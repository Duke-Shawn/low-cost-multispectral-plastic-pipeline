"""
plasim.py - simulation helpers for the PLA vs PET low-cost multispectral project.

Data (in ./data): from the Plastic Scanner open data repository, github.com/Plastic-Scanner/data
  avantes_pla_pet_reflectance.csv     <- 20230419_avantes_spectrometer_fifth_dataset (PLA + PET scans)
  db21_led_readings.csv               <- 20230419_DB2.1_fourth_dataset/measurement.csv (same pieces)
  led_emission_*.csv                  <- 20230328_LEDspectra_avantes_spectrometer_dataset
  3dprint_handheld_led_readings.csv   <- 20240915_3Dprintplastic (PLA vs PETG prints)

Pipeline:  real spectrum R(lambda)  x  LED emission E_i(lambda)  x  detector response D(lambda)
           -> band reading  -> device noise (gain, drift, read noise)  -> log features -> classifier
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASSES = ["PET", "PLA"]          # label 0 = PET, 1 = PLA
SEED = 42

# AS7265x channel centres (nm); the datasheet gives ~20 nm FWHM per channel
AS7265X_NM = [410, 435, 460, 485, 510, 535, 560, 585, 610,
              645, 680, 705, 730, 760, 810, 860, 900, 940]
LED_FILES = ["led_emission_940_1050.csv", "led_emission_1200_1720.csv"]


# --------------------------------------------------------------------------- loading
def load_avantes(types=("PLA", "PET")) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Lab spectrometer reflectance (Avantes, 1014-1901 nm). Returns wavelengths (nm),
    reflectance matrix (scans x wavelengths, relative to the reference tile), metadata."""
    d = pd.read_csv(os.path.join(DATA, "avantes_pla_pet_reflectance.csv"))
    d = d[d.type.isin(types)].reset_index(drop=True)
    wcols = [c for c in d.columns if c not in ("sample", "type", "scan", "file")]
    meta = d[["sample", "type", "scan", "file"]].copy()
    meta["sample"] = meta["sample"].astype(str)
    meta["y"] = (meta.type == "PLA").astype(int)
    return np.array([float(c) for c in wcols]), d[wcols].values.astype(float), meta


def _led_tables():
    for fname in LED_FILES:
        d = pd.read_csv(os.path.join(DATA, fname), skiprows=5)
        d = d.rename(columns={d.columns[0]: "wl"}).dropna()
        for c in d.columns[1:]:
            y = np.clip(d[c].values - np.percentile(d[c].values, 10), 0, None)   # remove dark baseline
            yield c.replace("nm", ""), d.wl.values, y / y.max()


def load_led_spectra(wl_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Measured LED emission spectra, interpolated onto wl_grid."""
    return {k: np.interp(wl_grid, x, y, left=0, right=0) for k, x, y in _led_tables()}


def led_spectra_native() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """LED spectra on their own wavelength axis (for plotting and coverage checks)."""
    return {k: (x, y) for k, x, y in _led_tables()}


def load_db21_real(types=("PLA", "PET")) -> tuple[pd.DataFrame, list[str]]:
    """Real DB2.1 8-LED readings, converted to reflectance using the white-reference scans."""
    d = pd.read_csv(os.path.join(DATA, "db21_led_readings.csv"))
    bands = ["nm940", "nm1050", "nm1200", "nm1300", "nm1450", "nm1550", "nm1650", "nm1720"]
    ref = d[d.PlasticType.str.lower().str.startswith("ref", na=False)][bands].mean()
    s = d[d.PlasticType.isin(types) & ~d.Name.astype(str).str.contains("PETG")].copy()   # PETG is logged as PET here
    s[bands] = s[bands] / ref
    s["sample"] = s.Name.str.split("_").str[0]
    s["y"] = (s.PlasticType == "PLA").astype(int)
    return s.reset_index(drop=True), bands


def load_3dprint_real() -> tuple[pd.DataFrame, list[str]]:
    """Real handheld LED-scanner readings of 3D-printed PLA vs PETG (PETG = glycol-modified PET)."""
    d = pd.read_csv(os.path.join(DATA, "3dprint_handheld_led_readings.csv"))
    bands = ["nm940", "nm1050", "nm1200", "nm1300", "nm1450", "nm1550", "nm1650", "nm1720"]
    s = d[d.PlasticType.isin(["PLA", "PETG"])].copy()
    s["sample"] = s.Name
    s["y"] = (s.PlasticType == "PLA").astype(int)
    return s.reset_index(drop=True), bands


# --------------------------------------------------------------------------- physics
def ingaas_response(wl: np.ndarray) -> np.ndarray:
    """Approximate relative responsivity of a standard InGaAs photodiode (900-1700 nm)."""
    rise = np.clip((wl - 850) / 700, 0, 1) * 0.5 + 0.5          # ~0.5 at 850 -> 1.0 at 1550
    cutoff = 1 / (1 + np.exp((wl - 1680) / 18))                   # falls off past ~1680 nm
    cuton = 1 / (1 + np.exp(-(wl - 880) / 15))
    return rise * cutoff * cuton


def gaussian(wl: np.ndarray, centre: float, fwhm: float) -> np.ndarray:
    sig = fwhm / 2.3548
    return np.exp(-0.5 * ((wl - centre) / sig) ** 2)


def band_readings(wl: np.ndarray, R: np.ndarray, weights: dict[str, np.ndarray],
                  detector: np.ndarray | None = None, min_coverage: float = 0.5):
    """Integrate each spectrum against each band's weight E_i*D. Bands whose weight lies mostly
    outside the measured wavelength range are dropped (returned in `skipped`)."""
    D = np.ones_like(wl) if detector is None else detector
    cols, names, skipped = [], [], []
    for name, w in weights.items():
        w = w * D
        if w.sum() <= 0:
            skipped.append(name); continue
        names.append(name)
        cols.append((R * w).sum(axis=1) / w.sum())
    return (np.column_stack(cols) if cols else np.empty((len(R), 0))), names, skipped


def band_coverage(wl: np.ndarray, native: tuple[np.ndarray, np.ndarray]) -> float:
    """Fraction of an LED's emitted power that falls inside [wl.min(), wl.max()]."""
    x, y = native
    inside = (x >= wl.min()) & (x <= wl.max())
    return float(y[inside].sum() / y.sum())


# --------------------------------------------------------------------------- noise model
NOISE_LEVELS = {
    #            gain sd  band drift sd  read noise sd (relative)
    "ideal":    (0.00,    0.000,         0.000),
    "low":      (0.05,    0.010,         0.005),
    "medium":   (0.10,    0.020,         0.010),
    "high":     (0.20,    0.040,         0.030),
}


def augment(X: np.ndarray, y: np.ndarray, groups: np.ndarray, level: str = "medium",
            n_virtual: int = 20, rng: np.random.Generator | None = None):
    """Make n_virtual noisy device scans per real spectrum.
    gain  : distance / lighting / sample tilt (same for all bands of a scan)
    drift : per-LED brightness change (temperature, ageing)
    read  : detector + ADC noise"""
    rng = rng or np.random.default_rng(SEED)
    g_sd, d_sd, n_sd = NOISE_LEVELS[level]
    Xr = np.repeat(X, n_virtual, axis=0)
    gain = rng.normal(1, g_sd, (len(Xr), 1))
    drift = rng.normal(1, d_sd, Xr.shape)
    read = rng.normal(0, n_sd, Xr.shape) * Xr.mean(axis=1, keepdims=True)
    Xn = np.clip(Xr * gain * drift + read, 1e-4, None)
    return Xn, np.repeat(y, n_virtual), np.repeat(groups, n_virtual)


def features(X: np.ndarray, center: bool = False) -> np.ndarray:
    """log reflectance; differences of logs = band ratios, which cancel overall gain.
    center=True subtracts each scan's mean log (removes gain explicitly; needs >= 2 bands)."""
    L = np.log(np.clip(X, 1e-4, None))
    if center and L.shape[1] >= 2:
        L = L - L.mean(axis=1, keepdims=True)
    return L


# --------------------------------------------------------------------------- models
def models() -> dict:
    return {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
        "Random forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=SEED)),
    }


class PLSDA:
    """PLS-DA baseline: PLS regression on the 0/1 label, threshold 0.5."""
    def __init__(self, n_components=5):
        self.n_components = n_components
    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.pls = PLSRegression(self.n_components).fit(self.sc.transform(X), y.astype(float))
        return self
    def predict(self, X):
        return (self.pls.predict(self.sc.transform(X)).ravel() > 0.5).astype(int)
    def get_params(self, deep=False):
        return {"n_components": self.n_components}
    def set_params(self, **p):
        self.__dict__.update(p); return self


def group_cv(model, X, y, groups, n_splits=5, augment_level=None, n_virtual=20, center=False,
             seed=SEED, raw_X=True):
    """Stratified GROUP k-fold: all scans of one physical sample stay in the same fold,
    so the model is always tested on plastic pieces it has never seen.
    If augment_level is given, X holds noise-free band readings; noise is added separately
    to train and test folds (train and test noise are independent draws)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    y_true, y_pred = [], []
    for tr, te in cv.split(X, y, groups):
        Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
        Xte, yte = X[te], y[te]
        if augment_level is not None:
            Xtr, ytr, _ = augment(Xtr, ytr, gtr, augment_level, n_virtual, rng)
            Xte, yte, _ = augment(Xte, yte, groups[te], augment_level, max(5, n_virtual // 4), rng)
        if raw_X:
            Xtr, Xte = features(Xtr, center), features(Xte, center)
        m = clone(model) if not isinstance(model, PLSDA) else PLSDA(model.n_components)
        m.fit(Xtr, ytr)
        y_true.append(yte); y_pred.append(m.predict(Xte))
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    return {"accuracy": accuracy_score(yt, yp), "macro_f1": f1_score(yt, yp, average="macro"),
            "cm": confusion_matrix(yt, yp, labels=[0, 1])}


def best_subsets(X, y, groups, names, model, level="medium", max_k=None, n_virtual=12, center=False):
    """Exhaustive search over all band subsets; best macro-F1 for each subset size k."""
    max_k = max_k or len(names)
    rows = []
    for k in range(1, max_k + 1):
        for idx in itertools.combinations(range(len(names)), k):
            r = group_cv(model, X[:, idx], y, groups, augment_level=level, n_virtual=n_virtual,
                         center=center and k >= 2)
            rows.append({"k": k, "bands": " + ".join(names[i] for i in idx),
                         "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})
    return pd.DataFrame(rows)


def greedy_forward(X, y, groups, names, model, level="medium", max_k=5, n_virtual=12):
    """Greedy forward selection over many candidate bands (for the 'ideal LED' scan)."""
    chosen, rows = [], []
    for k in range(1, max_k + 1):
        best = None
        for j in range(len(names)):
            if j in chosen:
                continue
            idx = chosen + [j]
            r = group_cv(model, X[:, idx], y, groups, augment_level=level, n_virtual=n_virtual)
            if best is None or r["macro_f1"] > best[1]["macro_f1"]:
                best = (j, r)
        chosen.append(best[0])
        rows.append({"k": k, "added": names[best[0]], "bands": " + ".join(names[i] for i in chosen),
                     "accuracy": best[1]["accuracy"], "macro_f1": best[1]["macro_f1"]})
    return pd.DataFrame(rows)


def nested_greedy(X, y, groups, names, model, level="medium", max_k=4, n_virtual=10,
                  outer_splits=5, seed=SEED):
    """Unbiased estimate for 'choose the best k bands': band selection is repeated INSIDE each
    outer training fold (the test samples never influence which bands are picked).
    Returns per-k scores and how often each band was picked."""
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    per_k = {k: ([], []) for k in range(1, max_k + 1)}
    picks = []
    for tr, te in outer.split(X, y, groups):
        sel = greedy_forward_inner(X[tr], y[tr], groups[tr], model, level, max_k, n_virtual, seed)
        picks.append([names[i] for i in sel])
        for k in range(1, max_k + 1):
            idx = sel[:k]
            Xtr, ytr, _ = augment(X[tr][:, idx], y[tr], groups[tr], level, n_virtual, rng)
            Xte, yte, _ = augment(X[te][:, idx], y[te], groups[te], level, 5, rng)
            m = clone(model).fit(features(Xtr), ytr)
            per_k[k][0].append(yte); per_k[k][1].append(m.predict(features(Xte)))
    rows = []
    for k, (yt, yp) in per_k.items():
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        rows.append({"k": k, "accuracy": accuracy_score(yt, yp), "macro_f1": f1_score(yt, yp, average="macro")})
    return pd.DataFrame(rows), picks


def greedy_forward_inner(X, y, groups, model, level, max_k, n_virtual, seed):
    chosen = []
    for _ in range(max_k):
        best = None
        for j in range(X.shape[1]):
            if j in chosen:
                continue
            r = group_cv(model, X[:, chosen + [j]], y, groups, n_splits=4, augment_level=level,
                         n_virtual=n_virtual, seed=seed)
            if best is None or r["macro_f1"] > best[1]:
                best = (j, r["macro_f1"])
        chosen.append(best[0])
    return chosen
