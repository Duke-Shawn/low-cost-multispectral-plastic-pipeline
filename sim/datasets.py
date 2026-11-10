"""Dataset loaders for the simulation. Each loader returns a Dataset that can give the reflectance a sample would
show at any set of LED centre wavelengths."""
from dataclasses import dataclass
import numpy as np, pandas as pd

LED_FWHM_NM = 80.0   # ASSUMPTION: SWIR LEDs are broad; varied in Notebook 4 (40 to 120 nm)

def gaussian_channels(R, wl, centres, fwhm):
    s = fwhm / 2.355
    W = np.exp(-0.5 * ((wl[None, :] - np.asarray(centres, float)[:, None]) / s) ** 2)
    return R @ (W / W.sum(1, keepdims=True)).T

@dataclass
class Dataset:
    name: str
    sample: np.ndarray        # sample id per row
    label: np.ndarray         # PLA, PET (or PETG), or the name of another material
    group: np.ndarray         # grouping used so test samples are never in training (substrate or sample name)
    role: np.ndarray          # "known" (PLA/PET classes) or "unknown" (should be rejected)
    _channels: callable
    pct: np.ndarray = None
    def channels(self, led_nm):
        return self._channels(list(led_nm))

def load_zenodo(path, min_pct=15.0, fwhm=LED_FWHM_NM):
    """Holt (2024) NIR/SWIR library: real PET and PLA mixed into six substrates. 850 to 2400 nm, values scaled to <= 1."""
    z = pd.read_csv(path); wl = z["wavelength"].to_numpy(float)
    conc = {"0X15": .15, "0X5": .5, "1X5": 1.5, "5": 5., "15": 15., "50": 50., "100": 100., "0": 0.}
    rows = []
    for c in z.columns[1:]:
        sub, pl, cc = c.split("_")[:3]
        rows.append(dict(col=c, substrate=sub or "PURE", plastic=pl or "NONE", pct=conc[cc]))
    m = pd.DataFrame(rows)
    keep = ((m.plastic.isin(["PET", "PLA"])) & (m.pct >= min_pct)) | \
           ((m.plastic.isin(["PE", "PP", "PVC", "SBR"])) & (m.pct >= min_pct)) | (m.plastic == "NONE")
    m = m[keep].reset_index(drop=True)
    R = z[m.col].to_numpy().T
    role = np.where(m.plastic.isin(["PET", "PLA"]), "known", "unknown")
    return Dataset("zenodo", m.col.to_numpy(), m.plastic.to_numpy(), m.substrate.to_numpy(), role,
                   lambda leds: gaussian_channels(R, wl, leds, fwhm), m.pct.to_numpy())

def load_db22(path):
    """Plastic Scanner DB22 scans: PLA and PETG (a PET proxy). The eight LED channels are measured directly."""
    d = pd.read_csv(path); d = d[d.PlasticType.isin(["PLA", "PETG", "TPU", "ASA", "ABS", "STONEFILL"])].reset_index(drop=True)
    bands = [940, 1050, 1200, 1300, 1450, 1550, 1650, 1720]
    X = d[[f"nm{b}" for b in bands]].to_numpy(float)
    role = np.where(d.PlasticType.isin(["PLA", "PETG"]), "known", "unknown")
    import hashlib                                   # 5 stable folds by sample name, so repeat scans of one sample stay together
    fold = np.array([f"fold{int(hashlib.md5(n.encode()).hexdigest(), 16) % 5}" for n in d.Name])
    return Dataset("db22", d.Name.to_numpy(), d.PlasticType.to_numpy(), fold, role,
                   lambda leds: X[:, [bands.index(l) for l in leds]])
