"""Builds bench_data.js for the virtual lab bench (run from the prototype_sim folder:
python bench/make_bench_data.py). Every model is trained with one fold of plastic pieces held
out; the page uses, for each piece, the model that never saw it."""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plasim as ps

wl, R, meta = ps.load_avantes(); y = meta.y.values; g = meta["sample"].values
leds = ps.load_led_spectra(wl); D = ps.ingaas_response(wl)
B6 = ["1200", "1300", "1460", "1550", "1650", "1720"]
X6, _, _ = ps.band_readings(wl, R, {k: leds[k] for k in B6}, D)
X2, _, _ = ps.band_readings(wl, R, {"1675": ps.gaussian(wl, 1675, 40), "1700": ps.gaussian(wl, 1700, 40)}, D)
real, _ = ps.load_db21_real()
a940 = real.groupby("sample").nm940.apply(list).to_dict()
a_type = real.groupby("sample").y.first().to_dict()

cv = StratifiedGroupKFold(5, shuffle=True, random_state=ps.SEED)
fold_of = {s: f for f, (_, te) in enumerate(cv.split(X6, y, g)) for s in set(g[te])}
rng = np.random.default_rng(1)

def feat(X, center):
    L = np.log(np.clip(X, 1e-4, None))
    return L - L.mean(1, keepdims=True) if center else L

def export(sc, lr):
    return {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0])}

from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

def export_svm(sc, cal):
    """RBF SVM + sigmoid calibration, exported so the page can run it:
    f = sum(coef_i * exp(-gamma * |sv_i - x|^2)) + b ;  P(PLA) = 1 / (1 + exp(a * f + c))"""
    inner = cal.calibrated_classifiers_[0]
    svm, sig = inner.estimator, inner.calibrators[0]
    return {"kind": "svm", "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
            "sv": svm.support_vectors_.round(5).tolist(), "coef": svm.dual_coef_[0].round(5).tolist(),
            "b": float(svm.intercept_[0]), "gamma": float(svm._gamma), "a": float(sig.a_), "c": float(sig.b_)}

def svm_proba(m, F):
    Z = (F - np.array(m["mean"])) / np.array(m["scale"])
    K = np.exp(-m["gamma"] * ((Z[:, None, :] - np.array(m["sv"])[None]) ** 2).sum(-1))
    f = K @ np.array(m["coef"]) + m["b"]
    return 1 / (1 + np.exp(m["a"] * f + m["c"]))

models = {}
for name, X, center in [("B6", X6, True), ("B2", X2, False)]:
    models[name] = []
    for f in range(5):
        tr = np.array([fold_of[s] != f for s in g])
        Xa, ya, _ = ps.augment(X[tr], y[tr], g[tr], "medium", 10, rng)
        F = feat(Xa, center); sc = StandardScaler().fit(F)
        cal = CalibratedClassifierCV(SVC(C=10, gamma="scale", class_weight="balanced"), method="sigmoid", cv=3, ensemble=False).fit(sc.transform(F), ya)
        m = export_svm(sc, cal)
        chk = np.abs(svm_proba(m, F[:200]) - cal.predict_proba(sc.transform(F[:200]))[:, 1]).max()
        assert chk < 5e-4, ("export mismatch", name, f, chk)
        models[name].append(m)
models["A"] = []
for f in range(5):
    trs = [s for s in a940 if fold_of.get(s, -1) != f]
    xs = np.log([v for s in trs for v in a940[s]]).reshape(-1, 1)
    ys = np.array([a_type[s] for s in trs for _ in a940[s]])
    sc = StandardScaler().fit(xs)
    models["A"].append(export(sc, LogisticRegression(class_weight="balanced").fit(sc.transform(xs), ys)))

samples = []
for s in sorted(set(g), key=lambda s: (meta.type.values[g == s][0], s)):
    idx = np.where(g == s)[0]
    samples.append({"id": s, "type": meta.type.values[idx[0]], "fold": fold_of[s],
                    "b6": [[round(float(v), 5) for v in X6[i]] for i in idx],
                    "b2": [[round(float(v), 5) for v in X2[i]] for i in idx],
                    "a940": [round(float(v), 5) for v in a940.get(s, [])],
                    "spec": [round(float(v), 4) for v in R[idx[0]][::2]]})
out = {"wl": [round(float(w), 1) for w in wl[::2]], "b6": B6, "b2": ["1675", "1700"],
       "noise": {k: list(v) for k, v in ps.NOISE_LEVELS.items()}, "models": models, "samples": samples}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_data.js")
with open(path, "w") as fh:
    fh.write("window.BENCH_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("wrote", path, os.path.getsize(path), "bytes,", len(samples), "pieces")
