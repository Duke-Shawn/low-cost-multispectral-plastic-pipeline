"""Does the OTHER class reject a plastic it has NEVER seen? Hold out one polymer completely, train on the rest, test on it.

    python sim/run_holdout_polymer.py
"""
import pathlib, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pipeline as P, datasets as D, run_simulation as RS

ROOT = RS.ROOT; OUT = RS.OUT
SETS = {"3 LEDs: 1200, 1300, 1650": [1200, 1300, 1650],
        "4 LEDs: 1200, 1300, 1650, 1720": [1200, 1300, 1650, 1720],
        "8 LEDs: 940 to 1720": [940, 1050, 1200, 1300, 1450, 1550, 1650, 1720]}
POLYMERS = ["PE", "PP", "PVC", "SBR"]
TH = 0.65

def run(ds, leds, profile, held, mode, seed=0, n_scans=10, copies=30):
    """mode 'two' = no OTHER class (old model). 'other' = OTHER class trained on the remaining polymers + plain substrate."""
    rng = np.random.default_rng(seed); ch = ds.channels(leds)
    train = np.isin(ds.label, ["PET", "PLA"]) | ((ds.role == "unknown") & (ds.label != held))
    if mode == "two": train = np.isin(ds.label, ["PET", "PLA"])
    lab = np.where(np.isin(ds.label[train], ["PET", "PLA"]), ds.label[train], "OTHER")
    clf = P.train(ch[train], lab, profile, len(leds), rng, copies); dev = P.Device(profile, len(leds), rng)
    rows = []
    for i in np.where(ds.label == held)[0]:
        for _ in range(n_scans):
            _, refl = P.measure(dev, ch[i], rng); d, c, reason = P.decide(clf, refl, TH)
            rows.append(dict(decision=d, reason=reason))
    r = pd.DataFrame(rows); return (r.decision == "UNKNOWN").mean(), (r.decision == "PLA").mean(), (r.decision == "PET").mean()

if __name__ == "__main__":
    ds = D.load_zenodo(RS.PATHS["zenodo"]); out = []
    for sname, leds in SETS.items():
        for prof in (P.BENIGN, P.FIELD):
            for held in POLYMERS:
                for mode in ("two", "other"):
                    rej, as_pla, as_pet = run(ds, leds, prof, held, mode)
                    out.append(dict(led_set=sname, profile=prof.name, held_out_polymer=held, model="2 classes (PLA, PET)" if mode == "two" else "3 classes (+ OTHER, polymer never seen)",
                                    rejected_as_unknown=rej, labelled_PLA=as_pla, labelled_PET=as_pet))
    res = pd.DataFrame(out); res.to_csv(OUT / "sim_holdout_polymer.csv", index=False)
    pv = res.pivot_table(index=["led_set", "profile", "model"], columns="held_out_polymer", values="rejected_as_unknown").round(2)
    pv["mean"] = pv.mean(axis=1).round(2); print(pv.to_string())
