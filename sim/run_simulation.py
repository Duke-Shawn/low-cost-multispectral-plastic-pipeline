"""Automated end-to-end simulation of the PLA vs PET device. One command, from the repo root:

    python sim/run_simulation.py                      # real PET vs PLA lab spectra (Zenodo), all LED sets, both profiles
    python sim/run_simulation.py --source db22        # PLA vs PETG scanner data (PETG is only a PET proxy)
    python sim/run_simulation.py --leds 1200,1300,1650 --threshold 0.7

Per scan: dark reading, white reference, LED-by-LED sweep, calibration, classification, PLA/PET/UNKNOWN decision, log.
Test samples never appear in training (leave-one-group-out). Other materials must be rejected as UNKNOWN.
"""
import argparse, json, pathlib, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pipeline as P, datasets as D

ROOT = pathlib.Path(__file__).resolve().parent.parent; OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
_ZEN = [ROOT / "data/__Mean_Spectra_Reflectance.csv", ROOT / "data/zenodo/__Mean_Spectra_Reflectance.csv"]   # repo layout, or a separate folder
PATHS = {"zenodo": next((q for q in _ZEN if q.exists()), _ZEN[0]),
         "db22": ROOT / "data/plastic_scanner/3D PRINT SCANS - DB22.csv"}
LED_SETS = {
    "2 LEDs: 1200, 1650":                       [1200, 1650],
    "3 LEDs: 1200, 1300, 1650 (literature)":    [1200, 1300, 1650],
    "4 LEDs: 1050, 1200, 1550, 1720 (PETG-derived)": [1050, 1200, 1550, 1720],
    "8 LEDs: 940 to 1720":                      [940, 1050, 1200, 1300, 1450, 1550, 1650, 1720],
}

def simulate(ds, leds, profile, seed, n_scans, copies, other_class=False):
    rng = np.random.default_rng(seed); ch = ds.channels(leds)
    known = ds.role == "known"; rows = []
    for g in sorted(set(ds.group[known])):
        tr = known & (ds.group != g); te = (ds.group == g)
        if other_class:                                              # everything that is not PLA/PET becomes class OTHER (training groups only)
            tr = (ds.group != g); lab_tr = np.where(ds.role[tr] == "known", ds.label[tr], "OTHER")
        else:
            lab_tr = ds.label[tr]
        clf = P.train(ch[tr], lab_tr, profile, len(leds), rng, copies)
        dev = P.Device(profile, len(leds), rng)                      # one fresh unit per fold
        for i in np.where(te)[0]:
            for s in range(n_scans):
                raw, refl = P.measure(dev, ch[i], rng)
                lab, conf, reason = P.decide(clf, refl, 0.0)
                _, _, dist = clf.predict(refl) if reason in ("ok", "out_of_distribution") else (None, 0, np.nan)
                rows.append(dict(profile=profile.name, group=g, sample=ds.sample[i], truth=ds.label[i], role=ds.role[i], scan=s,
                                 **{f"raw_{l}": v for l, v in zip(leds, raw)}, **{f"refl_{l}": v for l, v in zip(leds, refl)},
                                 label=lab, confidence=conf, ood_dist=dist, ood_tau=clf.tau, reason=reason,
                                 scan_seconds=dev.scan_seconds()))
    return pd.DataFrame(rows)

def apply_threshold(df, th):
    d = df.copy(); d["decision"] = np.where((d.reason == "ok") & (d.confidence >= th), d.label, "UNKNOWN"); return d

def metrics(d, classes, rng, n_boot=300):
    k, o = d[d.role == "known"], d[d.role == "unknown"]
    def stat(kk, oo):
        a = kk[kk.decision != "UNKNOWN"]
        return dict(coverage=len(a) / max(len(kk), 1),
                    acc_answered=(a.decision == a.truth).mean() if len(a) else np.nan,
                    macro_F1_answered=f1_score(a.truth, a.decision, average="macro", labels=classes, zero_division=0) if len(a) else np.nan,
                    known_rejected=1 - len(a) / max(len(kk), 1),
                    other_rejected=(oo.decision == "UNKNOWN").mean() if len(oo) else np.nan)
    base = stat(k, o); ks, os_ = k.groupby("sample"), o.groupby("sample"); kn, on = list(ks.groups), list(os_.groups)
    boots = []
    for _ in range(n_boot):                                        # cluster bootstrap: samples are the independent unit
        kk = pd.concat([ks.get_group(s) for s in rng.choice(kn, len(kn))]); oo = pd.concat([os_.get_group(s) for s in rng.choice(on, len(on))]) if on else o
        boots.append(stat(kk, oo))
    for m in ("acc_answered", "macro_F1_answered", "coverage", "other_rejected"):
        v = np.array([b[m] for b in boots], float); base[m + "_lo"], base[m + "_hi"] = np.nanpercentile(v, [2.5, 97.5])
    return base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="zenodo", choices=["zenodo", "db22"]); ap.add_argument("--leds", default=None)
    ap.add_argument("--threshold", type=float, default=0.65); ap.add_argument("--scans", type=int, default=10)
    ap.add_argument("--copies", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--other-class", action="store_true", help="train a third class OTHER from the non-PLA/PET materials")
    a = ap.parse_args()
    ds = D.load_zenodo(PATHS["zenodo"]) if a.source == "zenodo" else D.load_db22(PATHS["db22"])
    classes = ["PLA", "PET"] if a.source == "zenodo" else ["PLA", "PETG"]
    sets = {f"custom: {a.leds}": [int(x) for x in a.leds.split(",")]} if a.leds else LED_SETS
    known_n = int((ds.role == "known").sum()); unk = pd.Series(ds.label[ds.role == "unknown"]).value_counts().to_dict()
    print(f"source={a.source}: {known_n} known samples, other materials: {unk}")
    logs, rows = [], []
    for sname, leds in sets.items():
        for prof in (P.BENIGN, P.FIELD):
            df = simulate(ds, leds, prof, a.seed, a.scans, a.copies, a.other_class); df.insert(0, "led_set", sname); logs.append(df)
            m = metrics(apply_threshold(df, a.threshold), classes, np.random.default_rng(1))
            rows.append(dict(led_set=sname, n_leds=len(leds), profile=prof.name, threshold=a.threshold, **m)); print(sname, prof.name, {k: round(v, 2) for k, v in m.items() if "_lo" not in k and "_hi" not in k})
    tag = a.source + ("_otherclass" if a.other_class else ""); log = pd.concat(logs, ignore_index=True); log.to_csv(OUT / f"sim_{tag}_scan_log.csv", index=False)
    summ = pd.DataFrame(rows); summ.to_csv(OUT / f"sim_{tag}_summary.csv", index=False)
    sweep = []
    for (s, pr), g in log.groupby(["led_set", "profile"]):
        for th in np.linspace(0.5, 0.95, 10):
            m = metrics(apply_threshold(g, th), classes, np.random.default_rng(1), n_boot=0 + 1); sweep.append(dict(led_set=s, profile=pr, threshold=th, **{k: m[k] for k in ("coverage", "acc_answered", "other_rejected")}))
    pd.DataFrame(sweep).to_csv(OUT / f"sim_{tag}_threshold_sweep.csv", index=False)
    # per-material rejection for the report
    per = []
    for (s, pr), g in log.groupby(["led_set", "profile"]):
        d = apply_threshold(g, a.threshold)
        for mat, gg in d[d.role == "unknown"].groupby("truth"): per.append(dict(led_set=s, profile=pr, material=mat, n_samples=gg["sample"].nunique(), rejected=(gg.decision == "UNKNOWN").mean()))
    pd.DataFrame(per).to_csv(OUT / f"sim_{tag}_rejection_by_material.csv", index=False)
    # figure: LED set comparison
    fig, ax = plt.subplots(1, 3, figsize=(14, 4)); names = list(sets); x = np.arange(len(names)); w = 0.38
    for j, (prof, col) in enumerate([("benign", "tab:blue"), ("field", "tab:orange")]):
        s = summ[summ.profile == prof].set_index("led_set").loc[names]
        for k, (m, t) in enumerate([("acc_answered", "accuracy on answered scans"), ("coverage", "share of known scans answered"), ("other_rejected", "other materials rejected")]):
            err = np.vstack([s[m] - s[m + "_lo"], s[m + "_hi"] - s[m]]) if m + "_lo" in s else None
            ax[k].bar(x + (j - .5) * w, s[m], w, yerr=err, capsize=2, color=col, label=prof); ax[k].set_title(t, fontsize=10)
    for k in range(3): ax[k].set_xticks(x); ax[k].set_xticklabels([n.split(":")[0] for n in names], fontsize=8); ax[k].set_ylim(0, 1.05)
    ax[0].axhline(0.85, color="r", ls="--", lw=1, label="SRS 0.85"); ax[0].legend(fontsize=8)
    plt.suptitle(f"Simulated device, {tag} data, threshold {a.threshold} (error bars: 95% interval over samples)", fontsize=10); plt.tight_layout()
    plt.savefig(OUT / f"17_sim_{tag}_led_sets.png", dpi=150); plt.close()
    json.dump(dict(source=a.source, threshold=a.threshold, known_samples=known_n, other_materials=unk, summary=summ.round(3).to_dict("records")), open(OUT / f"sim_{tag}_summary.json", "w"), indent=2, default=float)

if __name__ == "__main__":
    main()
