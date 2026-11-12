"""Builds simulation.ipynb (run: python build_notebook.py && jupyter nbconvert --execute --inplace simulation.ipynb)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PLA vs PET: simulating the NIR LED scanner

**Project:** Low-Cost Multispectral Pipeline for Distinguishing PLA from PET in Resource-Constrained Recycling

This notebook simulates the project's scanner (NIR LEDs, an InGaAs photodiode and an Arduino) to find which LED bands it needs. It compares the standard Plastic Scanner LEDs with a two-band design, and checks why an off-the-shelf spectral chip (AS7265x) was not used. It uses **real public data** from the [Plastic Scanner data repository](https://github.com/Plastic-Scanner/data):

| Dataset | What it is | Used for |
|---|---|---|
| `20230419_avantes_spectrometer_fifth_dataset` | Lab NIR reflectance spectra, 1014–1901 nm (19 PLA, 105 PET scans) | The "true" spectra we simulate from |
| `20230328_LEDspectra_avantes_spectrometer_dataset` | Measured emission spectra of the Plastic Scanner LEDs | Realistic LED bands for the scanner |
| `20230419_DB2.1_fourth_dataset` | Real 8-LED scanner readings of the **same samples** | Checking the simulation against real hardware |
| `20240915_3Dprintplastic` | Real LED scanner readings of 3D-printed PLA vs PETG | Extra real-hardware check |

**How the simulation works:** each real spectrum R(λ) is multiplied by an LED's emission spectrum E(λ) and the photodiode's response D(λ), then integrated. That gives the number the device would read for that band. Device noise is then added: overall gain changes (distance, lighting), per-LED brightness drift, and read noise.

**Evaluation rule:** all scans of one physical plastic piece stay in the same cross-validation fold (*group* k-fold), so every score is on pieces the model has never seen. Metrics: accuracy and macro-F1 (macro-F1 matters because there are far fewer PLA than PET scans).""")

code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt, os, warnings
import plasim as ps
warnings.filterwarnings('ignore')
os.makedirs('figures', exist_ok=True); os.makedirs('results', exist_ok=True)
PET_C, PLA_C, GREY, INK, INK2 = '#2a78d6', '#eb6834', '#8f8e89', '#0b0b0b', '#52514e'
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#c9c8c2', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': '#ebeae6', 'grid.linewidth': 0.8, 'font.size': 10,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold', 'legend.frameon': False})
SUMMARY = []   # collects one row per experiment for results/summary.csv
def log(experiment, setup, model, r, note=''):
    SUMMARY.append({'experiment': experiment, 'setup': setup, 'model': model,
                    'accuracy': round(r['accuracy'], 3), 'macro_f1': round(r['macro_f1'], 3), 'note': note})""")

md("""## 1. The data: what separates PLA from PET?

The left plot shows raw reflectance; the right removes each scan's overall brightness (mean log), leaving only the *shape*. PET has a sharp, deep dip near **1660 nm** (aromatic C–H bond, from PET's benzene ring). PLA has no benzene ring: its dip is weaker and sits nearer **1690–1700 nm**. The grey curves are the measured emission spectra of the Plastic Scanner LEDs.""")

code("""wl, R, meta = ps.load_avantes()
y, g = meta.y.values, meta['sample'].values
print(f'{len(R)} scans, {wl.min():.0f}-{wl.max():.0f} nm, {len(wl)} wavelengths')
print(meta.groupby('type').agg(scans=('file', 'size'), pieces=('sample', 'nunique')))

leds_native = ps.led_spectra_native()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for t, c in [('PET', PET_C), ('PLA', PLA_C)]:
    m = (meta.type == t).values
    L = np.log(R[m]); Lc = L - L.mean(1, keepdims=True)
    for a, Y in [(ax[0], R[m]), (ax[1], Lc)]:
        mu, sd = Y.mean(0), Y.std(0)
        a.fill_between(wl, mu - sd, mu + sd, color=c, alpha=0.18, lw=0)
        a.plot(wl, mu, color=c, lw=2, label=f'{t} (mean ± 1 sd)')
for k, (x, e) in leds_native.items():
    sel = (x >= 1000) & (x <= 1900)
    ax[0].plot(x[sel], e[sel] * 0.35, color=GREY, lw=1)
    if e[sel].size and e[sel].max() > 0.5:
        xp = x[sel][e[sel].argmax()] + {'1650': -22, '1720': 30}.get(k, 0)
        ax[0].text(xp, 0.37, k, ha='center', fontsize=8, color=INK2)
ax[0].set(title='Reflectance (grey: Plastic Scanner LED emission)', xlabel='Wavelength (nm)', ylabel='Reflectance vs reference tile')
ax[1].set(title='Spectral shape (brightness removed)', xlabel='Wavelength (nm)', ylabel='log reflectance − scan mean')
for a in ax:
    a.axvspan(1640, 1710, color='#ebeae6', zorder=0)
ax[1].annotate('PET aromatic C–H dip\\n~1660 nm', xy=(1662, -0.29), xytext=(1400, -0.38), fontsize=9, color=INK,
               arrowprops=dict(arrowstyle='->', color=INK2))
ax[0].legend(loc='upper left')
plt.tight_layout(); plt.savefig('figures/01_spectra.png', dpi=200, bbox_inches='tight'); plt.show()""")

md("""## 2. Upper bound: the full spectrum (lab spectrometer)

Before reducing to a few bands, check how well the *full* spectrum separates PLA from PET. This is the best a sensor could hope for. PLS-DA is the classic chemometrics baseline; SVM is the comparison.""")

code("""for name, m in [('PLS-DA', ps.PLSDA(5)), ('SVM (RBF)', ps.models()['SVM (RBF)'])]:
    r = ps.group_cv(m, R, y, g)
    log('Full spectrum, 223 wavelengths', 'Lab spectrometer', name, r)
    print(f'{name:10s} accuracy {r["accuracy"]:.3f}  macro-F1 {r["macro_f1"]:.3f}')""")

md("""## 3. The scanner with the standard Plastic Scanner LEDs

The simulated device uses the LEDs' **measured** emission spectra. Only LEDs whose light falls inside the spectrometer range (1014–1901 nm) can be simulated:""")

code("""leds = ps.load_led_spectra(wl)
D = ps.ingaas_response(wl)
cov = {k: ps.band_coverage(wl, v) for k, v in leds_native.items()}
print(pd.Series(cov, name='share of LED light inside 1014-1901 nm').round(2).to_string())
LED6 = [k for k, c in cov.items() if c > 0.95]
X6, names6, _ = ps.band_readings(wl, R, {k: leds[k] for k in LED6}, D)
print('Simulated LEDs:', names6, '| 940 and 1050 nm cannot be simulated from this dataset')""")

md("""Each classifier is tested at four device-noise levels (see `ps.NOISE_LEVELS`): *ideal* (no noise), *low* (5% gain, 1% drift), *medium* (10% gain, 2% drift, 1% read noise), *high* (20% gain, 4% drift, 3% read noise).""")

code("""rows = []
for lvl in ps.NOISE_LEVELS:
    for name, m in ps.models().items():
        r = ps.group_cv(m, X6, y, g, augment_level=lvl, center=True)
        rows.append({'noise': lvl, 'model': name, 'accuracy': r['accuracy'], 'macro_f1': r['macro_f1']})
        if lvl == 'medium': log('6 Plastic Scanner LEDs (1200-1720 nm), medium noise', 'Standard LEDs (simulated)', name, r)
tab = pd.DataFrame(rows)
print(tab.pivot(index='model', columns='noise', values='macro_f1')[list(ps.NOISE_LEVELS)].round(3))""")

md("""**Reading this:** with the standard Plastic Scanner LEDs, PLA vs PET reaches only about 0.6–0.75 macro-F1. Look back at the spectra plot: these LEDs are **broad** (60–180 nm wide) and none is centred on the narrow 1660 nm PET dip, so the key feature is smeared out. They were chosen to sort many plastics, not this specific pair.""")

md("""## 4. Does the simulation match real hardware?

The DB2.1 dataset scanned **the same plastic pieces** with a real LED scanner. Three checks:
1. Real scanner, cross-validated (what the hardware actually achieves).
2. Train on *simulated* readings only, test on *real* readings (no calibration at all).
3. Correlation between simulated and real readings, piece by piece.""")

code("""real, rbands = ps.load_db21_real()
yr, gr = real.y.values, real['sample'].values
b6 = ['nm1200', 'nm1300', 'nm1450', 'nm1550', 'nm1650', 'nm1720']
print(real.groupby('PlasticType').agg(scans=('Name', 'size'), pieces=('sample', 'nunique')))

svm = ps.models()['SVM (RBF)']
r_real6 = ps.group_cv(svm, real[b6].values, yr, gr, center=True)
r_sim6 = ps.group_cv(svm, X6, y, g, augment_level='low', center=True)
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
Xa, ya, _ = ps.augment(X6, y, g, 'medium', 20)
m = clone(svm).fit(ps.features(Xa, True), ya)
p = m.predict(ps.features(real[b6].values, True))
r_transfer = {'accuracy': accuracy_score(yr, p), 'macro_f1': f1_score(yr, p, average='macro'), 'cm': confusion_matrix(yr, p)}
log('6 LEDs, real DB2.1 hardware', 'Standard LEDs (real scanner)', 'SVM (RBF)', r_real6)
log('Train on simulation, test on real hardware', 'Standard LEDs (sim -> real)', 'SVM (RBF)', r_transfer, 'no calibration')
check = pd.DataFrame({'Simulated (low noise)': r_sim6, 'Real hardware': r_real6, 'Sim-trained, tested on real': r_transfer}).T[['accuracy', 'macro_f1']]
print(check.astype(float).round(3))

sm = pd.DataFrame(ps.features(X6, True), columns=b6).assign(s=g).groupby('s').mean()
rm = pd.DataFrame(ps.features(real[b6].values, True), columns=b6).assign(s=gr).groupby('s').mean()
j = sm.index.intersection(rm.index)
corr = pd.Series({b: np.corrcoef(sm.loc[j, b], rm.loc[j, b])[0, 1] for b in b6}, name='r')
print(f'\\nPer-piece correlation, simulated vs real band shape ({len(j)} pieces):'); print(corr.round(2).to_string())""")

md("""**Reading this:** the simulation is in the same range as the real hardware but slightly pessimistic (about 0.64 vs 0.76 macro-F1), and both sit below the 0.80 target with these LEDs. A model trained *only* on simulated data still classifies real scanner readings well above chance (0.69 macro-F1) with no calibration at all. The weak per-piece correlations show the limit: the lab spectrometer and the scanner see each piece from a different spot and angle. That is why the project's final step is calibrating on a small set of your own device's readings.""")

md("""## 5. Contribution 2: what is the fewest bands that still works?

### 5a. Best subsets of the 6 real LEDs
Every combination (63 subsets) is tested; the best one for each size is kept.""")

code("""subs = ps.best_subsets(X6, y, g, names6, svm, level='medium', center=True)
best_real = subs.sort_values('macro_f1', ascending=False).groupby('k').head(1).sort_values('k')
print(best_real[['k', 'bands', 'accuracy', 'macro_f1']].round(3).to_string(index=False))""")

md("""### 5b. Designing better bands: where should the LEDs be?
Here every 25 nm from 1025 to 1700 nm is a *candidate* band (1700 nm is where a standard InGaAs photodiode stops seeing light; going further needs an expensive extended-range detector) (40 nm wide, like an LED with a bandpass filter). Greedy forward selection adds the band that helps most, one at a time. To keep the score honest, **selection is repeated inside each training fold** (nested cross-validation), so the test pieces never influence which bands are chosen.""")

code("""cand = {str(c): ps.gaussian(wl, c, 40) for c in range(1025, 1701, 25)}
Xc, namesc, _ = ps.band_readings(wl, R, cand, D)
nested, picks = ps.nested_greedy(Xc, y, g, namesc, svm, level='medium', max_k=4)
print(nested.round(3).to_string(index=False))
print('\\nBands picked in each outer fold (in order):')
for i, p in enumerate(picks, 1): print(f'  fold {i}: {" -> ".join(p)} nm')
freq = pd.Series([b for p in picks for b in p]).value_counts()
print('\\nMost often picked:', ', '.join(f'{b} nm (x{n})' for b, n in freq.head(5).items()))
for _, rw in nested.iterrows():
    log(f'{int(rw.k)} designed band(s), nested selection, medium noise', 'Designed bands (simulated)', 'SVM (RBF)', rw)""")

md("""### 5c. How narrow do the bands need to be?
The bands picked most often are re-simulated at different widths. Real SWIR LEDs are about 60–180 nm wide on their own; narrower bands need a bandpass filter in front of the photodiode or LED.""")

code("""top = [int(b) for b in freq.index[:4]]
rows = []
for fw in [20, 40, 80, 120]:
    Xw, _, _ = ps.band_readings(wl, R, {str(c): ps.gaussian(wl, c, fw) for c in top}, D)
    for lvl in ['low', 'medium', 'high']:
        r = ps.group_cv(svm, Xw, y, g, augment_level=lvl)
        rows.append({'FWHM (nm)': fw, 'noise': lvl, 'macro_f1': r['macro_f1']})
width = pd.DataFrame(rows).pivot(index='FWHM (nm)', columns='noise', values='macro_f1')[['low', 'medium', 'high']]
print('Bands:', top, 'nm'); print(width.round(3))
print('(selection bias note: these bands were chosen on all data; treat 5b as the unbiased score)')""")

code("""fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.1, 1]})
ax[0].plot(best_real.k, best_real.macro_f1, '-o', color=GREY, lw=2, ms=8, label='Plastic Scanner LEDs (best subset)')
ax[0].plot(nested.k, nested.macro_f1, '-o', color=PET_C, lw=2, ms=8, label='Designed 40 nm bands (nested CV)')
ax[0].axhline(0.80, color=INK2, lw=1, ls='--'); ax[0].text(6, 0.81, 'SRS target 0.80', ha='right', fontsize=8, color=INK2)
full = [s for s in SUMMARY if s['experiment'].startswith('Full') and s['model'] == 'SVM (RBF)'][0]['macro_f1']
ax[0].axhline(full, color=INK2, lw=1, ls=':'); ax[0].text(6, full + 0.01, f'full spectrum {full:.2f}', ha='right', fontsize=8, color=INK2)
ax[0].set(title='Accuracy vs number of bands (medium noise)', xlabel='Number of bands', ylabel='Macro-F1 (unseen pieces)', ylim=(0.4, 1.02), xticks=range(1, 7))
ax[0].legend(loc='lower right')
for fw, c in zip(width.index, ['#1c5aa6', PET_C, '#7fb0ec', '#bcd5f5']):
    ax[1].plot(['low', 'medium', 'high'], width.loc[fw], '-o', lw=2, ms=8, color=c, label=f'{fw} nm wide')
ax[1].axhline(0.80, color=INK2, lw=1, ls='--')
ax[1].set(title=f'Band width matters (bands {", ".join(map(str, top))} nm)', xlabel='Device noise', ylabel='Macro-F1', ylim=(0.4, 1.02))
ax[1].legend(loc='lower left')
plt.tight_layout(); plt.savefig('figures/02_bands_vs_accuracy.png', dpi=200, bbox_inches='tight'); plt.show()""")

md("""## 6. Why not an off-the-shelf chip? (AS7265x, 410–940 nm)

The AS7265x's 18 channels stop at 940 nm, and the spectrometer data starts at 1014 nm, so **it cannot be simulated from these spectra**. `ps.AS7265X_NM` and `ps.band_readings()` are ready to run the moment visible/NIR spectra (400–1000 nm) of PLA and PET are available, for example from the HZDR dataset.

What we *can* do with real data: the DB2.1 scanner has a **940 nm** LED, which is the AS7265x's top channel. Using it alone, plus 940 + 1050 nm, shows how much PLA/PET information lives at the edge of the chip's range.""")

code("""for cols, label in [(['nm940'], '940 nm only (AS7265x top channel)'), (['nm940', 'nm1050'], '940 + 1050 nm')]:
    r = ps.group_cv(svm, real[cols].values, yr, gr, center=len(cols) > 1)
    log(label + ', real DB2.1 hardware', 'AS7265x proxy (real scanner)', 'SVM (RBF)', r)
    print(f'{label:36s} accuracy {r["accuracy"]:.3f}  macro-F1 {r["macro_f1"]:.3f}')
print('Coverage check for AS7265x channels in this dataset:', sum(wl.min() <= c <= wl.max() for c in ps.AS7265X_NM), 'of 18')""")

md("""**Reading this:** 940 nm alone is no better than guessing (macro-F1 about 0.4). PLA and PET are both clear, colourless polymers in the visible range; their chemical differences show up beyond 1100 nm. So the AS7265x was **not built**: it shows what a popular low-cost chip cannot do, and why the design uses two filtered SWIR bands instead.""")

md("""## 7. Extra real-hardware check: 3D-printed PLA vs PETG
PETG is glycol-modified PET, a harder case. This uses the Plastic Scanner handheld device's real readings (8 LEDs).""")

code("""p3, b3 = ps.load_3dprint_real()
print(p3.groupby('PlasticType').agg(scans=('Name', 'size'), pieces=('sample', 'nunique')))
r3 = ps.group_cv(svm, p3[b3].values, p3.y.values, p3['sample'].values, center=True)
log('8 LEDs, PLA vs PETG prints, real handheld', 'Standard LEDs (real handheld)', 'SVM (RBF)', r3, 'PETG not PET')
print(f'accuracy {r3["accuracy"]:.3f}  macro-F1 {r3["macro_f1"]:.3f}')""")

md("""## 8. Confusion matrices for the poster""")

code("""two = [int(b) for b in picks[0][:2]]
Xbest, _, _ = ps.band_readings(wl, R, {str(c): ps.gaussian(wl, c, 40) for c in two}, D)
cms = [('Full spectrum (lab)', ps.group_cv(svm, R, y, g)['cm']),
       ('Standard 6 LEDs', ps.group_cv(svm, X6, y, g, augment_level='medium', center=True)['cm']),
       (f'Designed 2 bands ({two[1]} + {two[0]} nm)', ps.group_cv(svm, Xbest, y, g, augment_level='medium')['cm'])]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (t, cm) in zip(ax, cms):
    pct = cm / cm.sum(1, keepdims=True)
    a.imshow(pct, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j_ in range(2):
            a.text(j_, i, f'{pct[i, j_]:.0%}\\n({cm[i, j_]})', ha='center', va='center', fontsize=10,
                   color='white' if pct[i, j_] > 0.6 else INK)
    a.set(title=t, xticks=[0, 1], yticks=[0, 1], xticklabels=['PET', 'PLA'], yticklabels=['PET', 'PLA'], xlabel='Predicted', ylabel='True')
    a.grid(False)
plt.tight_layout(); plt.savefig('figures/03_confusion_matrices.png', dpi=200, bbox_inches='tight'); plt.show()""")

md("""## 9. Summary""")

code("""summary = pd.DataFrame(SUMMARY)
summary.to_csv('results/summary.csv', index=False)
pd.set_option('display.max_colwidth', 70)
summary""")

md("""### Findings
1. **PLA and PET are separable with NIR.** The full lab spectrum gives 0.97 macro-F1 on unseen pieces. The key feature is PET's sharp aromatic C–H dip near 1660 nm, against PLA's weaker dip near 1690–1700 nm.
2. **Off-the-shelf Plastic Scanner LEDs are not enough for this pair.** Simulated: about 0.56–0.59 macro-F1 at medium noise. Real hardware on the same pieces: 0.76. Both fall below the 0.80 SRS target, because the LEDs are 60–180 nm wide and none sits on the 1650–1700 nm feature.
3. **Two well-placed bands beat six broad ones (contribution 2).** With nested cross-validation, every fold picked the same bands, 1700 → 1675 → 1650 nm. Just 2 bands (1700 + 1675 nm) reach about 0.91 macro-F1, above the target.
4. **The bands must be narrow.** At 40 nm wide or less, macro-F1 stays above about 0.8 even at high noise. At 80 nm or wider it falls below the target. In hardware, put narrow bandpass filters (1675 and 1700 nm) on a broad 1650 nm LED, or on the photodiode.
5. **An off-the-shelf AS7265x chip was ruled out.** Its 18 channels stop at 940 nm, below where PLA and PET differ, and the real 940 nm channel alone gives 0.41 macro-F1 (no better than chance).
6. **Final design:** two 1650 nm SWIR LEDs behind 1675 nm and 1700 nm bandpass filters (about 40 nm wide), one InGaAs photodiode, a transimpedance amplifier and an ADS1115, driven by an Arduino. See `../docs/Prototype_Hardware_Design.pdf` and `../firmware/prototype_B_led_scanner/`.

### Limits
- Only 9 PLA pieces (19 scans) exist in the spectrometer dataset, so scores carry real uncertainty. More PLA spectra would tighten them.
- The noise model is a reasonable assumption, not measured from your device. Re-fit it once your prototype gives repeat readings.
- The InGaAs detector response is an approximation of a typical datasheet curve.""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "simulation.ipynb")
print("wrote simulation.ipynb")
