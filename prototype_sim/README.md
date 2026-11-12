# PLA vs PET: scanner simulation

Simulates the project's low-cost NIR scanner (SWIR LEDs, an InGaAs photodiode and an Arduino) on real public spectra, to find which LED bands it needs to tell PLA from PET. The simulation is checked against real LED-scanner readings of the same plastic pieces.

**Final design:** two 1650 nm SWIR LEDs behind 1675 nm and 1700 nm bandpass filters (about 40 nm wide), one InGaAs photodiode, a transimpedance amplifier and an ADS1115. Full details: `../docs/Prototype_Hardware_Design.pdf`; firmware: `../firmware/prototype_B_led_scanner/`.

An off-the-shelf AS7265x spectral chip (18 bands, 410–940 nm) was also considered and ruled out (see the results below).

## Key results (unseen pieces, group cross-validation)

| Setup | Macro-F1 |
|---|---|
| Full lab spectrum, 1014–1901 nm (upper bound) | 0.97 |
| 6 standard Plastic Scanner LEDs, simulated (medium noise) | 0.56–0.59 |
| Same 6 LEDs, **real scanner** | 0.76 |
| **2 designed bands (1675 + 1700 nm, 40 nm wide)**, nested CV | **0.91** |
| AS7265x proxy: real 940 nm channel only | 0.41 (no better than chance) |

**Main finding:** two narrow bands placed on PET's aromatic C–H feature (about 1650–1700 nm) beat six broad off-the-shelf LEDs, and they meet the 0.80 macro-F1 target. See `simulation.ipynb`, section 9, for all findings and limits.

![bands](figures/02_bands_vs_accuracy.png)

## Run it

```bash
pip install -r requirements.txt
# then open simulation.ipynb in VS Code, pick the .venv kernel, and click Run All
```

| File | What it is |
|---|---|
| `simulation.ipynb` | The full, executed analysis, with explanations |
| `plasim.py` | Loading, LED/detector physics, noise model, group CV, band selection |
| `build_notebook.py` | Regenerates the notebook |
| `figures/` | Poster-ready figures (200 dpi) |
| `results/summary.csv` | Every experiment's accuracy and macro-F1 |
| `data/` | The public data used, packed into 5 CSV files |

## Data

All data comes from the Plastic Scanner open data repository, <https://github.com/Plastic-Scanner/data> (commit `d07d5f8`, Sept 2024). Folders used: `20230419_avantes_spectrometer_fifth_dataset`, `20230419_DB2.1_fourth_dataset`, `20230328_LEDspectra_avantes_spectrometer_dataset` and `20240915_3Dprintplastic`. The repository has no licence file; credit the Plastic Scanner project when you use it.

## Limits

- Only 9 PLA pieces (19 scans) in the spectrometer data.
- The noise model is assumed, not measured. Re-fit it once the prototype exists.
- The AS7265x couldn't be fully simulated: no PLA/PET spectra in 400–1000 nm were available. `plasim.AS7265X_NM` with `band_readings()` will run if such spectra are added.

## 2D virtual lab bench (backup)

Double-click `bench/virtual_lab_bench.html`. It shows the scanner next to the AS7265x reference chip: pick a plastic piece, press **Scan on both**, and watch the LEDs, LCD and serial monitor. Switch the scanner between **6 standard LEDs** and **2 designed bands**.

To rebuild it after changing the models: `python bench/make_bench_data.py`, then `python bench/build_bench.py`.

## Virtual Lab Bench 3D (main presentation demo)

Double-click `bench3d/virtual_lab_bench_3d.html` (works offline; use Chrome or Edge, charger plugged in, F11 for fullscreen).

- One device on a 3D bench: the NIR LED scanner, switchable between **6 standard LEDs** and **2 designed bands**.
- Load a PLA, PET or mystery piece, then **Scan**, **Race both LED sets**, **Scan this piece 20×**, or **Test 20 random pieces**.
- Views: Eye/Camera, X-ray light paths, Exploded parts, floating spectrum, camera presets, quality switch.
- Each scan averages 5 flashes per band, like the firmware. Verdicts come from the notebook's SVM models, each trained without the piece it judges; confidence below 70% shows as UNSURE.
- Source code is in `bench3d/src` (rebuild: `npm install three@0.160.0 esbuild@0.20.2`, then `python build.py`).

The 2D bench in `bench/` is the backup.

## Firmware

`../firmware/prototype_B_led_scanner` is set for the designed version: two 1650 nm LEDs behind 1675 nm and 1700 nm bandpass filters, one InGaAs photodiode, an MCP6002 transimpedance amplifier and an ADS1115 ADC.

