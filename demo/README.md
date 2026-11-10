# Interactive demo

Double-click `pla_pet_demo.html`. It opens in any browser and works offline (no Python, no install).

1. Pick a sample (or press **Mystery sample**), then press **Scan sample**.
2. Watch the device states, the 3 LEDs lighting in turn, the raw counts, the spectrum with the LED windows, and the PLA / PET / UNKNOWN answer with confidence.
3. Change the device conditions (ambient light, distance, noise, confidence needed) and scan again. **Scan 20 times** fills the log with repeated scans, and **Download log** saves a CSV.

**What it is:** the simulated 3-LED device and classifier from Notebook 5 (`sim/pipeline.py`), ported to the browser. Sample reflectances come from real laboratory spectra (Zenodo library, Holt 2024).

**What it is not:** a built sensor. Device noise, ambient light and distance effects are assumed. The classifier in the demo was trained on all samples, including the other plastics, so its scores are optimistic. Quote the held-out numbers from Notebook 5 instead (about 85% of other materials refused on unseen backgrounds, 76% to 85% for a plastic never seen, 3 LEDs). Try scanning the SBR (rubber) samples to see the weakest case.

When the real sensor exists, the same page layout can show real counts instead of simulated ones.
