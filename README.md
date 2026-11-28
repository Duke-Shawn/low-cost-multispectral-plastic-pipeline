# Low-Cost Multispectral Pipeline for Distinguishing PLA from PET in Resource-Constrained Recycling

Final-year project, BSc Computer Science, Uganda Christian University (UCU).

**Status: preliminary.** This repository contains simulation studies on public spectral data and an automated simulation of the planned device.
No physical sensor has been used yet. All numbers come from the files in `results/` and `prototype_sim/results/`, produced by the notebooks and scripts in this repository.

**Current headline (simulation on public data, 27 Nov 2026):** two narrow bands at **1675 and 1700 nm** (40 nm wide, on PET's aromatic C–H feature) reach **macro-F1 0.91** on plastic pieces held out of training (nested CV), against 0.97 for a full laboratory spectrum. Six standard Plastic Scanner LEDs reach 0.56–0.59 in simulation and 0.76 on real scanner data. See `prototype_sim/`.

The project follows design science research in two design cycles: **Stage 1, digital prototype** (device simulation, 3D virtual bench, firmware, serial emulator, Wokwi circuit simulation; working) and **Stage 2, physical bench scanner** (design, wiring and firmware done; optics awaited).

## Research question
Can a low-cost spectral sensor separate PLA bioplastic from PET well enough to be useful in a resource-constrained recycling setting,
and how few bands or LEDs does that take?

## Gap and contributions
Low-cost handheld NIR studies mostly omit PLA, a growing contaminant in PET recycling. This project makes two contributions:
1. A PLA vs PET study specifically with a low-cost device.
2. The fewest bands or LEDs that still separate them, which directly lowers hardware cost.

## Notebooks and what they show

Run order: `01` to `05` (each runs top to bottom in a few minutes). `python sim/run_simulation.py` reproduces the simulation tables without a notebook.

| Notebook | Question | Data | Headline result |
| --- | --- | --- | --- |
| `01_zenodo_pla_pet_sensor_simulation` | Can simulated AS7265x and AS7421 channels separate PET from PLA on unseen backgrounds? | Zenodo lab library (Holt 2024) | At 15% plastic and above, simulated AS7265x 0.81 and AS7421 0.85 accuracy; the two chips cannot be told apart |
| `02_plastic_scanner_pla_petg` | How well does a model separate PLA from PETG on a real scanner, and how fast does that fall under sensor disturbance? | Plastic Scanner DB22, 68 samples | Best macro-F1 0.71 (accuracy 0.79, always-PLA baseline 0.74). PLS-DA near chance. SRS target not met |
| `03_minimum_band_selection` | How few LEDs on that data? | Same | About 4 LEDs match 8 (macro-F1 about 0.70). **These bands did not transfer to real PET** |
| `04_real_pet_vs_pla_led_bands` | Full-spectrum baseline vs reduced LED sets on **real PET and PLA** | Zenodo lab library (Holt 2024) | At 15% plastic and above (n=26): full spectrum 0.92 to 1.00, 8 LEDs 0.96, 3 LEDs (1200/1300/1650) 0.96, 2 LEDs (1200/1650) 1.00, PETG-derived 4 LEDs 0.73. 1650 nm is the key LED. Across all concentrations (n=74): full spectrum 0.84, 8 LEDs 0.81, 3 LEDs 0.78 |
| `05_end_to_end_simulation` | What would the finished device do? | Zenodo, plus scanner data as a proxy run | Simulated 3-LED device answers 87% to 95% of PLA/PET scans at 0.99 to 1.00 accuracy. With an OTHER class, about 85% of other materials are refused (52% to 65% without it), and 76% to 85% of a plastic never seen in training. Rubber (SBR) is the weakest case |

**Read these caveats with any number.**
- **PETG is not PET.** Notebooks 2 and 3 and the `--source db22` simulation use PETG as a proxy. Notebook 4 shows bands chosen on PETG do not work on real PET.
- Notebook 4 and the main simulation use **26 independent samples** at 15% plastic and above, scaled laboratory spectra and ideal Gaussian LED channels (width assumed 80 nm). Real sensor data will be harder.
- **All hardware numbers in the simulation are assumptions.**
- Only four other materials (PE, PP, PVC, SBR) exist in the Zenodo library, so "a plastic never seen" is tested on four cases. Real recycling streams contain many more.
- **Update:** the AS7265x was later **ruled out** for PLA vs PET. In `prototype_sim/`, its 940 nm channel scored macro-F1 0.41 (chance) on real scanner data, because PLA and PET differ near 1660 nm, beyond its range. (Notebook 1's 860/900/940 nm result, about 0.92 at 15% plastic and above, used only 3 of its 18 channels on pre-processed lab spectra.)
- Below about 15% plastic accuracy falls, and no LED set reaches the SRS target across all concentrations except the 8-LED set at about 0.81.

## Automated simulation (`sim/`)
`python sim/run_simulation.py --other-class` simulates the planned device flow for every scan: dark reading, white reference, LED-by-LED sweep, calibration, classification, a PLA / PET / UNKNOWN decision with a confidence score, and a log row.
Test samples are never in training. Other materials must be refused as UNKNOWN. `python sim/run_holdout_polymer.py` holds one plastic out of training completely and checks that it is still refused.
See `sim/README.md`. A three-class model for the microcontroller is written to `results/esp32_model_3led.h`.

## Two-band design and Stage 1 digital prototype
| Folder | What it is |
| --- | --- |
| `prototype_sim/` | Scanner simulation on real Avantes lab spectra, checked against real LED-scanner readings; band selection; the 0.91 two-band result; 2D and 3D virtual lab benches (`bench3d/virtual_lab_bench_3d.html`) |
| `firmware/prototype_B_led_scanner/` | Arduino firmware for the bench scanner (two 1650 nm LEDs behind 1675/1700 nm filters, InGaAs photodiode, MCP6002 amplifier, ADS1115 ADC) |
| `emulator/emulate_scanner.py` | Serial data emulator: prints the firmware's CSV (`proto,sample,rep,units,nm1675,nm1700`) from the real spectra with assumed noise, so software can be tested before the optics arrive. `--selftest` runs check QC9 |
| `wokwi/` | Wokwi Arduino circuit simulation with a custom "SWIR Sensor" chip whose readings come from the real spectra. Live: https://wokwi.com/projects/481888649253960705. Its on-screen PLA/PET rule (one ratio threshold) is a demo only; it is not the reported result |

Final hardware design: `docs/Prototype_Hardware_Design.pdf`. Limits: only 9 PLA pieces (19 scans) in the spectrometer data; the device noise model is assumed; PETG is not PET.

## Interactive demo
`demo/pla_pet_demo.html` is a self-contained page (open it in a browser, no install). It simulates a scan with the 3-LED device model from Notebook 5 and shows the device states, raw counts, the sample spectrum and the PLA / PET / UNKNOWN answer with a confidence score.
The classifier in the demo is trained on all samples, including the other plastics, so use the held-out numbers in Notebook 5 for any accuracy claim.

## Data
Holt, Z. (2024). *NIR/SWIR Spectral Library of Plastic-Substrate Mixtures* (version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14419753
Licence: CC BY 4.0. The record lists a related journal article: https://doi.org/10.1016/j.envpol.2025.126426. See `data/DATA_SOURCE.md`.

Files used: `__Mean_Spectra_Reflectance.csv` and `__Mean_Spectra_Absorption_der1.csv` (850 to 2400 nm, 1 nm step, 228 samples each).

What it contains for this project: 37 PET and 37 PLA mean spectra. They are made of one pure sample per plastic plus mixtures at six concentrations (0.15% to 50%)
in six backgrounds (three soils, crushed cement, oak leaf powder, deionised water). Spectra were pre-processed by the authors (continuum removal, SNV, smoothing).

Plastic Scanner scan data (Notebooks 2 and 3, `--source db22`): https://github.com/Plastic-Scanner/Data (folder `data/20240915_3Dprintplastic`).
Download it into `data/plastic_scanner/`. It is not redistributed here.

## Method for Notebook 1
1. Decode sample names into substrate, plastic and concentration.
2. Simulate each chip by averaging the laboratory spectrum into the chip's channels (Gaussian bands). Only channels that lie fully inside the library range (850 nm and above) are simulated:
   3 of the 18 AS7265x channels and 40 of the AS7421's.
3. Evaluate with **leave-one-substrate-out cross-validation**, so every prediction is made on a background the model has not seen.
4. Report accuracy with a 95% Wilson confidence interval, macro-F1, and a label-permutation test against chance.
   Primary model: logistic regression on SNV-normalised channels. Secondary: random forest. All configurations that were run are reported.
5. Three stages: all concentrations, an operational scope (at least 15% plastic, 26 samples), and derivative features.

## Results of Notebook 1 (logistic regression, tested on unseen substrates)

| Scope | Features | Accuracy | 95% CI |
|---|---|---|---|
| All concentrations (n = 74) | Full lab spectrum (reference) | 0.80 (59/74) | 0.69 to 0.87 |
| All concentrations (n = 74) | AS7265x simulated (3 channels) | 0.72 (53/74) | 0.60 to 0.81 |
| All concentrations (n = 74) | AS7421 simulated (40 channels) | 0.65 (48/74) | 0.54 to 0.75 |
| At least 15% plastic (n = 26) | Full lab spectrum (reference) | 0.92 (24/26) | 0.76 to 0.98 |
| At least 15% plastic (n = 26) | AS7265x simulated (3 channels) | 0.81 (21/26) | 0.62 to 0.91 |
| At least 15% plastic (n = 26) | AS7421 simulated (40 channels) | 0.85 (22/26) | 0.66 to 0.94 |

![Accuracy by stage](results/04_accuracy_by_stage.png)

Main observations:
- Simulated reflectance channels separate PET from PLA above chance on unseen backgrounds, and accuracy rises with plastic concentration.
- The two chips are **not distinguishable** on these data (paired tests, p between 0.42 and 1.0). The direction of the difference even flips between scopes.
- Derivative features did not give a reliable improvement; the largest apparent gains are inside the confidence intervals.
- Accuracy depends strongly on the background (cement and water are hardest).

![Accuracy by concentration](results/06_accuracy_by_concentration.png)

## Limitations
- The Zenodo library holds **one pure PET and one pure PLA sample**. Every other row is the same plastic diluted into a background. Nothing here tests different products, colours, ageing or thickness.
- Pre-processed laboratory spectra are easier than raw sensor counts. Hardware accuracy will be lower.
- Simulated chips use ideal Gaussian channels. The device simulation adds noise, drift and distance effects, but all of its numbers are assumptions.
- The library starts at 850 nm, so most of the AS7265x's visible channels could not be simulated.
- Many configurations were evaluated on small samples. The best single score is optimistic by selection.
- Supplier listings suggest the AS7421 is discontinued.

## Evaluation history
An earlier version of this project used a random 70/30 split and a 26-sample test of 8 samples. Samples from the same substrate appeared in both train and test sets, so those figures were not comparable to held-out-substrate results and have been superseded by this evaluation.

## Roadmap
- [x] Dataset inventory and selection
- [x] Chip simulation and leave-one-substrate-out evaluation (Notebook 1)
- [x] Real PET vs PLA LED-band analysis and end-to-end device simulation (Notebooks 4 and 5)
- [x] Systematic literature review: gap evidence for low-cost sensing in Africa
- [ ] Check raw ASD spectra for readings below 850 nm
- [ ] Add further real PET and PLA spectral sources
- [x] Two-band design (1675 + 1700 nm) selected in simulation; AS7265x ruled out
- [x] Stage 1 digital prototype: device simulation, virtual benches, firmware, serial emulator, Wokwi simulation
- [ ] Stage 2 bench scanner on Arduino (optics supplied by the university), white-reference calibration
- [ ] Hardware validation on real PLA and PET items (subject to supervisor approval)

## Repository layout
```
README.md
requirements.txt
01_zenodo_pla_pet_sensor_simulation.ipynb   simulated AS7265x / AS7421 chips on the Zenodo library
02_plastic_scanner_pla_petg.ipynb           PLA vs PETG (PET proxy) on real scanner data
03_minimum_band_selection.ipynb             fewest LEDs on the scanner data
04_real_pet_vs_pla_led_bands.ipynb          real PET vs PLA, full spectrum vs LED sets
05_end_to_end_simulation.ipynb              automated device simulation
prototype_sim/                              two-band scanner simulation, virtual lab benches (main result)
firmware/                                   Arduino firmware for the bench scanner
emulator/                                   serial data emulator (firmware CSV from real spectra)
wokwi/                                      Wokwi circuit simulation with a real-spectra sensor chip
docs/                                       hardware design
sim/                                        simulation code (pipeline, datasets, run scripts)
demo/                                       interactive browser demo
data/                                       Zenodo CSV files (plastic_scanner/ is not committed)
results/                                    figures and result tables
```

## Reproduce
```
pip install -r requirements.txt
python sim/run_simulation.py --other-class
```
Place the two Zenodo CSV files in `data/`, open a notebook and choose Run All. Figures and tables are written to `results/`.

## Citation and AI assistance
If you use the data, cite the dataset above. The code was written for academic assessment. AI assistance (Claude, by Anthropic) was used for parts of the analysis code, the simulation, the demo, the emulator and the Wokwi simulation.