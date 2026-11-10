# Automated end-to-end simulation

Run from the repo root: `python sim/run_simulation.py` (about 1 minute). Add `--other-class` to train a third class OTHER (PE, PP, PVC, SBR, plain background) so other materials are refused, `--source db22` for the PLA vs PETG scanner data, `--leds 1200,1300,1650` for one custom LED set, `--threshold 0.7` to change the confidence threshold.

**Per scan** the simulated device does: dark reading, white reference, LED-by-LED sweep, calibration to reflectance, classification, a PLA / PET / UNKNOWN decision with a confidence score and an out-of-distribution gate, and a log row. This is the state flow planned for the ESP32 prototype.

**Test design.** Test samples are never in training (leave-one-substrate-out for the Zenodo data, 5 sample-grouped folds for the scanner data). Each sample is scanned 10 times by a fresh simulated unit. Other materials (PE, PP, PVC, SBR and plain substrates in the Zenodo run; TPU, ASA, ABS and stonefill in the scanner run) must be rejected as UNKNOWN. Confidence intervals resample whole samples, because scans of one sample are not independent.

**Files:** `datasets.py` (loaders and the LED-channel model), `pipeline.py` (device, calibration, classifier, decision), `run_simulation.py` (experiment, tables, figures), `run_holdout_polymer.py` (rejection of a plastic never seen).

**All hardware numbers in `pipeline.py` are assumptions, not measurements** (LED signal, noise, ambient light, drift, distance variation, LED width). Replace them with values measured on the prototype before quoting any accuracy as a device result.

Outputs in `results/`: `sim_<source>_scan_log.csv`, `sim_<source>_summary.csv` and `.json`, `sim_<source>_threshold_sweep.csv`, `sim_<source>_rejection_by_material.csv`, and figure `17_sim_<source>_led_sets.png`.

**Other plastics.** `python sim/run_holdout_polymer.py` (a few minutes) holds one polymer out of training completely and checks whether the device still refuses to label it, with and without the OTHER class. Output: `results/sim_holdout_polymer.csv`.
