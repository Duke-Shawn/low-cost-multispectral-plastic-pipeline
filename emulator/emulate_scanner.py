#!/usr/bin/env python3
"""
emulate_scanner.py - serial data emulator for the PLA vs PET Prototype B scanner.

Produces exactly the CSV lines that firmware/prototype_B_led_scanner/prototype_B_led_scanner.ino
prints over USB serial, so logging and classification software can be built and tested before
the real optics arrive.

    proto,sample,rep,units,nm1675,nm1700
    B,1,1,refl,0.71640,0.66350

How a reading is made (SIMULATION, not a measurement):
    real lab reflectance spectrum (Plastic Scanner Avantes data, 1014-1901 nm)
      x filtered-LED band (Gaussian, centre 1675 / 1700 nm, 40 nm FWHM)
      x InGaAs photodiode response
      -> band reflectance -> assumed device noise (gain, per-band drift, read noise)
All noise values are ASSUMPTIONS taken from prototype_sim/plasim.py ("medium" level).

Usage
    python emulate_scanner.py --samples 20 --reps 5 --out run.csv
    python emulate_scanner.py --samples 4 --delay 0.2          # print to screen like the Serial Monitor
    python emulate_scanner.py --serial COM7                    # write to a virtual COM port (needs pyserial)
    python emulate_scanner.py --selftest                       # quality check QC9
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [   # works inside the research repo (../prototype_sim) and the website repo (../../prototype_sim)
    os.path.join(HERE, "..", "prototype_sim", "data", "avantes_pla_pet_reflectance.csv"),
    os.path.join(HERE, "..", "..", "prototype_sim", "data", "avantes_pla_pet_reflectance.csv"),
]
DEFAULT_DATA = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])
HEADER = "proto,sample,rep,units,nm1675,nm1700"
BANDS_NM = (1675, 1700)
FWHM_NM = 40.0
NOISE = {"ideal": (0.00, 0.000, 0.000), "low": (0.05, 0.010, 0.005),
         "medium": (0.10, 0.020, 0.010), "high": (0.20, 0.040, 0.030)}   # gain sd, drift sd, read sd


def ingaas_response(wl: np.ndarray) -> np.ndarray:
    """Approximate InGaAs photodiode responsivity (same model as plasim.py)."""
    rise = np.clip((wl - 850) / 700, 0, 1) * 0.5 + 0.5
    cutoff = 1 / (1 + np.exp((wl - 1680) / 18))
    cuton = 1 / (1 + np.exp(-(wl - 880) / 15))
    return rise * cutoff * cuton


def gaussian(wl: np.ndarray, centre: float, fwhm: float) -> np.ndarray:
    sig = fwhm / 2.3548
    return np.exp(-0.5 * ((wl - centre) / sig) ** 2)


def load_spectra(path: str):
    d = pd.read_csv(path)
    d = d[d["type"].isin(["PLA", "PET"])].reset_index(drop=True)
    wcols = [c for c in d.columns if c not in ("sample", "type", "scan", "file")]
    wl = np.array([float(c) for c in wcols])
    return wl, d[wcols].values.astype(float), d[["sample", "type"]].astype(str)


def band_reflectance(wl, R):
    D = ingaas_response(wl)
    out = []
    for c in BANDS_NM:
        w = gaussian(wl, c, FWHM_NM) * D
        out.append((R * w).sum(axis=1) / w.sum())
    return np.column_stack(out)


class Emulator:
    """Plays the role of the Arduino: stores dark/white references, then 'measures' samples."""

    def __init__(self, data_path: str, noise: str = "medium", seed: int = 42):
        self.wl, self.R, self.meta = load_spectra(data_path)
        self.bands = band_reflectance(self.wl, self.R)
        self.g_sd, self.d_sd, self.n_sd = NOISE[noise]
        self.rng = np.random.default_rng(seed)
        self.drift = self.rng.normal(1, self.d_sd, len(BANDS_NM))   # per-LED brightness for this session
        self.sample_id = 1

    def _raw(self, refl):
        """Volts at the ADC for a given true reflectance (assumed 3.0 V full scale for the white tile)."""
        gain = self.rng.normal(1, self.g_sd)
        read = self.rng.normal(0, self.n_sd, len(BANDS_NM))
        return 3.0 * refl * gain * self.drift + 3.0 * read

    def lines(self, n_samples: int, reps: int, label_file: str | None = None):
        """Yield firmware-format lines: header, comments for references, then sample rows."""
        yield "# Prototype B ready. Commands: d w m n h  [EMULATED]"
        yield HEADER
        dark = np.mean([self._raw(np.zeros(2)) for _ in range(5)], axis=0)
        yield "# dark ref stored"
        white = np.mean([self._raw(np.ones(2)) for _ in range(5)], axis=0)
        yield "# white ref stored"
        labels = []
        idx = self.rng.choice(len(self.bands), size=n_samples, replace=n_samples > len(self.bands))
        for k in idx:
            for r in range(1, reps + 1):
                v = self._raw(self.bands[k])
                span = white - dark
                refl = np.where(span > 0.0005, (v - dark) / span, 0.0)
                yield f"B,{self.sample_id},{r},refl,{refl[0]:.5f},{refl[1]:.5f}"
            labels.append((self.sample_id, self.meta.iloc[k]["type"], self.meta.iloc[k]["sample"]))
            self.sample_id += 1
        if label_file:   # ground truth kept SEPARATE from the device output, as on the real bench
            pd.DataFrame(labels, columns=["sample", "true_type", "source_piece"]).to_csv(label_file, index=False)


def selftest(data_path: str) -> int:
    """QC9: header matches the firmware, values are positive and within the source data range (the
    Avantes spectra are relative to a reference tile, so shiny PET can read above 1.0), 100 rows in < 5 s."""
    t0 = time.perf_counter()
    rows = [l for l in Emulator(data_path).lines(20, 5) if not l.startswith("#")]
    dt = time.perf_counter() - t0
    header_ok = rows[0] == HEADER
    data = [r.split(",") for r in rows[1:]]
    vals = np.array([[float(x) for x in r[4:]] for r in data])
    fmt_ok = all(r[0] == "B" and r[3] == "refl" and len(r) == 6 for r in data)
    range_ok = bool(((vals > 0) & (vals < 2.6)).all())   # source data is relative to a reference tile and reaches about 2.5
    print(f"QC9 header matches firmware : {header_ok}")
    print(f"QC9 row format (6 fields)   : {fmt_ok}")
    print(f"QC9 rows produced           : {len(data)}")
    print(f"QC9 values in plausible range: {range_ok}  (min {vals.min():.3f}, max {vals.max():.3f})")
    print(f"QC9 time for {len(data)} rows      : {dt:.2f} s (target < 5 s) -> {dt < 5}")
    ok = header_ok and fmt_ok and range_ok and len(data) == 100 and dt < 5
    print("QC9 RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA, help="Avantes PLA/PET reflectance CSV")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--reps", type=int, default=5, help="repeat scans per sample (firmware REPS = 5)")
    p.add_argument("--noise", choices=NOISE, default="medium")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delay", type=float, default=0.0, help="seconds between lines, to mimic serial timing")
    p.add_argument("--out", help="write lines to this file instead of the screen")
    p.add_argument("--labels", help="also write the true PLA/PET labels to this CSV (for testing a classifier)")
    p.add_argument("--serial", help="write to this serial port, e.g. COM7 or /dev/ttyUSB0 (needs pyserial)")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)

    if not os.path.exists(a.data):
        sys.exit(f"Spectra file not found: {a.data}\nUse --data to point at avantes_pla_pet_reflectance.csv")
    if a.selftest:
        return selftest(a.data)

    emu = Emulator(a.data, a.noise, a.seed)
    sink = None
    if a.serial:
        import serial   # pip install pyserial
        sink = serial.Serial(a.serial, 115200)
    f = open(a.out, "w", encoding="utf-8") if a.out else None
    for line in emu.lines(a.samples, a.reps, a.labels):
        if sink:
            sink.write((line + "\n").encode())
        elif f:
            f.write(line + "\n")
        else:
            print(line, flush=True)
        if a.delay:
            time.sleep(a.delay)
    if f:
        f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
