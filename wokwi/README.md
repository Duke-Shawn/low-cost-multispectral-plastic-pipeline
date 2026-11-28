# Wokwi simulation: PLA vs PET two-band scanner (Stage 1 digital prototype)

Arduino Uno + a custom Wokwi chip ("SWIR Sensor") that stands in for the two filtered
1650 nm LEDs (1675 / 1700 nm, 40 nm) + InGaAs photodiode + amplifier of the bench scanner.

## How the readings are made
- Each of the 44 samples is a real piece from the public Plastic Scanner Avantes spectra
  (9 PLA pieces = samples 0-8, 35 PET pieces = samples 9-43; see `sample_key.csv`).
- Its spectrum is integrated over each filter band with the same model as
  `emulator/emulate_scanner.py` (Gaussian band x InGaAs response), averaged per piece.
- The chip adds assumed read noise. Per-LED brightness drift is not simulated because the
  real scanner removes it with a white reference.
- **This is a simulation of the device. No sensor was used.**

Live project: https://wokwi.com/projects/481888649253960705

## What the Arduino does
dark reading -> 1675 nm LED -> 1700 nm LED, 3 repeats, CSV to Serial
(`proto,sample,rep,units,nm1675,nm1700`), then a DEMO rule on the ratio R1700/R1675:
PET above 1.014, PLA below, UNKNOWN within +/-0.015. PET's C-H dip near 1660-1675 nm makes
its ratio higher. The threshold was chosen on the same 44 pieces, so it is optimistic.
The project's reported result (macro-F1 0.91) is the SVM in prototype_sim/, not this rule.

## Differences from the bench scanner
- The custom chip replaces the optics and photodiode.
- The Uno's 10-bit ADC (A0) replaces the 16-bit ADS1115.
- The verdict is printed in the Serial Monitor (the laptop side of the real device).
- The SCAN button is on D12 (with GND.1 next to it) so the wiring has no crossings.

## Files
sketch.ino, diagram.json, swir-sensor.chip.c, swir-sensor.chip.json, libraries.txt
(no extra libraries), sample_key.csv. To run: wokwi.com -> new Arduino Uno project -> create
these files with the same names -> paste -> press play -> click the chip to pick a sample ->
press SCAN.

## Checked (27 Nov 2026)
Sample 0 (PLA piece A): ratio 0.976 and 0.982 on two runs -> PLA (spectrum value 0.979).
A PET piece (123): ratio 1.048 -> PET (spectrum value 1.043).
