"""Automated PLA-vs-PET sensing pipeline: device model, calibration, classifier, decision.

Mirrors the firmware flow planned for the ESP32 prototype:
  IDLE -> DARK -> WHITE_REF -> SCAN (one LED at a time) -> CALIBRATE -> CLASSIFY -> DECIDE -> LOG
ALL hardware numbers are ASSUMPTIONS for simulation, not measurements of a real device.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

@dataclass
class DeviceProfile:
    name: str
    adc_bits: int = 16
    led_signal: float = 20000.0     # counts for reflectance 1.0 at nominal distance
    dark_counts: float = 400.0
    read_noise: float = 8.0         # counts per sample
    shot_k: float = 0.05            # shot noise: sd = shot_k * sqrt(signal counts)
    ambient_mean: float = 200.0
    ambient_drift: float = 0.0      # sd of ambient change between the dark reading and the scan (counts)
    distance_sd: float = 0.05       # log-normal sd of overall gain (distance / tilt)
    led_gain_sd: float = 0.02       # fixed per-LED gain mismatch of one unit
    n_avg: int = 8                  # readings averaged per LED
    led_settle_s: float = 0.010
    adc_s: float = 0.002

BENIGN = DeviceProfile("benign")
FIELD = DeviceProfile("field", read_noise=30.0, shot_k=0.15, ambient_mean=1500.0, ambient_drift=250.0,
                      distance_sd=0.15, led_gain_sd=0.05)

class Device:
    """Simulated LED + InGaAs photodiode front end. Takes the reflectance of a sample at each LED, returns raw counts."""
    def __init__(self, profile, n_leds, rng):
        self.p, self.n, self.rng = profile, n_leds, rng
        self.led_gain = 1 + rng.normal(0, profile.led_gain_sd, n_leds)
        self.full = 2 ** profile.adc_bits - 1
    def _counts(self, signal, ambient):
        p = self.p
        sd = np.sqrt(p.read_noise ** 2 + p.shot_k ** 2 * np.clip(signal, 0, None)) / np.sqrt(p.n_avg)
        return np.clip(np.round(p.dark_counts + ambient + signal + self.rng.normal(0, sd, np.shape(signal))), 0, self.full)
    def read_dark(self):
        return self._counts(np.zeros(self.n), self.p.ambient_mean + self.rng.normal(0, self.p.ambient_drift / 2))
    def read_white(self):
        return self._counts(self.p.led_signal * self.led_gain, self.p.ambient_mean)
    def read_scan(self, refl_leds, dist_gain):
        amb = self.p.ambient_mean + self.rng.normal(0, self.p.ambient_drift)
        return self._counts(self.p.led_signal * self.led_gain * dist_gain * np.asarray(refl_leds, float), amb)
    def scan_seconds(self):
        return self.n * (self.p.led_settle_s + self.p.n_avg * self.p.adc_s) * 2     # LED-on pass + dark pass

def calibrate(raw, dark, white):
    return (raw - dark) / np.maximum(white - dark, 1.0)

def features(refl):
    """Calibrated reflectance plus log-ratios of neighbouring LEDs (cancels the common gain from distance and tilt)."""
    r = np.clip(np.atleast_2d(refl), 1e-3, None)
    return np.hstack([r, np.log(r[:, 1:] / r[:, :-1])]) if r.shape[1] > 1 else r

def measure(dev, refl_leds, rng):
    """One full automated scan: dark, white reference, LED sweep, calibration."""
    dark, white = dev.read_dark(), dev.read_white()
    gain = float(np.exp(rng.normal(0, dev.p.distance_sd)))
    raw = dev.read_scan(refl_leds, gain)
    return raw, calibrate(raw, dark, white)

class Classifier:
    """Logistic regression (tiny enough to run on an ESP32) plus an out-of-distribution gate."""
    def __init__(self, labels):
        self.labels = labels
    def fit(self, F, y, ood_pct=99.0):
        self.sc = StandardScaler().fit(F); Z = self.sc.transform(F)
        self.lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(Z, y)
        self.cent = np.array([Z[y == c].mean(0) for c in self.lr.classes_])
        d = np.min(np.linalg.norm(Z[:, None, :] - self.cent[None], axis=2), axis=1)
        self.tau = float(np.percentile(d, ood_pct)); return self
    def predict(self, refl):
        Z = self.sc.transform(features(refl)); p = self.lr.predict_proba(Z)[0]; k = int(np.argmax(p))
        dist = float(np.min(np.linalg.norm(self.cent - Z, axis=1)))
        return self.lr.classes_[k], float(p[k]), dist

def train(ch_train, y_train, profile, n_leds, rng, copies=30):
    """Domain randomisation: pass the training samples through many simulated units and scans."""
    F, y = [], []
    for _ in range(copies):
        dev = Device(profile, n_leds, rng)
        for s, l in zip(ch_train, y_train):
            _, refl = measure(dev, s, rng); F.append(features(refl)[0]); y.append(l)
    return Classifier(None).fit(np.array(F), np.array(y))

def decide(clf, refl, conf_th, min_signal=0.02, max_signal=1.6):
    """PLA / PET / UNKNOWN with a reason. Applies sanity checks, the OTHER class, the OOD gate and the confidence threshold."""
    if refl.mean() < min_signal: return "UNKNOWN", 0.0, "no_sample_or_too_dark"
    if refl.max() > max_signal:  return "UNKNOWN", 0.0, "saturated_or_bad_calibration"
    lab, conf, dist = clf.predict(refl)
    if lab == "OTHER":           return "UNKNOWN", conf, "other_plastic"
    if dist > clf.tau:           return "UNKNOWN", conf, "out_of_distribution"
    if conf < conf_th:           return "UNKNOWN", conf, "low_confidence"
    return lab, conf, "ok"
