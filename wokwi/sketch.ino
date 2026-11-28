// PLA vs PET scanner - Wokwi simulation (Stage 1 digital prototype)
// Kakaire Fortune Shawn, UCU. Same scan sequence as the bench scanner firmware:
//   dark reading -> 1675 nm LED -> 1700 nm LED -> CSV line to the laptop.
// Differences from the real bench scanner (stated on purpose):
//   - the custom "SWIR Sensor" chip replaces the filtered LEDs + InGaAs photodiode + amplifier;
//     its readings come from real lab spectra, its noise is assumed
//   - the Uno's own 10-bit ADC (A0) replaces the 16-bit ADS1115
//   - the verdict is printed to the Serial Monitor (the laptop side of the real device)
//   - the PLA/PET rule below is a simple DEMO rule (one ratio threshold); the project's
//     reported result (macro-F1 0.91) uses an SVM on the laptop, not this rule

const int LED_1675 = 4, LED_1700 = 5, SENSOR = A0, BUTTON = 12;
const int REPS = 3, SETTLE_MS = 20;
// Demo rule from the real band data: ratio = R1700 / R1675.
// PET has a C-H dip at 1660-1675 nm, so its ratio sits higher than PLA's.
const float THRESHOLD = 1.014;   // chosen on the 44 public-data pieces (best balanced accuracy)
const float UNSURE = 0.015;      // within +/- this of the threshold -> UNKNOWN

int sampleNo = 0;

float readAvg(int n) {
  long s = 0;
  for (int i = 0; i < n; i++) { s += analogRead(SENSOR); delay(1); }
  return (float)s / n;
}

float band(int pin) {            // LED on minus LED off, like the bench firmware
  digitalWrite(pin, HIGH); delay(SETTLE_MS);
  float lit = readAvg(16);
  digitalWrite(pin, LOW);  delay(SETTLE_MS);
  float dark = readAvg(16);
  return max(lit - dark, 0.0f);
}

void setup() {
  pinMode(LED_1675, OUTPUT); pinMode(LED_1700, OUTPUT);
  pinMode(BUTTON, INPUT_PULLUP);
  Serial.begin(115200);
  Serial.println("# Wokwi sim: pick a sample on the SWIR chip, press the button");
  Serial.println("proto,sample,rep,units,nm1675,nm1700");
}

void loop() {
  if (digitalRead(BUTTON) != LOW) return;
  sampleNo++;
  float sum1 = 0, sum2 = 0;
  for (int rep = 1; rep <= REPS; rep++) {
    float b1 = band(LED_1675), b2 = band(LED_1700);
    sum1 += b1; sum2 += b2;
    Serial.print("W,"); Serial.print(sampleNo); Serial.print(','); Serial.print(rep);
    Serial.print(",adc,"); Serial.print(b1, 1); Serial.print(','); Serial.println(b2, 1);
  }
  const char *verdict;
  float ratio = (sum1 > 5) ? sum2 / sum1 : 0;
  if (sum1 <= 5)                                  verdict = "NO SIGNAL";
  else if (fabs(ratio - THRESHOLD) < UNSURE)      verdict = "UNKNOWN";
  else if (ratio > THRESHOLD)                     verdict = "PET";
  else                                            verdict = "PLA";
  Serial.print("# ratio 1700/1675 = "); Serial.print(ratio, 3);
  Serial.print("  -> "); Serial.println(verdict);
  Serial.println();
  while (digitalRead(BUTTON) == LOW) delay(10);
}
