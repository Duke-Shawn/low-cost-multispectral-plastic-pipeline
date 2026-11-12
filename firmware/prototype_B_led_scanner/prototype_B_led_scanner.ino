/*
  Prototype B - Discrete NIR LED scanner (PLA vs PET)
  Board : Arduino Uno + ADS1115 16-bit ADC + photodiode transimpedance amplifier
  LEDs  : designed version = two 1650 nm SWIR LEDs, each behind a bandpass filter
          (1675 nm and 1700 nm, ~40 nm FWHM), switched by a 2N7000 MOSFET (or BC547 + 1k base resistor)
          on D4 and D5. For the 6 standard Plastic Scanner LEDs, see the commented-out block below.
  Libs  : "Adafruit ADS1X15" (Library Manager)

  How a band is measured:
    1. read detector with all LEDs off      -> ambient
    2. switch ONE LED on, wait SETTLE_MS, read -> lit
    3. LED off; signal = lit - ambient       (cancels room light and offset)

  Serial commands (115200 baud): d dark ref, w white ref, m measure, n next id, h header
  Buttons (optional): D2 = measure, D3 = white reference (to GND).

  Output (same format as Prototype A):
    proto,sample,rep,units,nm<band1>,...,nm<bandN>
*/
#include <Wire.h>
#include <Adafruit_ADS1X15.h>

Adafruit_ADS1115 ads;

// ---- LED set ------------------------------------------------------------
// Designed bands from the simulation (prototype_sim/simulation.ipynb, section 5):
// two bands at 1675 and 1700 nm reached ~0.91 macro-F1. LED_NM is the FILTER centre.
const uint8_t  N_LED = 2;
const uint8_t  LED_PIN[N_LED] = {4, 5};
const uint16_t LED_NM[N_LED]  = {1675, 1700};
// Standard Plastic Scanner set (comparison only):
// const uint8_t  N_LED = 6;
// const uint8_t  LED_PIN[N_LED] = {4, 5, 6, 7, 8, 9};
// const uint16_t LED_NM[N_LED]  = {1200, 1300, 1460, 1550, 1650, 1720};
// If your filters are a different wavelength, change LED_NM and re-run the simulation.
// --------------------------------------------------------------------------

const uint8_t  BTN_MEASURE = 2;
const uint8_t  BTN_WHITE   = 3;
const uint16_t SETTLE_MS   = 5;    // LED + amplifier settling time
const uint8_t  ADC_AVG     = 16;   // ADC samples averaged per read
const uint8_t  REPS        = 5;    // repeat scans per sample

float darkRef[N_LED], whiteRef[N_LED], reading[N_LED];
bool haveDark = false, haveWhite = false;
uint16_t sampleId = 1;

float readDetectorVolts() {
  long sum = 0;
  for (uint8_t i = 0; i < ADC_AVG; i++) sum += ads.readADC_SingleEnded(0);
  return ads.computeVolts((int16_t)(sum / ADC_AVG));
}

void allLedsOff() {
  for (uint8_t i = 0; i < N_LED; i++) digitalWrite(LED_PIN[i], LOW);
}

float measureBand(uint8_t i) {
  allLedsOff();
  delay(SETTLE_MS);
  float ambient = readDetectorVolts();
  digitalWrite(LED_PIN[i], HIGH);
  delay(SETTLE_MS);
  float lit = readDetectorVolts();
  digitalWrite(LED_PIN[i], LOW);
  return lit - ambient;
}

void scan(float *v) {
  for (uint8_t i = 0; i < N_LED; i++) v[i] = measureBand(i);
}

void scanAveraged(float *v, uint8_t n) {
  float tmp[N_LED];
  for (uint8_t i = 0; i < N_LED; i++) v[i] = 0;
  for (uint8_t k = 0; k < n; k++) {
    scan(tmp);
    for (uint8_t i = 0; i < N_LED; i++) v[i] += tmp[i] / n;
  }
}

void printHeader() {
  Serial.print(F("proto,sample,rep,units"));
  for (uint8_t i = 0; i < N_LED; i++) { Serial.print(F(",nm")); Serial.print(LED_NM[i]); }
  Serial.println();
}

void measureSample() {
  bool refl = haveDark && haveWhite;
  for (uint8_t r = 1; r <= REPS; r++) {
    scan(reading);
    Serial.print(F("B,")); Serial.print(sampleId); Serial.print(',');
    Serial.print(r); Serial.print(refl ? F(",refl") : F(",raw"));
    for (uint8_t i = 0; i < N_LED; i++) {
      float out = reading[i];
      if (refl) {
        float span = whiteRef[i] - darkRef[i];
        out = (span > 0.0005) ? (reading[i] - darkRef[i]) / span : 0;
      }
      Serial.print(','); Serial.print(out, 5);
    }
    Serial.println();
  }
}

void setup() {
  Serial.begin(115200);
  for (uint8_t i = 0; i < N_LED; i++) { pinMode(LED_PIN[i], OUTPUT); digitalWrite(LED_PIN[i], LOW); }
  pinMode(BTN_MEASURE, INPUT_PULLUP);
  pinMode(BTN_WHITE, INPUT_PULLUP);
  if (!ads.begin()) {               // default address 0x48 (ADDR pin to GND)
    Serial.println(F("# ERROR: ADS1115 not found - check SDA=A4, SCL=A5"));
    while (1) {}
  }
  ads.setGain(GAIN_ONE);            // +/-4.096 V range, 0.125 mV per bit
  ads.setDataRate(RATE_ADS1115_860SPS);
  Serial.println(F("# Prototype B ready. Commands: d w m n h"));
  printHeader();
}

void loop() {
  char cmd = 0;
  if (Serial.available()) cmd = Serial.read();
  if (digitalRead(BTN_MEASURE) == LOW) { cmd = 'm'; delay(300); }
  if (digitalRead(BTN_WHITE)   == LOW) { cmd = 'w'; delay(300); }

  switch (cmd) {
    case 'd': scanAveraged(darkRef, 5);  haveDark = true;  Serial.println(F("# dark ref stored"));  break;
    case 'w': scanAveraged(whiteRef, 5); haveWhite = true; Serial.println(F("# white ref stored")); break;
    case 'm': measureSample(); break;
    case 'n': sampleId++; Serial.print(F("# sample id = ")); Serial.println(sampleId); break;
    case 'h': printHeader(); break;
    default: break;
  }
}
