/*
  Prototype A - AS7265x reference sensor (PLA vs PET)
  Board : Arduino Uno (5 V) + SparkFun Triad AS7265x (3.3 V) via logic level shifter
  Libs  : "SparkFun Spectral Triad AS7265X" (Library Manager)

  Serial commands (115200 baud, send one character):
    d  dark reference   (chamber closed, empty, bulbs OFF)
    w  white reference  (white PTFE / white tile in the sample spot)
    m  measure current sample (REPS repeats, each printed as a CSV row)
    n  next sample id
    h  print CSV header again
  Buttons (optional): D2 = measure, D3 = white reference. Wire button to GND.

  Output (same format as Prototype B):
    proto,sample,rep,units,nm410,...,nm940
  units = "raw" until both dark and white are taken, then "refl" (0..1 reflectance).
*/
#include <Wire.h>
#include "SparkFun_AS7265X.h"

AS7265X sensor;

const uint8_t BTN_MEASURE = 2;
const uint8_t BTN_WHITE   = 3;
const uint8_t REPS        = 5;   // repeat readings per sample
const uint8_t NCH         = 18;

// Channel order returned by readAll(): sorted by wavelength
const uint16_t WL[NCH] = {410, 435, 460, 485, 510, 535, 560, 585, 610,
                          645, 680, 705, 730, 760, 810, 860, 900, 940};

float darkRef[NCH], whiteRef[NCH], reading[NCH];
bool haveDark = false, haveWhite = false;
uint16_t sampleId = 1;

void readAll(float *v, bool bulbs) {
  if (bulbs) sensor.takeMeasurementsWithBulb();
  else       sensor.takeMeasurements();
  v[0]  = sensor.getCalibratedA();  // 410
  v[1]  = sensor.getCalibratedB();  // 435
  v[2]  = sensor.getCalibratedC();  // 460
  v[3]  = sensor.getCalibratedD();  // 485
  v[4]  = sensor.getCalibratedE();  // 510
  v[5]  = sensor.getCalibratedF();  // 535
  v[6]  = sensor.getCalibratedG();  // 560
  v[7]  = sensor.getCalibratedH();  // 585
  v[8]  = sensor.getCalibratedR();  // 610
  v[9]  = sensor.getCalibratedI();  // 645
  v[10] = sensor.getCalibratedS();  // 680
  v[11] = sensor.getCalibratedJ();  // 705
  v[12] = sensor.getCalibratedT();  // 730
  v[13] = sensor.getCalibratedU();  // 760
  v[14] = sensor.getCalibratedV();  // 810
  v[15] = sensor.getCalibratedW();  // 860
  v[16] = sensor.getCalibratedK();  // 900
  v[17] = sensor.getCalibratedL();  // 940
}

void readAveraged(float *v, bool bulbs, uint8_t n) {
  float tmp[NCH];
  for (uint8_t c = 0; c < NCH; c++) v[c] = 0;
  for (uint8_t i = 0; i < n; i++) {
    readAll(tmp, bulbs);
    for (uint8_t c = 0; c < NCH; c++) v[c] += tmp[c] / n;
  }
}

void printHeader() {
  Serial.print(F("proto,sample,rep,units"));
  for (uint8_t c = 0; c < NCH; c++) { Serial.print(F(",nm")); Serial.print(WL[c]); }
  Serial.println();
}

void measureSample() {
  bool refl = haveDark && haveWhite;
  for (uint8_t r = 1; r <= REPS; r++) {
    readAll(reading, true);
    Serial.print(F("A,")); Serial.print(sampleId); Serial.print(',');
    Serial.print(r); Serial.print(refl ? F(",refl") : F(",raw"));
    for (uint8_t c = 0; c < NCH; c++) {
      float out = reading[c];
      if (refl) {
        float span = whiteRef[c] - darkRef[c];
        out = (span > 0.001) ? (reading[c] - darkRef[c]) / span : 0;
      }
      Serial.print(','); Serial.print(out, 4);
    }
    Serial.println();
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(BTN_MEASURE, INPUT_PULLUP);
  pinMode(BTN_WHITE, INPUT_PULLUP);
  Wire.begin();
  if (!sensor.begin()) {
    Serial.println(F("# ERROR: AS7265x not found - check wiring / level shifter"));
    while (1) {}
  }
  sensor.disableIndicator();                 // blue status LED off (stray light)
  sensor.setGain(AS7265X_GAIN_16X);
  sensor.setIntegrationCycles(49);           // ~140 ms per reading
  sensor.setMeasurementMode(AS7265X_MEASUREMENT_MODE_6CHAN_ONE_SHOT);
  Serial.println(F("# Prototype A ready. Commands: d w m n h"));
  printHeader();
}

void loop() {
  char cmd = 0;
  if (Serial.available()) cmd = Serial.read();
  if (digitalRead(BTN_MEASURE) == LOW) { cmd = 'm'; delay(300); }
  if (digitalRead(BTN_WHITE)   == LOW) { cmd = 'w'; delay(300); }

  switch (cmd) {
    case 'd': readAveraged(darkRef, false, 5);  haveDark = true;  Serial.println(F("# dark ref stored"));  break;
    case 'w': readAveraged(whiteRef, true, 5);  haveWhite = true; Serial.println(F("# white ref stored")); break;
    case 'm': measureSample(); break;
    case 'n': sampleId++; Serial.print(F("# sample id = ")); Serial.println(sampleId); break;
    case 'h': printHeader(); break;
    default: break;
  }
}
