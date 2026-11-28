// swir-sensor.chip.c - Wokwi custom chip for the PLA vs PET scanner (Kakaire Fortune Shawn, UCU)
// Stands in for the sensor module: filtered 1650 nm LEDs (1675 / 1700 nm, 40 nm) + InGaAs photodiode
// + amplifier. LED1/LED2 are the Arduino's LED control lines (D4, D5); OUT goes to A0.
// Readings come from REAL lab reflectance spectra (Plastic Scanner Avantes data), integrated over
// each filter band with the same model as emulator/emulate_scanner.py (one mean value per piece).
// Device noise is ASSUMED ("medium" level from prototype_sim/plasim.py). Not a measurement.
#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N_SAMPLES 44   // 0-8 = PLA pieces, 9-43 = PET pieces (see sample_key.csv)
static const float BANDS[N_SAMPLES][2] = {
  {0.7069f, 0.6919f}  /*  0 PLA piece A */,
  {0.8273f, 0.8093f}  /*  1 PLA piece B */,
  {0.8326f, 0.8188f}  /*  2 PLA piece C */,
  {0.6323f, 0.6201f}  /*  3 PLA piece D */,
  {0.7728f, 0.7272f}  /*  4 PLA piece DW901 */,
  {0.8549f, 0.8520f}  /*  5 PLA piece DW902 */,
  {0.7711f, 0.7127f}  /*  6 PLA piece DW903 */,
  {0.7661f, 0.7189f}  /*  7 PLA piece DW904 */,
  {0.7461f, 0.6952f}  /*  8 PLA piece DW905 */,
  {0.7335f, 0.8023f}  /*  9 PET piece 101 */,
  {0.9635f, 1.0400f}  /* 10 PET piece 102 */,
  {0.6910f, 0.7287f}  /* 11 PET piece 103 */,
  {0.8987f, 1.0082f}  /* 12 PET piece 104 */,
  {0.7276f, 0.8117f}  /* 13 PET piece 105 */,
  {0.5052f, 0.5943f}  /* 14 PET piece 106 */,
  {1.3461f, 1.4317f}  /* 15 PET piece 107 */,
  {0.7159f, 0.8502f}  /* 16 PET piece 108 */,
  {1.0036f, 1.0442f}  /* 17 PET piece 109 */,
  {1.4079f, 1.4957f}  /* 18 PET piece 110 */,
  {1.5501f, 1.6175f}  /* 19 PET piece 111 */,
  {1.2868f, 1.4026f}  /* 20 PET piece 112 */,
  {1.6740f, 1.7638f}  /* 21 PET piece 113 */,
  {1.1173f, 1.1572f}  /* 22 PET piece 114 */,
  {0.8834f, 0.9743f}  /* 23 PET piece 115 */,
  {0.9869f, 1.1387f}  /* 24 PET piece 118 */,
  {0.4073f, 0.4459f}  /* 25 PET piece 119 */,
  {1.0347f, 1.0867f}  /* 26 PET piece 120 */,
  {1.3809f, 1.4775f}  /* 27 PET piece 121 */,
  {0.9916f, 1.0352f}  /* 28 PET piece 122 */,
  {1.4132f, 1.4738f}  /* 29 PET piece 123 */,
  {1.3959f, 1.4623f}  /* 30 PET piece 124 */,
  {0.4439f, 0.4970f}  /* 31 PET piece 125 */,
  {1.1942f, 1.3225f}  /* 32 PET piece 126 */,
  {1.1316f, 1.1968f}  /* 33 PET piece 127 */,
  {1.2575f, 1.3227f}  /* 34 PET piece 128 */,
  {1.4410f, 1.5261f}  /* 35 PET piece 129 */,
  {0.8117f, 0.8836f}  /* 36 PET piece 130 */,
  {1.4610f, 1.5460f}  /* 37 PET piece 131 */,
  {1.4155f, 1.4897f}  /* 38 PET piece 132 */,
  {1.2022f, 1.2679f}  /* 39 PET piece 134 */,
  {1.1274f, 1.1878f}  /* 40 PET piece 135 */,
  {0.5667f, 0.6563f}  /* 41 PET piece 136 */,
  {1.1267f, 1.1936f}  /* 42 PET piece 137 */,
  {1.4302f, 1.4606f}  /* 43 PET piece 138 */
};

typedef struct {
  pin_t led1, led2, out;
  uint32_t sample_attr;
  float drift[2];
} chip_state_t;

static float randn(void) {              // Box-Muller, standard normal
  float u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
  float u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
  return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void update(chip_state_t *chip) {
  uint32_t s = attr_read(chip->sample_attr);
  if (s >= N_SAMPLES) s = N_SAMPLES - 1;
  float v = 0.10f + 0.004f * randn();   // dark level: amplifier offset + stray light (volts)
  int on1 = pin_read(chip->led1), on2 = pin_read(chip->led2);
  if (on1) v += 2.0f * (BANDS[s][0] * chip->drift[0] + 0.010f * randn());
  if (on2) v += 2.0f * (BANDS[s][1] * chip->drift[1] + 0.010f * randn());
  if (v < 0) v = 0;
  if (v > 5) v = 5;
  pin_dac_write(chip->out, v);
}

static void on_pin_change(void *user_data, pin_t pin, uint32_t value) {
  update((chip_state_t *)user_data);
}

static void on_timer(void *user_data) {  // refresh so noise and slider changes show up
  update((chip_state_t *)user_data);
}

void chip_init(void) {
  chip_state_t *chip = malloc(sizeof(chip_state_t));
  chip->led1 = pin_init("LED1", INPUT);
  chip->led2 = pin_init("LED2", INPUT);
  chip->out = pin_init("OUT", ANALOG);
  chip->sample_attr = attr_init("sample", 0);
  // Per-LED brightness differences are removed by the white-reference step on the real scanner,
  // so the chip outputs calibrated readings: drift fixed at 1.0. Read noise is still simulated.
  chip->drift[0] = 1.0f;
  chip->drift[1] = 1.0f;
  const pin_watch_config_t watch = { .edge = BOTH, .pin_change = on_pin_change, .user_data = chip };
  pin_watch(chip->led1, &watch);
  pin_watch(chip->led2, &watch);
  const timer_config_t tcfg = { .callback = on_timer, .user_data = chip };
  timer_t t = timer_init(&tcfg);
  timer_start(t, 5000, true);   // every 5 ms
  update(chip);
  printf("SWIR sensor ready: samples 0-8 PLA, 9-43 PET (real spectra, simulated device)\n");
}
