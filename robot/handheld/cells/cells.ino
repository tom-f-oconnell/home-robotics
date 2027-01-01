// Reads two load cells on any ESP32 board, each through its own HX711 or NAU7802 amplifier, or both through one ADS1220. Nothing to install besides the ESP32 boards.
//   Cell 1: HX711 DT to GPIO 16, SCK to 17; or NAU7802 SDA to 21, SCL to 22
//   Cell 2: HX711 DT to GPIO 18, SCK to 19; or NAU7802 SDA to 25, SCL to 26
//   Both cells on one ADS1220: cell 1 to AIN0 and AIN1, cell 2 to AIN2 and AIN3, both fed from 3V3, which is also what they are compared with.
//     SCLK to GPIO 27, DIN to 32, DOUT to 33, CS to 13, DRDY to 35; CLK to GND
//   All amplifiers: power to 3V3, GND to GND. HX711: its RATE pin has to be high for 80 readings a second.
//   Button, or the two halves of the contact in `cells delay`: GPIO 4 and GND. Light: LED from GPIO 23 through 330 ohms to GND.
// Sends over USB, times in ms since the start:
//   "cells <ms> <first> <second>"    "-" where none answers
//   "button down", "button up", and "press <ms>" at the first touch
//   "light <ms> <1 or 0>"            after a "b" from the PC, which blinks the light in an uneven pattern
//   "amplifiers <first> <second>"    at the start, and after an "a" from the PC
#include <SPI.h>
#include <Wire.h>

const int DT[2] = {16, 18}, CLOCK_PIN[2] = {17, 19}, SDA_PIN[2] = {21, 25}, SCL_PIN[2] = {22, 26}, BUTTON = 4, LIGHT = 23;
const int PATTERN[] = {200, 300, 500, 200, 200, 500, 300};  // ms: on, off, on, ...
const int STEPS = 7, NAU = 0x2A, ADS_SCLK = 27, ADS_DIN = 32, ADS_DOUT = 33, ADS_CS = 13, ADS_DRDY = 35;
TwoWire *bus[2] = {&Wire, &Wire1};
bool ads = false, nau[2] = {false, false}, fresh[2] = {false, false};
long value[2] = {0, 0};
unsigned long seen[2] = {0, 0}, changed = 0, moved = 0;
int turn = 0, blinking = -1, last = HIGH;
portMUX_TYPE lock = portMUX_INITIALIZER_UNLOCKED;

// ---------------------------------------------------------------- HX711
long readHx(int k) {
  unsigned long v = 0;
  portENTER_CRITICAL(&lock);  // a clock pulse longer than 60 us would switch the amplifier off
  for (int i = 0; i < 25; i++) {  // 24 bits, and one pulse more for channel A at gain 128
    digitalWrite(CLOCK_PIN[k], HIGH);
    delayMicroseconds(1);
    if (i < 24) v = v << 1 | digitalRead(DT[k]);
    digitalWrite(CLOCK_PIN[k], LOW);
    delayMicroseconds(1);
  }
  portEXIT_CRITICAL(&lock);
  return v & 0x800000 ? (long)v - 0x1000000 : (long)v;
}

// ---------------------------------------------------------------- NAU7802
int get(int k, int reg) {
  bus[k]->beginTransmission(NAU);
  bus[k]->write(reg);
  if (bus[k]->endTransmission() != 0 || bus[k]->requestFrom(NAU, 1) != 1) return -1;
  return bus[k]->read();
}

bool put(int k, int reg, int v) {
  bus[k]->beginTransmission(NAU);
  bus[k]->write(reg);
  bus[k]->write(v);
  return bus[k]->endTransmission() == 0;
}

bool startNau(int k) {
  bus[k]->begin(SDA_PIN[k], SCL_PIN[k], 400000);
  bus[k]->setTimeOut(5);
  if (!put(k, 0x00, 0x01)) return false;  // reset; fails if there is none
  delay(1);
  put(k, 0x00, 0x06);  // digital and analogue part on
  for (int i = 0; i < 100 && !(get(k, 0x00) & 0x08); i++) delay(1);
  put(k, 0x01, 0x2F);  // cell fed with 3.0 V, gain 128
  put(k, 0x00, 0x96);  // that supply on, and start converting
  put(k, 0x02, 0x70);  // 320 readings a second
  put(k, 0x15, get(k, 0x15) | 0x30);
  put(k, 0x1B, get(k, 0x1B) & ~0x40);
  put(k, 0x1C, get(k, 0x1C) | 0x80);
  delay(250);
  put(k, 0x02, 0x74);  // adjust its own zero, which takes about a third of a second
  for (int i = 0; i < 1000 && (get(k, 0x02) & 0x04); i++) delay(1);
  return !(get(k, 0x02) & 0x08);
}

bool readNau(int k, long *v) {
  int s = get(k, 0x00);
  if (s < 0 || !(s & 0x20)) return false;
  bus[k]->beginTransmission(NAU);
  bus[k]->write(0x12);
  if (bus[k]->endTransmission() != 0 || bus[k]->requestFrom(NAU, 3) != 3) return false;
  long n = (long)bus[k]->read() << 16;
  n |= (long)bus[k]->read() << 8;
  n |= bus[k]->read();
  *v = n & 0x800000 ? n - 0x1000000 : n;
  return true;
}

// ---------------------------------------------------------------- ADS1220
int talk(int a, int b = -1) {  // one or two bytes; answers with the last
  SPI.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE1));
  digitalWrite(ADS_CS, LOW);
  int got = SPI.transfer(a);
  if (b >= 0) got = SPI.transfer(b);
  digitalWrite(ADS_CS, HIGH);
  SPI.endTransaction();
  return got;
}

void convert(int k) {  // one settled conversion of cell k, about 1.7 ms
  talk(0x40, k ? 0x5E : 0x0E);  // AIN2 and AIN3, or AIN0 and AIN1; gain 128
  talk(0x08);
}

bool startAds() {
  pinMode(ADS_CS, OUTPUT);
  digitalWrite(ADS_CS, HIGH);
  pinMode(ADS_DRDY, INPUT);
  SPI.begin(ADS_SCLK, ADS_DOUT, ADS_DIN, ADS_CS);
  delay(1);
  talk(0x06);  // reset
  delay(1);
  talk(0x44, 0xA0);  // 600 readings a second, one at a time
  talk(0x48, 0xC0);  // compared with the supply, which also feeds the cells
  if (talk(0x24, 0) != 0xA0 || talk(0x28, 0) != 0xC0) return false;  // there is none
  convert(0);
  return true;
}

void readAds() {
  if (digitalRead(ADS_DRDY) == HIGH) return;
  SPI.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE1));
  digitalWrite(ADS_CS, LOW);
  long n = 0;
  SPI.transfer(0x10);
  for (int i = 0; i < 3; i++) n = n << 8 | SPI.transfer(0);
  digitalWrite(ADS_CS, HIGH);
  SPI.endTransaction();
  value[turn] = n & 0x800000 ? n - 0x1000000 : n;
  fresh[turn] = true;
  seen[turn] = millis();
  turn = 1 - turn;
  convert(turn);
}

// ---------------------------------------------------------------- all
void tellAmplifiers() {
  Serial.print("amplifiers");
  for (int k = 0; k < 2; k++) Serial.print(ads ? " ads1220" : nau[k] ? " nau7802" : seen[k] ? " hx711" : " -");
  Serial.print("\n");
}

void light(bool on) {
  digitalWrite(LIGHT, on);
  changed = millis();
  Serial.printf("light %lu %d\n", changed, on ? 1 : 0);
}

void setup() {
  Serial.begin(460800);
  pinMode(BUTTON, INPUT_PULLUP);
  pinMode(LIGHT, OUTPUT);
  ads = startAds();
  for (int k = 0; k < 2 && !ads; k++) {
    nau[k] = startNau(k);
    if (nau[k]) continue;
    pinMode(CLOCK_PIN[k], OUTPUT);
    digitalWrite(CLOCK_PIN[k], LOW);
    pinMode(DT[k], INPUT_PULLUP);  // an amplifier that isn't there never looks ready
  }
  tellAmplifiers();
}

void loop() {
  int b = digitalRead(BUTTON);
  unsigned long now = millis();
  if (b != last && now - moved > 30) {
    last = b;
    moved = now;
    if (b == LOW) Serial.printf("press %lu\n", now);
    Serial.println(b == LOW ? "button down" : "button up");
  }

  int c = Serial.available() ? Serial.read() : 0;
  if (c == 'a') tellAmplifiers();
  if (c == 'b' && blinking < 0) {
    blinking = 0;
    light(true);
  } else if (blinking >= 0 && now - changed >= (unsigned long)PATTERN[blinking]) {
    blinking = blinking + 1 < STEPS ? blinking + 1 : -1;
    light(blinking >= 0 && blinking % 2 == 0);
  }

  if (ads) readAds();
  for (int k = 0; k < 2 && !ads; k++) {
    if (fresh[k] || !(nau[k] ? readNau(k, &value[k]) : digitalRead(DT[k]) == LOW)) continue;
    if (!nau[k]) value[k] = readHx(k);
    fresh[k] = true;
    seen[k] = millis();
  }
  bool waiting = false;  // for the other cell, if that one was heard lately
  for (int k = 0; k < 2; k++) waiting |= !fresh[k] && (ads || (seen[k] && now - seen[k] < 250));
  if ((fresh[0] || fresh[1]) && !waiting) {
    Serial.printf("cells %lu", max(fresh[0] ? seen[0] : 0, fresh[1] ? seen[1] : 0));
    for (int k = 0; k < 2; k++) {
      if (fresh[k]) Serial.printf(" %ld", value[k]); else Serial.print(" -");
      fresh[k] = false;
    }
    Serial.print("\n");
  }
}
