// Runs robot/handheld/cells/cells.ino on a PC against pretend amplifiers, to test the program itself. Built by tests/test_cells_sketch.py.
// Cell 1 is a NAU7802 or HX711 (argv[1]: n, h or -), cell 2 likewise (argv[2]), or a for one ADS1220 on both. Both read 1000 * seconds, cell 2 negated.
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>
using std::max;
const int HIGH = 1, LOW = 0, INPUT_PULLUP = 2, OUTPUT = 3, INPUT = 4, MSBFIRST = 1, SPI_MODE1 = 1;
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(x) (void)(x)
#define portEXIT_CRITICAL(x) (void)(x)
double us = 0;
char kind[2];
long truth(int k) { return (long)(us / 1000) * (k ? -1 : 1) - 5; }
unsigned long millis() { us += 2; return (unsigned long)(us / 1000); }
void delay(int ms) { us += 1000.0 * ms; }
void delayMicroseconds(int n) { us += n; }

struct Hx { double next = 0; int bit = 0; long v = 0; } hx[2];
void pinMode(int, int) {}
int pinState[40];
struct SPISettings { SPISettings(int, int, int) {} };
struct {
  int r[4] = {0}, cmd = -1, n = 0;
  double ready = 1e18;
  long v = 0;
  void begin(int, int, int, int) {}
  void beginTransaction(SPISettings) { cmd = -1; n = 0; }
  void endTransaction() {}
  int transfer(int b) {
    us += 4;
    if (kind[0] != 'a') return 255;
    if (cmd < 0) {
      cmd = b;
      if (b == 0x06) for (int &x : r) x = 0;
      if (b == 0x08) { ready = us + 1707; v = 0; }
      if (b == 0x10) { v = (r[0] >> 4) == 5 ? truth(1) : (r[0] >> 4) == 0 ? truth(0) : 0; ready = 1e18; }
      return 0;
    }
    if ((cmd & 0xF0) == 0x40) r[cmd >> 2 & 3] = b;
    if ((cmd & 0xF0) == 0x20) return r[cmd >> 2 & 3];
    return cmd == 0x10 ? (v >> (16 - 8 * n++)) & 255 : 0;
  }
} SPI;
int digitalRead(int pin) {
  us += 0.2;
  if (pin == 35) return us >= SPI.ready ? LOW : HIGH;
  if (pin == 4) return (us > 3.0e6 && us < 3.2e6) ? LOW : HIGH;
  int k = pin == 18;
  if (kind[k] != 'h') return HIGH;
  if (hx[k].bit) return (hx[k].v >> (24 - hx[k].bit)) & 1;
  return us >= hx[k].next ? LOW : HIGH;
}
void digitalWrite(int pin, int v) {
  int k = pin == 19;
  if ((pin == 17 || pin == 19) && v == HIGH && !pinState[pin]) {
    if (!hx[k].bit) hx[k].v = truth(k) & 0xFFFFFF;
    if (++hx[k].bit == 25) { hx[k].bit = 0; hx[k].next = us + 12500; }
  }
  pinState[pin] = v;
}

struct TwoWire {
  int k, reg = 0, n = 0, out[3], at = 0, r[256] = {0}, sent = 0, calibrate = 0;
  double next = 0;
  explicit TwoWire(int k) : k(k) {}
  void begin(int, int, int) {}
  void setTimeOut(int) {}
  void beginTransmission(int) { sent = 0; }
  void write(int v) { if (sent++ == 0) reg = v; else { r[reg] = v; if (reg == 2 && (v & 4)) calibrate = 3; } }
  int endTransmission() { us += 50; return kind[k] == 'n' ? 0 : 2; }
  int requestFrom(int, int count) {
    us += 30 * count;
    at = 0;
    if (reg == 0x12) { long v = truth(k); for (int i = 0; i < 3; i++) out[i] = (v >> (16 - 8 * i)) & 255; next = us + 3125; }
    else {
      out[0] = r[reg];
      if (reg == 0) out[0] |= 0x08 | (((r[0] & 0x96) == 0x96 && r[2] >> 4 == 7 && us >= next) ? 0x20 : 0);
      if (reg == 2 && calibrate && --calibrate == 0) r[2] &= ~4;
    }
    return count;
  }
  int read() { return out[at++]; }
} Wire(0), Wire1(1);

struct {
  bool asked = false;
  void begin(long) {}
  int available() { return us > 1.5e6 && !asked; }
  int read() { asked = true; return 'b'; }
  void print(const char *s) { fputs(s, stdout); }
  void println(const char *s) { printf("%s\r\n", s); }
  void printf(const char *f, ...) { va_list a; va_start(a, f); vprintf(f, a); va_end(a); }
} Serial;

#include SKETCH
int main(int, char **argv) {
  kind[0] = argv[1][0];
  kind[1] = argv[2][0];
  setup();
  while (us < 5e6) loop();
}
