// Handheld gripper's button: between GPIO 4 and GND on any ESP32 board.
// Sends "button down" and "button up" over USB.
const int PIN = 4;
int last = HIGH;

void setup() {
  Serial.begin(115200);
  pinMode(PIN, INPUT_PULLUP);
}

void loop() {
  int now = digitalRead(PIN);
  if (now != last) {
    last = now;
    Serial.println(now == LOW ? "button down" : "button up");
    delay(30);  // let the contacts settle
  }
}
