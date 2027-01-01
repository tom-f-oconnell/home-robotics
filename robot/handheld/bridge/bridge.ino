// Passes bytes between USB and the servo cable on Waveshare's "Servo Driver with ESP32".
// Pins and speed: https://docs.waveshare.com/ST3215_Servo/Arduino-Use
// This replaces the program the board comes with. Waveshare's own can be put back with their flash tool.
void setup() {
  Serial.begin(115200);
  Serial1.begin(1000000, SERIAL_8N1, 18, 19);
}

void loop() {
  while (Serial.available()) Serial1.write(Serial.read());
  while (Serial1.available()) Serial.write(Serial1.read());
}
