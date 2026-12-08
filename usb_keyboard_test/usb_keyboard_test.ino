// Verifies that Windows receives a USB HID keyboard event from the XIAO.
// It sends the uncommon, harmless F13 key five times after boot.

#include "../usb_keyboard_output.h"

UsbKeyboardOutput keyboardOutput;

void setup() {
  keyboardOutput.begin();
  delay(3000);
  for (int i = 0; i < 5; ++i) {
    keyboardOutput.sendTestKey(300);
    delay(700);
  }
}

void loop() {
  delay(1000);
}
