#pragma once

#include "USB.h"
#include "USBHIDKeyboard.h"

// ESP32-S3 TinyUSB keyboard output. Call begin() once from setup(), then
// call flap() whenever the model chooses the Flappy Bird action.
class UsbKeyboardOutput {
 public:
  void begin() {
    keyboard.begin();
    USB.begin();
    delay(500);
  }

  void flap(uint16_t holdMs = 35) {
    keyboard.press(KEY_SPACE);
    delay(holdMs);
    keyboard.release(KEY_SPACE);
  }

  // Harmless test key; it does not type text or trigger common shortcuts.
  void sendTestKey(uint16_t holdMs = 500) {
    keyboard.press(KEY_F13);
    delay(holdMs);
    keyboard.release(KEY_F13);
  }

 private:
  USBHIDKeyboard keyboard;
};
