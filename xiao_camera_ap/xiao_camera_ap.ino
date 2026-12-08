// USB serial camera capture for the Seeed Studio XIAO ESP32S3 Sense.
// Send "CAPTURE\n" at 921600 baud; the board responds with "JPEG <length>\n"
// followed immediately by that many JPEG bytes. Send "STOP\n" to end a stream.

#include "esp_camera.h"

// Camera pin mapping from Espressif's CAMERA_MODEL_XIAO_ESP32S3 definition.
#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     10
#define SIOD_GPIO_NUM     40
#define SIOC_GPIO_NUM     39
#define Y9_GPIO_NUM       48
#define Y8_GPIO_NUM       11
#define Y7_GPIO_NUM       12
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       16
#define Y4_GPIO_NUM       18
#define Y3_GPIO_NUM       17
#define Y2_GPIO_NUM       15
#define VSYNC_GPIO_NUM    38
#define HREF_GPIO_NUM     47
#define PCLK_GPIO_NUM     13

bool discardFrame() {
  camera_fb_t *frame = esp_camera_fb_get();
  if (!frame) {
    return false;
  }
  esp_camera_fb_return(frame);
  return true;
}

bool sendFrame() {
  camera_fb_t *frame = esp_camera_fb_get();
  if (!frame) {
    Serial.println("ERROR Camera capture failed");
    return false;
  }
  Serial.printf("JPEG %u\n", static_cast<unsigned int>(frame->len));
  Serial.write(frame->buf, frame->len);
  Serial.flush();
  esp_camera_fb_return(frame);
  return true;
}

void capture() {
  // Let the sensor's automatic exposure and white balance settle before saving.
  for (int i = 0; i < 4; ++i) {
    if (!discardFrame()) {
      Serial.println("ERROR Camera warm-up failed");
      return;
    }
    delay(120);
  }
  sendFrame();
}

void burst(int count) {
  sensor_t *sensor = esp_camera_sensor_get();
  if (!sensor || count < 1 || count > 10000) {
    Serial.println("ERROR Invalid burst count");
    return;
  }

  // QVGA JPEG keeps frames small enough for sustained USB serial transfer.
  if (sensor->set_framesize(sensor, FRAMESIZE_QVGA) != 0 ||
      sensor->set_quality(sensor, 30) != 0) {
    Serial.println("ERROR Could not set burst camera mode");
    return;
  }

  for (int i = 0; i < 3; ++i) {
    if (!discardFrame()) {
      Serial.println("ERROR Burst warm-up failed");
      return;
    }
  }
  for (int i = 0; i < count; ++i) {
    if (!sendFrame()) {
      return;
    }
  }

  // Restore the camera's maximum resolution for the next single-photo command.
  framesize_t maxSize = FRAMESIZE_UXGA;
  if (sensor->id.PID == OV3660_PID) maxSize = FRAMESIZE_QXGA;
  if (sensor->id.PID == OV5640_PID) maxSize = FRAMESIZE_QSXGA;
  sensor->set_framesize(sensor, maxSize);
  sensor->set_quality(sensor, 4);
}

void streamDataset(int fps, int count) {
  sensor_t *sensor = esp_camera_sensor_get();
  if (!sensor || fps < 1 || fps > 30 || count < 1 || count > 100000) {
    Serial.println("ERROR Invalid stream settings");
    return;
  }
  if (sensor->set_framesize(sensor, FRAMESIZE_VGA) != 0 ||
      sensor->set_quality(sensor, 24) != 0) {
    Serial.println("ERROR Could not set dataset camera mode");
    return;
  }

  for (int i = 0; i < 3; ++i) {
    if (!discardFrame()) {
      Serial.println("ERROR Stream warm-up failed");
      return;
    }
  }

  const int64_t periodUs = 1000000LL / fps;
  bool stoppedEarly = false;
  for (int i = 0; i < count; ++i) {
    if (Serial.available()) {
      String command = Serial.readStringUntil('\n');
      command.trim();
      if (command == "STOP") {
        stoppedEarly = true;
        break;
      }
    }

    const int64_t frameStartUs = esp_timer_get_time();
    if (!sendFrame()) {
      return;
    }
    const int64_t remainingUs = periodUs - (esp_timer_get_time() - frameStartUs);
    if (remainingUs > 0) {
      delayMicroseconds(static_cast<uint32_t>(remainingUs));
    }
  }

  // Restore maximum-resolution still-photo settings after the dataset stream.
  framesize_t maxSize = FRAMESIZE_UXGA;
  if (sensor->id.PID == OV3660_PID) maxSize = FRAMESIZE_QXGA;
  if (sensor->id.PID == OV5640_PID) maxSize = FRAMESIZE_QSXGA;
  sensor->set_framesize(sensor, maxSize);
  sensor->set_quality(sensor, 4);
  if (stoppedEarly) {
    Serial.println("STOPPED");
  }
}

void setup() {
  Serial.begin(921600);
  const unsigned long serialWaitStart = millis();
  while (!Serial && millis() - serialWaitStart < 3000) {
    delay(10);
  }
  Serial.println("BOOT: camera sketch starting");
  Serial.flush();

  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  // The driver detects the installed sensor and caps this at its native maximum:
  // UXGA for OV2640, QXGA for OV3660, or QSXGA for OV5640.
  config.frame_size = FRAMESIZE_QSXGA;
  config.jpeg_quality = 4;
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = CAMERA_FB_IN_PSRAM;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x\n", err);
    return;
  }

  sensor_t *sensor = esp_camera_sensor_get();
  if (sensor) {
    // Keep exposure, gain, and white balance automatic, but bias darker for
    // bright monitor screens and reduce the ISP brightness a little.
    sensor->set_exposure_ctrl(sensor, 1);
    sensor->set_gain_ctrl(sensor, 1);
    sensor->set_whitebal(sensor, 1);
    sensor->set_awb_gain(sensor, 1);
    sensor->set_ae_level(sensor, -2);
    sensor->set_brightness(sensor, -1);
    sensor->set_contrast(sensor, 1);
    if (sensor->id.PID == OV3660_PID) {
      sensor->set_vflip(sensor, 1);
      sensor->set_saturation(sensor, -2);
    }
  }

  Serial.printf("READY: PID=0x%02x; automatic exposure with dark monitor compensation; maximum sensor resolution; JPEG quality=4\n",
                sensor ? sensor->id.PID : 0);
}

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    if (command == "CAPTURE") {
      capture();
    } else if (command.startsWith("BURST ")) {
      burst(command.substring(6).toInt());
    } else if (command.startsWith("STREAM ")) {
      String settings = command.substring(7);
      int separator = settings.indexOf(' ');
      if (separator <= 0) {
        Serial.println("ERROR Use STREAM <fps> <count>");
      } else {
        streamDataset(settings.substring(0, separator).toInt(),
                      settings.substring(separator + 1).toInt());
      }
    } else if (command.length() > 0) {
      Serial.println("ERROR Unknown command");
    }
  }
}
