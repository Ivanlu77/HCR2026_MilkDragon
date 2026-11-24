// ESP32-C3 + BNO08x orientation streamer for the Jetson.
//
// Wiring (Seeed XIAO ESP32-C3):
//   BNO08x SDA -> D0 (GPIO2)    BNO08x SCL -> D1 (GPIO3)
//   BNO08x VCC -> 3V3           BNO08x GND -> GND
//
// Output, one line per sample over USB serial (baud rate is ignored by USB CDC):
//   $IMU,<t_us>,<qw>,<qx>,<qy>,<qz>,<head_acc_rad>,<gx>,<gy>,<gz>,<ax>,<ay>,<az>,<acc_q>,<acc_g>,<acc_a>,<acc_m>*<XOR checksum hex>
// Quaternion: game rotation vector (accel+gyro, no magnetometer), sensor
// frame -> a world frame with z up and an arbitrary, slowly drifting yaw
// origin. Without the magnetometer the yaw cannot jump when the field near
// the robot's motors and steel changes. head_acc_rad is -1: the game
// rotation vector has no heading accuracy estimate.
// Gyro: calibrated, rad/s. Accel: m/s^2 including gravity (REP-145).
// acc_*: SH-2 status 0..3 (unreliable/low/medium/high) for quat, gyro, accel, mag.
// Other lines start with '#' (status/diagnostic messages).
//
// Commands (send a single character):
//   s  save the current dynamic calibration (incl. magnetometer) to BNO08x flash
//   r  reinitialise the sensor
//   p  print status

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO08x.h>

static constexpr int PIN_SDA = 2;   // D0
static constexpr int PIN_SCL = 3;   // D1
static constexpr uint8_t BNO_ADDR = 0x4B;
static constexpr uint32_t REPORT_US = 10000;  // 100 Hz
static constexpr uint32_t STALL_MS = 1000;    // reinit if silent this long

Adafruit_BNO08x bno(-1);
sh2_SensorValue_t ev;

struct {
  float qw = 1, qx = 0, qy = 0, qz = 0, head_acc = -1.0f;  // -1: none
  float gx = 0, gy = 0, gz = 0, ax = 0, ay = 0, az = 0;
  uint8_t acc_q = 0, acc_g = 0, acc_a = 0, acc_m = 0;
  bool have_q = false, have_g = false, have_a = false;
} s;

bool sensor_ok = false;
uint32_t last_event_ms = 0;
uint32_t lines_sent = 0;

void emit(const char *body) {
  uint8_t cs = 0;
  for (const char *p = body; *p; ++p) cs ^= (uint8_t)*p;
  Serial.printf("$%s*%02X\n", body, cs);
}

bool enable_reports() {
  bool ok = true;
  // Continuous calibration of accel, gyro and mag (gyro is off by default).
  int cal_rc = sh2_setCalConfig(SH2_CAL_ACCEL | SH2_CAL_GYRO | SH2_CAL_MAG);
  if (cal_rc != SH2_OK) Serial.printf("# WARN setCalConfig rc=%d\n", cal_rc);
  ok &= bno.enableReport(SH2_GAME_ROTATION_VECTOR, REPORT_US);
  ok &= bno.enableReport(SH2_GYROSCOPE_CALIBRATED, REPORT_US);
  ok &= bno.enableReport(SH2_ACCELEROMETER, REPORT_US);
  ok &= bno.enableReport(SH2_MAGNETIC_FIELD_CALIBRATED, 50000);  // for mag accuracy
  return ok;
}

// Clock out a slave that is holding SDA low after a glitch mid-transfer.
void clear_bus() {
  pinMode(PIN_SDA, INPUT_PULLUP);
  pinMode(PIN_SCL, OUTPUT_OPEN_DRAIN);
  for (int i = 0; i < 9 && digitalRead(PIN_SDA) == LOW; ++i) {
    digitalWrite(PIN_SCL, LOW); delayMicroseconds(5);
    digitalWrite(PIN_SCL, HIGH); delayMicroseconds(5);
  }
}

int init_failures = 0;

bool init_sensor() {
  Wire.end();
  clear_bus();
  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  if (!bno.begin_I2C(BNO_ADDR, &Wire)) {
    Serial.println("# ERROR BNO08x not found on I2C 0x4B");
    if (++init_failures >= 3) {
      // A full chip reset reliably recovers the I2C peripheral and the link.
      Serial.println("# WARN restarting ESP32 to recover I2C");
      Serial.flush();
      delay(100);
      ESP.restart();
    }
    return false;
  }
  if (!enable_reports()) {
    Serial.println("# ERROR could not enable reports");
    return false;
  }
  Serial.printf("# OK BNO08x part %lu sw %u.%u.%u\n",
                (unsigned long)bno.prodIds.entry[0].swPartNumber,
                bno.prodIds.entry[0].swVersionMajor,
                bno.prodIds.entry[0].swVersionMinor,
                bno.prodIds.entry[0].swVersionPatch);
  init_failures = 0;
  last_event_ms = millis();
  return true;
}

void handle_command(int c) {
  switch (c) {
    case 's': {
      int rc = sh2_saveDcdNow();
      Serial.printf("# CAL saved rc=%d\n", rc);
      break;
    }
    case 'r':
      sensor_ok = init_sensor();
      break;
    case 'p':
      Serial.printf("# STATUS ok=%d lines=%lu acc q/g/a/m=%u/%u/%u/%u head_acc_deg=%.1f\n",
                    sensor_ok, (unsigned long)lines_sent, s.acc_q, s.acc_g, s.acc_a,
                    s.acc_m, s.head_acc * 57.2958f);
      break;
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("# esp32_imu start");
  while (!(sensor_ok = init_sensor())) delay(1000);
}

void loop() {
  while (Serial.available()) handle_command(Serial.read());

  if (!sensor_ok || millis() - last_event_ms > STALL_MS) {
    Serial.println("# WARN sensor stalled, reinitialising");
    sensor_ok = init_sensor();
    if (!sensor_ok) { delay(500); return; }
  }

  if (bno.wasReset()) {
    Serial.println("# WARN BNO08x reset, re-enabling reports");
    enable_reports();
  }

  while (bno.getSensorEvent(&ev)) {
    last_event_ms = millis();
    switch (ev.sensorId) {
      case SH2_GAME_ROTATION_VECTOR:
        s.qw = ev.un.gameRotationVector.real;
        s.qx = ev.un.gameRotationVector.i;
        s.qy = ev.un.gameRotationVector.j;
        s.qz = ev.un.gameRotationVector.k;
        s.acc_q = ev.status & 0x03;
        s.have_q = true;
        break;
      case SH2_GYROSCOPE_CALIBRATED:
        s.gx = ev.un.gyroscope.x; s.gy = ev.un.gyroscope.y; s.gz = ev.un.gyroscope.z;
        s.acc_g = ev.status & 0x03;
        s.have_g = true;
        break;
      case SH2_ACCELEROMETER:
        s.ax = ev.un.accelerometer.x; s.ay = ev.un.accelerometer.y; s.az = ev.un.accelerometer.z;
        s.acc_a = ev.status & 0x03;
        s.have_a = true;
        break;
      case SH2_MAGNETIC_FIELD_CALIBRATED:
        s.acc_m = ev.status & 0x03;
        break;
    }
    // Emit once per new orientation sample, after gyro/accel have arrived at least once.
    if (ev.sensorId == SH2_GAME_ROTATION_VECTOR && s.have_g && s.have_a) {
      char buf[200];
      snprintf(buf, sizeof(buf),
               "IMU,%lu,%.6f,%.6f,%.6f,%.6f,%.4f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%u,%u,%u,%u",
               (unsigned long)micros(), s.qw, s.qx, s.qy, s.qz, s.head_acc,
               s.gx, s.gy, s.gz, s.ax, s.ay, s.az, s.acc_q, s.acc_g, s.acc_a, s.acc_m);
      emit(buf);
      ++lines_sent;
    }
  }
}
