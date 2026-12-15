// =========================================================
// NSL glove firmware v2
//
// Changes vs v1:
//  * Gyro full scale is +/-2000 dps (v1 clipped at ~999 dps).
//  * 'S' and 'z' run a HEALTH CHECK (is each MPU still reading ~1 g at the scale
//    measured in Step 1?). A sensor that drifted back to another range gets its
//    registers re-asserted; if it still fails the firmware answers HEALTH_FAIL
//    and does NOT stream (so no bad data gets recorded).
//  * While streaming, a watchdog re-reads the range registers (wrist every 0.5 s,
//    one finger per check) and prints WARN:FS_FIXED (or WARN:FS_FAIL) if they changed.
//    Frequent I2C read failures print WARN:I2C_FAIL.
//  * Step 4 now also tracks the continuous flex angle, so closeAngle is no longer
//    capped at 180 deg (v1 pinned 4 fingers at ~179.5 -> everything read 100%).
//  * 'S' needs Steps 1, 2 and 4 to have passed.
//  * New 'D' command prints a diagnostic dump (WHO_AM_I, PWR_MGMT_1, range regs,
//    live |a| in g) so a bad/clone chip can be identified.
//  * READY now prints "READY:fw=<version>".
//
// Serial protocol is otherwise unchanged (CSV frame, 13 columns, 50 Hz).
// =========================================================
#include <Wire.h>
#include <math.h>

#define FW_VERSION     "glove-fw-2"
#define TCA_ADDR       0x70
#define MPU_ADDR       0x68
#define SAMPLES        150
#define I2C_TIMEOUT_MS 50

#define SDA_PIN 21
#define SCL_PIN 22

#define NUM_SENSORS 6
#define WRIST_IDX   5

// 1 = Absolute gravity-referenced wrist pitch/roll (recommended for ML training/inference)
// 0 = Tare wrist pitch/roll to zero in Step 3 / 'S' / 'z'
#define USE_ABSOLUTE_WRIST_EULER 1

// Desired MPU6050 full-scale register codes (bits 4:3)
#define TARGET_GYRO_FS_REG   0x18  // +/-2000 deg/s (16.4 LSB/deg/s)
#define TARGET_ACCEL_FS_REG  0x10  // +/-8 g        (4096 LSB/g)

// Fixed 50 Hz sampling rate (20,000 microseconds)
const unsigned long SAMPLE_INTERVAL_US = 20000;

// Mux channel mapping: Pinky, Ring, Middle, Index, Thumb, Wrist
const uint8_t muxChannels[NUM_SENSORS] = {3, 4, 5, 6, 7, 2};
const char*   sensorNames[NUM_SENSORS] = {"pinky", "ring", "middle", "index", "thumb", "wrist"};

struct IMUState {
  float accel_lsb_per_g    = 4096.0f; // Verified via reg readback + Step 1
  float expected_accel_lsb = 4096.0f; // Expected from 0x1C readback
  float gyro_lsb_per_dps   = 16.4f;   // Verified via reg readback + Step 2
  float gx_off_raw = 0, gy_off_raw = 0, gz_off_raw = 0; // Raw LSB offsets
  float q0 = 1, q1 = 0, q2 = 0, q3 = 0;
  float iFBx = 0, iFBy = 0, iFBz = 0;
};

struct FingerCal {
  float m0 = 1, m1 = 0, m2 = 0, m3 = 0;
  float flexAxis[3] = {1, 0, 0};
  float closeAngle  = 60.0f;
  float prevR[4]    = {1.0f, 0.0f, 0.0f, 0.0f}; // Continuous quaternion sign reference
  float prevAngleDeg = 0.0f;                    // Continuous unwrapped flex angle
  float prevPct      = 0.0f;                    // Last emitted bend % for slew guard
  bool  hasPrevPct   = false;
};

IMUState  imus[NUM_SENSORS];
FingerCal fingerCal[5];
float gRest[NUM_SENSORS][3] = {{0}};

// What the range registers read back as right after mpuInit(); the watchdog
// compares against these (so a chip that can't hold the target does not spam).
uint8_t fsGyroExp[NUM_SENSORS]  = {TARGET_GYRO_FS_REG,  TARGET_GYRO_FS_REG,  TARGET_GYRO_FS_REG,
                                   TARGET_GYRO_FS_REG,  TARGET_GYRO_FS_REG,  TARGET_GYRO_FS_REG};
uint8_t fsAccelExp[NUM_SENSORS] = {TARGET_ACCEL_FS_REG, TARGET_ACCEL_FS_REG, TARGET_ACCEL_FS_REG,
                                   TARGET_ACCEL_FS_REG, TARGET_ACCEL_FS_REG, TARGET_ACCEL_FS_REG};

bool  step1Done = false, step2Done = false, step4Done = false;
bool  wristUpsideDown = false;
float wristPitchOffset = 0, wristRollOffset = 0;
float twoKp = 3.0f;
float twoKi = 0.05f;

bool isStreaming = false;
unsigned long lastTime = 0;

// Streaming housekeeping
uint16_t failCnt[NUM_SENSORS] = {0};
uint8_t  wdTicks = 0, reportTicks = 0, wdFinger = 0;

// =========================================================
// Quaternion, Vector & Scale Helpers
// =========================================================
float wrap180(float deg) {
  while (deg > 180.0f)  deg -= 360.0f;
  while (deg < -180.0f) deg += 360.0f;
  return deg;
}

float accelLsbFromReg(uint8_t reg) {
  switch ((reg >> 3) & 0x03) {
    case 0:  return 16384.0f; // +/-2 g
    case 1:  return 8192.0f;  // +/-4 g
    case 2:  return 4096.0f;  // +/-8 g
    default: return 2048.0f;  // +/-16 g
  }
}

float gyroLsbFromReg(uint8_t reg) {
  switch ((reg >> 3) & 0x03) {
    case 0:  return 131.0f; // +/-250 deg/s
    case 1:  return 65.5f;  // +/-500 deg/s
    case 2:  return 32.8f;  // +/-1000 deg/s
    default: return 16.4f;  // +/-2000 deg/s
  }
}

float snapGyroLsb(float est) {
  static const float stdLsb[4] = {16.4f, 32.8f, 65.5f, 131.0f};
  float best = stdLsb[0];
  float bestRelErr = fabsf(est - best) / best;
  for (int i = 1; i < 4; i++) {
    float relErr = fabsf(est - stdLsb[i]) / stdLsb[i];
    if (relErr < bestRelErr) {
      bestRelErr = relErr;
      best = stdLsb[i];
    }
  }
  if (bestRelErr <= 0.25f) return best;
  return constrain(est, 10.0f, 200.0f);
}

void qMul(float a0, float a1, float a2, float a3,
          float b0, float b1, float b2, float b3,
          float &r0, float &r1, float &r2, float &r3) {
  r0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
  r1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
  r2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
  r3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
}

void qNorm(float &q0, float &q1, float &q2, float &q3) {
  float n = sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  if (n > 1e-6f) {
    q0 /= n; q1 /= n; q2 /= n; q3 /= n;
  }
}

void qRotVec(float q0, float q1, float q2, float q3,
             float vx, float vy, float vz,
             float &rx, float &ry, float &rz) {
  float tx = 2.0f * (q2 * vz - q3 * vy);
  float ty = 2.0f * (q3 * vx - q1 * vz);
  float tz = 2.0f * (q1 * vy - q2 * vx);
  rx = vx + q0 * tx + (q2 * tz - q3 * ty);
  ry = vy + q0 * ty + (q3 * tx - q1 * tz);
  rz = vz + q0 * tz + (q1 * ty - q2 * tx);
}

void qFromTwoVectors(float ux, float uy, float uz,
                     float vx, float vy, float vz,
                     float &q0, float &q1, float &q2, float &q3) {
  float d = ux * vx + uy * vy + uz * vz;
  if (d < -0.9999f) {
    float ax = (fabsf(ux) < 0.9f) ? 1.0f : 0.0f;
    float ay = (fabsf(ux) < 0.9f) ? 0.0f : 1.0f;
    float az = 0.0f;
    float cx = uy * az - uz * ay;
    float cy = uz * ax - ux * az;
    float cz = ux * ay - uy * ax;
    float cn = sqrtf(cx * cx + cy * cy + cz * cz);
    if (cn > 1e-6f) {
      q0 = 0.0f; q1 = cx / cn; q2 = cy / cn; q3 = cz / cn;
    } else {
      q0 = 1.0f; q1 = 0.0f; q2 = 0.0f; q3 = 0.0f;
    }
  } else {
    q0 = 1.0f + d;
    q1 = uy * vz - uz * vy;
    q2 = uz * vx - ux * vz;
    q3 = ux * vy - uy * vx;
    qNorm(q0, q1, q2, q3);
  }
}

void qInitFromAccel(IMUState &imu, float ax, float ay, float az) {
  float norm = sqrtf(ax * ax + ay * ay + az * az);
  if (norm < 1e-6f) {
    imu.q0 = 1; imu.q1 = 0; imu.q2 = 0; imu.q3 = 0;
    return;
  }
  ax /= norm; ay /= norm; az /= norm;

  if (az < -0.999f) {
    imu.q0 = 0; imu.q1 = 1; imu.q2 = 0; imu.q3 = 0;
  } else {
    imu.q0 = 1.0f + az;
    imu.q1 = ay;
    imu.q2 = -ax;
    imu.q3 = 0.0f;
    qNorm(imu.q0, imu.q1, imu.q2, imu.q3);
  }
  imu.iFBx = imu.iFBy = imu.iFBz = 0;
}

void quatToEuler(const IMUState &imu, float &pitch, float &roll, bool flipUpsideDown) {
  float q0 = imu.q0, q1 = imu.q1, q2 = imu.q2, q3 = imu.q3;
  if (flipUpsideDown) {
    // Right-multiply by q_flipX = (0, 1, 0, 0) so an upside-down wrist PCB
    // reads (0, 0) when flat palm-down instead of sitting on the +/-180 roll cut.
    float f0 = -q1;
    float f1 =  q0;
    float f2 =  q3;
    float f3 = -q2;
    q0 = f0; q1 = f1; q2 = f2; q3 = f3;
  }
  roll  = atan2f(2.0f * (q0 * q1 + q2 * q3), 1.0f - 2.0f * (q1 * q1 + q2 * q2)) * 180.0f / PI;
  float sp = constrain(2.0f * (q0 * q2 - q3 * q1), -1.0f, 1.0f);
  pitch = asinf(sp) * 180.0f / PI;
}

// =========================================================
// TCA9548A & MPU6050 I2C Helpers
// =========================================================
void tcaClose() {
  Wire.beginTransmission(TCA_ADDR);
  Wire.write(0);
  Wire.endTransmission();
}

void tcaSelect(uint8_t ch) {
  Wire.beginTransmission(TCA_ADDR);
  Wire.write(1 << ch);
  Wire.endTransmission();
  delayMicroseconds(20);
}

bool mpuWriteReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return (Wire.endTransmission() == 0);
}

bool mpuReadReg(uint8_t reg, uint8_t &val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 1, true) < 1) return false;
  val = Wire.read();
  return true;
}

// Reads two consecutive registers in one transaction (0x1B GYRO_CONFIG, 0x1C ACCEL_CONFIG).
bool mpuRead2(uint8_t reg, uint8_t &v0, uint8_t &v1) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 2, true) < 2) return false;
  v0 = Wire.read();
  v1 = Wire.read();
  return true;
}

int16_t readInt16BE() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void mpuInit(int idx) {
  uint8_t ch = muxChannels[idx];
  tcaSelect(ch);

  // Clean reset & wake with X-gyro PLL clock source
  mpuWriteReg(0x6B, 0x80);
  delay(50);
  mpuWriteReg(0x6B, 0x01);
  delay(25);

  mpuWriteReg(0x19, 0x00); // SMPLRT_DIV = 0
  mpuWriteReg(0x1A, 0x03); // DLPF ~44 Hz

  uint8_t gyroReg = TARGET_GYRO_FS_REG, accelReg = TARGET_ACCEL_FS_REG;
  bool readbackOk = false;
  for (int attempt = 0; attempt < 3; attempt++) {
    mpuWriteReg(0x1B, TARGET_GYRO_FS_REG);
    mpuWriteReg(0x1C, TARGET_ACCEL_FS_REG);
    delay(5);
    uint8_t gTmp = 0, aTmp = 0;
    bool okG = mpuReadReg(0x1B, gTmp);
    bool okA = mpuReadReg(0x1C, aTmp);
    readbackOk = okG && okA;
    if (readbackOk) {
      gyroReg  = gTmp;
      accelReg = aTmp;
      if (((gyroReg & 0x18) == TARGET_GYRO_FS_REG) &&
          ((accelReg & 0x18) == TARGET_ACCEL_FS_REG)) {
        break;
      }
    }
    delay(10);
  }

  // Match software divisors to what the hardware actually reports (or target on read failure)
  uint8_t effGyroReg  = readbackOk ? gyroReg  : TARGET_GYRO_FS_REG;
  uint8_t effAccelReg = readbackOk ? accelReg : TARGET_ACCEL_FS_REG;

  imus[idx].gyro_lsb_per_dps   = gyroLsbFromReg(effGyroReg);
  imus[idx].expected_accel_lsb = accelLsbFromReg(effAccelReg);
  imus[idx].accel_lsb_per_g    = imus[idx].expected_accel_lsb;

  // Remember what the registers say now, for the watchdog.
  fsGyroExp[idx]  = effGyroReg;
  fsAccelExp[idx] = effAccelReg;

  tcaClose();
}

// True if the range registers still match what mpuInit() saw. A failed read is
// NOT treated as a mismatch (the I2C-failure counters cover that case).
bool mpuFsOk(int idx) {
  tcaSelect(muxChannels[idx]);
  uint8_t g = 0, a = 0;
  bool ok = mpuRead2(0x1B, g, a);
  tcaClose();
  if (!ok) return true;
  return ((g & 0x18) == (fsGyroExp[idx] & 0x18)) &&
         ((a & 0x18) == (fsAccelExp[idx] & 0x18));
}

// Re-write wake + DLPF + range registers WITHOUT resetting the chip and WITHOUT
// touching the calibrated scale factors / gyro offsets.
bool mpuReassert(int idx) {
  tcaSelect(muxChannels[idx]);
  mpuWriteReg(0x6B, 0x01);
  mpuWriteReg(0x1A, 0x03);
  mpuWriteReg(0x1B, TARGET_GYRO_FS_REG);
  mpuWriteReg(0x1C, TARGET_ACCEL_FS_REG);
  delay(3);
  uint8_t g = 0, a = 0;
  bool ok = mpuRead2(0x1B, g, a);
  tcaClose();
  if (!ok) return false;
  return ((g & 0x18) == (fsGyroExp[idx] & 0x18)) &&
         ((a & 0x18) == (fsAccelExp[idx] & 0x18));
}

bool readRawCounts(uint8_t ch, int16_t &axR, int16_t &ayR, int16_t &azR,
                   int16_t &gxR, int16_t &gyR, int16_t &gzR) {
  tcaSelect(ch);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) { tcaClose(); return false; }

  if (Wire.requestFrom(MPU_ADDR, 14, true) < 14) { tcaClose(); return false; }

  axR = readInt16BE();
  ayR = readInt16BE();
  azR = readInt16BE();
  readInt16BE(); // temperature (unused)
  gxR = readInt16BE();
  gyR = readInt16BE();
  gzR = readInt16BE();

  tcaClose();
  return true;
}

bool readScaled(uint8_t ch, const IMUState &imu,
                float &ax, float &ay, float &az,
                float &gx, float &gy, float &gz) {
  int16_t axR, ayR, azR, gxR, gyR, gzR;
  if (!readRawCounts(ch, axR, ayR, azR, gxR, gyR, gzR)) return false;

  ax = axR / imu.accel_lsb_per_g;
  ay = ayR / imu.accel_lsb_per_g;
  az = azR / imu.accel_lsb_per_g;
  gx = (gxR - imu.gx_off_raw) / imu.gyro_lsb_per_dps;
  gy = (gyR - imu.gy_off_raw) / imu.gyro_lsb_per_dps;
  gz = (gzR - imu.gz_off_raw) / imu.gyro_lsb_per_dps;
  return true;
}

// =========================================================
// Health check: ground truth is the measured |a| of a still sensor, NOT the registers.
// =========================================================
// |a| of sensor idx in g, using the accel scale measured in Step 1.
bool measureAccelG(int idx, float &g) {
  float sx = 0, sy = 0, sz = 0;
  int n = 0;
  for (int i = 0; i < 8; i++) {
    int16_t axR, ayR, azR, gxR, gyR, gzR;
    if (readRawCounts(muxChannels[idx], axR, ayR, azR, gxR, gyR, gzR)) {
      sx += axR; sy += ayR; sz += azR;
      n++;
    }
    delay(3);
  }
  if (n < 4) return false;
  float mag = sqrtf(sx * sx + sy * sy + sz * sz) / n;
  g = mag / imus[idx].accel_lsb_per_g;
  return true;
}

// Call with the hand still. Re-asserts the range registers of any sensor that
// no longer reads ~1 g; fills `report` with the sensors that still fail.
bool sensorsHealthy(String &report) {
  bool allOk = true;
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    float g = 0;
    bool ok = measureAccelG(idx, g) && g > 0.85f && g < 1.15f;
    if (!ok) {
      mpuReassert(idx);
      delay(5);
      ok = measureAccelG(idx, g) && g > 0.85f && g < 1.15f;
      if (ok) {
        Serial.print("WARN:FS_FIXED,");
        Serial.println(sensorNames[idx]);
      }
    }
    if (!ok) {
      allOk = false;
      report += sensorNames[idx];
      report += "(";
      report += String(g, 2);
      report += "g) ";
    }
  }
  return allOk;
}

void printDiagnostics() {
  Serial.print("DIAG:fw=");
  Serial.println(FW_VERSION);
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    uint8_t who = 0xFF, pwr = 0xFF, gcfg = 0xFF, acfg = 0xFF;
    tcaSelect(muxChannels[idx]);
    mpuReadReg(0x75, who);
    mpuReadReg(0x6B, pwr);
    mpuRead2(0x1B, gcfg, acfg);
    tcaClose();
    float g = 0;
    bool okMeasure = measureAccelG(idx, g);

    Serial.print("DIAG:");
    Serial.print(sensorNames[idx]);
    Serial.print(",who=0x");     Serial.print(who, HEX);
    Serial.print(",pwr=0x");     Serial.print(pwr, HEX);
    Serial.print(",gyroReg=0x"); Serial.print(gcfg, HEX);
    Serial.print(",accelReg=0x"); Serial.print(acfg, HEX);
    Serial.print(",|a|=");
    if (okMeasure) Serial.print(g, 2); else Serial.print("READ_FAIL");
    Serial.print("g,accelLsb="); Serial.print(imus[idx].accel_lsb_per_g, 0);
    Serial.print(",gyroLsb=");   Serial.println(imus[idx].gyro_lsb_per_dps, 1);
  }
  Serial.println("DIAG_END");
}

// =========================================================
// 6-DOF Mahony AHRS Update
// =========================================================
void mahonyUpdate6DOF(IMUState &imu, float gx, float gy, float gz,
                      float ax, float ay, float az, float dt) {
  float q0 = imu.q0, q1 = imu.q1, q2 = imu.q2, q3 = imu.q3;

  gx *= (PI / 180.0f);
  gy *= (PI / 180.0f);
  gz *= (PI / 180.0f);

  float aNorm = sqrtf(ax * ax + ay * ay + az * az);
  if (aNorm > 0.75f && aNorm < 1.25f) {
    ax /= aNorm; ay /= aNorm; az /= aNorm;

    float halfvx = q1 * q3 - q0 * q2;
    float halfvy = q0 * q1 + q2 * q3;
    float halfvz = q0 * q0 - 0.5f + q3 * q3;

    float halfex = (ay * halfvz - az * halfvy);
    float halfey = (az * halfvx - ax * halfvz);
    float halfez = (ax * halfvy - ay * halfvx);

    if (twoKi > 0.0f) {
      imu.iFBx += twoKi * halfex * dt;
      imu.iFBy += twoKi * halfey * dt;
      imu.iFBz += twoKi * halfez * dt;
      gx += imu.iFBx; gy += imu.iFBy; gz += imu.iFBz;
    }

    gx += twoKp * halfex;
    gy += twoKp * halfey;
    gz += twoKp * halfez;
  }

  gx *= (0.5f * dt); gy *= (0.5f * dt); gz *= (0.5f * dt);
  float qa = q0, qb = q1, qc = q2;
  q0 += (-qb * gx - qc * gy - q3 * gz);
  q1 += (qa * gx + qc * gz - q3 * gy);
  q2 += (qa * gy - qb * gz + q3 * gx);
  q3 += (qa * gz + qb * gy - qc * gx);

  qNorm(q0, q1, q2, q3);
  imu.q0 = q0; imu.q1 = q1; imu.q2 = q2; imu.q3 = q3;
}

void updateAllSensors(float dt, bool &wristOk) {
  float wax, way, waz, wgx, wgy, wgz;
  wristOk = readScaled(muxChannels[WRIST_IDX], imus[WRIST_IDX], wax, way, waz, wgx, wgy, wgz);
  if (wristOk) {
    mahonyUpdate6DOF(imus[WRIST_IDX], wgx, wgy, wgz, wax, way, waz, dt);
  }

  for (int i = 0; i < 5; i++) {
    float fax, fay, faz, fgx, fgy, fgz;
    if (readScaled(muxChannels[i], imus[i], fax, fay, faz, fgx, fgy, fgz)) {
      float ax, ay, az, gx, gy, gz;
      qRotVec(fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3, fax, fay, faz, ax, ay, az);
      qRotVec(fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3, fgx, fgy, fgz, gx, gy, gz);
      mahonyUpdate6DOF(imus[i], gx, gy, gz, ax, ay, az, dt);
    }
  }
}

// Continuous relative quaternion (tracks hemisphere via dot(r, prevR) >= 0,
// avoiding the hard discontinuity when r0 crosses 0).
void getFingerRelQuat(int i, float &r0, float &r1, float &r2, float &r3) {
  const IMUState &w = imus[WRIST_IDX];
  qMul(w.q0, -w.q1, -w.q2, -w.q3,
       imus[i].q0, imus[i].q1, imus[i].q2, imus[i].q3,
       r0, r1, r2, r3);
  qNorm(r0, r1, r2, r3);

  float dotPrev = r0 * fingerCal[i].prevR[0] +
                  r1 * fingerCal[i].prevR[1] +
                  r2 * fingerCal[i].prevR[2] +
                  r3 * fingerCal[i].prevR[3];
  if (dotPrev < 0.0f) {
    r0 = -r0; r1 = -r1; r2 = -r2; r3 = -r3;
  }
  fingerCal[i].prevR[0] = r0;
  fingerCal[i].prevR[1] = r1;
  fingerCal[i].prevR[2] = r2;
  fingerCal[i].prevR[3] = r3;
}

float getFingerFlexDeg(int i) {
  float r0, r1, r2, r3;
  getFingerRelQuat(i, r0, r1, r2, r3);

  float signedSinHalf = r1 * fingerCal[i].flexAxis[0] +
                        r2 * fingerCal[i].flexAxis[1] +
                        r3 * fingerCal[i].flexAxis[2];

  // With continuous r, 2*atan2f spans (-360, +360) smoothly with no -90 deg cliff.
  float rawAngle = 2.0f * atan2f(signedSinHalf, r0) * 180.0f / PI;

  // Unwrap incrementally around the previous angle so hyperextension stays negative
  // (clamped to 0% later) instead of wrapping +360 deg to 100%.
  float delta = wrap180(rawAngle - fingerCal[i].prevAngleDeg);
  float angleDeg = constrain(fingerCal[i].prevAngleDeg + delta, -60.0f, 285.0f);
  fingerCal[i].prevAngleDeg = angleDeg;
  return angleDeg;
}

// =========================================================
// STEP 1: Static Gyro Bias, 1g Accel Scale & Gravity Direction
// =========================================================
void runStep1_StaticCal() {
  step1Done = false;
  step2Done = false;
  step4Done = false;

  // Re-initialize all IMUs so any boot-time glitch is cleanly recovered
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    mpuInit(idx);
  }
  delay(50);

  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    float sax = 0, say = 0, saz = 0;
    double sgx = 0, sgy = 0, sgz = 0;
    double sgx2 = 0, sgy2 = 0, sgz2 = 0;
    int valid = 0;

    for (int i = 0; i < SAMPLES; i++) {
      int16_t axR, ayR, azR, gxR, gyR, gzR;
      if (readRawCounts(muxChannels[idx], axR, ayR, azR, gxR, gyR, gzR)) {
        sax += axR; say += ayR; saz += azR;
        sgx += gxR; sgy += gyR; sgz += gzR;
        sgx2 += (double)gxR * gxR;
        sgy2 += (double)gyR * gyR;
        sgz2 += (double)gzR * gzR;
        valid++;
      }
      delay(4);
    }

    if (valid < 50) {
      Serial.print("STEP1_RETRY:Sensor read failed on channel ");
      Serial.println(muxChannels[idx]);
      return;
    }

    float mx = sax / valid, my = say / valid, mz = saz / valid;
    float mag = sqrtf(mx * mx + my * my + mz * mz);
    if (mag < 500.0f) {
      Serial.print("STEP1_RETRY:Invalid accel reading on channel ");
      Serial.println(muxChannels[idx]);
      return;
    }

    // If a clone lied on 0x1C readback (e.g. locked at +/-2g = 16384 instead of 4096),
    // pre-scale gyro_lsb_per_dps by the same ratio; Step 2 will verify it directly.
    float accelRatio = mag / imus[idx].expected_accel_lsb;
    if (accelRatio > 1.5f || accelRatio < 0.67f) {
      imus[idx].gyro_lsb_per_dps = snapGyroLsb(imus[idx].gyro_lsb_per_dps * accelRatio);
    }

    double mgx = sgx / valid, mgy = sgy / valid, mgz = sgz / valid;
    double invLsb2 = 1.0 / ((double)imus[idx].gyro_lsb_per_dps * imus[idx].gyro_lsb_per_dps);
    double var = ((sgx2 / valid - mgx * mgx) +
                  (sgy2 / valid - mgy * mgy) +
                  (sgz2 / valid - mgz * mgz)) * invLsb2;
    if (var > 25.0) {
      Serial.println("STEP1_RETRY:Hand moved during static calibration. Keep it completely still.");
      return;
    }

    imus[idx].gx_off_raw = (float)mgx;
    imus[idx].gy_off_raw = (float)mgy;
    imus[idx].gz_off_raw = (float)mgz;

    imus[idx].accel_lsb_per_g = mag;
    gRest[idx][0] = mx / mag;
    gRest[idx][1] = my / mag;
    gRest[idx][2] = mz / mag;
  }

  wristUpsideDown = (gRest[WRIST_IDX][2] < 0.0f);
  step1Done = true;

  Serial.print("STEP1_OK:accelLsb=");
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    Serial.print(imus[idx].accel_lsb_per_g, 0);
    if (idx < NUM_SENSORS - 1) Serial.print(",");
  }
  Serial.println();
}

// =========================================================
// STEP 2: Flat-Hand Wrist Pitch/Roll Alignment + Gyro Scale Check
// =========================================================
void runStep2_Alignment(unsigned long durationMs) {
  step2Done = false;
  step4Done = false;
  if (!step1Done) {
    Serial.println("STEP2_RETRY:Run Step 1 static calibration first.");
    return;
  }

  float gw0 = gRest[WRIST_IDX][0];
  float gw1 = gRest[WRIST_IDX][1];
  float gw2 = gRest[WRIST_IDX][2];

  float m0q[5][4];
  for (int i = 0; i < 5; i++) {
    qFromTwoVectors(gRest[i][0], gRest[i][1], gRest[i][2],
                    gw0, gw1, gw2,
                    m0q[i][0], m0q[i][1], m0q[i][2], m0q[i][3]);
  }

  float sumC[5] = {0}, sumS[5] = {0};
  int activeFrames = 0;

  // 5-frame (100 ms) gravity-kinematics accumulators to verify true gyro_lsb_per_dps
  // d(g_hat)/dt = -(omega_rad x g_hat)
  float gStart[NUM_SENSORS][3] = {{0}};
  float gPrev[NUM_SENSORS][3]  = {{0}};
  float dgPred[NUM_SENSORS][3] = {{0}};
  int   winCnt[NUM_SENSORS]    = {0};
  float scaleNum[NUM_SENSORS]  = {0};
  float scaleDen[NUM_SENSORS]  = {0};
  int   scaleWins[NUM_SENSORS] = {0};

  auto updateGyroScaleWindow = [&](int idx, float ax, float ay, float az,
                                   float gx, float gy, float gz, float dt) {
    float aNorm = sqrtf(ax * ax + ay * ay + az * az);
    if (aNorm < 0.80f || aNorm > 1.20f) {
      winCnt[idx] = 0;
      return;
    }
    float ux = ax / aNorm, uy = ay / aNorm, uz = az / aNorm;
    if (winCnt[idx] == 0) {
      gStart[idx][0] = gPrev[idx][0] = ux;
      gStart[idx][1] = gPrev[idx][1] = uy;
      gStart[idx][2] = gPrev[idx][2] = uz;
      dgPred[idx][0] = dgPred[idx][1] = dgPred[idx][2] = 0.0f;
      winCnt[idx] = 1;
      return;
    }

    float mx = 0.5f * (gPrev[idx][0] + ux);
    float my = 0.5f * (gPrev[idx][1] + uy);
    float mz = 0.5f * (gPrev[idx][2] + uz);
    float wx = gx * (PI / 180.0f);
    float wy = gy * (PI / 180.0f);
    float wz = gz * (PI / 180.0f);

    // -(omega x g_mid) * dt
    dgPred[idx][0] += -(wy * mz - wz * my) * dt;
    dgPred[idx][1] += -(wz * mx - wx * mz) * dt;
    dgPred[idx][2] += -(wx * my - wy * mx) * dt;

    gPrev[idx][0] = ux; gPrev[idx][1] = uy; gPrev[idx][2] = uz;
    winCnt[idx]++;

    if (winCnt[idx] >= 6) { // 5 intervals = 100 ms
      float dmx = ux - gStart[idx][0];
      float dmy = uy - gStart[idx][1];
      float dmz = uz - gStart[idx][2];
      float dm2 = dmx * dmx + dmy * dmy + dmz * dmz;
      if (dm2 > 0.0025f) { // > ~3 deg gravity rotation in 100 ms
        float px = dgPred[idx][0], py = dgPred[idx][1], pz = dgPred[idx][2];
        scaleNum[idx] += dmx * px + dmy * py + dmz * pz;
        scaleDen[idx] += px * px + py * py + pz * pz;
        scaleWins[idx]++;
      }
      gStart[idx][0] = ux; gStart[idx][1] = uy; gStart[idx][2] = uz;
      dgPred[idx][0] = dgPred[idx][1] = dgPred[idx][2] = 0.0f;
      winCnt[idx] = 1;
    }
  };

  unsigned long start = millis();
  unsigned long prevUs = micros();

  while (millis() - start < durationMs) {
    unsigned long nowUs = micros();
    if (nowUs - prevUs < SAMPLE_INTERVAL_US) continue;
    float dt = constrain((nowUs - prevUs) / 1e6f, 0.001f, 0.1f);
    prevUs = nowUs;

    float wax, way, waz, wgx, wgy, wgz;
    if (!readScaled(muxChannels[WRIST_IDX], imus[WRIST_IDX], wax, way, waz, wgx, wgy, wgz)) continue;
    updateGyroScaleWindow(WRIST_IDX, wax, way, waz, wgx, wgy, wgz, dt);

    bool wristMoving = (wgx * wgx + wgy * wgy + wgz * wgz >= 225.0f);
    float wpx = 0, wpy = 0, wpz = 0;
    if (wristMoving) {
      activeFrames++;
      float dw = wgx * gw0 + wgy * gw1 + wgz * gw2;
      wpx = wgx - dw * gw0;
      wpy = wgy - dw * gw1;
      wpz = wgz - dw * gw2;
    }

    for (int i = 0; i < 5; i++) {
      float fax, fay, faz, fgx, fgy, fgz;
      if (!readScaled(muxChannels[i], imus[i], fax, fay, faz, fgx, fgy, fgz)) continue;
      updateGyroScaleWindow(i, fax, fay, faz, fgx, fgy, fgz, dt);

      if (!wristMoving) continue;

      float fx, fy, fz;
      qRotVec(m0q[i][0], m0q[i][1], m0q[i][2], m0q[i][3], fgx, fgy, fgz, fx, fy, fz);

      float df = fx * gw0 + fy * gw1 + fz * gw2;
      float fpx = fx - df * gw0;
      float fpy = fy - df * gw1;
      float fpz = fz - df * gw2;

      sumC[i] += fpx * wpx + fpy * wpy + fpz * wpz;
      float cx = fpy * wpz - fpz * wpy;
      float cy = fpz * wpx - fpx * wpz;
      float cz = fpx * wpy - fpy * wpx;
      sumS[i] += gw0 * cx + gw1 * cy + gw2 * cz;
    }
  }

  if (activeFrames < 25) {
    Serial.println("STEP2_RETRY:Not enough wrist movement detected. Tilt up/down and twist side-to-side.");
    return;
  }

  // Verify and snap true gyro sensitivity for all 6 IMUs against gravity
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    if (scaleWins[idx] >= 4 && scaleNum[idx] > 0.05f) {
      float ratio = scaleDen[idx] / scaleNum[idx];
      float estLsb = imus[idx].gyro_lsb_per_dps * ratio;
      imus[idx].gyro_lsb_per_dps = snapGyroLsb(estLsb);
    }
  }

  step2Done = true;
  Serial.print("STEP2_OK:yawDeg=");
  for (int i = 0; i < 5; i++) {
    float psi = (sumC[i] * sumC[i] + sumS[i] * sumS[i] > 1.0f) ? atan2f(sumS[i], sumC[i]) : 0.0f;
    float half = 0.5f * psi;
    float sh = sinf(half);
    float p0 = cosf(half), p1 = gw0 * sh, p2 = gw1 * sh, p3 = gw2 * sh;

    qMul(p0, p1, p2, p3,
         m0q[i][0], m0q[i][1], m0q[i][2], m0q[i][3],
         fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3);
    qNorm(fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3);

    Serial.print(psi * 180.0f / PI, 1);
    if (i < 4) Serial.print(",");
  }
  Serial.print(";gyroLsb=");
  for (int idx = 0; idx < NUM_SENSORS; idx++) {
    Serial.print(imus[idx].gyro_lsb_per_dps, 1);
    if (idx < NUM_SENSORS - 1) Serial.print(",");
  }
  Serial.println();
}

// =========================================================
// STEP 3: Open-Hand Zero Baseline (returns false if the wrist could not be read)
// =========================================================
bool runStep3_OpenHandZero(bool printOk) {
  float sax = 0, say = 0, saz = 0;
  int valid = 0;

  for (int s = 0; s < 40; s++) {
    float ax, ay, az, gx, gy, gz;
    if (readScaled(muxChannels[WRIST_IDX], imus[WRIST_IDX], ax, ay, az, gx, gy, gz)) {
      sax += ax; say += ay; saz += az;
      valid++;
    }
    delay(5);
  }

  if (valid < 10) {
    if (printOk) Serial.println("STEP3_RETRY:Wrist sensor read failed.");
    return false;
  }

  qInitFromAccel(imus[WRIST_IDX], sax / valid, say / valid, saz / valid);

  // Lock all 5 aligned finger frames directly to the wrist frame and reset unwrap state
  const IMUState &w = imus[WRIST_IDX];
  for (int i = 0; i < 5; i++) {
    imus[i].q0 = w.q0;
    imus[i].q1 = w.q1;
    imus[i].q2 = w.q2;
    imus[i].q3 = w.q3;
    imus[i].iFBx = imus[i].iFBy = imus[i].iFBz = 0;

    fingerCal[i].prevR[0] = 1.0f;
    fingerCal[i].prevR[1] = 0.0f;
    fingerCal[i].prevR[2] = 0.0f;
    fingerCal[i].prevR[3] = 0.0f;
    fingerCal[i].prevAngleDeg = 0.0f;
    fingerCal[i].prevPct      = 0.0f;
    fingerCal[i].hasPrevPct   = false;
  }

  quatToEuler(imus[WRIST_IDX], wristPitchOffset, wristRollOffset, wristUpsideDown);
  if (printOk) Serial.println("STEP3_OK");
  return true;
}

// =========================================================
// STEP 4: Tight Fist Range Calibration
//   closeAngle = largest flex angle seen, measured on the SAME continuous scale
//   that streaming uses ([-90, 270) deg), so deep curls > 180 deg are no longer
//   capped at 180.
// =========================================================
void runStep4_FistCal(unsigned long durationMs) {
  step4Done = false;
  if (!step1Done || !step2Done) {
    Serial.println("STEP4_RETRY:Run Steps 1 and 2 before Step 4.");
    return;
  }

  float maxDeg[5] = {0, 0, 0, 0, 0};   // unsigned angle, used to learn the flex axis
  float maxExt[5] = {0, 0, 0, 0, 0};   // continuous signed angle along the learned axis
for (int i = 0; i < 5; i++) {
    fingerCal[i].flexAxis[0]  = 1.0f;
    fingerCal[i].flexAxis[1]  = 0.0f;
    fingerCal[i].flexAxis[2]  = 0.0f;
    fingerCal[i].prevR[0]     = 1.0f;
    fingerCal[i].prevR[1]     = 0.0f;
    fingerCal[i].prevR[2]     = 0.0f;
    fingerCal[i].prevR[3]     = 0.0f;
    fingerCal[i].prevAngleDeg = 0.0f;
  }
  unsigned long start = millis();
  unsigned long prevUs = micros();

  while (millis() - start < durationMs) {
    unsigned long nowUs = micros();
    if (nowUs - prevUs < SAMPLE_INTERVAL_US) continue;
    float dt = constrain((nowUs - prevUs) / 1e6f, 0.001f, 0.1f);
    prevUs = nowUs;

    bool wristOk = false;
    updateAllSensors(dt, wristOk);

    for (int i = 0; i < 5; i++) {
      float r0, r1, r2, r3;
      getFingerRelQuat(i, r0, r1, r2, r3); // r0 >= 0 guaranteed
      float sinHalf = sqrtf(r1 * r1 + r2 * r2 + r3 * r3);
      float deg = 2.0f * atan2f(sinHalf, r0) * 180.0f / PI;

      if (deg > maxDeg[i] && sinHalf > 1e-4f) {
        float ax = r1 / sinHalf;
        float ay = r2 / sinHalf;
        float az = r3 / sinHalf;
        // Guard against axis flip if a fingertip curls past 180 deg
        bool flipped = false;
        if (maxDeg[i] >= 15.0f) {
          float alignDot = ax * fingerCal[i].flexAxis[0] +
                           ay * fingerCal[i].flexAxis[1] +
                           az * fingerCal[i].flexAxis[2];
          flipped = (alignDot < 0.0f);
        }
        if (!flipped) {
          maxDeg[i] = deg;
          fingerCal[i].flexAxis[0] = ax;
          fingerCal[i].flexAxis[1] = ay;
          fingerCal[i].flexAxis[2] = az;
        }
      }

      // Once the axis is trustworthy, also track the continuous angle (can exceed 180).
      if (maxDeg[i] >= 25.0f) {
        float ext = getFingerFlexDeg(i);
        if (ext > maxExt[i]) maxExt[i] = ext;
      }
    }
  }

  float best[5];
  for (int i = 0; i < 5; i++) {
    best[i] = (maxExt[i] > maxDeg[i]) ? maxExt[i] : maxDeg[i];
    if (best[i] > 280.0f) best[i] = 280.0f;
  }

  bool failed = false;
  String failedList = "";
  for (int i = 0; i < 5; i++) {
    if (best[i] < 25.0f) {
      if (failed) failedList += ", ";
      failedList += sensorNames[i];
      failedList += "(" + String(best[i], 0) + "deg)";
      failed = true;
    }
  }

  if (failed) {
    Serial.print("STEP4_RETRY:Curl these fingers tighter into your palm: ");
    Serial.println(failedList);
    return;
  }

  step4Done = true;
  Serial.print("STEP4_OK:closeAngles=");
  for (int i = 0; i < 5; i++) {
    fingerCal[i].closeAngle = best[i];
    Serial.print(fingerCal[i].closeAngle, 1);
    if (i < 4) Serial.print(",");
  }
  Serial.println();
}

// =========================================================
// Streaming housekeeping (range-register watchdog + I2C failure report)
// =========================================================
void housekeeping() {
  if (++wdTicks >= 25) {            // every 0.5 s: wrist + one finger
    wdTicks = 0;
    int idxs[2] = {WRIST_IDX, (int)wdFinger};
    wdFinger = (wdFinger + 1) % 5;
    for (int k = 0; k < 2; k++) {
      int idx = idxs[k];
      if (!mpuFsOk(idx)) {
        if (mpuReassert(idx)) {
          Serial.print("WARN:FS_FIXED,");
        } else {
          Serial.print("WARN:FS_FAIL,");
        }
        Serial.println(sensorNames[idx]);
      }
    }
  }
  if (++reportTicks >= 50) {        // every 1 s
    reportTicks = 0;
    for (int i = 0; i < NUM_SENSORS; i++) {
      if (failCnt[i] >= 10) {
        Serial.print("WARN:I2C_FAIL,");
        Serial.print(sensorNames[i]);
        Serial.print(",");
        Serial.println(failCnt[i]);
      }
      failCnt[i] = 0;
    }
  }
}

// =========================================================
// Setup & Loop
// =========================================================
void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(I2C_TIMEOUT_MS);

  delay(100); // Allow all 6 MPU6050 rails to stabilize at boot
  for (int i = 0; i < NUM_SENSORS; i++) mpuInit(i);
  delay(50);

  Serial.println("CAL_MODE");
}

void loop() {
  while (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == '\n' || cmd == '\r' || cmd == ' ') continue;

    if (cmd == '1') {
      isStreaming = false;
      runStep1_StaticCal();
    } else if (cmd == '2') {
      isStreaming = false;
      runStep2_Alignment(5000);
    } else if (cmd == '3') {
      isStreaming = false;
      runStep3_OpenHandZero(true);
    } else if (cmd == '4') {
      isStreaming = false;
      runStep4_FistCal(4000);
    } else if (cmd == 'S' || cmd == 's') {
      isStreaming = false;
      String report = "";
      if (!(step1Done && step2Done && step4Done)) {
        Serial.println("HEALTH_FAIL:calibration steps 1, 2 and 4 must pass first");
      } else if (!sensorsHealthy(report)) {
        Serial.print("HEALTH_FAIL:");
        Serial.println(report);
      } else if (!runStep3_OpenHandZero(false)) {
        Serial.println("HEALTH_FAIL:wrist read failed");
      } else {
        for (int i = 0; i < NUM_SENSORS; i++) failCnt[i] = 0;
        wdTicks = 0; reportTicks = 0;
        isStreaming = true;
        lastTime = micros();
        Serial.print("READY:fw=");
        Serial.println(FW_VERSION);
      }
    } else if (cmd == 'z' || cmd == 'Z') {
      String report = "";
      if (!(step1Done && step2Done && step4Done)) {
        isStreaming = false;
        Serial.println("HEALTH_FAIL:calibration steps 1, 2 and 4 must pass first");
      } else if (!sensorsHealthy(report)) {
        isStreaming = false;           // never stream from a sensor that failed its check
        Serial.print("HEALTH_FAIL:");
        Serial.println(report);
      } else if (!runStep3_OpenHandZero(false)) {
        isStreaming = false;
        Serial.println("REZERO_FAIL");
      } else {
        for (int i = 0; i < NUM_SENSORS; i++) failCnt[i] = 0;
        isStreaming = true;
        lastTime = micros();
        Serial.println("REZEROED");
      }
    } else if (cmd == 'D' || cmd == 'd') {
      printDiagnostics();
      lastTime = micros();
    } else if (cmd == 'c' || cmd == 'C') {
      isStreaming = false;
      step1Done = step2Done = step4Done = false;
      Serial.println("CAL_MODE");
    }
  }

  if (!isStreaming) return;

  unsigned long now = micros();
  if (now - lastTime < SAMPLE_INTERVAL_US) return;
  float dt = constrain((now - lastTime) / 1e6f, 0.001f, 0.1f);
  lastTime = now;

  float wax, way, waz, wgx, wgy, wgz;
  if (!readScaled(muxChannels[WRIST_IDX], imus[WRIST_IDX], wax, way, waz, wgx, wgy, wgz)) {
    failCnt[WRIST_IDX]++;
    housekeeping();
    return;
  }
  mahonyUpdate6DOF(imus[WRIST_IDX], wgx, wgy, wgz, wax, way, waz, dt);

  const float MAX_FINGER_PCT_PER_SEC = 1100.0f; // 22% per 20 ms frame (below 30% QC limit)
  float maxStep = MAX_FINGER_PCT_PER_SEC * dt;

  float fingerPct[5];
  for (int i = 0; i < 5; i++) {
    float fax, fay, faz, fgx, fgy, fgz;
    if (readScaled(muxChannels[i], imus[i], fax, fay, faz, fgx, fgy, fgz)) {
      float ax, ay, az, gx, gy, gz;
      qRotVec(fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3, fax, fay, faz, ax, ay, az);
      qRotVec(fingerCal[i].m0, fingerCal[i].m1, fingerCal[i].m2, fingerCal[i].m3, fgx, fgy, fgz, gx, gy, gz);
      mahonyUpdate6DOF(imus[i], gx, gy, gz, ax, ay, az, dt);
    } else {
      failCnt[i]++;
    }

    float angleDeg = getFingerFlexDeg(i);
    float targetPct = constrain(100.0f * angleDeg / fingerCal[i].closeAngle, 0.0f, 100.0f);

    if (fingerCal[i].hasPrevPct) {
      targetPct = constrain(targetPct,
                            fingerCal[i].prevPct - maxStep,
                            fingerCal[i].prevPct + maxStep);
    }
    fingerCal[i].prevPct = targetPct;
    fingerCal[i].hasPrevPct = true;
    fingerPct[i] = targetPct;
  }

  float wristPitch, wristRoll;
  quatToEuler(imus[WRIST_IDX], wristPitch, wristRoll, wristUpsideDown);

#if USE_ABSOLUTE_WRIST_EULER
  float outWristPitch = wristPitch;
  float outWristRoll  = wristRoll;
#else
  float outWristPitch = wrap180(wristPitch - wristPitchOffset);
  float outWristRoll  = wrap180(wristRoll  - wristRollOffset);
#endif

  for (int i = 0; i < 5; i++) {
    Serial.print(fingerPct[i], 2); Serial.print(",");
  }
  Serial.print(outWristPitch, 2); Serial.print(",");
  Serial.print(outWristRoll, 2);  Serial.print(",");
  Serial.print(wax, 3); Serial.print(",");
  Serial.print(way, 3); Serial.print(",");
  Serial.print(waz, 3); Serial.print(",");
  Serial.print(wgx, 2); Serial.print(",");
  Serial.print(wgy, 2); Serial.print(",");
  Serial.println(wgz, 2);

  housekeeping();
}