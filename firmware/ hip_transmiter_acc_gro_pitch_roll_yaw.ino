#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <Wire.h>
#include <math.h>

// =====================================================
// DEVICE SETTINGS
// =====================================================
#define DEVICE_ID 1
#define WIFI_CHANNEL 1

// MPU6050 I2C
#define SDA_PIN 7
#define SCL_PIN 6
#define MPU6050_ADDRESS 0x68

// Sampling
#define SAMPLE_INTERVAL_MS 20   // 50 Hz

// =====================================================
// RECEIVER MAC ADDRESS
// =====================================================
uint8_t receiverAddress[] = {
   0x28, 0x84, 0x85, 0x8A, 0x76, 0x18
};

// =====================================================
// MPU6050 VARIABLES
// =====================================================
float ax = 0;
float ay = 0;
float az = 0;

float gx = 0;
float gy = 0;
float gz = 0;

// =====================================================
// ORIENTATION VARIABLES
// =====================================================
float roll = 0;
float pitch = 0;
float yaw = 0;

unsigned long lastOrientationTime = 0;

// =====================================================
// TIMING
// =====================================================
unsigned long lastSampleTime = 0;

// =====================================================
// PACKET STRUCTURE
// =====================================================
typedef struct __attribute__((packed))
{
  uint16_t magic;
  uint8_t deviceID;

  uint32_t packetNumber;
  uint32_t time_ms;

  // Accelerometer
  float ax;
  float ay;
  float az;

  // Gyroscope
  float gx;
  float gy;
  float gz;

  // Orientation
  float roll;
  float pitch;
  float yaw;


} SensorPacket;

SensorPacket packet;

uint32_t packetNumber = 0;

// =====================================================
// WRITE MPU6050 REGISTER
// =====================================================
void writeMPURegister(uint8_t reg, uint8_t value)
{
  Wire.beginTransmission(MPU6050_ADDRESS);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// =====================================================
// CHECK MPU6050
// =====================================================
bool checkMPU6050()
{
  Wire.beginTransmission(MPU6050_ADDRESS);
  Wire.write(0x75);

  if (Wire.endTransmission(false) != 0)
  {
    return false;
  }

  Wire.requestFrom(MPU6050_ADDRESS, 1);

  if (Wire.available())
  {
    uint8_t whoAmI = Wire.read();

    Serial.print("MPU6050 WHO_AM_I = 0x");
    Serial.println(whoAmI, HEX);

    return (whoAmI == 0x68);
  }

  return false;
}

// =====================================================
// INITIALIZE MPU6050
// =====================================================
bool initializeMPU6050()
{
  Serial.println("Initializing MPU6050...");

  // Wake up MPU6050
  writeMPURegister(0x6B, 0x00);

  delay(100);

  // Accelerometer ±2g
  writeMPURegister(0x1C, 0x00);

  // Gyroscope ±250 dps
  writeMPURegister(0x1B, 0x00);

  // Digital Low Pass Filter
  writeMPURegister(0x1A, 0x03);

  delay(100);

  if (checkMPU6050())
  {
    Serial.println("MPU6050 OK");
    return true;
  }

  Serial.println("MPU6050 ERROR");
  return false;
}

// =====================================================
// READ MPU6050
// =====================================================
bool readMPU6050()
{
  Wire.beginTransmission(MPU6050_ADDRESS);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0)
  {
    return false;
  }

  // Read 14 bytes
  if (Wire.requestFrom(MPU6050_ADDRESS, 14) != 14)
  {
    return false;
  }

  int16_t rawAX = (Wire.read() << 8) | Wire.read();
  int16_t rawAY = (Wire.read() << 8) | Wire.read();
  int16_t rawAZ = (Wire.read() << 8) | Wire.read();

  // Temperature - not used
  Wire.read();
  Wire.read();

  int16_t rawGX = (Wire.read() << 8) | Wire.read();
  int16_t rawGY = (Wire.read() << 8) | Wire.read();
  int16_t rawGZ = (Wire.read() << 8) | Wire.read();

  // Convert accelerometer to g
  ax = rawAX / 16384.0f;
  ay = rawAY / 16384.0f;
  az = rawAZ / 16384.0f;

  // Convert gyroscope to degrees/second
  gx = rawGX / 131.0f;
  gy = rawGY / 131.0f;
  gz = rawGZ / 131.0f;

  return true;
}

// =====================================================
// CALCULATE ROLL, PITCH AND YAW
// =====================================================
void calculateOrientation()
{
  unsigned long currentTime = micros();

  float dt =
      (currentTime - lastOrientationTime) / 1000000.0f;

  lastOrientationTime = currentTime;

  // Ignore invalid time interval
  if (dt <= 0 || dt > 0.1f)
  {
    return;
  }

  // ---------------------------------------------------
  // ACCELEROMETER ANGLES
  // ---------------------------------------------------

  float accelRoll =
      atan2(ay, az) * 180.0f / PI;

  float accelPitch =
      atan2(
          -ax,
          sqrt(ay * ay + az * az)
      ) * 180.0f / PI;

  // ---------------------------------------------------
  // COMPLEMENTARY FILTER
  // ---------------------------------------------------

  // Gyroscope integration
  float gyroRoll =
      roll + gx * dt;

  float gyroPitch =
      pitch + gy * dt;

  // Combine gyro + accelerometer
  roll =
      0.98f * gyroRoll +
      0.02f * accelRoll;

  pitch =
      0.98f * gyroPitch +
      0.02f * accelPitch;

  // ---------------------------------------------------
  // YAW
  // ---------------------------------------------------

  // MPU6050 has no magnetometer.
  // Therefore yaw is calculated only from gyro.
  yaw += gz * dt;

  // Keep yaw between -180 and +180
  if (yaw > 180.0f)
  {
    yaw -= 360.0f;
  }

  if (yaw < -180.0f)
  {
    yaw += 360.0f;
  }
}

// =====================================================
// ESP-NOW INITIALIZATION
// =====================================================
bool initializeESPNow()
{
  WiFi.mode(WIFI_STA);

  WiFi.setSleep(false);

  // Set WiFi channel
  esp_wifi_set_channel(
      WIFI_CHANNEL,
      WIFI_SECOND_CHAN_NONE
  );

  Serial.print("Receiver MAC: ");
  Serial.println(WiFi.macAddress());

  if (esp_now_init() != ESP_OK)
  {
    Serial.println("ESP-NOW initialization failed!");
    return false;
  }

  esp_now_peer_info_t peerInfo = {};

  memcpy(
      peerInfo.peer_addr,
      receiverAddress,
      6
  );

  peerInfo.channel = WIFI_CHANNEL;
  peerInfo.encrypt = false;

  if (esp_now_add_peer(&peerInfo) != ESP_OK)
  {
    Serial.println("Failed to add receiver peer!");
    return false;
  }

  Serial.println("ESP-NOW initialized");
  Serial.println("Receiver peer added");

  return true;
}

// =====================================================
// SEND HIP PACKET
// =====================================================
void sendHipPacket()
{
  bool imuOK = readMPU6050();

  if (imuOK)
  {
    calculateOrientation();
  }

  // ---------------------------------------------------
  // CREATE PACKET
  // ---------------------------------------------------

  packet.magic = 0xB66B;
  packet.deviceID = DEVICE_ID;

  packet.packetNumber = packetNumber++;

  packet.time_ms = millis();

  packet.ax = ax;
  packet.ay = ay;
  packet.az = az;

  packet.gx = gx;
  packet.gy = gy;
  packet.gz = gz;

  packet.roll = roll;
  packet.pitch = pitch;
  packet.yaw = yaw;


  // ---------------------------------------------------
  // SEND
  // ---------------------------------------------------

  esp_err_t result =
      esp_now_send(
          receiverAddress,
          (uint8_t *)&packet,
          sizeof(packet)
      );

  // ---------------------------------------------------
  // SERIAL OUTPUT
  // ---------------------------------------------------

  if (result == ESP_OK)
  {
    Serial.print("HIP,");
    Serial.print(packet.packetNumber);
    Serial.print(",");
    Serial.print(packet.time_ms);
    Serial.print(",");

    Serial.print(packet.ax, 4);
    Serial.print(",");

    Serial.print(packet.ay, 4);
    Serial.print(",");

    Serial.print(packet.az, 4);
    Serial.print(",");

    Serial.print(packet.gx, 2);
    Serial.print(",");

    Serial.print(packet.gy, 2);
    Serial.print(",");

    Serial.print(packet.gz, 2);
    Serial.print(",");

    Serial.print(packet.roll, 2);
    Serial.print(",");

    Serial.print(packet.pitch, 2);
    Serial.print(",");

    Serial.print(packet.yaw, 2);
    Serial.print(",");

  }
  else
  {
    Serial.print("ESP-NOW SEND ERROR: ");
    Serial.println(result);
  }
}

// =====================================================
// SETUP
// =====================================================
void setup()
{
  Serial.begin(115200);

  delay(1000);

  Serial.println();
  Serial.println("====================================");
  Serial.println("HIP / PELVIS IMU TRANSMITTER");
  Serial.println("====================================");

  // ---------------------------------------------------
  // I2C
  // ---------------------------------------------------

  Wire.begin(
      SDA_PIN,
      SCL_PIN
  );

  Wire.setClock(400000);

  Serial.println("I2C initialized");

  // ---------------------------------------------------
  // MPU6050
  // ---------------------------------------------------

  if (!initializeMPU6050())
  {
    Serial.println("MPU6050 initialization failed!");
    Serial.println("Check wiring.");

    while (1)
    {
      delay(1000);
    }
  }

  // ---------------------------------------------------
  // INITIALIZE ORIENTATION TIMER
  // ---------------------------------------------------

  lastOrientationTime = micros();

  // ---------------------------------------------------
  // ESP-NOW
  // ---------------------------------------------------

  if (!initializeESPNow())
  {
    Serial.println("ESP-NOW initialization failed!");

    while (1)
    {
      delay(1000);
    }
  }

  // ---------------------------------------------------
  // HEADER
  // ---------------------------------------------------

  Serial.println();
  Serial.println(
      "HIP,Packet,Time_ms,"
      "AX_g,AY_g,AZ_g,"
      "GX_dps,GY_dps,GZ_dps,"
      "Roll_deg,Pitch_deg,Yaw_deg,"
  );

  Serial.print("Packet size: ");
  Serial.println(sizeof(SensorPacket));

  Serial.println("Sampling rate: 50 Hz");
  Serial.println("System ready");

  lastSampleTime = millis();
}

// =====================================================
// LOOP
// =====================================================
void loop()
{
  unsigned long currentTime = millis();

  if (currentTime - lastSampleTime >= SAMPLE_INTERVAL_MS)
  {
    lastSampleTime += SAMPLE_INTERVAL_MS;

    sendHipPacket();
  }
}
