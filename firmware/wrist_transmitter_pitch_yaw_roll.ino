#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <math.h>

// =====================================================
// MPU6050 SETTINGS
// =====================================================

#define SDA_PIN       7
#define SCL_PIN       6
#define MPU6050_ADDR  0x68

#define DEVICE_ID     2
#define WIFI_CHANNEL  1

// =====================================================
// RECEIVER MAC ADDRESS
// =====================================================

uint8_t receiverMAC[] =
{
  0x28, 0x84, 0x85, 0x8A, 0x76, 0x18
};

// =====================================================
// DATA PACKET
// IMPORTANT:
// Sender and receiver MUST use exactly the same structure.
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

} WristPacket;

WristPacket sensorData;

// =====================================================
// ORIENTATION VARIABLES
// =====================================================

float roll = 0.0f;
float pitch = 0.0f;
float yaw = 0.0f;

uint32_t lastOrientationTime = 0;

// =====================================================
// SAMPLING
// =====================================================

const uint32_t SAMPLE_INTERVAL_MS = 20;   // 50 Hz

uint32_t packetNumber = 0;
uint32_t lastSampleTime = 0;

// =====================================================
// WRITE MPU6050 REGISTER
// =====================================================

void writeMPU6050(uint8_t reg, uint8_t value)
{
  Wire.beginTransmission(MPU6050_ADDR);

  Wire.write(reg);
  Wire.write(value);

  Wire.endTransmission();
}

// =====================================================
// INITIALIZE MPU6050
// =====================================================

void setupMPU6050()
{
  // Wake up MPU6050
  writeMPU6050(0x6B, 0x00);

  delay(100);

  // Accelerometer ±4g
  writeMPU6050(0x1C, 0x08);

  // Gyroscope ±500 deg/s
  writeMPU6050(0x1B, 0x08);

  // Digital Low Pass Filter
  writeMPU6050(0x1A, 0x03);

  Serial.println("MPU6050 initialized");

  Serial.println("Accelerometer: +/-4g");
  Serial.println("Gyroscope: +/-500 deg/s");
}

// =====================================================
// READ MPU6050
// =====================================================

bool readMPU6050(
  float &ax,
  float &ay,
  float &az,
  float &gx,
  float &gy,
  float &gz
)
{
  Wire.beginTransmission(MPU6050_ADDR);

  Wire.write(0x3B);

  // Repeated start
  if (Wire.endTransmission(false) != 0)
  {
    return false;
  }

  uint8_t received =
    Wire.requestFrom(MPU6050_ADDR, 14);

  if (received != 14)
  {
    return false;
  }

  // -----------------------------
  // Accelerometer
  // -----------------------------

  int16_t rawAX =
    (int16_t)((Wire.read() << 8) | Wire.read());

  int16_t rawAY =
    (int16_t)((Wire.read() << 8) | Wire.read());

  int16_t rawAZ =
    (int16_t)((Wire.read() << 8) | Wire.read());

  // Temperature - not used
  Wire.read();
  Wire.read();

  // -----------------------------
  // Gyroscope
  // -----------------------------

  int16_t rawGX =
    (int16_t)((Wire.read() << 8) | Wire.read());

  int16_t rawGY =
    (int16_t)((Wire.read() << 8) | Wire.read());

  int16_t rawGZ =
    (int16_t)((Wire.read() << 8) | Wire.read());

  // -----------------------------
  // Convert accelerometer
  // ±4g = 8192 LSB/g
  // -----------------------------

  ax = rawAX / 8192.0f;
  ay = rawAY / 8192.0f;
  az = rawAZ / 8192.0f;

  // -----------------------------
  // Convert gyroscope
  // ±500°/s = 65.5 LSB/(°/s)
  // -----------------------------

  gx = rawGX / 65.5f;
  gy = rawGY / 65.5f;
  gz = rawGZ / 65.5f;

  return true;
}

// =====================================================
// CALCULATE ROLL, PITCH AND YAW
// =====================================================

void calculateOrientation(
  float ax,
  float ay,
  float az,
  float gx,
  float gy,
  float gz
)
{
  // Current time in microseconds
  uint32_t currentTime = micros();

  // Calculate time difference
  float dt =
    (currentTime - lastOrientationTime)
    / 1000000.0f;

  lastOrientationTime = currentTime;

  // Ignore invalid time
  if (dt <= 0.0f || dt > 0.1f)
  {
    return;
  }

  // =================================================
  // ACCELEROMETER ANGLES
  // =================================================

  float accelRoll =
    atan2(ay, az)
    * 180.0f
    / PI;

  float accelPitch =
    atan2(
      -ax,
      sqrt(ay * ay + az * az)
    )
    * 180.0f
    / PI;

  // =================================================
  // COMPLEMENTARY FILTER
  // =================================================

  // Gyroscope integration
  float gyroRoll =
    roll + gx * dt;

  float gyroPitch =
    pitch + gy * dt;

  // Combine gyro and accelerometer
  roll =
    0.98f * gyroRoll +
    0.02f * accelRoll;

  pitch =
    0.98f * gyroPitch +
    0.02f * accelPitch;

  // =================================================
  // YAW
  // =================================================

  // Yaw is calculated only from gyro Z.
  // MPU6050 has no magnetometer, so yaw will drift.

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
// I2C SCANNER
// =====================================================

void scanI2C()
{
  Serial.println();
  Serial.println("I2C Scanner");
  Serial.println("--------------------");

  for (uint8_t address = 1; address < 127; address++)
  {
    Wire.beginTransmission(address);

    uint8_t error =
      Wire.endTransmission();

    if (error == 0)
    {
      Serial.print("Found I2C device: 0x");

      if (address < 16)
      {
        Serial.print("0");
      }

      Serial.println(address, HEX);
    }
  }

  Serial.println("--------------------");
  Serial.println();
}

// =====================================================
// ESP-NOW INITIALIZATION
// =====================================================

void setupESPNow()
{
  // WiFi Station mode
  WiFi.mode(WIFI_STA);

  WiFi.disconnect();

  delay(100);

  // Set WiFi channel
  esp_wifi_set_channel(
    WIFI_CHANNEL,
    WIFI_SECOND_CHAN_NONE
  );

  Serial.print("WRIST ESP32-C3 MAC: ");
  Serial.println(WiFi.macAddress());

  // Initialize ESP-NOW
  if (esp_now_init() != ESP_OK)
  {
    Serial.println("ESP-NOW initialization FAILED!");

    while (1)
    {
      delay(1000);
    }
  }

  // -----------------------------
  // Add receiver
  // -----------------------------

  esp_now_peer_info_t peerInfo;

  memset(
    &peerInfo,
    0,
    sizeof(peerInfo)
  );

  memcpy(
    peerInfo.peer_addr,
    receiverMAC,
    6
  );

  peerInfo.channel = WIFI_CHANNEL;

  peerInfo.ifidx = WIFI_IF_STA;

  peerInfo.encrypt = false;

  if (esp_now_add_peer(&peerInfo) != ESP_OK)
  {
    Serial.println("Failed to add ESP32-S3 peer!");

    while (1)
    {
      delay(1000);
    }
  }

  Serial.println("ESP-NOW initialized");
}

// =====================================================
// SEND WRIST DATA
// =====================================================

void sendWristData(
  float ax,
  float ay,
  float az,
  float gx,
  float gy,
  float gz
)
{
  // -----------------------------
  // Fill packet
  // -----------------------------

  sensorData.magic = 0xA55A;

  sensorData.deviceID = DEVICE_ID;

  sensorData.packetNumber = packetNumber++;

  sensorData.time_ms = millis();

  sensorData.ax = ax;
  sensorData.ay = ay;
  sensorData.az = az;

  sensorData.gx = gx;
  sensorData.gy = gy;
  sensorData.gz = gz;

  // Orientation
  sensorData.roll = roll;
  sensorData.pitch = pitch;
  sensorData.yaw = yaw;

  // -----------------------------
  // Send using ESP-NOW
  // -----------------------------

  esp_err_t result =
    esp_now_send(
      receiverMAC,
      (uint8_t *)&sensorData,
      sizeof(sensorData)
    );

  // -----------------------------
  // USB Serial output
  // -----------------------------

  if (result == ESP_OK)
  {
    Serial.printf(
      "WRIST,%lu,%lu,"
      "%.4f,%.4f,%.4f,"
      "%.4f,%.4f,%.4f,"
      "%.2f,%.2f,%.2f\n",

      (unsigned long)sensorData.packetNumber,

      (unsigned long)sensorData.time_ms,

      sensorData.ax,
      sensorData.ay,
      sensorData.az,

      sensorData.gx,
      sensorData.gy,
      sensorData.gz,

      sensorData.roll,
      sensorData.pitch,
      sensorData.yaw
    );
  }
  else
  {
    Serial.printf(
      "SEND_ERROR,%d\n",
      result
    );
  }
}

// =====================================================
// SETUP
// =====================================================

void setup()
{
  Serial.begin(115200);

  delay(1500);

  Serial.println();
  Serial.println("========================================");
  Serial.println("WRIST WEARABLE TRANSMITTER");
  Serial.println("MPU6050 + ESP-NOW");
  Serial.println("6-AXIS IMU + ORIENTATION");
  Serial.println("========================================");

  Serial.print("Device ID: ");
  Serial.println(DEVICE_ID);

  Serial.println("Device location: WRIST");

  // -----------------------------
  // I2C
  // -----------------------------

  Wire.begin(
    SDA_PIN,
    SCL_PIN
  );

  Wire.setClock(100000);

  Serial.println("SDA = GPIO 8");
  Serial.println("SCL = GPIO 7");

  // -----------------------------
  // Scan I2C
  // -----------------------------

  scanI2C();

  // -----------------------------
  // MPU6050
  // -----------------------------

  setupMPU6050();

  // -----------------------------
  // ESP-NOW
  // -----------------------------

  setupESPNow();

  // -----------------------------
  // Initialize orientation timer
  // -----------------------------

  lastOrientationTime = micros();

  // -----------------------------
  // Initialize packet
  // -----------------------------

  sensorData.magic = 0xA55A;

  sensorData.deviceID = DEVICE_ID;

  // -----------------------------
  // Ready
  // -----------------------------

  Serial.println();
  Serial.println("========================================");
  Serial.println("WRIST TRANSMITTER READY");
  Serial.println("========================================");

  Serial.println();

  Serial.println("Sampling rate: 50 Hz");

  Serial.print("Packet size: ");
  Serial.print(sizeof(WristPacket));
  Serial.println(" bytes");

  Serial.println();

  Serial.println(
    "WRIST,Packet,Time_ms,"
    "AX,AY,AZ,"
    "GX,GY,GZ,"
    "Roll,Pitch,Yaw"
  );

  Serial.println();
}

// =====================================================
// LOOP
// =====================================================

void loop()
{
  uint32_t currentTime = millis();

  // -----------------------------
  // 50 Hz sampling
  // -----------------------------

  if (
    currentTime - lastSampleTime
    >= SAMPLE_INTERVAL_MS
  )
  {
    lastSampleTime += SAMPLE_INTERVAL_MS;

    // -----------------------------
    // Variables
    // -----------------------------

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;

    // -----------------------------
    // Read MPU6050
    // -----------------------------

    bool sensorOK =
      readMPU6050(
        ax,
        ay,
        az,
        gx,
        gy,
        gz
      );

    // -----------------------------
    // Calculate orientation
    // -----------------------------

    if (sensorOK)
    {
      calculateOrientation(
        ax,
        ay,
        az,
        gx,
        gy,
        gz
      );

      // -----------------------------
      // Send data
      // -----------------------------

      sendWristData(
        ax,
        ay,
        az,
        gx,
        gy,
        gz
      );
    }
    else
    {
      Serial.println(
        "MPU6050 READ ERROR"
      );
    }
  }
}
