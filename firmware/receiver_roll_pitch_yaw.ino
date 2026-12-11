#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_mac.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

// =====================================================
// WIFI / ESP-NOW
// =====================================================

#define WIFI_CHANNEL 1

// =====================================================
// DEVICE IDs
// =====================================================

#define HIP_DEVICE_ID    1
#define WRIST_DEVICE_ID  2

// =====================================================
// MAGIC NUMBERS
// =====================================================

#define WRIST_MAGIC 0xA55A
#define HIP_MAGIC   0xB66B

// =====================================================
// HIP PACKET STRUCTURE
// AX, AY, AZ, GX, GY, GZ
// ROLL, PITCH, YAW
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

} HipPacket;

// =====================================================
// WRIST PACKET STRUCTURE
// AX, AY, AZ, GX, GY, GZ
// ROLL, PITCH, YAW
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

// =====================================================
// RECEIVED MESSAGE
// =====================================================

typedef struct
{
  uint8_t deviceID;
  int8_t rssi;

  WristPacket wrist;
  HipPacket hip;

} ReceivedMessage;

// =====================================================
// RECEIVE QUEUE
// =====================================================

QueueHandle_t receiveQueue;

// =====================================================
// PACKET COUNTERS
// =====================================================

uint32_t hipPacketsReceived = 0;
uint32_t wristPacketsReceived = 0;
uint32_t invalidPackets = 0;

// =====================================================
// ESP-NOW RECEIVE CALLBACK
// =====================================================

void OnDataRecv(
  const esp_now_recv_info_t *info,
  const uint8_t *incomingData,
  int len
)
{
  ReceivedMessage message;

  memset(&message, 0, sizeof(message));

  // ===================================================
  // GET RSSI
  // ===================================================

  if (info != nullptr && info->rx_ctrl != nullptr)
  {
    message.rssi = info->rx_ctrl->rssi;
  }
  else
  {
    message.rssi = 0;
  }

  // ===================================================
  // CHECK HIP PACKET
  // ===================================================

  if (len == sizeof(HipPacket))
  {
    HipPacket hipPacket;

    memcpy(&hipPacket, incomingData, sizeof(HipPacket));

    if (
      hipPacket.magic == HIP_MAGIC &&
      hipPacket.deviceID == HIP_DEVICE_ID
    )
    {
      message.deviceID = HIP_DEVICE_ID;

      memcpy(
        &message.hip,
        &hipPacket,
        sizeof(HipPacket)
      );

      xQueueSend(receiveQueue, &message, 0);

      return;
    }
  }

  // ===================================================
  // CHECK WRIST PACKET
  // ===================================================

  if (len == sizeof(WristPacket))
  {
    WristPacket wristPacket;

    memcpy(
      &wristPacket,
      incomingData,
      sizeof(WristPacket)
    );

    if (
      wristPacket.magic == WRIST_MAGIC &&
      wristPacket.deviceID == WRIST_DEVICE_ID
    )
    {
      message.deviceID = WRIST_DEVICE_ID;

      memcpy(
        &message.wrist,
        &wristPacket,
        sizeof(WristPacket)
      );

      xQueueSend(receiveQueue, &message, 0);

      return;
    }
  }

  // ===================================================
  // INVALID PACKET
  // ===================================================

  invalidPackets++;
}

// =====================================================
// PRINT MAC ADDRESS
// =====================================================

void printMAC()
{
  uint8_t mac[6];

  esp_err_t result = esp_read_mac(
    mac,
    ESP_MAC_WIFI_STA
  );

  if (result == ESP_OK)
  {
    Serial.print("Receiver MAC Address: ");

    Serial.printf(
      "%02X:%02X:%02X:%02X:%02X:%02X\n",
      mac[0],
      mac[1],
      mac[2],
      mac[3],
      mac[4],
      mac[5]
    );
  }
  else
  {
    Serial.print("MAC read failed. Error: ");
    Serial.println(result);
  }
}

// =====================================================
// PRINT HIP DATA
// =====================================================

void printHipData(const ReceivedMessage &message)
{
  /*
    HIP CSV FORMAT:

    HIP,
    Packet,
    Time_ms,
    AX_g,
    AY_g,
    AZ_g,
    GX_dps,
    GY_dps,
    GZ_dps,
    Roll_deg,
    Pitch_deg,
    Yaw_deg,
    RSSI
  */

  Serial.printf(
    "HIP,%lu,%lu,"
    "%.4f,%.4f,%.4f,"
    "%.3f,%.3f,%.3f,"
    "%.3f,%.3f,%.3f,"
    "%d\n",

    // Packet
    (unsigned long)message.hip.packetNumber,

    // Time
    (unsigned long)message.hip.time_ms,

    // Accelerometer
    message.hip.ax,
    message.hip.ay,
    message.hip.az,

    // Gyroscope
    message.hip.gx,
    message.hip.gy,
    message.hip.gz,

    // Orientation
    message.hip.roll,
    message.hip.pitch,
    message.hip.yaw,

    // RSSI
    message.rssi
  );
}

// =====================================================
// PRINT WRIST DATA
// =====================================================

void printWristData(const ReceivedMessage &message)
{
  /*
    WRIST CSV FORMAT:

    WRIST,
    Packet,
    Time_ms,
    AX_g,
    AY_g,
    AZ_g,
    GX_dps,
    GY_dps,
    GZ_dps,
    Roll_deg,
    Pitch_deg,
    Yaw_deg,
    RSSI
  */

  Serial.printf(
    "WRIST,%lu,%lu,"
    "%.4f,%.4f,%.4f,"
    "%.3f,%.3f,%.3f,"
    "%.3f,%.3f,%.3f,"
    "%d\n",

    // Packet
    (unsigned long)message.wrist.packetNumber,

    // Time
    (unsigned long)message.wrist.time_ms,

    // Accelerometer
    message.wrist.ax,
    message.wrist.ay,
    message.wrist.az,

    // Gyroscope
    message.wrist.gx,
    message.wrist.gy,
    message.wrist.gz,

    // Orientation
    message.wrist.roll,
    message.wrist.pitch,
    message.wrist.yaw,

    // RSSI
    message.rssi
  );
}

// =====================================================
// SETUP
// =====================================================

void setup()
{
  Serial.begin(115200);

  delay(2000);

  Serial.println();
  Serial.println("==========================================");
  Serial.println("HIP + WRIST ESP-NOW HAR RECEIVER");
  Serial.println("==========================================");

  // ===================================================
  // MAC ADDRESS
  // ===================================================

  printMAC();

  // ===================================================
  // WIFI
  // ===================================================

  WiFi.mode(WIFI_STA);

  delay(100);

  // Disable Wi-Fi power saving
  esp_wifi_set_ps(WIFI_PS_NONE);

  // ===================================================
  // SET WIFI CHANNEL
  // ===================================================

  esp_err_t channelResult =
    esp_wifi_set_channel(
      WIFI_CHANNEL,
      WIFI_SECOND_CHAN_NONE
    );

  if (channelResult == ESP_OK)
  {
    Serial.print("ESP-NOW Channel: ");
    Serial.println(WIFI_CHANNEL);
  }
  else
  {
    Serial.print("Channel setting failed: ");
    Serial.println(channelResult);
  }

  // ===================================================
  // PRINT PACKET SIZES
  // ===================================================

  Serial.println();

  Serial.print("Wrist packet size: ");
  Serial.print(sizeof(WristPacket));
  Serial.println(" bytes");

  Serial.print("Hip packet size: ");
  Serial.print(sizeof(HipPacket));
  Serial.println(" bytes");

  // ===================================================
  // CREATE QUEUE
  // ===================================================

  receiveQueue = xQueueCreate(
    60,
    sizeof(ReceivedMessage)
  );

  if (receiveQueue == NULL)
  {
    Serial.println("Queue creation FAILED!");

    while (1)
    {
      delay(1000);
    }
  }

  // ===================================================
  // ESP-NOW INITIALIZATION
  // ===================================================

  if (esp_now_init() != ESP_OK)
  {
    Serial.println("ESP-NOW initialization FAILED!");

    while (1)
    {
      delay(1000);
    }
  }

  // ===================================================
  // REGISTER RECEIVE CALLBACK
  // ===================================================

  esp_now_register_recv_cb(OnDataRecv);

  // ===================================================
  // READY
  // ===================================================

  Serial.println();
  Serial.println("ESP-NOW receiver READY");
  Serial.println();

  Serial.println("Device IDs:");
  Serial.println("1 = HIP");
  Serial.println("2 = WRIST");

  Serial.println();

  Serial.println("HIP Data Format:");
  Serial.println(
    "HIP,Packet,Time_ms,"
    "AX_g,AY_g,AZ_g,"
    "GX_dps,GY_dps,GZ_dps,"
    "Roll_deg,Pitch_deg,Yaw_deg,RSSI"
  );

  Serial.println();

  Serial.println("WRIST Data Format:");
  Serial.println(
    "WRIST,Packet,Time_ms,"
    "AX_g,AY_g,AZ_g,"
    "GX_dps,GY_dps,GZ_dps,"
    "Roll_deg,Pitch_deg,Yaw_deg,RSSI"
  );

  Serial.println();
  Serial.println("==========================================");
  Serial.println();
}

// =====================================================
// LOOP
// =====================================================

void loop()
{
  ReceivedMessage message;

  if (
    xQueueReceive(
      receiveQueue,
      &message,
      portMAX_DELAY
    ) == pdTRUE
  )
  {
    // =================================================
    // HIP
    // =================================================

    if (message.deviceID == HIP_DEVICE_ID)
    {
      hipPacketsReceived++;

      printHipData(message);
    }

    // =================================================
    // WRIST
    // =================================================

    else if (message.deviceID == WRIST_DEVICE_ID)
    {
      wristPacketsReceived++;

      printWristData(message);
    }
  }
}
