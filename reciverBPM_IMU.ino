#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_mac.h>

#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <BLEClient.h>
#include <BLERemoteService.h>
#include <BLERemoteCharacteristic.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"

// =====================================================
// CONFIGURATION
// =====================================================
#define WIFI_CHANNEL     1
#define HIP_DEVICE_ID    1
#define WRIST_DEVICE_ID  2

#define WRIST_MAGIC      0xA55A
#define HIP_MAGIC        0xB66B

#define TARGET_HR_NAME   "H6M 08902"

// =====================================================
// PACKET STRUCTURES
// =====================================================
typedef struct __attribute__((packed)) {
  uint16_t magic;
  uint8_t deviceID;
  uint32_t packetNumber;
  uint32_t time_ms;
  float ax, ay, az;
  float gx, gy, gz;
  float roll, pitch, yaw;
} HipPacket;

typedef struct __attribute__((packed)) {
  uint16_t magic;
  uint8_t deviceID;
  uint32_t packetNumber;
  uint32_t time_ms;
  float ax, ay, az;
  float gx, gy, gz;
  float roll, pitch, yaw;
} WristPacket;

typedef struct {
  uint8_t deviceID;
  int8_t rssi;
  WristPacket wrist;
  HipPacket hip;
} ReceivedMessage;

// =====================================================
// FREERTOS HANDLES & GLOBALS
// =====================================================
QueueHandle_t receiveQueue = nullptr;
SemaphoreHandle_t serialMutex = nullptr;

// ESP-NOW status & counters
volatile bool espNowReady = false;
uint32_t hipPacketsReceived = 0;
uint32_t wristPacketsReceived = 0;
uint32_t invalidPackets = 0;

// BLE status & objects
BLEAdvertisedDevice* h6Device = nullptr;
BLEClient* bleClient = nullptr;
volatile bool bleDeviceFound = false;
volatile bool bleConnected = false;

// =====================================================
// THREAD-SAFE SERIAL HELPER
// =====================================================
void safePrintln(const String& msg) {
  if (serialMutex != nullptr && xSemaphoreTake(serialMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
    Serial.println(msg);
    xSemaphoreGive(serialMutex);
  }
}

// =====================================================
// ESP-NOW RECEIVE CALLBACK (ISR / Wi-Fi Task Context)
// =====================================================
void OnDataRecv(const esp_now_recv_info_t *info, const uint8_t *incomingData, int len) {
  if (receiveQueue == nullptr) return;

  ReceivedMessage message;
  memset(&message, 0, sizeof(message));
  message.rssi = (info != nullptr && info->rx_ctrl != nullptr) ? info->rx_ctrl->rssi : 0;

  if (len == sizeof(HipPacket)) {
    HipPacket hipPacket;
    memcpy(&hipPacket, incomingData, sizeof(HipPacket));
    if (hipPacket.magic == HIP_MAGIC && hipPacket.deviceID == HIP_DEVICE_ID) {
      message.deviceID = HIP_DEVICE_ID;
      memcpy(&message.hip, &hipPacket, sizeof(HipPacket));
      xQueueSend(receiveQueue, &message, 0);
      return;
    }
  }

  if (len == sizeof(WristPacket)) {
    WristPacket wristPacket;
    memcpy(&wristPacket, incomingData, sizeof(WristPacket));
    if (wristPacket.magic == WRIST_MAGIC && wristPacket.deviceID == WRIST_DEVICE_ID) {
      message.deviceID = WRIST_DEVICE_ID;
      memcpy(&message.wrist, &wristPacket, sizeof(WristPacket));
      xQueueSend(receiveQueue, &message, 0);
      return;
    }
  }

  invalidPackets++;
}

// =====================================================
// PRINT IMU DATA (MUTEX PROTECTED)
// =====================================================
void printHipData(const ReceivedMessage &message) {
  if (xSemaphoreTake(serialMutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    Serial.printf(
      "HIP,%lu,%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
      (unsigned long)message.hip.packetNumber,
      (unsigned long)message.hip.time_ms,
      message.hip.ax, message.hip.ay, message.hip.az,
      message.hip.gx, message.hip.gy, message.hip.gz,
      message.hip.roll, message.hip.pitch, message.hip.yaw,
      message.rssi
    );
    xSemaphoreGive(serialMutex);
  }
}

void printWristData(const ReceivedMessage &message) {
  if (xSemaphoreTake(serialMutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    Serial.printf(
      "WRIST,%lu,%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
      (unsigned long)message.wrist.packetNumber,
      (unsigned long)message.wrist.time_ms,
      message.wrist.ax, message.wrist.ay, message.wrist.az,
      message.wrist.gx, message.wrist.gy, message.wrist.gz,
      message.wrist.roll, message.wrist.pitch, message.wrist.yaw,
      message.rssi
    );
    xSemaphoreGive(serialMutex);
  }
}

// =====================================================
// BLE CALLBACKS (COOSPO H6)
// =====================================================
void notifyCallback(
  BLERemoteCharacteristic* characteristic,
  uint8_t* data,
  size_t length,
  bool isNotify
) {
  if (length >= 2) {
    // Bit 0 of flags (data[0]) indicates if HR is uint8 (0) or uint16 (1)
    uint16_t bpm = (data[0] & 0x01) && (length >= 3)
                   ? (uint16_t)(data[1] | (data[2] << 8))
                   : data[1];

    if (serialMutex != nullptr && xSemaphoreTake(serialMutex, pdMS_TO_TICKS(20)) == pdTRUE) {
      Serial.printf("HR,%lu,%u\n", (unsigned long)millis(), bpm);
      xSemaphoreGive(serialMutex);
    }
  }
}

class MyClientCallbacks : public BLEClientCallbacks {
  void onConnect(BLEClient* pclient) override {
    bleConnected = true;
  }
  void onDisconnect(BLEClient* pclient) override {
    bleConnected = false;
    safePrintln("[BLE] COOSPO H6 disconnected. Will retry scan...");
  }
};

class MyAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice advertisedDevice) override {
    if (!advertisedDevice.haveName()) return;

    String name = advertisedDevice.getName().c_str();
    if (name == TARGET_HR_NAME) {
      BLEDevice::getScan()->stop();
      if (h6Device != nullptr) {
        delete h6Device;
        h6Device = nullptr;
      }
      h6Device = new BLEAdvertisedDevice(advertisedDevice);
      bleDeviceFound = true;
    }
  }
};

bool connectToH6() {
  if (h6Device == nullptr) return false;

  safePrintln("[BLE] Connecting to COOSPO H6...");

  if (bleClient == nullptr) {
    bleClient = BLEDevice::createClient();
    bleClient->setClientCallbacks(new MyClientCallbacks());
  }

  if (!bleClient->connect(h6Device)) {
    safePrintln("[BLE] Connection failed.");
    return false;
  }

  BLERemoteService* service = bleClient->getService(BLEUUID((uint16_t)0x180D));
  if (service == nullptr) {
    safePrintln("[BLE] Heart Rate Service 0x180D not found.");
    bleClient->disconnect();
    return false;
  }

  BLERemoteCharacteristic* hrChar = service->getCharacteristic(BLEUUID((uint16_t)0x2A37));
  if (hrChar == nullptr || !hrChar->canNotify()) {
    safePrintln("[BLE] Heart Rate Characteristic 0x2A37 invalid.");
    bleClient->disconnect();
    return false;
  }

  hrChar->registerForNotify(notifyCallback);
  bleConnected = true;
  safePrintln("[BLE] COOSPO H6 subscribed and streaming HR!");
  return true;
}

// =====================================================
// CORE 0 TASK: BLE HEART RATE MONITOR (INDEPENDENT)
// =====================================================
void bleHeartRateTask(void *pvParameters) {
  BLEDevice::init("ESP32S3_HAR_HR");

  BLEScan* scan = BLEDevice::getScan();
  scan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
  scan->setActiveScan(true);
  // Coexistence-friendly scan intervals so ESP-NOW packets aren't starved
  scan->setInterval(160);
  scan->setWindow(80);

  for (;;) {
    if (!bleConnected) {
      bleDeviceFound = false;
      safePrintln("[BLE] Scanning for " TARGET_HR_NAME "...");

      // Scan for 5 seconds; if not found, yield and retry without blocking Core 1
      scan->start(5, false);
      scan->clearResults();

      if (bleDeviceFound) {
        if (!connectToH6()) {
          vTaskDelay(pdMS_TO_TICKS(2000));
        }
      } else {
        safePrintln("[BLE] H6 not found yet (IMU receiver continues unaffected).");
        vTaskDelay(pdMS_TO_TICKS(2000));
      }
    } else {
      // Check connection health periodically
      if (bleClient != nullptr && !bleClient->isConnected()) {
        bleConnected = false;
      }
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }
}

// =====================================================
// CORE 1 TASK: ESP-NOW IMU RECEIVER (INDEPENDENT)
// =====================================================
void imuReceiverTask(void *pvParameters) {
  if (!espNowReady) {
    safePrintln("[ESP-NOW] Disabled due to init error. BLE HR task will still run.");
    vTaskDelete(NULL);
    return;
  }

  ReceivedMessage message;
  for (;;) {
    // Wait up to 5 seconds for a packet; if none arrive, log status and keep waiting
    if (xQueueReceive(receiveQueue, &message, pdMS_TO_TICKS(5000)) == pdTRUE) {
      if (message.deviceID == HIP_DEVICE_ID) {
        hipPacketsReceived++;
        printHipData(message);
      } else if (message.deviceID == WRIST_DEVICE_ID) {
        wristPacketsReceived++;
        printWristData(message);
      }
    } else {
      safePrintln("[ESP-NOW] Waiting for HIP/WRIST packets (BLE HR continues unaffected)...");
    }
  }
}

// =====================================================
// SETUP
// =====================================================
void setup() {
  Serial.begin(115200);
  delay(1500);

  serialMutex = xSemaphoreCreateMutex();

  Serial.println("\n==========================================");
  Serial.println("DUAL-CORE IMU (ESP-NOW) + HR (BLE) RECEIVER");
  Serial.println("==========================================");

  // 1. Initialize Wi-Fi & ESP-NOW (Non-fatal if it fails)
  WiFi.mode(WIFI_STA);
  delay(100);

  // IMPORTANT: Use WIFI_PS_MIN_MODEM (not WIFI_PS_NONE) for BLE + Wi-Fi coexistence
  esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);

  uint8_t mac[6];
  if (esp_read_mac(mac, ESP_MAC_WIFI_STA) == ESP_OK) {
    Serial.printf("Receiver MAC: %02X:%02X:%02X:%02X:%02X:%02X\n",
                  mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
  }

  receiveQueue = xQueueCreate(80, sizeof(ReceivedMessage));
  if (receiveQueue != nullptr && esp_now_init() == ESP_OK) {
    esp_now_register_recv_cb(OnDataRecv);
    espNowReady = true;
    Serial.println("[INIT] ESP-NOW IMU Receiver Ready (Core 1)");
  } else {
    espNowReady = false;
    Serial.println("[INIT] ESP-NOW Failed! Continuing with BLE only.");
  }

  // 2. Launch Independent Tasks on Separate Cores
  // Core 0: BLE Heart Rate Monitor
  xTaskCreatePinnedToCore(
    bleHeartRateTask,
    "BLE_HR_Task",
    8192,
    NULL,
    1,
    NULL,
    0   // Core 0
  );

  // Core 1: ESP-NOW IMU Receiver
  xTaskCreatePinnedToCore(
    imuReceiverTask,
    "IMU_Recv_Task",
    4096,
    NULL,
    2,
    NULL,
    1   // Core 1
  );
}

void loop() {
  // Arduino loop() runs on Core 1; delete it so Core 1 is fully dedicated to IMU packets
  vTaskDelete(NULL);
}