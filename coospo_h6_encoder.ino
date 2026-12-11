#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <BLEClient.h>
#include <BLERemoteService.h>
#include <BLERemoteCharacteristic.h>

BLEAdvertisedDevice* h6Device = nullptr;
BLEClient* client = nullptr;

bool deviceFound = false;
bool connected = false;


// =====================================================
// H6 NOTIFICATION CALLBACK
// =====================================================

void notifyCallback(
    BLERemoteCharacteristic* characteristic,
    uint8_t* data,
    size_t length,
    bool isNotify
) {
    if (length >= 2) {

        uint8_t bpm = data[1];

        Serial.print("BPM: ");
        Serial.println(bpm);
    }
}

// =====================================================
// BLE SCANNER CALLBACK
// =====================================================

class MyAdvertisedDeviceCallbacks
    : public BLEAdvertisedDeviceCallbacks {

    void onResult(BLEAdvertisedDevice advertisedDevice) {

        if (!advertisedDevice.haveName())
            return;

        String name =
            advertisedDevice.getName().c_str();

        Serial.print("Found: ");
        Serial.print(name);

        Serial.print("  Address: ");
        Serial.print(
            advertisedDevice
                .getAddress()
                .toString()
                .c_str()
        );

        Serial.print("  RSSI: ");
        Serial.println(
            advertisedDevice.getRSSI()
        );


        // Find COOSPO H6

        if (name == "H6M 08902") {

            Serial.println();
            Serial.println(
                "******** H6 FOUND ********"
            );

            Serial.print("H6 Address: ");

            Serial.println(
                advertisedDevice
                    .getAddress()
                    .toString()
                    .c_str()
            );

            h6Device =
                new BLEAdvertisedDevice(
                    advertisedDevice
                );

            deviceFound = true;
        }
    }
};


// =====================================================
// CONNECT TO H6
// =====================================================

bool connectToH6() {

    if (h6Device == nullptr) {

        Serial.println(
            "H6 device pointer is NULL"
        );

        return false;
    }

    Serial.println();
    Serial.println(
        "Connecting to discovered H6..."
    );

    client = BLEDevice::createClient();

    if (!client->connect(h6Device)) {

        Serial.println(
            "Connection FAILED!"
        );

        return false;
    }

    Serial.println();
    Serial.println(
        "********************************"
    );

    Serial.println(
        "        H6 CONNECTED!"
    );

    Serial.println(
        "********************************"
    );


    // =================================================
    // HEART RATE SERVICE
    // =================================================

    BLERemoteService* service =
        client->getService(
            BLEUUID((uint16_t)0x180D)
        );

    if (service == nullptr) {

        Serial.println(
            "Heart Rate Service 0x180D NOT FOUND!"
        );

        client->disconnect();

        return false;
    }

    Serial.println(
        "Heart Rate Service 0x180D FOUND!"
    );


    // =================================================
    // HEART RATE MEASUREMENT
    // =================================================

    BLERemoteCharacteristic* hrCharacteristic =
        service->getCharacteristic(
            BLEUUID((uint16_t)0x2A37)
        );

    if (hrCharacteristic == nullptr) {

        Serial.println(
            "Heart Rate Measurement 0x2A37 NOT FOUND!"
        );

        client->disconnect();

        return false;
    }

    Serial.println(
        "Heart Rate Measurement 0x2A37 FOUND!"
    );


    Serial.print("Notify: ");

    Serial.println(
        hrCharacteristic->canNotify()
        ? "YES"
        : "NO"
    );


    // =================================================
    // SUBSCRIBE
    // =================================================

    if (hrCharacteristic->canNotify()) {

        hrCharacteristic->registerForNotify(
            notifyCallback
        );

        Serial.println();
        Serial.println(
            "********************************"
        );

        Serial.println(
            "SUBSCRIBED TO HEART RATE!"
        );

        Serial.println(
            "Waiting for BPM..."
        );

        Serial.println(
            "********************************"
        );

        connected = true;

        return true;
    }


    Serial.println(
        "H6 does not support notifications."
    );

    client->disconnect();

    return false;
}


// =====================================================
// SETUP
// =====================================================

void setup() {

    Serial.begin(115200);

    delay(1000);

    Serial.println();
    Serial.println(
        "======================================"
    );

    Serial.println(
        "       COOSPO H6 ESP32-S3"
    );

    Serial.println(
        "======================================"
    );


    BLEDevice::init("");


    // =================================================
    // SCAN
    // =================================================

    BLEScan* scan =
        BLEDevice::getScan();

    scan->setAdvertisedDeviceCallbacks(
        new MyAdvertisedDeviceCallbacks()
    );

    scan->setActiveScan(true);

    scan->setInterval(100);

    scan->setWindow(80);


    Serial.println();
    Serial.println(
        "Scanning for COOSPO H6..."
    );


    scan->start(10, false);

    scan->stop();


    // =================================================
    // CONNECT
    // =================================================

    if (deviceFound) {

        connectToH6();

    } else {

        Serial.println();
        Serial.println(
            "H6 NOT FOUND!"
        );
    }
}


// =====================================================
// LOOP
// =====================================================

void loop() {

    if (connected &&
        client != nullptr &&
        client->isConnected()) {

        delay(1000);

    } else {

        if (connected) {

            Serial.println();
            Serial.println(
                "H6 DISCONNECTED!"
            );

            connected = false;
        }

        delay(1000);
    }
}