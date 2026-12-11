# Human Activity Recognition (HAR) Using Dual ESP32-C3 & MPU6050 Nodes

A lightweight, low-cost wearable Human Activity Recognition (HAR) system built with **two sensor nodes** worn on the **wrist** and **hip**. By capturing multi-point inertial motion data from just two compact devices, the system classifies daily physical activities without requiring cameras or complex multi-sensor rigs.

---

## System Architecture

The setup consists of two independent wearable nodes communicating wirelessly (e.g., via BLE / ESP-NOW / Wi-Fi) with a host computer or central receiver for real-time logging and activity classification:

- **Wrist Node:** Captures upper-limb gestures, arm swings, and fine hand/arm movements.
- **Hip Node:** Captures core body posture, locomotion cadence, and center-of-mass orientation.

---

## Hardware Components

Each wearable node uses only two core electronic components (plus a LiPo battery/power source):

| Component | Quantity (Total) | Role |
| :--- | :---: | :--- |
| **ESP32-C3** | 2 | Microcontroller & wireless transceiver |
| **MPU6050** | 2 | 6-axis IMU (3-axis Accelerometer + 3-axis Gyroscope) |

### Default I2C Wiring (Per Node)

| MPU6050 Pin | ESP32-C3 Pin | Notes |
| :--- | :--- | :--- |
| **VCC** | `3.3V` | Regulated 3.3V power supply |
| **GND** | `GND` | Common ground |
| **SDA** | `GPIO 8` | I2C Data *(update if using custom pins)* |
| **SCL** | `GPIO 9` | I2C Clock *(update if using custom pins)* |

---

## Recognized Activities

*(Update this list with the exact classes your model is trained on)*
- Walking
- Sitting
- Standing / Idle
- Daily functional tasks (e.g., sweeping, wheelchair propulsion)

---

## Project Structure

```text
├── firmware/
│   ├── wrist_node/          # ESP32-C3 firmware for the wrist IMU
│   └── hip_node/            # ESP32-C3 firmware for the hip IMU
├── data_collection/         # Host script to receive, synchronize, and log CSV sensor streams
├── model/                   # Training notebooks, feature scaling, and trained HAR classifier
└── README.md
