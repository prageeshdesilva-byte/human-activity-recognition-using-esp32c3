# Human Activity Recognition (HAR) Using Dual ESP32-C3 & MPU6050 Nodes

A lightweight, low-cost wearable Human Activity Recognition (HAR) system built with **two sensor nodes** worn on the **wrist** and **hip**. By capturing multi-point inertial motion data from just two compact devices, the system classifies daily physical activities without requiring cameras or complex multi-sensor rigs.

---

## System Architecture

The setup consists of two independent wearable nodes communicating wirelessly with a central receiver connected to a host computer for data logging and real-time activity classification:

- **Wrist Node:** Captures upper-limb gestures, arm swings, and fine hand/arm movements.
- **Hip Node:** Captures core body posture, locomotion cadence, and center-of-mass orientation.

---

## Hardware Components

Each wearable node uses only two core electronic components (plus a battery/power source):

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

- Walking
- Sitting
- Standing / Idle
- Daily functional tasks (e.g., sweeping, wheelchair propulsion)

---

## Project Structure

```text
├── firmware/                # ESP32-C3 Arduino firmware for Wrist, Hip, and Receiver nodes
├── dara_collection/         # Python script to receive and record labeled CSV sensor streams
├── Model/                   # Jupyter notebook (HAR_using_LSTM.ipynb) for LSTM model training
├── Real_time_HAR/           # Real-time inference script (lstm_with_calibiration.py)
├── LICENSE
└── README.md
