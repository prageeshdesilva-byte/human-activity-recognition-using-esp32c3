import serial
import csv
import os
import time
from datetime import datetime
from collections import deque


# ============================================================
# USER SETTINGS
# ============================================================

SERIAL_PORT = "COM14"
BAUD_RATE = 115200

# Folder where CSV files will be saved
SAVE_FOLDER = "HAR_Training_bisrul"

# Maximum allowed time difference between HIP and WRIST
# packets when synchronizing them
SYNC_TOLERANCE_MS = 100


# ============================================================
# USER / PERSON ID
# ============================================================

PERSON_ID = input(
    "Enter Person ID (example: Person01): "
).strip()


# ============================================================
# ACTIVITIES
# ============================================================

ACTIVITIES = {
    "1": "standing",
    "2": "sitting",
    "3": "walking",
    "4": "pushing_wheelchair",
    "5": "Carring_equpment",
    "6": "pusing_trolly",
    "7": "stairs_up",
    "8": "stairs_down",
    "9": "sweeping"
}


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    SAVE_FOLDER,
    exist_ok=True
)


# ============================================================
# PARSE HIP PACKET
# ============================================================

def parse_hip(parts, pc_time_ms):

    # Receiver sends:
    #
    # HIP,Packet,Time_ms,
    # AX_g,AY_g,AZ_g,
    # GX_dps,GY_dps,GZ_dps,
    # Roll_deg,Pitch_deg,Yaw_deg,
    # RSSI
    #
    # Total = 13 fields

    if len(parts) != 13:
        return None

    try:

        return {

            "pc_time_ms": pc_time_ms,

            # Packet information
            "packet": int(parts[1]),
            "time_ms": int(parts[2]),

            # Accelerometer
            "ax": float(parts[3]),
            "ay": float(parts[4]),
            "az": float(parts[5]),

            # Gyroscope
            "gx": float(parts[6]),
            "gy": float(parts[7]),
            "gz": float(parts[8]),

            # Orientation
            "roll": float(parts[9]),
            "pitch": float(parts[10]),
            "yaw": float(parts[11]),

            # RSSI
            "rssi": int(parts[12])
        }

    except ValueError:

        return None


# ============================================================
# PARSE WRIST PACKET
# ============================================================

def parse_wrist(parts, pc_time_ms):

    # Receiver sends:
    #
    # WRIST,Packet,Time_ms,
    # AX_g,AY_g,AZ_g,
    # GX_dps,GY_dps,GZ_dps,
    # Roll_deg,Pitch_deg,Yaw_deg,
    # RSSI
    #
    # Total = 13 fields

    if len(parts) != 13:
        return None

    try:

        return {

            "pc_time_ms": pc_time_ms,

            # Packet information
            "packet": int(parts[1]),
            "time_ms": int(parts[2]),

            # Accelerometer
            "ax": float(parts[3]),
            "ay": float(parts[4]),
            "az": float(parts[5]),

            # Gyroscope
            "gx": float(parts[6]),
            "gy": float(parts[7]),
            "gz": float(parts[8]),

            # Orientation
            "roll": float(parts[9]),
            "pitch": float(parts[10]),
            "yaw": float(parts[11]),

            # RSSI
            "rssi": int(parts[12])
        }

    except ValueError:

        return None


# ============================================================
# ACTIVITY SELECTION
# ============================================================

def select_activity():

    print()
    print("==========================================")
    print("SELECT ACTIVITY")
    print("==========================================")

    for number, activity in ACTIVITIES.items():

        print(
            f"{number} = {activity}"
        )

    print("0 = Exit")

    while True:

        choice = input(
            "\nEnter activity number: "
        ).strip()

        if choice == "0":
            return None

        if choice in ACTIVITIES:
            return ACTIVITIES[choice]

        print(
            "Invalid choice. Try again."
        )


# ============================================================
# RECORD ACTIVITY
# ============================================================

def record_activity(
    ser,
    activity,
    duration
):

    # ========================================================
    # CREATE FILENAME
    # ========================================================

    date_string = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    filename = (
        f"{PERSON_ID}_{activity}_{date_string}.csv"
    )

    filepath = os.path.join(
        SAVE_FOLDER,
        filename
    )


    # ========================================================
    # BUFFERS
    # ========================================================

    hip_buffer = deque()
    wrist_buffer = deque()


    # ========================================================
    # COUNTERS
    # ========================================================

    hip_received = 0
    wrist_received = 0

    saved_samples = 0

    bad_lines = 0

    unmatched_hip = 0
    unmatched_wrist = 0


    # ========================================================
    # CLEAR OLD SERIAL DATA
    # ========================================================

    ser.reset_input_buffer()


    # ========================================================
    # RECORDING INFORMATION
    # ========================================================

    print()
    print("==========================================")
    print("RECORDING STARTED")
    print("==========================================")

    print(
        "Activity :",
        activity
    )

    print(
        "Duration :",
        duration,
        "seconds"
    )

    print(
        "File     :",
        filepath
    )

    print()
    print(
        "Press Ctrl+C to stop early."
    )

    print(
        "=========================================="
    )

    print()


    # ========================================================
    # PC TIMING REFERENCE
    # ========================================================

    start_monotonic = time.monotonic()


    # ========================================================
    # OPEN CSV FILE
    # ========================================================

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)


        # ====================================================
        # CSV HEADER
        # ====================================================

        writer.writerow([

            # ------------------------------------------------
            # Recording information
            # ------------------------------------------------

            "Sample",
            "PC_Time_s",
            "Activity",


            # ------------------------------------------------
            # HIP
            # ------------------------------------------------

            "Hip_Packet",
            "Hip_Time_ms",

            "Hip_AX_g",
            "Hip_AY_g",
            "Hip_AZ_g",

            "Hip_GX_dps",
            "Hip_GY_dps",
            "Hip_GZ_dps",

            "Hip_RSSI",


            # ------------------------------------------------
            # WRIST
            # ------------------------------------------------

            "Wrist_Packet",
            "Wrist_Time_ms",

            "Wrist_AX_g",
            "Wrist_AY_g",
            "Wrist_AZ_g",

            "Wrist_GX_dps",
            "Wrist_GY_dps",
            "Wrist_GZ_dps",

            "Wrist_RSSI",


            # ------------------------------------------------
            # SYNCHRONIZATION
            # ------------------------------------------------

            "Sync_Difference_ms",


            # ------------------------------------------------
            # HIP ORIENTATION
            # ------------------------------------------------

            "Hip_Roll_deg",
            "Hip_Pitch_deg",
            "Hip_Yaw_deg",


            # ------------------------------------------------
            # WRIST ORIENTATION
            # ------------------------------------------------

            "Wrist_Roll_deg",
            "Wrist_Pitch_deg",
            "Wrist_Yaw_deg"
        ])


        # ====================================================
        # RECORDING LOOP
        # ====================================================

        try:

            while True:

                # ============================================
                # CHECK RECORDING DURATION
                # ============================================

                elapsed = (
                    time.monotonic()
                    -
                    start_monotonic
                )

                if elapsed >= duration:
                    break


                # ============================================
                # READ SERIAL LINE
                # ============================================

                raw = ser.readline()

                if not raw:
                    continue


                try:

                    line = raw.decode(
                        "utf-8",
                        errors="ignore"
                    ).strip()

                except Exception:

                    bad_lines += 1
                    continue


                if not line:
                    continue


                # ============================================
                # PC RECEIVE TIME
                # ============================================

                pc_receive_ms = (

                    time.monotonic()
                    -
                    start_monotonic

                ) * 1000.0


                # ============================================
                # SPLIT CSV
                # ============================================

                parts = [
                    p.strip()
                    for p in line.split(",")
                ]


                if len(parts) == 0:
                    continue


                # =================================================
                # HIP PACKET
                # =================================================

                if parts[0].upper() == "HIP":

                    hip = parse_hip(
                        parts,
                        pc_receive_ms
                    )

                    if hip is not None:

                        hip_buffer.append(
                            hip
                        )

                        hip_received += 1

                    else:

                        bad_lines += 1


                # =================================================
                # WRIST PACKET
                # =================================================

                elif parts[0].upper() == "WRIST":

                    wrist = parse_wrist(
                        parts,
                        pc_receive_ms
                    )

                    if wrist is not None:

                        wrist_buffer.append(
                            wrist
                        )

                        wrist_received += 1

                    else:

                        bad_lines += 1


                # =================================================
                # IGNORE OTHER SERIAL MESSAGES
                # =================================================

                else:

                    continue


                # =================================================
                # SYNCHRONIZE HIP + WRIST
                # =================================================

                while (
                    hip_buffer
                    and
                    wrist_buffer
                ):

                    hip = hip_buffer[0]
                    wrist = wrist_buffer[0]


                    # --------------------------------------------
                    # Difference between PC receive times
                    # --------------------------------------------

                    sync_difference = (
                        hip["pc_time_ms"]
                        -
                        wrist["pc_time_ms"]
                    )

                    abs_difference = abs(
                        sync_difference
                    )


                    # =================================================
                    # GOOD MATCH
                    # =================================================

                    if (
                        abs_difference
                        <=
                        SYNC_TOLERANCE_MS
                    ):

                        hip = hip_buffer.popleft()

                        wrist = wrist_buffer.popleft()

                        saved_samples += 1


                        # -----------------------------------------
                        # Combined PC timestamp
                        # -----------------------------------------

                        combined_pc_time_s = (

                            (
                                hip["pc_time_ms"]
                                +
                                wrist["pc_time_ms"]
                            )
                            /
                            2.0
                            /
                            1000.0
                        )


                        # =================================================
                        # WRITE CSV ROW
                        # =================================================

                        writer.writerow([

                            # -------------------------------------
                            # Sample
                            # -------------------------------------

                            saved_samples,


                            # -------------------------------------
                            # PC Time
                            # -------------------------------------

                            round(
                                combined_pc_time_s,
                                4
                            ),


                            # -------------------------------------
                            # Activity
                            # -------------------------------------

                            activity,


                            # =====================================
                            # HIP
                            # =====================================

                            hip["packet"],
                            hip["time_ms"],

                            hip["ax"],
                            hip["ay"],
                            hip["az"],

                            hip["gx"],
                            hip["gy"],
                            hip["gz"],

                            hip["rssi"],


                            # =====================================
                            # WRIST
                            # =====================================

                            wrist["packet"],
                            wrist["time_ms"],

                            wrist["ax"],
                            wrist["ay"],
                            wrist["az"],

                            wrist["gx"],
                            wrist["gy"],
                            wrist["gz"],

                            wrist["rssi"],


                            # =====================================
                            # SYNCHRONIZATION
                            # =====================================

                            round(
                                abs_difference,
                                3
                            ),


                            # =====================================
                            # HIP ORIENTATION
                            # =====================================

                            hip["roll"],
                            hip["pitch"],
                            hip["yaw"],


                            # =====================================
                            # WRIST ORIENTATION
                            # =====================================

                            wrist["roll"],
                            wrist["pitch"],
                            wrist["yaw"]
                        ])


                        # -----------------------------------------
                        # Flush every 25 samples
                        # -----------------------------------------

                        if (
                            saved_samples % 25
                            == 0
                        ):

                            file.flush()


                    # =================================================
                    # HIP IS TOO OLD
                    # =================================================

                    elif (
                        hip["pc_time_ms"]
                        <
                        wrist["pc_time_ms"]
                    ):

                        hip_buffer.popleft()

                        unmatched_hip += 1


                    # =================================================
                    # WRIST IS TOO OLD
                    # =================================================

                    else:

                        wrist_buffer.popleft()

                        unmatched_wrist += 1


                # =================================================
                # REMOVE OLD BUFFER DATA
                # =================================================

                old_limit = (
                    pc_receive_ms
                    -
                    500
                )


                while (
                    hip_buffer
                    and
                    hip_buffer[0]["pc_time_ms"]
                    <
                    old_limit
                ):

                    hip_buffer.popleft()

                    unmatched_hip += 1


                while (
                    wrist_buffer
                    and
                    wrist_buffer[0]["pc_time_ms"]
                    <
                    old_limit
                ):

                    wrist_buffer.popleft()

                    unmatched_wrist += 1


                # =================================================
                # LIVE STATUS
                # =================================================

                if (
                    saved_samples > 0
                    and
                    saved_samples % 25 == 0
                ):

                    print(

                        f"\rActivity: {activity:<22} | "

                        f"Time: "
                        f"{elapsed:6.1f}/"
                        f"{duration:.1f}s | "

                        f"HIP: "
                        f"{hip_received:<6} | "

                        f"WRIST: "
                        f"{wrist_received:<6} | "

                        f"Saved: "
                        f"{saved_samples:<6}",

                        end="",
                        flush=True
                    )


        except KeyboardInterrupt:

            print(
                "\n\nRecording manually stopped."
            )


        file.flush()


    # ========================================================
    # RECORDING RESULTS
    # ========================================================

    print()
    print()

    print("==========================================")
    print("RECORDING COMPLETE")
    print("==========================================")

    print(
        "Activity          :",
        activity
    )

    print(
        "HIP packets       :",
        hip_received
    )

    print(
        "WRIST packets     :",
        wrist_received
    )

    print(
        "Combined samples  :",
        saved_samples
    )

    print(
        "Unmatched HIP     :",
        unmatched_hip
    )

    print(
        "Unmatched WRIST   :",
        unmatched_wrist
    )

    print(
        "Bad serial lines  :",
        bad_lines
    )

    print(
        "Saved file        :",
        filepath
    )

    print(
        "=========================================="
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print()
    print("==========================================")
    print("HIP + WRIST HAR TRAINING DATA RECORDER")
    print("==========================================")
    print()

    print(
        "Opening serial port:",
        SERIAL_PORT
    )


    # ========================================================
    # OPEN SERIAL PORT
    # ========================================================

    try:

        ser = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=0.2
        )

    except serial.SerialException as error:

        print()
        print(
            "Could not open serial port!"
        )

        print(error)

        print()

        print(
            "Check the COM port and close "
            "Arduino Serial Monitor."
        )

        return


    # ========================================================
    # ALLOW ESP32 TO STABILIZE
    # ========================================================

    time.sleep(2)


    print(
        "Connected successfully."
    )

    print()

    # ========================================================
    # EXPECTED RECEIVER FORMAT
    # ========================================================

    print("Data format expected:")

    print(
        "  HIP: "
        "HIP,Packet,Time_ms,"
        "AX,AY,AZ,GX,GY,GZ,"
        "Roll,Pitch,Yaw,RSSI"
    )

    print(
        "  WRIST: "
        "WRIST,Packet,Time_ms,"
        "AX,AY,AZ,GX,GY,GZ,"
        "Roll,Pitch,Yaw,RSSI"
    )

    print()


    # ========================================================
    # ACTIVITY RECORDING LOOP
    # ========================================================

    try:

        while True:

            activity = select_activity()


            if activity is None:
                break


            # =================================================
            # ASK DURATION
            # =================================================

            while True:

                try:

                    duration = float(
                        input(
                            f"\nRecording duration for "
                            f"'{activity}' in seconds: "
                        )
                    )

                    if duration > 0:
                        break

                except ValueError:

                    pass

                print(
                    "Enter a valid number."
                )


            # =================================================
            # PREPARE USER
            # =================================================

            print()

            print(
                "Prepare for activity:",
                activity
            )

            print(
                "Recording starts in..."
            )


            for number in range(
                3,
                0,
                -1
            ):

                print(number)

                time.sleep(1)


            print("GO!")


            # =================================================
            # RECORD
            # =================================================

            record_activity(
                ser,
                activity,
                duration
            )


            print()

            input(
                "Press ENTER to record another activity..."
            )


    finally:

        ser.close()

        print()

        print(
            "Serial port closed."
        )


# ============================================================
# START PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
