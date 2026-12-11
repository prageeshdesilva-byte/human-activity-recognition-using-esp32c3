import serial
import serial.tools.list_ports
import tkinter as tk
from tkinter import ttk
import threading
import re
import time


# ============================================================
# SETTINGS
# ============================================================

SERIAL_PORT = "COM15"       # CHANGE THIS
BAUD_RATE = 115200


# ============================================================
# GLOBAL VARIABLES
# ============================================================

running = True
latest_bpm = "--"


# ============================================================
# SERIAL CONNECTION
# ============================================================

try:

    ser = serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=1
    )

    print("Connected to:", SERIAL_PORT)

except Exception as e:

    ser = None

    print("Serial connection failed:")
    print(e)


# ============================================================
# SERIAL READING THREAD
# ============================================================

def read_serial():

    global latest_bpm
    global running

    while running:

        if ser is None:
            time.sleep(1)
            continue

        try:

            line = ser.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if line == "":
                continue

            print("ESP32:", line)

            # ------------------------------------------------
            # Look for:
            #
            # BPM: 67
            #
            # ------------------------------------------------

            match = re.search(
                r"BPM:\s*(\d+)",
                line
            )

            if match:

                bpm = int(match.group(1))

                latest_bpm = bpm

                # Update GUI
                root.after(
                    0,
                    update_bpm,
                    bpm
                )

        except Exception as e:

            print("Serial error:", e)

            time.sleep(1)


# ============================================================
# UPDATE GUI
# ============================================================

def update_bpm(bpm):

    bpm_label.config(
        text=f"{bpm} BPM"
    )

    # Change status according to BPM

    if bpm < 60:

        status_label.config(
            text="Low"
        )

    elif bpm <= 100:

        status_label.config(
            text="Normal"
        )

    elif bpm <= 120:

        status_label.config(
            text="Elevated"
        )

    else:

        status_label.config(
            text="High"
        )


# ============================================================
# CLOSE PROGRAM
# ============================================================

def close_program():

    global running

    running = False

    if ser is not None:

        ser.close()

    root.destroy()


# ============================================================
# GUI
# ============================================================

root = tk.Tk()

root.title(
    "COOSPO H6 - Real-Time Heart Rate"
)

root.geometry(
    "500x350"
)

root.resizable(
    False,
    False
)


# ============================================================
# TITLE
# ============================================================

title_label = tk.Label(
    root,
    text="COOSPO H6",
    font=("Arial", 24, "bold")
)

title_label.pack(
    pady=(30, 5)
)


subtitle_label = tk.Label(
    root,
    text="Real-Time Heart Rate",
    font=("Arial", 14)
)

subtitle_label.pack(
    pady=5
)


# ============================================================
# BPM
# ============================================================

bpm_label = tk.Label(
    root,
    text="-- BPM",
    font=("Arial", 48, "bold")
)

bpm_label.pack(
    pady=30
)


# ============================================================
# STATUS
# ============================================================

status_frame = tk.Frame(root)

status_frame.pack()


status_title = tk.Label(
    status_frame,
    text="Heart Rate Status:",
    font=("Arial", 13)
)

status_title.grid(
    row=0,
    column=0,
    padx=10
)


status_label = tk.Label(
    status_frame,
    text="Waiting...",
    font=("Arial", 13, "bold")
)

status_label.grid(
    row=0,
    column=1,
    padx=10
)


# ============================================================
# CONNECTION
# ============================================================

connection_label = tk.Label(
    root,
    text=f"ESP32-S3: {SERIAL_PORT}",
    font=("Arial", 11)
)

connection_label.pack(
    pady=20
)


# ============================================================
# CLOSE BUTTON
# ============================================================

close_button = ttk.Button(
    root,
    text="Close",
    command=close_program
)

close_button.pack(
    pady=5
)


# ============================================================
# START SERIAL THREAD
# ============================================================

serial_thread = threading.Thread(
    target=read_serial,
    daemon=True
)

serial_thread.start()


# ============================================================
# START GUI
# ============================================================

root.protocol(
    "WM_DELETE_WINDOW",
    close_program
)

root.mainloop()
