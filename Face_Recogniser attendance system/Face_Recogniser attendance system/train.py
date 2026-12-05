import tkinter as tk
from tkinter import messagebox
import cv2
import os
import csv
import numpy as np
from PIL import Image
import pandas as pd
import time
import requests
import threading

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
ESP_IP                = "http://10.29.203.32"
CAMERA_URL            = "http://10.189.252.145:4747/video"

MAX_FAILED_FRAMES     = 30

CONF_MIN              = 10   # below this = blank/corrupt frame, ignore
CONF_MAX              = 55   # above this = unknown face  (raised from 50 → 55 for more tolerance)

# How many GOOD frames needed inside the window to grant access
MATCH_FRAMES_REQUIRED = 6    # lowered from 8 → easier to reach

# Sliding-window size — we look at the last N frames
WINDOW_SIZE           = 12   # out of 12 frames, need 6 good ones

# Rolling average window for smoothing raw confidence
BUFFER_SIZE           = 5

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
TRAINING_IMG_DIR  = "TrainingImage"
TRAINING_LBL_DIR  = "TrainingImageLabel"
TRAINER_FILE      = os.path.join(TRAINING_LBL_DIR, "Trainer.yml")
EMPLOYEE_DIR      = "EmployeeDetails"
EMPLOYEE_CSV      = os.path.join(EMPLOYEE_DIR, "EmployeeDetails.csv")
CASCADE_PATH      = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class FaceRecognitionApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Face Recogniser System")
        self.root.geometry("1024x720")
        self.root.configure(bg="#f0f0f0")
        self.setup_ui()

    # ── UI ────────────────────────────────────
    def setup_ui(self):
        tk.Label(self.root, text="Face Recognition System",
                 font=("Arial", 25, "bold"), bg="#282c34",
                 fg="white", pady=20).pack(fill=tk.X)

        form_frame = tk.Frame(self.root, bg="#f0f0f0")
        form_frame.pack(pady=20)

        tk.Label(form_frame, text="Unique ID",     font=("Arial", 14)).grid(row=0, column=0, padx=10)
        tk.Label(form_frame, text="Family Member", font=("Arial", 14)).grid(row=1, column=0, padx=10)

        self.emp_id_entry   = tk.Entry(form_frame, font=("Arial", 14))
        self.emp_name_entry = tk.Entry(form_frame, font=("Arial", 14))
        self.emp_id_entry.grid(row=0, column=1, pady=6)
        self.emp_name_entry.grid(row=1, column=1, pady=6)

        btn_frame = tk.Frame(self.root, bg="#f0f0f0")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Capture Images", font=("Arial", 14),
                  command=self.take_images).pack(side=tk.LEFT, padx=20)
        tk.Button(btn_frame, text="Train Images",   font=("Arial", 14),
                  command=self.train_images).pack(side=tk.LEFT, padx=20)
        tk.Button(btn_frame, text="Track",          font=("Arial", 14),
                  command=self.track_images).pack(side=tk.LEFT, padx=20)

    # ── Helpers ───────────────────────────────
    def is_number(self, s):
        try:
            float(s)
            return True
        except Exception:
            return False

    def open_camera(self, url, timeout_sec=8):
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            ret, _ = cap.read()
            if ret:
                return cap
            time.sleep(0.2)
        cap.release()
        return None

    # ── CAPTURE ───────────────────────────────
    def take_images(self):
        Id   = self.emp_id_entry.get().strip()
        name = self.emp_name_entry.get().strip()

        if not (self.is_number(Id) and name.replace(" ", "").isalpha()):
            messagebox.showerror("Error", "Invalid ID or Name")
            return

        messagebox.showinfo("Connecting", "Connecting to camera, please wait...")

        cam = self.open_camera(CAMERA_URL)
        if cam is None:
            messagebox.showerror("Error", "Camera not reachable. Check IP and connection.")
            return

        cam.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_FPS,          30)

        detector      = cv2.CascadeClassifier(CASCADE_PATH)
        os.makedirs(TRAINING_IMG_DIR, exist_ok=True)

        sample_num    = 0
        failed_frames = 0
        frame_skip    = 0

        while True:
            ret, img = cam.read()

            if not ret:
                failed_frames += 1
                time.sleep(0.02)
                if failed_frames >= MAX_FAILED_FRAMES:
                    messagebox.showerror("Error", "Camera disconnected during capture.")
                    break
                continue

            failed_frames = 0

            small  = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
            gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces  = detector.detectMultiScale(gray_s, 1.2, 5, minSize=(60, 60))
            gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            for (x, y, w, h) in faces:
                x2, y2, w2, h2 = x*2, y*2, w*2, h*2
                frame_skip += 1
                if frame_skip % 2 == 0:
                    sample_num += 1
                    face = cv2.resize(gray_full[y2:y2+h2, x2:x2+w2], (200, 200))
                    cv2.imwrite(
                        os.path.join(TRAINING_IMG_DIR, f"{name}.{Id}.{sample_num}.jpg"),
                        face
                    )
                cv2.rectangle(img, (x2, y2), (x2+w2, y2+h2), (255, 0, 0), 2)

            cv2.imshow("Capturing – press Q to stop", img)

            if cv2.waitKey(1) & 0xFF == ord("q") or sample_num >= 60:
                break

        cam.release()
        cv2.destroyAllWindows()

        if sample_num > 0:
            os.makedirs(EMPLOYEE_DIR, exist_ok=True)
            with open(EMPLOYEE_CSV, "a", newline="") as f:
                csv.writer(f).writerow([Id, name])
            messagebox.showinfo("Success", f"Images Saved for {name}")

    # ── TRAIN ─────────────────────────────────
    def train_images(self):
        if not os.path.isdir(TRAINING_IMG_DIR):
            messagebox.showerror("Error", "No training images found!")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, Ids = self.get_images_and_labels(TRAINING_IMG_DIR)

        if len(faces) == 0:
            messagebox.showerror("Error", "No valid images found!")
            return

        recognizer.train(faces, np.array(Ids))
        os.makedirs(TRAINING_LBL_DIR, exist_ok=True)
        recognizer.save(TRAINER_FILE)
        messagebox.showinfo("Success", "Training Complete")

    def get_images_and_labels(self, path):
        faces, Ids = [], []
        for fname in os.listdir(path):
            if not fname.lower().endswith(".jpg"):
                continue
            parts = fname.split(".")
            if len(parts) < 3:
                continue
            try:
                uid = int(parts[1])
            except ValueError:
                continue
            img = Image.open(os.path.join(path, fname)).convert("L")
            arr = cv2.resize(np.array(img, dtype="uint8"), (200, 200))
            faces.append(arr)
            Ids.append(uid)
        return faces, Ids

    # ── TRACK ─────────────────────────────────
    def track_images(self):
        if not os.path.exists(TRAINER_FILE):
            messagebox.showerror("Error", "Please train images first!")
            return

        messagebox.showinfo("Connecting", "Connecting to camera, please wait...")
        cam = self.open_camera(CAMERA_URL)
        if cam is None:
            messagebox.showerror("Error", "Camera not reachable. Check IP and connection.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_FILE)

        faceCascade = cv2.CascadeClassifier(CASCADE_PATH)
        df          = pd.read_csv(EMPLOYEE_CSV, header=None, names=["Id", "Name"])

        font          = cv2.FONT_HERSHEY_SIMPLEX
        conf_buffer   = []        # smoothing buffer (raw confidence)
        match_window  = []        # ✅ sliding window: True/False per frame
        last_known_id = None      # track which person is being verified
        failed_frames = 0

        def reset_all():
            """Full reset — call when face is lost or a different/unknown person appears."""
            nonlocal last_known_id
            conf_buffer.clear()
            match_window.clear()
            last_known_id = None

        while True:
            ret, im = cam.read()

            if not ret:
                failed_frames += 1
                time.sleep(0.05)
                if failed_frames >= MAX_FAILED_FRAMES:
                    cam.release()
                    cv2.destroyAllWindows()
                    messagebox.showerror("Error", "Camera disconnected. Please reconnect and try again.")
                    return
                continue

            failed_frames = 0
            gray  = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            faces = faceCascade.detectMultiScale(gray, 1.2, 6)

            # ── No face visible → full reset ──────────────────────────────
            if len(faces) == 0:
                reset_all()

            for (x, y, w, h) in faces:
                face     = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                Id, conf = recognizer.predict(face)

                # ── Smooth confidence with rolling average ─────────────────
                conf_buffer.append(conf)
                if len(conf_buffer) > BUFFER_SIZE:
                    conf_buffer.pop(0)
                avg_conf = sum(conf_buffer) / len(conf_buffer)

                known    = CONF_MIN < avg_conf < CONF_MAX
                name_data = df[df["Id"] == Id] if known else pd.DataFrame()
                id_found  = not name_data.empty

                # ── If a DIFFERENT person appears, reset ───────────────────
                if known and id_found:
                    if last_known_id is not None and last_known_id != Id:
                        reset_all()   # switched person → start fresh
                    last_known_id = Id

                # ── Sliding window: record this frame as good or bad ───────
                # ✅ KEY FIX: bad frames shrink the count but do NOT wipe it
                match_window.append(1 if (known and id_found) else 0)
                if len(match_window) > WINDOW_SIZE:
                    match_window.pop(0)

                good_frames = sum(match_window)

                # If too many bad frames in window, give up and reset
                bad_frames = len(match_window) - good_frames
                if bad_frames > (WINDOW_SIZE - MATCH_FRAMES_REQUIRED):
                    # More failures than we can recover from → hard reset
                    reset_all()
                    color = (0, 0, 255)
                    label = "Unknown"
                    cv2.rectangle(im, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(im, label, (x, y - 10), font, 0.75, color, 2)
                    continue

                if known and id_found:
                    if good_frames >= MATCH_FRAMES_REQUIRED:
                        # ── ACCESS GRANTED ────────────────────────────────
                        member_name = name_data["Name"].values[0]

                        def send_unlock():
                            try:
                                response = requests.get(f"{ESP_IP}/unlock", timeout=3)
                                print("ESP Response:", response.text)
                            except Exception as e:
                                print("ESP Error:", e)

                        threading.Thread(target=send_unlock, daemon=True).start()

                        cv2.putText(im, f"Access Granted {member_name}", (30, 55),
                                    font, 1, (0, 255, 0), 2)
                        cv2.imshow("Tracking", im)
                        cv2.waitKey(2000)
                        cam.release()
                        cv2.destroyAllWindows()
                        messagebox.showinfo("Access Granted", f"Door Unlocked for {member_name}")
                        return

                    else:
                        # Still verifying — show progress bar
                        progress_pct = int((good_frames / MATCH_FRAMES_REQUIRED) * 100)
                        bar_len      = 20
                        filled       = int(bar_len * good_frames / MATCH_FRAMES_REQUIRED)
                        bar          = "█" * filled + "░" * (bar_len - filled)
                        label_top    = f"Verifying {good_frames}/{MATCH_FRAMES_REQUIRED}  [{bar}] {progress_pct}%"
                        cv2.putText(im, label_top, (30, 40), font, 0.6, (0, 200, 255), 2)

                    color = (0, 255, 0)
                    label = f"Conf: {avg_conf:.1f}"
                else:
                    color = (0, 0, 255)
                    label = "Unknown"

                cv2.rectangle(im, (x, y), (x+w, y+h), color, 2)
                cv2.putText(im, label, (x, y - 10), font, 0.75, color, 2)

            cv2.imshow("Tracking", im)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cam.release()
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = FaceRecognitionApp(root)
    root.mainloop()