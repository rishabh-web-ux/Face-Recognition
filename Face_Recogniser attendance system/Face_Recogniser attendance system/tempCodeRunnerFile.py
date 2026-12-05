import tkinter as tk
from tkinter import messagebox
import cv2
import os
import csv
import numpy as np
from PIL import Image
import pandas as pd
import datetime
import time
import requests
import threading

ESP_IP = "http://192.168.81.158"   # 🔥 your ESP IP


class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recogniser System")
        self.root.geometry('1024x720')
        self.root.configure(bg="#f0f0f0")

        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="Face Recognition System",
                 font=('Arial', 25, 'bold'), bg="#282c34",
                 fg="white", pady=20).pack(fill=tk.X)

        form_frame = tk.Frame(self.root, bg="#f0f0f0")
        form_frame.pack(pady=20)

        tk.Label(form_frame, text="Unique ID", font=('Arial', 14)).grid(row=0, column=0)
        self.emp_id_entry = tk.Entry(form_frame, font=('Arial', 14))
        self.emp_id_entry.grid(row=0, column=1)

        tk.Label(form_frame, text="Family Member", font=('Arial', 14)).grid(row=1, column=0)
        self.emp_name_entry = tk.Entry(form_frame, font=('Arial', 14))
        self.emp_name_entry.grid(row=1, column=1)

        btn_frame = tk.Frame(self.root, bg="#f0f0f0")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Capture Images", font=('Arial', 14),
                  command=self.take_images).pack(side=tk.LEFT, padx=20)
        tk.Button(btn_frame, text="Train Images", font=('Arial', 14),
                  command=self.train_images).pack(side=tk.LEFT, padx=20)
        tk.Button(btn_frame, text="Track", font=('Arial', 14),
                  command=self.track_images).pack(side=tk.LEFT, padx=20)

    def is_number(self, s):
        try:
            float(s)
            return True
        except:
            return False

    # ------------------ THREAD REQUEST ------------------
    def send_request(self, url):
        def task():
            try:
                requests.get(url, timeout=0.5)
            except:
                pass
        threading.Thread(target=task).start()

    # ------------------ CAPTURE ------------------
    def take_images(self):
        Id = self.emp_id_entry.get()
        name = self.emp_name_entry.get()

        if not (self.is_number(Id) and name.isalpha()):
            messagebox.showerror("Error", "Invalid ID or Name")
            return

        cam = cv2.VideoCapture("http://192.168.80.223:4747/video")

        cam.set(3, 320)
        cam.set(4, 240)

        detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

        sampleNum = 0
        os.makedirs("TrainingImage", exist_ok=True)

        while True:
            ret, img = cam.read()
            if not ret:
                continue

            img = cv2.resize(img, (320, 240))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                sampleNum += 1
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))

                cv2.imwrite(f"TrainingImage/{name}.{Id}.{sampleNum}.jpg", face)
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

            cv2.imshow('Capturing', img)

            if cv2.waitKey(1) & 0xFF == ord('q') or sampleNum >= 50:
                break

        cam.release()
        cv2.destroyAllWindows()

        os.makedirs("EmployeeDetails", exist_ok=True)
        with open('EmployeeDetails/EmployeeDetails.csv', 'a+', newline='') as f:
            csv.writer(f).writerow([Id, name])

        messagebox.showinfo("Success", f"Images Saved for {name}")

    # ------------------ TRAIN ------------------
    def train_images(self):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, Ids = self.get_images_and_labels("TrainingImage")

        recognizer.train(faces, np.array(Ids))

        os.makedirs("TrainingImageLabel", exist_ok=True)
        recognizer.save("TrainingImageLabel/Trainer.yml")

        messagebox.showinfo("Success", "Training Complete")

    def get_images_and_labels(self, path):
        imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]

        faces = []
        Ids = []

        for imagePath in imagePaths:
            pilImage = Image.open(imagePath).convert('L')
            imageNp = np.array(pilImage, 'uint8')
            imageNp = cv2.resize(imageNp, (200, 200))

            Id = int(os.path.split(imagePath)[-1].split(".")[1])

            faces.append(imageNp)
            Ids.append(Id)

        return faces, Ids

    # ------------------ TRACK ------------------
    def track_images(self):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read("TrainingImageLabel/Trainer.yml")

        faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        df = pd.read_csv("EmployeeDetails/EmployeeDetails.csv",
                         header=None, names=["Id", "Name"])

        cam = cv2.VideoCapture("http://192.168.80.223:4747/video")
        cam.set(3, 320)
        cam.set(4, 240)

        font = cv2.FONT_HERSHEY_SIMPLEX

        attendance = pd.DataFrame(columns=['Id', 'Name', 'Date', 'Time'])

        frame_count = 0
        last_sent = 0
        last_action = ""

        while True:
            ret, im = cam.read()
            if not ret:
                continue

            frame_count += 1
            if frame_count % 3 != 0:
                continue

            im = cv2.resize(im, (320, 240))
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

            faces = faceCascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))

                Id, conf = recognizer.predict(face)

                current_time = time.time()

                if conf < 70:
                    name_data = df[df['Id'] == Id]

                    if not name_data.empty:
                        name = name_data['Name'].values[0]
                        label = f"{name} (Matched)"

                        if last_action != "unlock" or current_time - last_sent > 3:
                            self.send_request(f"{ESP_IP}/unlock")
                            last_action = "unlock"
                            last_sent = current_time

                        ts = datetime.datetime.now()
                        attendance.loc[len(attendance)] = [Id, name,
                                                          ts.strftime('%Y-%m-%d'),
                                                          ts.strftime('%H:%M:%S')]
                    else:
                        label = "Unknown"

                else:
                    label = "Unknown"

                    if last_action != "deny" or current_time - last_sent > 3:
                        self.send_request(f"{ESP_IP}/deny")
                        last_action = "deny"
                        last_sent = current_time

                cv2.rectangle(im, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(im, label, (x, y-10), font, 0.6, (0, 255, 0), 2)

            cv2.imshow('Tracking', im)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cam.release()
        cv2.destroyAllWindows()

        attendance.drop_duplicates(subset=['Id'], inplace=True)
        os.makedirs("Attendance", exist_ok=True)

        filename = f"Attendance/Attendance_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
        attendance.to_csv(filename, index=False)

        messagebox.showinfo("Saved", "Door Process Completed")


# ------------------ MAIN ------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()