import argparse
import time

import cv2
import numpy as np

from daily_attendance import (
    init_database,
    preprocess_face_region,
    save_student_registration,
    student_exists,
    update_registration_status,
)


TARGET_SAMPLES = 3


def face_sample_from_frame(gray, faces):
    x, y, w, h = faces[0]
    return preprocess_face_region(gray[y : y + h, x : x + w])


def is_duplicate_sample(samples, face):
    return any(np.mean(np.abs(old.astype(np.float32) - face.astype(np.float32))) < 2 for old in samples)


def collect_samples(student_name, auto_capture=False, session_id=None):
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    samples = []
    last_capture = 0
    message = "Auto capture is ON. Keep one face inside box." if auto_capture else "C=capture, S=skip, Q=quit"
    update_registration_status(session_id, "capturing", message, 0, TARGET_SAMPLES)

    while len(samples) < TARGET_SAMPLES:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94), 2)

        if len(faces) > 1:
            message = "Only one face should be visible."
        elif auto_capture and len(faces) == 1 and time.time() - last_capture > 1.0:
            face = face_sample_from_frame(gray, faces)
            samples.append(face)
            last_capture = time.time()
            message = f"Captured {len(samples)}/{TARGET_SAMPLES}"
            update_registration_status(session_id, "capturing", message, len(samples), TARGET_SAMPLES)
        elif auto_capture and len(faces) == 0:
            message = "No face detected. Look at the camera."

        cv2.putText(frame, f"Student: {student_name}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"Samples: {len(samples)}/{TARGET_SAMPLES}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, message, (12, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            message = "Registration cancelled before all pictures were captured."
            update_registration_status(session_id, "failed", message, len(samples), TARGET_SAMPLES)
            break
        if key == ord("s"):
            break
        if key == ord("c"):
            if len(faces) == 0:
                message = "No face detected."
                continue
            if len(faces) > 1:
                message = "Only one face should be visible."
                continue

            face = face_sample_from_frame(gray, faces)
            if is_duplicate_sample(samples, face):
                message = "Duplicate sample. Move face slightly."
                continue

            samples.append(face)
            message = f"Captured {len(samples)}/{TARGET_SAMPLES}"
            update_registration_status(session_id, "capturing", message, len(samples), TARGET_SAMPLES)

    cap.release()
    cv2.destroyAllWindows()
    return samples


def parse_args():
    parser = argparse.ArgumentParser(description="Register student face in MongoDB.")
    parser.add_argument("--name", help="Student name to register.")
    parser.add_argument("--auto", action="store_true", help="Automatically capture 3 face pictures.")
    parser.add_argument("--session", help="Registration status session id.")
    return parser.parse_args()


def register_student(student_name, auto_capture=False, session_id=None):
    if not student_name:
        update_registration_status(session_id, "failed", "Student name is required.", 0, TARGET_SAMPLES)
        print("Student name is required.")
        return
    if student_exists(student_name):
        message = f"{student_name} is already registered."
        update_registration_status(session_id, "failed", message, 0, TARGET_SAMPLES)
        print(message)
        return

    samples = collect_samples(student_name, auto_capture=auto_capture, session_id=session_id)
    if len(samples) == TARGET_SAMPLES:
        save_student_registration(student_name, samples)
        message = f"Registration successful for {student_name}. Saved {len(samples)} cleaned face samples to MongoDB."
        update_registration_status(session_id, "success", message, len(samples), TARGET_SAMPLES)
        print(message)
    else:
        message = f"Registration failed. Only {len(samples)} of {TARGET_SAMPLES} pictures captured."
        update_registration_status(session_id, "failed", message, len(samples), TARGET_SAMPLES)
        print(message)


def main():
    args = parse_args()
    init_database()
    print("\nStudent Face Registration")
    print("Capture 2 face pictures. Run daily_attendance.py after registration to mark IN/OUT.")

    if args.name:
        try:
            register_student(args.name, auto_capture=args.auto, session_id=args.session)
        except Exception as exc:
            update_registration_status(args.session, "failed", f"Registration error: {exc}", 0, TARGET_SAMPLES)
            raise
        return

    while True:
        student_name = input("\nEnter student name, or 'exit': ").strip()
        if student_name.lower() == "exit":
            break
        if not student_name:
            print("Student name is required.")
            continue
        if student_exists(student_name):
            print(f"{student_name} is already registered.")
            continue

        register_student(student_name)


if __name__ == "__main__":
    main()
