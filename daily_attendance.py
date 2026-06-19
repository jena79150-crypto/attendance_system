import json
import os
from datetime import datetime, timedelta

import numpy as np
from pymongo import ASCENDING, MongoClient


MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "attendance_system")
FACE_SIZE = (50, 50)
FACE_THRESHOLD = 50.0
MIN_WORK_HOURS = 4

_client = None


def get_db():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        _client.admin.command("ping")
    return _client[MONGO_DB]


def init_database():
    db = get_db()
    db.students.create_index([("name_lc", ASCENDING)], unique=True)
    db.attendance.create_index([("student_name_lc", ASCENDING), ("date", ASCENDING)], unique=True)
    db.attendance.create_index([("date", ASCENDING)])
    db.registration_status.create_index([("session_id", ASCENDING)], unique=True)
    db.registration_status.create_index([("created_at", ASCENDING)])


def preprocess_face_region(face_gray):
    import cv2

    face = cv2.resize(face_gray, FACE_SIZE)
    face = cv2.equalizeHist(face)
    face = cv2.GaussianBlur(face, (3, 3), 0)
    return face.flatten().astype(np.float32)


def student_exists(student_name):
    init_database()
    return get_db().students.find_one({"name_lc": student_name.strip().lower()}, {"_id": 1}) is not None


def save_student_registration(student_name, face_samples):
    init_database()
    cleaned_name = student_name.strip()
    if not cleaned_name:
        raise ValueError("Student name is required.")
    if student_exists(cleaned_name):
        raise ValueError(f"{cleaned_name} is already registered.")
    if not face_samples:
        raise ValueError("At least one face sample is required.")

    cleaned_samples = [np.asarray(sample, dtype=np.float32) for sample in face_samples]
    average_face = np.mean(cleaned_samples, axis=0).astype(float).tolist()
    sample_data = [sample.astype(float).tolist() for sample in cleaned_samples]
    now = datetime.now().isoformat(timespec="seconds")

    get_db().students.insert_one(
        {
            "name": cleaned_name,
            "name_lc": cleaned_name.lower(),
            "face_samples": sample_data,
            "average_face": average_face,
            "sample_count": len(face_samples),
            "face_processing": {
                "size": f"{FACE_SIZE[0]}x{FACE_SIZE[1]}",
                "steps": ["grayscale", "resize", "histogram_equalization", "gaussian_blur", "flatten"],
            },
            "status": "active",
            "registered_at": now,
        }
    )


def create_registration_status(session_id, student_name):
    init_database()
    now = datetime.now().isoformat(timespec="seconds")
    get_db().registration_status.update_one(
        {"session_id": session_id},
        {
            "$set": {
                "session_id": session_id,
                "student_name": student_name.strip(),
                "student_name_lc": student_name.strip().lower(),
                "status": "pending",
                "message": "Registration request received.",
                "captures": 0,
                "required_captures": 3,
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )


def update_registration_status(session_id, status, message, captures=0, required_captures=3):
    if not session_id:
        return
    init_database()
    get_db().registration_status.update_one(
        {"session_id": session_id},
        {
            "$set": {
                "status": status,
                "message": message,
                "captures": captures,
                "required_captures": required_captures,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        },
        upsert=False,
    )


def get_registration_status(session_id):
    if not session_id:
        return None
    init_database()
    doc = get_db().registration_status.find_one({"session_id": session_id}, {"_id": 0})
    return doc


def load_registered_students():
    init_database()
    rows = get_db().students.find({"status": "active"}, {"name": 1, "average_face": 1}).sort("name", ASCENDING)
    students = []
    for row in rows:
        students.append(
            {
                "id": row["_id"],
                "name": row["name"],
                "face": np.array(row["average_face"], dtype=np.float32),
            }
        )
    return students


def recognize_face(face_pixels, students=None):
    if students is None:
        students = load_registered_students()
    if not students:
        return None

    face_vector = face_pixels.astype(np.float32)
    best_name = None
    best_distance = float("inf")

    for student in students:
        distance = float(np.mean(np.abs(student["face"] - face_vector)))
        if distance < best_distance:
            best_distance = distance
            best_name = student["name"]

    return best_name if best_distance < FACE_THRESHOLD else None


def calculate_work_duration(in_time, out_time):
    if not in_time or not out_time:
        return 0, 0, 0
    try:
        start = datetime.strptime(in_time, "%H:%M:%S")
        end = datetime.strptime(out_time, "%H:%M:%S")
    except ValueError:
        return 0, 0, 0

    seconds = int((end - start).total_seconds())
    if seconds < 0:
        seconds += 24 * 60 * 60
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return hours, minutes, seconds


def format_duration(in_time, out_time):
    if not in_time or not out_time:
        return "-"
    hours, minutes, _ = calculate_work_duration(in_time, out_time)
    return f"{hours}h {minutes}m"


def get_student_doc(student_name):
    return get_db().students.find_one({"name_lc": student_name.strip().lower()}, {"_id": 1, "name": 1})


def get_today_attendance(student_name):
    today = datetime.now().strftime("%Y-%m-%d")
    doc = get_db().attendance.find_one({"student_name_lc": student_name.lower(), "date": today})
    if not doc:
        return None
    return (str(doc["_id"]), doc.get("in_time"), doc.get("out_time"), doc.get("status"))


def mark_attendance(student_name, attendance_type, gesture_type):
    init_database()
    student_doc = get_student_doc(student_name)
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    now_stamp = datetime.now().isoformat(timespec="seconds")
    query = {"student_name_lc": student_name.strip().lower(), "date": today}
    existing = get_db().attendance.find_one(query)

    if attendance_type == "IN_TIME":
        if existing and existing.get("in_time"):
            return False, f"IN already marked at {existing['in_time']}."

        update = {
            "$set": {
                "student_id": student_doc["_id"] if student_doc else None,
                "student_name": student_name,
                "student_name_lc": student_name.strip().lower(),
                "date": today,
                "in_time": now_time,
                "in_gesture": gesture_type,
                "status": "Present",
                "updated_at": now_stamp,
            },
            "$setOnInsert": {"created_at": now_stamp},
        }
        get_db().attendance.update_one(query, update, upsert=True)
        return True, f"{student_name} marked IN at {now_time}."

    if attendance_type == "OUT_TIME":
        if not existing or not existing.get("in_time"):
            return False, "Mark IN before marking OUT."
        if existing.get("out_time"):
            return False, f"OUT already marked at {existing['out_time']}."

        hours, minutes, seconds = calculate_work_duration(existing["in_time"], now_time)
        if seconds < MIN_WORK_HOURS * 3600:
            return False, f"Work duration is {hours}h {minutes}m. Minimum is {MIN_WORK_HOURS} hours."

        get_db().attendance.update_one(
            query,
            {
                "$set": {
                    "out_time": now_time,
                    "out_gesture": gesture_type,
                    "status": "Completed",
                    "updated_at": now_stamp,
                }
            },
        )
        return True, f"{student_name} marked OUT at {now_time}. Duration: {hours}h {minutes}m."

    return False, "Unknown attendance type."


def detect_thumb_gesture(hand_landmarks):
    landmarks = hand_landmarks.landmark
    thumb_tip = np.array([landmarks[4].x, landmarks[4].y])
    thumb_mcp = np.array([landmarks[2].x, landmarks[2].y])
    thumb_vector = thumb_tip - thumb_mcp
    magnitude = np.linalg.norm(thumb_vector)
    if magnitude < 0.01:
        return None

    vertical = (thumb_vector / magnitude)[1]
    if vertical < -0.5:
        return "THUMB_UP"
    if vertical > 0.5:
        return "THUMB_DOWN"
    return None


def map_gesture_to_attendance(gesture):
    if gesture == "THUMB_UP":
        return "IN_TIME"
    if gesture == "THUMB_DOWN":
        return "OUT_TIME"
    return None


def build_record(doc):
    return {
        "student_name": doc.get("student_name", ""),
        "date": doc.get("date", ""),
        "in_time": doc.get("in_time"),
        "out_time": doc.get("out_time"),
        "work_duration": format_duration(doc.get("in_time"), doc.get("out_time")),
        "status": doc.get("status", "Present"),
    }


def attendance_query(date_filter=None, start_date=None, end_date=None):
    if date_filter:
        return {"date": date_filter}

    query = {}
    date_range = {}
    if start_date:
        date_range["$gte"] = start_date
    if end_date:
        date_range["$lte"] = end_date
    if date_range:
        query["date"] = date_range
    return query


def get_attendance_records(date_filter=None, start_date=None, end_date=None):
    init_database()
    rows = get_db().attendance.find(attendance_query(date_filter, start_date, end_date)).sort(
        [("date", -1), ("student_name", ASCENDING)]
    )
    return [build_record(row) for row in rows]


def get_student_count():
    init_database()
    return get_db().students.count_documents({"status": "active"})


def get_daily_chart_data(date_filter=None, start_date=None, end_date=None):
    records = get_attendance_records(date_filter, start_date, end_date)
    by_date = {}
    for record in records:
        item = by_date.setdefault(
            record["date"],
            {"date": record["date"], "present": 0, "completed": 0, "total_seconds": 0, "duration_count": 0},
        )
        if record["in_time"]:
            item["present"] += 1
        if record["out_time"]:
            item["completed"] += 1
            _, _, seconds = calculate_work_duration(record["in_time"], record["out_time"])
            item["total_seconds"] += seconds
            item["duration_count"] += 1

    if not records and not any([date_filter, start_date, end_date]):
        today = datetime.now().date()
        for offset in range(6, -1, -1):
            date_text = (today - timedelta(days=offset)).strftime("%Y-%m-%d")
            by_date.setdefault(
                date_text,
                {"date": date_text, "present": 0, "completed": 0, "total_seconds": 0, "duration_count": 0},
            )

    days = []
    for date_text in sorted(by_date.keys())[-10:]:
        item = by_date[date_text]
        avg_hours = 0
        if item["duration_count"]:
            avg_hours = item["total_seconds"] / item["duration_count"] / 3600
        days.append(
            {
                "date": date_text,
                "label": datetime.strptime(date_text, "%Y-%m-%d").strftime("%d %b"),
                "present": item["present"],
                "completed": item["completed"],
                "avg_hours": round(avg_hours, 2),
            }
        )
    return days


def get_dashboard_data(date_filter=None, start_date=None, end_date=None):
    records = get_attendance_records(date_filter, start_date, end_date)
    present = sum(1 for record in records if record["in_time"])
    completed = sum(1 for record in records if record["out_time"])
    duration_seconds = []

    for record in records:
        if record["in_time"] and record["out_time"]:
            _, _, seconds = calculate_work_duration(record["in_time"], record["out_time"])
            duration_seconds.append(seconds)

    avg_hours = (sum(duration_seconds) / len(duration_seconds) / 3600) if duration_seconds else 0
    return {
        "stats": {
            "students": get_student_count(),
            "present": present,
            "completed": completed,
            "avg_hours": round(avg_hours, 2),
        },
        "daily": get_daily_chart_data(date_filter, start_date, end_date),
        "records": records,
    }


def run_attendance_camera():
    import cv2
    import mediapipe as mp

    init_database()
    students = load_registered_students()
    if not students:
        print("No registered students found. Run register_face.py first.")
        return

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.5,
    )
    drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    recognized_name = None
    detected_gesture = None
    message = "Show face and thumb gesture. S=save, Q=quit"

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        height = frame.shape[0]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face_results = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        hand_results = hands.process(rgb)

        if hand_results.multi_hand_landmarks:
            hand_landmarks = hand_results.multi_hand_landmarks[0]
            drawing.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            detected_gesture = detect_thumb_gesture(hand_landmarks)

        for (x, y, w, h) in face_results:
            face = preprocess_face_region(gray[y : y + h, x : x + w])
            name = recognize_face(face, students)
            if name:
                recognized_name = name
            cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94), 2)
            cv2.putText(frame, name or "Unknown", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (34, 197, 94), 2)

        cv2.putText(frame, f"Student: {recognized_name or '-'}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"Gesture: {detected_gesture or '-'}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, message, (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.imshow("Daily Attendance", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            attendance_type = map_gesture_to_attendance(detected_gesture)
            if not recognized_name:
                message = "Face not recognized."
            elif not attendance_type:
                message = "Use thumb up for IN or thumb down for OUT."
            else:
                _, message = mark_attendance(recognized_name, attendance_type, detected_gesture)
                print(message)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_attendance_camera()
