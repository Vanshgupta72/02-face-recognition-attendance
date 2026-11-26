import cv2
import os
import numpy as np
import pandas as pd
import onnxruntime as ort
from datetime import datetime

# =========================
# PATHS
# =========================
known_dir = "known_images"
Models_dir = "Models"
Excel_path = "attendance.xlsx"

# =========================
# LOAD MODELS
# =========================
face_proto = os.path.join(Models_dir, "deploy.prototxt")
face_model = os.path.join(Models_dir, "res10_300x300_ssd_iter_140000.caffemodel")
face_net = cv2.dnn.readNetFromCaffe(face_proto, face_model)

facenet_model = os.path.join(Models_dir, "facenet.onnx")
facenet_session = ort.InferenceSession(
    facenet_model,
    providers=["CPUExecutionProvider"]
)

print("✅ Models loaded successfully!")

# =========================
# PARAMETERS (LOW QUALITY FIXED)
# =========================
FRAME_SKIP = 3
DETECT_EVERY = 6
FACE_CONF = 0.4
DIST_THRESHOLD = 1.35     # Unknown fix
IMG_SIZE = (640, 480)

# =========================
# EXCEL INIT
# =========================
if not os.path.exists(Excel_path):
    df = pd.DataFrame(columns=["Name", "Timestamp"])
    df.to_excel(Excel_path, index=False)

# =========================
# FACE DETECTOR
# =========================
def detect_face(img):
    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    best_conf = 0
    best_box = None

    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > FACE_CONF and conf > best_conf:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            best_conf = conf
            best_box = (x1, y1, x2, y2)

    return best_box, best_conf

# =========================
# FACENET EMBEDDING (368x368)
# =========================
def get_embedding(face_img):
    face = cv2.resize(face_img, (368, 368))
    face = face.astype("float32") / 255.0
    face = np.transpose(face, (2, 0, 1))
    face = np.expand_dims(face, axis=0)

    inputs = {facenet_session.get_inputs()[0].name: face}
    emb = facenet_session.run(None, inputs)[0][0]
    emb = emb / np.linalg.norm(emb)
    return emb

# =========================
# COMPARE FACES (DEBUG)
# =========================
def compare_faces(known_embeddings, new_emb):
    min_dist = float("inf")
    name = "Unknown"

    for k, emb in known_embeddings.items():
        dist = np.linalg.norm(emb - new_emb)
        print(f"🔍 Comparing with {k}, distance = {dist:.3f}")

        if dist < min_dist:
            min_dist = dist
            name = k

    if min_dist > DIST_THRESHOLD:
        name = "Unknown"

    return name, min_dist

# =========================
# ATTENDANCE WRITE (FIXED)
# =========================
def mark_attendance(name):
    if name == "Unknown":
        return

    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    today = now.strftime("%Y-%m-%d")

    try:
        df = pd.read_excel(Excel_path)
    except:
        df = pd.DataFrame(columns=["Name", "Timestamp"])

    df["Timestamp"] = df["Timestamp"].astype(str)

    # Check duplicate same-day
    mask = (df["Name"] == name) & (df["Timestamp"].str.contains(today))
    if not mask.any():
        df.loc[len(df)] = [name, timestamp]
        df.to_excel(Excel_path, index=False)
        print(f"📝 Attendance written to Excel: {name}")
    else:
        print(f"⚠ Already marked today: {name}")

# =========================
# LOAD KNOWN FACES
# =========================
known_embeddings = {}

print("\n🔍 Loading known faces...")
for file in os.listdir(known_dir):
    if file.lower().endswith(('.jpg', '.png', '.jpeg')):
        name = os.path.splitext(file)[0]
        img = cv2.imread(os.path.join(known_dir, file))

        if img is None:
            continue

        box, _ = detect_face(img)
        if box:
            x1, y1, x2, y2 = box
            face = img[y1:y2, x1:x2]

            if face.size == 0 or face.shape[0] < 100 or face.shape[1] < 100:
                print(f"⚠ Face too small in {file}")
                continue

            known_embeddings[name] = get_embedding(face)
            print(f"✔ Encoded: {name}")
        else:
            print(f"❌ No face in {file}")

print("Total known faces:", len(known_embeddings))

# =========================
# CAMERA SETUP
# =========================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)
cap.set(cv2.CAP_PROP_CONTRAST, 50)

frame_count = 0
last_box = None
last_name = "Unknown"
stable_count = 0
display_name = "Unknown"

print("\n🎥 Camera started (Press Q to quit)")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, IMG_SIZE)
    frame_count += 1

    if frame_count % DETECT_EVERY == 0:
        last_box, _ = detect_face(frame)

    if last_box:
        x1, y1, x2, y2 = last_box
        face = frame[y1:y2, x1:x2]

        if face.size > 0 and face.shape[0] > 100 and face.shape[1] > 100:
            if frame_count % FRAME_SKIP == 0:
                emb = get_embedding(face)
                name, dist = compare_faces(known_embeddings, emb)

                print(f"🎯 Result: {name}, distance = {dist:.3f}")

                if name == last_name:
                    stable_count += 1
                else:
                    stable_count = 0

                if stable_count >= 2:
                    display_name = name
                    mark_attendance(name)

                last_name = name

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            display_name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    cv2.imshow("Face Recognition + Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
