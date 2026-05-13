# ─────────────────────────────────────────────────────────────────
#  dlib 20 + OpenCV — Real-Time Face Recognition
#  No face_recognition wrapper — calls dlib directly
#
#  Requirements:
#    pip install dlib opencv-python numpy firebase-admin plyer
#
#  Models (already in C:\FaceModels):
#    shape_predictor_68_face_landmarks.dat
#    dlib_face_recognition_resnet_model_v1.dat
# ─────────────────────────────────────────────────────────────────

import cv2
import dlib
import numpy as np
import os
import pickle
import time
from collections import Counter, defaultdict
from plyer import notification
import firebase_admin
from firebase_admin import credentials, db

# ─────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────
MODELS_FOLDER       = r"C:\FaceModels"
PERSONS_FOLDER      = "persons"
ENCODINGS_FILE      = "encodings.pkl"
TOLERANCE           = 0.45
CAMERA_INDEX        = 1
PROCESS_EVERY       = 2
SMOOTHING_VOTES     = 10
SCALE_FACTOR        = 0.5
UNKNOWN_ALERT_DELAY = 30     # seconds before alert fires

# ─────────────────────────────────────────
#  FIREBASE SETUP
# ─────────────────────────────────────────
FIREBASE_CRED_PATH = r"C:\Users\Ash-Shanqîtî\Documents\AI_IMAGE_Rocignition\serviceAccountKey.json"
FIREBASE_DB_URL = "https://data-bc5c9-default-rtdb.europe-west1.firebasedatabase.app"

cred = credentials.Certificate(FIREBASE_CRED_PATH)
firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})

firebase_ref = db.reference("alertes")  # ← même nœud que l'Arduino (/alertes/)


# ─────────────────────────────────────────
#  LOAD DLIB MODELS
# ─────────────────────────────────────────
print("Loading dlib models...")

PREDICTOR_PATH  = os.path.join(MODELS_FOLDER, "shape_predictor_68_face_landmarks.dat")
RECOGNIZER_PATH = os.path.join(MODELS_FOLDER, "dlib_face_recognition_resnet_model_v1.dat")

if not os.path.exists(PREDICTOR_PATH):
    raise FileNotFoundError(f"Missing: {PREDICTOR_PATH}")
if not os.path.exists(RECOGNIZER_PATH):
    raise FileNotFoundError(f"Missing: {RECOGNIZER_PATH}")

detector   = dlib.get_frontal_face_detector()
predictor  = dlib.shape_predictor(PREDICTOR_PATH)
recognizer = dlib.face_recognition_model_v1(RECOGNIZER_PATH)

print("Models loaded.\n")


# ─────────────────────────────────────────
#  GET FACE EMBEDDING (128-d vector)
# ─────────────────────────────────────────
def get_embedding(img_rgb: np.ndarray, rect: dlib.rectangle) -> np.ndarray:
    img_rgb = np.ascontiguousarray(img_rgb, dtype=np.uint8)
    shape   = predictor(img_rgb, rect)
    desc    = recognizer.compute_face_descriptor(img_rgb, shape)
    return np.array(desc)


# ─────────────────────────────────────────
#  ENCODE KNOWN FACES
# ─────────────────────────────────────────
def encode_known_faces(folder: str):
    known_encodings = []
    known_names     = []

    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder '{folder}' not found.")

    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not files:
        raise ValueError("No images found in persons folder.")

    print(f"Encoding {len(files)} image(s)...")

    for filename in files:
        path = os.path.join(folder, filename)
        name = os.path.splitext(filename)[0].replace("_", " ")

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            print(f"  WARNING: Cannot read '{filename}' — skipping.")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        added   = 0

        flipped = np.ascontiguousarray(np.fliplr(img_rgb), dtype=np.uint8)

        for variant in [img_rgb, flipped]:
            rects = detector(variant, 1)
            for rect in rects:
                emb = get_embedding(variant, rect)
                known_encodings.append(emb)
                known_names.append(name)
                added += 1

        if added:
            print(f"  OK: {name} — {added} encoding(s)")
        else:
            print(f"  WARNING: No face found in '{filename}' — skipping.")

    if not known_names:
        raise RuntimeError("No faces encoded. Check your persons folder.")

    print(f"\nReady: {len(set(known_names))} person(s), "
          f"{len(known_encodings)} encoding(s) total.\n")
    return known_encodings, known_names


# ─────────────────────────────────────────
#  LOAD OR BUILD ENCODINGS
# ─────────────────────────────────────────
def load_or_build_encodings():
    if os.path.exists(ENCODINGS_FILE):
        print("Loading saved encodings...")
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, tuple):
            print("Old format detected — rebuilding...")
            os.remove(ENCODINGS_FILE)
            return load_or_build_encodings()

        enc   = data["encodings"]
        names = data["names"]
        print(f"Loaded {len(set(names))} person(s): {sorted(set(names))}\n")
        return enc, names

    enc, names = encode_known_faces(PERSONS_FOLDER)
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": enc, "names": names}, f)
    print("Encodings saved.\n")
    return enc, names


# ─────────────────────────────────────────
#  FIND BEST MATCH
# ─────────────────────────────────────────
def find_best_match(embedding, known_encodings, known_names, tolerance):
    if not known_encodings:
        return "Unknown", 0.0

    distances  = np.linalg.norm(
        np.array(known_encodings) - embedding, axis=1
    )
    best_idx   = int(np.argmin(distances))
    best_dist  = float(distances[best_idx])
    confidence = round(max(0.0, 1.0 - best_dist), 2)

    if best_dist <= tolerance:
        return known_names[best_idx], confidence
    return "Unknown", confidence


# ─────────────────────────────────────────
#  FACE TRACKER (smoothing)
# ─────────────────────────────────────────
class FaceTracker:
    def __init__(self, history_size=SMOOTHING_VOTES):
        self.history      = []
        self.history_size = history_size
        self.stable_name  = "..."
        self.stable_conf  = 0.0
        self.last_box     = None

    def update(self, name, conf, box):
        self.history.append(name)
        if len(self.history) > self.history_size:
            self.history.pop(0)
        top_name, top_count = Counter(self.history).most_common(1)[0]
        if top_count / len(self.history) >= 0.55:
            self.stable_name = top_name
            self.stable_conf = conf
        self.last_box = box

    def display(self):
        return self.stable_name, self.stable_conf, self.last_box


# ─────────────────────────────────────────
#  DRAWING
# ─────────────────────────────────────────
FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 220, 80)
RED   = (0, 60, 220)
WHITE = (255, 255, 255)
GRAY  = (180, 180, 180)


def draw_face_box(frame, name, conf, box):
    left, top, right, bottom = box
    color = GREEN if name not in ("Unknown", "...") else RED

    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    (lw, _), _ = cv2.getTextSize(name, FONT, 0.85, 1)
    box_w = max(right - left, lw + 16)
    cv2.rectangle(frame, (left, bottom), (left + box_w, bottom + 52), color, cv2.FILLED)

    cv2.putText(frame, name,
                (left + 6, bottom + 34),
                FONT, 0.85, WHITE, 1, cv2.LINE_AA)

    cv2.putText(frame, f"{int(conf * 100)}%",
                (left + box_w - 42, bottom + 34),
                FONT_SMALL, 0.45, WHITE, 1, cv2.LINE_AA)

    bar_max = box_w - 12
    bar_len = int(bar_max * min(conf, 1.0))
    cv2.rectangle(frame, (left+6, bottom+40), (left+6+bar_max, bottom+48), (60,60,60), cv2.FILLED)
    cv2.rectangle(frame, (left+6, bottom+40), (left+6+bar_len, bottom+48), WHITE, cv2.FILLED)


def draw_hud(frame, fps, n_faces):
    _, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 44), (0, 0, 0), cv2.FILLED)
    cv2.putText(frame,
                f"FPS: {fps:.1f}   Faces: {n_faces}   Q: Quit   R: Re-encode   C: Clear",
                (10, 29), FONT_SMALL, 0.58, GRAY, 1, cv2.LINE_AA)


# ─────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────
def run():
    known_encodings, known_names = load_or_build_encodings()

    trackers     = defaultdict(FaceTracker)
    last_results = []

    # ── Unknown face alert state ──
    unknown_start_time = None
    alert_sent         = False

    print("Opening camera...  Press Q to quit\n")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}.")
        return

    frame_count = 0
    fps_avg     = 0.0
    tick_freq   = cv2.getTickFrequency()

    while True:
        t0        = cv2.getTickCount()
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break

        frame_count += 1

        if frame_count % PROCESS_EVERY == 0:
            small = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
            rgb   = np.ascontiguousarray(
                cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dtype=np.uint8
            )
            scale = 1.0 / SCALE_FACTOR

            rects = detector(rgb, 0)
            raw   = []

            for rect in rects:
                emb        = get_embedding(rgb, rect)
                name, conf = find_best_match(emb, known_encodings, known_names, TOLERANCE)

                left   = int(rect.left()   * scale)
                top    = int(rect.top()    * scale)
                right  = int(rect.right()  * scale)
                bottom = int(rect.bottom() * scale)

                raw.append((name, conf, (left, top, right, bottom)))

            for i, (name, conf, box) in enumerate(raw):
                trackers[i].update(name, conf, box)
            for i in list(trackers.keys()):
                if i >= len(raw):
                    del trackers[i]

            last_results = [trackers[i].display() for i in sorted(trackers)]

            # ── Unknown face alert logic ──────────────────────────
            any_unknown = any(
                name in ("Unknown", "...")
                for name, _, box in last_results
                if box is not None
            )

            if any_unknown:
                if unknown_start_time is None:
                    unknown_start_time = time.time()
                    alert_sent         = False

                elapsed = time.time() - unknown_start_time

                if elapsed >= UNKNOWN_ALERT_DELAY and not alert_sent:
                    ts_unix = int(time.time() * 1000)  # ms comme l'Arduino (millis())

                    # Desktop notification
                    notification.notify(
                        title   = "⚠️ Visage Inconnu Détecté",
                        message = f"Visage inconnu détecté depuis {int(elapsed)} secondes !",
                        timeout = 5
                    )

                    # ← Même chemin et même structure que l'Arduino
                    chemin = f"alertes/visage_{ts_unix}"
                    firebase_ref.child(f"visage_{ts_unix}").set({
                        "type":      "visage",
                        "message":   f"Visage inconnu détecté depuis {int(elapsed)} secondes !",
                        "timestamp": ts_unix,
                        "lu":        False
                    })

                    print(f"[ALERT] Unknown face for {int(elapsed)}s — saved to Firebase at alertes/visage_{ts_unix}")
                    alert_sent = True

            else:
                unknown_start_time = None
                alert_sent         = False
            # ─────────────────────────────────────────────────────

        for name, conf, box in last_results:
            if box is not None:
                draw_face_box(frame, name, conf, box)

        fps_avg = 0.9 * fps_avg + 0.1 * (tick_freq / max(cv2.getTickCount() - t0, 1))
        draw_hud(frame, fps_avg, len(last_results))

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            print("\nRe-encoding...")
            if os.path.exists(ENCODINGS_FILE):
                os.remove(ENCODINGS_FILE)
            known_encodings, known_names = encode_known_faces(PERSONS_FOLDER)
            with open(ENCODINGS_FILE, "wb") as f:
                pickle.dump({"encodings": known_encodings, "names": known_names}, f)
            trackers.clear()
            last_results       = []
            unknown_start_time = None
            alert_sent         = False
            print("Done.\n")

        elif key == ord("c"):
            trackers.clear()
            last_results       = []
            unknown_start_time = None
            alert_sent         = False
            print("Tracker cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    run()