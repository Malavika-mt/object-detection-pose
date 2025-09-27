# save as debug_yolo_pose.py and run: python debug_yolo_pose.py
import cv2, os, sys, traceback
from pathlib import Path

# ---- CONFIG ----
INPUT_VIDEO = r"C:\Users\ADMIN\OneDrive\Desktop\projects\vid.mov.mp4"
OUTPUT_VIDEO = r"C:\Users\ADMIN\OneDrive\Desktop\projects\output_yolo_pose.mp4"
USE_YOLO = True
USE_MEDIAPIPE = True
SHOW_WINDOW = False            # set True to see frames realtime (press 'q' to quit)
PRINT_EVERY_N = 30             # prints progress every N frames

# ---- optional lazy imports wrapped for clear errors ----
yolo_model = None
pose = None
try:
    if USE_YOLO:
        from ultralytics import YOLO
        try:
            yolo_model = YOLO("yolov8n.pt")  # make sure ultralytics installed and model available/downloadable
            print("✅ YOLO model loaded.")
        except Exception as e:
            print("⚠️ Could not load YOLO model — continuing without YOLO. Error:", e)
            USE_YOLO = False
except Exception as e:
    print("⚠️ ultralytics not available. Install with: pip install ultralytics")
    USE_YOLO = False

try:
    if USE_MEDIAPIPE:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        mp_draw = mp.solutions.drawing_utils
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        print("✅ MediaPipe Pose loaded.")
except Exception as e:
    print("⚠️ mediapipe not available or failed to initialize:", e)
    USE_MEDIAPIPE = False

# ---- open input ----
if not Path(INPUT_VIDEO).exists():
    print(f"❌ Input file not found: {INPUT_VIDEO}")
    sys.exit(1)

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print("❌ Failed to open input video. Check the path & file permissions.")
    sys.exit(1)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1

print(f"📹 Opened input: {INPUT_VIDEO}")
print(f"   Resolution: {frame_width}x{frame_height}  FPS: {fps}  Frame count (est): {frame_count}")

# ---- helper: try create VideoWriter, fallback to .avi ----
def create_writer(path, fps, w, h):
    path = str(path)
    ext = Path(path).suffix.lower()
    candidates = []
    if ext in ['.mp4', '.m4v']:
        candidates = ['mp4v', 'XVID', 'MJPG']
    else:
        candidates = ['XVID', 'MJPG', 'DIVX']
    for codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if out.isOpened():
            print(f"✅ VideoWriter opened with codec '{codec}' -> {path}")
            return out
        else:
            print(f"   codec '{codec}' failed for {path}")
    return None

out = create_writer(OUTPUT_VIDEO, fps, frame_width, frame_height)
# fallback: try .avi beside the mp4 if mp4 failed
if out is None:
    fallback = str(Path(OUTPUT_VIDEO).with_suffix('.avi'))
    print("⚠️ Could not open writer for mp4; trying fallback .avi:", fallback)
    out = create_writer(fallback, fps, frame_width, frame_height)
    OUTPUT_VIDEO = fallback

if out is None:
    print("❌ Failed to open any VideoWriter. This usually indicates missing codecs on your machine.")
    cap.release()
    sys.exit(1)

# ---- processing loop ----
processed = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # a safety check (frame must be a color image)
        if frame is None or frame.size == 0:
            print("⚠️ Skipping empty frame at index", processed)
            continue

        # YOLO detection (optional)
        if USE_YOLO and yolo_model is not None:
            try:
                results = yolo_model(frame, verbose=False)
                plotted = results[0].plot()  # returns an image
                if plotted is not None:
                    frame = plotted
            except Exception as e:
                print("⚠️ YOLO processing error at frame", processed, " — disabling YOLO:", e)
                USE_YOLO = False
                yolo_model = None

        # MediaPipe pose (optional)
        if USE_MEDIAPIPE and pose is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                if res.pose_landmarks:
                    lm_spec = mp_draw.DrawingSpec(color=(255,255,255), thickness=2, circle_radius=2)
                    conn_spec = mp_draw.DrawingSpec(color=(255,255,255), thickness=2)
                    mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS, lm_spec, conn_spec)
            except Exception as e:
                print("⚠️ MediaPipe processing error — disabling MediaPipe:", e)
                USE_MEDIAPIPE = False
                pose = None

        out.write(frame)
        processed += 1
        if processed % PRINT_EVERY_N == 0:
            print(f"   processed {processed} frames...")

        if SHOW_WINDOW:
            cv2.imshow("preview", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User requested quit.")
                break

except Exception:
    print("❌ Exception during processing:")
    traceback.print_exc()

finally:
    cap.release()
    out.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

print(f"✅ Done. Processed frames: {processed}")
if Path(OUTPUT_VIDEO).exists():
    size = os.path.getsize(OUTPUT_VIDEO)
    print(f"Saved output to: {OUTPUT_VIDEO}  (size: {size:,} bytes)")
else:
    print("❌ Output file not created. Check earlier messages for errors.")
