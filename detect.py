import cv2
import sys
from ultralytics import YOLO

# ✅ Load trained model
model = YOLO("runs/detect/train5/weights/last.pt")

def analyze_frame(frame):
    # 🔥 Focus on lower region (where weeds usually exist)
    h, w, _ = frame.shape
    frame = frame[int(h * 0.4):h, 0:w]

    # 🔥 Detection (high sensitivity)
    results = model(frame, conf=0.02, imgsz=640)

    weed_count = 0
    crop_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            if cls == 0:
                crop_count += 1
            elif cls == 1:
                weed_count += 1

    # ✅ Decision system
    if weed_count > 10:
        status = "HIGH WEED - SPRAY REQUIRED"
    elif weed_count > 5:
        status = "MODERATE WEED"
    else:
        status = "LOW WEED"

    # ✅ Weed percentage
    total = weed_count + crop_count
    if total > 0:
        weed_percent = (weed_count / total) * 100
    else:
        weed_percent = 0

    # ✅ Draw results
    annotated = results[0].plot()

    cv2.putText(annotated, f"Weeds: {weed_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(annotated, f"Crops: {crop_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(annotated, status, (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(annotated, f"Weed %: {weed_percent:.2f}%", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return annotated


# ───────────── MODE SELECTION ─────────────

# ✅ IMAGE MODE
if len(sys.argv) > 1:
    image_path = sys.argv[1]
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"❌ Could not load image: {image_path}")
        sys.exit(1)

    print(f"✅ Loaded image: {image_path}")

    annotated = analyze_frame(frame)

    display = cv2.resize(annotated, (900, 600))
    cv2.imshow("Weed Detection - Image", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ✅ VIDEO MODE (instead of webcam)
else:
    cap = cv2.VideoCapture("plant_video.mp4")

    if not cap.isOpened():
        print("❌ Video not found")
        exit()

    print("✅ Video running | Press ESC to quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Video ended")
            break

        annotated = analyze_frame(frame)
        cv2.imshow("Weed Detection - Video", annotated)

        if cv2.waitKey(25) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()