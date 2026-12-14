
import cv2
from pathlib import Path
from ultralytics import YOLO

# -------------------------
# PROJECT PATHS
# -------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "best.pt"

# -------------------------
# LOAD MODEL
# -------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

# -------------------------
# INITIALIZE WEBCAM
# -------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Helmet Detection Started!")
print("Press Q to quit.")

# -------------------------
# REAL-TIME DETECTION
# -------------------------

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        # Run YOLO detection
        results = model.predict(
            source=frame,
            conf=0.5,
            verbose=False
        )

        # Draw bounding boxes
        annotated_img = results[0].plot()

        # Display output
        cv2.imshow(
            "Helmet Detection",
            annotated_img
        )

        # Quit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    print("Helmet Detection Stopped!")