from pathlib import Path
from ultralytics import YOLO

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "best.pt"
IMAGE_PATH = BASE_DIR / "test" / "images" / "BikesHelmets569_png.rf.e6bf52f2af7e0ca70c71351fceb3d83d.jpg"

# Check files
if not MODEL_PATH.exists():
    raise FileNotFoundError("Model file not found!")

if not IMAGE_PATH.exists():
    raise FileNotFoundError("Input image not found!")

# Load model
model = YOLO(str(MODEL_PATH))

# Run prediction
results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.5,
    save=True,
    verbose=False
)

# Display detection results
for result in results:
    print("\nDetection Results:")

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = result.names[class_id]

        print(
            f"{class_name}: {confidence:.2%}"
        )

print("\nDetection completed successfully!")
