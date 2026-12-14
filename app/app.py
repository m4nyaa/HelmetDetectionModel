import cv2
import numpy as np
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form , HTTPException
from fastapi.responses import StreamingResponse
from ultralytics import YOLO
from io import BytesIO

#---------------------
#PROJECT CONFIGURATION
#---------------------

BASE_DIR= Path(__file__).resolve().parent.parent
MODEL_PATH= BASE_DIR/"model"/"best.pt"
MAXUPLOADSIZE=10*1024*1024

#--------------
#INITIALIZE API AND LOAD

app= FastAPI(title="Helmet Detection API", description="YOLOv8 based Helmet Detection System ",)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))


# -------------------------
# HOME ENDPOINT

@app.get("/")
def home():
    return {
        "message": "Helmet Detection API is running!",
        "model": "YOLOv8",
        "status" :"active"
    }

#HEALTH CHECKPOINT------

@app.get("/health")
def health():
    return{
        "status":"healthy",
        "model_loaded": model is not None
    }

# -------------------------
# PREDICTION ENDPOINT

@app.post("/predict")
def predict(file: UploadFile = File(...),
    conf: float = Form(0.25)):

    if not 0 <= conf <= 1:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0 and 1"
        )

    # Read uploaded image
    contents = file.file.read()

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # Run YOLO prediction
    results = model.predict(
        source=image,
        conf=conf,
        verbose=False
    )

    # Draw detection boxes
    output = results[0].plot()

    # Encode output image
    success, encoded_image = cv2.imencode(
        ".jpg",
        output
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not process detection result"
        )

    image_bytes = BytesIO(encoded_image.tobytes())

    return StreamingResponse(
        image_bytes,
        media_type="image/jpeg"
    )
