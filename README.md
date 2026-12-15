# 🪖 Helmet Detection System
A YOLOv8-based Helmet Detection System built using **Python, FastAPI, Streamlit, OpenCV, and Ultralytics YOLO**. This project detects helmets in uploaded images and real-time webcam video using a custom-trained deep learning model.

##  ››Features

- **Helmet Detection:** Detects helmets using a trained YOLO model.
- **Image Upload:** Upload JPG, JPEG, and PNG images for detection.
- **Confidence Threshold:** Adjust the confidence threshold for predictions.
- **Bounding Box Visualization:** Displays detected objects with bounding boxes and class labels.
- **Real-Time Detection:** Detect helmets using a webcam.
- **FastAPI Backend:** Provides an API for image prediction.
- **Streamlit Frontend:** Provides an interactive user interface.
- **Download Results:** Download annotated detection images.

## 🛠️ Technologies Used

- Python
- YOLOv8 (Ultralytics)
- FastAPI
- Streamlit
- OpenCV
- NumPy
- Pillow
- Requests

## 📁 Project Structure

```text
Helmet-Detection/
│
├── app/
│   ├── app.py
│   ├── streamlit.py
│   └── requirements.txt
│
├── model/
│   └── best.pt
│
├── notebook/
│   └── helmetdetection.ipynb
│
├── results/
│   ├── BoxPR_curve.png
│   ├── confusion_matrix.png
│   └── results.png
│
├── src/
│   ├── predict.py
│   └── webcam.py
│
├── data.yaml
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/m4nyaa/HelmetDetectionModel
cd Helmet-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r app/requirements.txt
```

**Note:** For local webcam functionality, use `opencv-python` instead of `opencv-python-headless`.

## ▶️ Usage

### 1. Start the FastAPI Backend

Run the following command from the project root directory:

```bash
uvicorn app.app:app --reload
```

The API will run at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start the Streamlit Application

Open another terminal and run:

```bash
streamlit run app/streamlit.py
```

Open the local Streamlit URL displayed in your terminal.

Upload an image, adjust the confidence threshold, and click **Detect Helmet** to view the detection results.

### 3. Run Standalone Image Prediction

```bash
python src/predict.py
```

The prediction results will be saved in the YOLO output directory.

### 4. Run Real-Time Webcam Detection

```bash
python src/webcam.py
```

Press **Q** to stop webcam detection.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Check API health |
| POST | `/predict` | Perform image detection |

### Prediction API Parameters

- `file`: Input image (JPG, JPEG, PNG).
- `conf`: Confidence threshold (default: 0.25).

The prediction endpoint returns an annotated JPEG image.

## 📊 Model Evaluation

The project includes evaluation visualizations generated during YOLO training:

- Precision-Recall Curve
- Confusion Matrix
- Training and Validation Results

These visualizations are available in the `results/` directory.

## 🤖 Trained Model

The trained YOLO model is stored at:

```text
model/best.pt
```

The model is loaded by the FastAPI backend and standalone prediction scripts.

## 📂 Dataset

The helmet detection dataset was downloaded from Roboflow Universe.

The dataset is not included in this repository.

Refer to the original dataset source for licensing and attribution information.

## 🔮 Future Improvements

- Real-time video stream integration.
- Model performance optimization.
- Deployment using cloud platforms.
- Additional safety equipment detection.

### You can try through the link: https://helmetdetectionmodel-km4ept73e4iu7njhwhyixt.streamlit.app/

## 🧘🏻‍♀️ Author

**Manya**

GitHub: https://github.com/m4nyaa

⭐ If you find this project useful, consider giving it a star!
