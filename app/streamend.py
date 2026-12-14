import streamlit as st
import requests
from PIL import Image
from io import BytesIO
import os


# -------------------------
# PAGE CONFIGURATION
# -------------------------

st.set_page_config(
    page_title="Helmet Detection System",
    page_icon="🪖",
    layout="wide"
)


# -------------------------
# APPLICATION TITLE
# -------------------------

st.title("🪖 Helmet Detection System")

st.write(
    "YOLO-powered Helmet Detection Application "
    "using FastAPI and Streamlit."
)


# -------------------------
# BACKEND CONFIGURATION
# -------------------------

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)


# -------------------------
# IMAGE UPLOAD
# -------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)


# -------------------------
# IMAGE DETECTION
# -------------------------

if uploaded_file is not None:

    try:
        img = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(
                img,
                use_container_width=True
            )

        with col2:

            st.subheader("Detection Results")

            if st.button(
                "🔍 Detect Helmet",
                use_container_width=True
            ):

                with st.spinner("Running YOLO detection..."):

                    response = requests.post(
                        API_URL,
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type
                            )
                        },
                        data={
                            "conf": confidence
                        },
                        timeout=100
                    )

                    response.raise_for_status()

                    # Process output image
                    result_image = Image.open(
                        BytesIO(response.content)
                    ).convert("RGB")

                    st.success("Detection Completed!")

                    st.image(
                        result_image,
                        use_container_width=True
                    )

                    # Download result
                    buffer = BytesIO()

                    result_image.save(
                        buffer,
                        format="JPEG"
                    )

                    st.download_button(
                        label="⬇️ Download Detection Result",
                        data=buffer.getvalue(),
                        file_name="helmet_detection_result.jpg",
                        mime="image/jpeg",
                        use_container_width=True
                    )

    except requests.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please start the backend server."
        )

    except requests.Timeout:
        st.error(
            "Request timed out. Try a smaller image."
        )

    except requests.HTTPError as e:
        st.error(
            f"API returned an error: {e.response.text}"
        )

    except Exception as e:
        st.error(f"Something went wrong: {e}")
