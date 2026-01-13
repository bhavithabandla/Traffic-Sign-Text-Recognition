import cv2
import numpy as np
import easyocr
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# -------------------------------
# Image Preprocessing
# -------------------------------
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    kernel = np.ones((3, 3), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    return processed


# -------------------------------
# OCR
# -------------------------------
@st.cache_resource
def load_reader():
    return easyocr.Reader(['en'], gpu=False)

def recognize_text(image):
    reader = load_reader()
    return reader.readtext(image, detail=1)


# -------------------------------
# Draw OCR Results
# -------------------------------
def draw_results(image, results):
    for bbox, text, confidence in results:
        pts = np.array(bbox, np.int32)
        cv2.polylines(image, [pts], True, (0, 255, 0), 2)
        x, y = pts[0]
        cv2.putText(
            image,
            f"{text}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )
    return image


# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🚦 Traffic Sign Text Recognition")
st.write("Upload a traffic sign image to extract text using OCR")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Read image
    image = Image.open(uploaded_file)
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    st.subheader("Original Image")
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)

    # Preprocess
    processed = preprocess_image(image)

    st.subheader("Preprocessed Image")
    st.image(processed, use_column_width=True)

    # OCR
    results = recognize_text(image)
    output = draw_results(image.copy(), results)

    st.subheader("OCR Output")
    st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB), use_column_width=True)

    st.subheader("Detected Text")
    if results:
        for _, text, confidence in results:
            st.write(f"**{text}** (confidence: {confidence:.2f})")
    else:
        st.write("No text detected")
