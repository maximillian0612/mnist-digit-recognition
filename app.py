import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps


# ============================================
# 1. PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢"
)


# ============================================
# 2. LOAD MODEL
# ============================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        "mnist_digit_model.keras"
    )


model = load_model()


# ============================================
# 3. TITLE
# ============================================

st.title("🔢 MNIST Digit Recognition")

st.write(
    "Upload an image of a handwritten digit "
    "and the neural network will predict it."
)


# ============================================
# 4. UPLOAD IMAGE
# ============================================

uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)


# ============================================
# 5. PROCESS IMAGE
# ============================================

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file)

    # Display original
    st.subheader("Original image")

    st.image(
        image,
        width=300
    )


    # ========================================
    # CONVERT TO GRAYSCALE
    # ========================================

    image = ImageOps.grayscale(image)


    # ========================================
    # INVERT IF NECESSARY
    # ========================================

    # MNIST:
    # black background
    # white digit

    image_array = np.array(image)

    # If the background is mostly white,
    # invert the image.
    if image_array.mean() > 127:

        image = ImageOps.invert(image)


    # ========================================
    # RESIZE
    # ========================================

    image = image.resize(
        (28, 28),
        Image.Resampling.LANCZOS
    )


    # ========================================
    # CONVERT TO NUMPY
    # ========================================

    image_array = np.array(image)


    # ========================================
    # NORMALIZE
    # ========================================

    image_array = (
        image_array.astype("float32")
        / 255.0
    )


    # ========================================
    # DISPLAY MODEL INPUT
    # ========================================

    st.subheader(
        "Image sent to the model"
    )

    st.image(
        image_array,
        width=200
    )


    # ========================================
    # ADD BATCH DIMENSION
    # ========================================

    model_input = np.expand_dims(
        image_array,
        axis=0
    )


    # ========================================
    # PREDICT
    # ========================================

    prediction = model.predict(
        model_input,
        verbose=0
    )


    # ========================================
    # GET PREDICTION
    # ========================================

    predicted_digit = int(
        np.argmax(prediction[0])
    )


    # ========================================
    # CONFIDENCE
    # ========================================

    confidence = (
        prediction[0][predicted_digit]
        * 100
    )


    # ========================================
    # DISPLAY RESULT
    # ========================================

    st.success(
        f"Prediction: {predicted_digit}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )


    # ========================================
    # PROBABILITIES
    # ========================================

    st.subheader(
        "Prediction probabilities"
    )

    for digit, probability in enumerate(
        prediction[0]
    ):

        st.write(
            f"{digit}: "
            f"{probability * 100:.2f}%"
        )