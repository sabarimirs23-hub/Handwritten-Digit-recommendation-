import os
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered",
)

MODEL_PATH = "digit_model.keras"

st.title("✍️ Handwritten Digit Recognizer")
st.write(
    "Draw one digit (0–9) in the box, then select **Predict Digit**. "
    "This school project demonstrates supervised machine learning."
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_canvas(rgba_image):
    """Convert the white canvas/black ink drawing to an MNIST-like 28x28 image."""
    rgba = np.asarray(rgba_image).astype(np.uint8)
    rgb = rgba[:, :, :3]
    image = Image.fromarray(rgb).convert("L")

    # Canvas has black ink on white; MNIST uses bright digits on a dark background.
    inverted = Image.fromarray(255 - np.asarray(image))
    pixels = np.asarray(inverted)

    # Remove faint antialiasing/noise and locate the drawn digit.
    mask = pixels > 30
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None

    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    cropped = inverted.crop((left, top, right, bottom))

    # Fit the digit inside a 20x20 box, then center it on a 28x28 MNIST canvas.
    width, height = cropped.size
    if width == 0 or height == 0:
        return None
    scale = 20.0 / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)

    digit = Image.new("L", (28, 28), color=0)
    x_offset = (28 - new_size[0]) // 2
    y_offset = (28 - new_size[1]) // 2
    digit.paste(cropped, (x_offset, y_offset))

    arr = np.asarray(digit, dtype=np.float32) / 255.0
    return arr.reshape(1, 28, 28)

model = load_model()

if model is None:
    st.error(
        "The trained model file `digit_model.keras` was not found. "
        "Run `python train_model.py` first, then add the generated file "
        "to your GitHub repository."
    )
    st.stop()

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

st.subheader("Draw your digit")
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=16,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key=f"digit_canvas_{st.session_state.canvas_key}",
    display_toolbar=True,
)

col1, col2 = st.columns(2)
with col1:
    predict_clicked = st.button("🔍 Predict Digit", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("🧹 Clear Canvas", use_container_width=True)

if clear_clicked:
    st.session_state.canvas_key += 1
    st.rerun()

if predict_clicked:
    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")
    else:
        processed = preprocess_canvas(canvas_result.image_data)
        if processed is None:
            st.warning("The canvas looks blank. Draw a digit and try again.")
        else:
            probabilities = model.predict(processed, verbose=0)[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit]) * 100

            st.success(f"Predicted digit: **{predicted_digit}**")
            st.metric("Model confidence", f"{confidence:.1f}%")
            st.caption(
                "Confidence is the model's estimated probability for its top prediction; "
                "it is not a guarantee that the prediction is correct."
            )

            st.subheader("Probability for each digit")
            chart_data = {
                "Digit": [str(i) for i in range(10)],
                "Probability (%)": [float(p * 100) for p in probabilities],
            }
            st.bar_chart(chart_data, x="Digit", y="Probability (%)")

with st.expander("About this project"):
    st.markdown(
        """
        - **AI method:** supervised learning with a neural network.
        - **Dataset:** MNIST handwritten digits (0–9).
        - **SDG link:** SDG 4 — Quality Education, by demonstrating an accessible
          educational application of AI.
        - **Limitations:** predictions can be wrong, especially for unusual handwriting
          or drawings unlike the MNIST training examples.
        """
    )

st.divider()
st.caption("Class 12 CBSE Artificial Intelligence Project • SDG 4: Quality Education")
