import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "digit_model.keras"


@st.cache_resource(show_spinner="Preparing the AI model (first run may take a few minutes)...")
def get_model():
    """Load the saved model, or train it automatically if it is missing."""
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)

    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    # A few epochs are sufficient for a classroom demonstration.
    model.fit(
        x_train,
        y_train,
        epochs=3,
        batch_size=128,
        validation_split=0.1,
        verbose=0,
    )
    model.save(MODEL_PATH)
    return model


def preprocess_canvas(rgba_image):
    """Convert the canvas image to a centered 28x28 MNIST-like image."""
    rgba = np.asarray(rgba_image).astype(np.uint8)
    gray = Image.fromarray(rgba[:, :, :3]).convert("L")

    # Canvas: black ink on white. MNIST: bright ink on black.
    inverted = Image.fromarray(255 - np.asarray(gray))
    pixels = np.asarray(inverted)

    ys, xs = np.where(pixels > 30)
    if len(xs) == 0:
        return None

    cropped = inverted.crop((
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    ))

    width, height = cropped.size
    scale = 20.0 / max(width, height)
    new_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)

    digit = Image.new("L", (28, 28), color=0)
    digit.paste(cropped, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))
    arr = np.asarray(digit, dtype=np.float32) / 255.0
    return arr.reshape(1, 28, 28)


st.title("✍️ Handwritten Digit Recognizer")
st.write(
    "Draw one digit from **0 to 9** on the canvas and click **Predict Digit**."
)
st.caption("Class 12 CBSE Artificial Intelligence Project • SDG 4: Quality Education")

try:
    model = get_model()
except Exception as exc:
    st.error("The AI model could not be loaded or trained.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.info(
        "Check the Streamlit app logs and confirm that requirements.txt "
        "contains the listed dependencies and the app uses Python 3.11."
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
    predict_clicked = st.button(
        "🔍 Predict Digit", type="primary", use_container_width=True
    )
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
            st.warning("The canvas is blank. Draw a digit and try again.")
        else:
            probabilities = model.predict(processed, verbose=0)[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit]) * 100

            st.success(f"Predicted digit: **{predicted_digit}**")
            st.metric("Model confidence", f"{confidence:.1f}%")
            st.caption(
                "Confidence is the model's estimate, not a guarantee of correctness."
            )
            st.subheader("Probability for each digit")
            st.bar_chart({
                "Digit": [str(i) for i in range(10)],
                "Probability (%)": [float(p * 100) for p in probabilities],
            }, x="Digit", y="Probability (%)")

with st.expander("About this project"):
    st.markdown(
        """
        - **AI technique:** supervised learning with a neural network.
        - **Dataset:** MNIST handwritten digits.
        - **SDG connection:** SDG 4 — Quality Education.
        - **Limitation:** unusual handwriting may be misclassified.
        """
    )
