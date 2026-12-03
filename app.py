import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="✍️", layout="centered")
st.title("✍️ Handwritten Digit Recognizer")
st.write("Draw one digit from 0 to 9, then click **Predict Digit**.")
st.caption("Class 12 CBSE Artificial Intelligence Project | SDG 4: Quality Education")

@st.cache_resource
def train_model():
    dataset = load_digits()
    x = dataset.images.reshape(len(dataset.images), -1)
    y = dataset.target
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, accuracy

def prepare_drawing(rgba_image):
    rgba = np.asarray(rgba_image, dtype=np.uint8)
    gray = Image.fromarray(rgba[:, :, :3]).convert("L")
    inverted = Image.fromarray(255 - np.asarray(gray))
    pixels = np.asarray(inverted)
    ys, xs = np.where(pixels > 35)
    if len(xs) == 0:
        return None
    cropped = inverted.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    width, height = cropped.size
    scale = 6.0 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    cropped = cropped.resize(size, Image.Resampling.LANCZOS)
    centered = Image.new("L", (8, 8), 0)
    centered.paste(cropped, ((8 - size[0]) // 2, (8 - size[1]) // 2))
    arr = np.asarray(centered, dtype=np.float32) / 255.0 * 16.0
    return arr.reshape(1, 64)

model, test_accuracy = train_model()
st.info(f"Model ready. Test accuracy on a held-out sample: **{test_accuracy * 100:.1f}%**. Your drawing may still be misclassified.")

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

st.subheader("Draw a digit")
canvas = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=16,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}",
    display_toolbar=True,
)

left, right = st.columns(2)
with left:
    predict = st.button("🔍 Predict Digit", type="primary", use_container_width=True)
with right:
    clear = st.button("🧹 Clear Canvas", use_container_width=True)

if clear:
    st.session_state.canvas_key += 1
    st.rerun()

if predict:
    if canvas.image_data is None:
        st.warning("Draw a digit before clicking Predict.")
    else:
        features = prepare_drawing(canvas.image_data)
        if features is None:
            st.warning("The canvas is blank. Please draw a digit first.")
        else:
            prediction = int(model.predict(features)[0])
            st.success(f"Predicted digit: **{prediction}**")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                st.metric("Model confidence estimate", f"{max(probabilities) * 100:.1f}%")
                st.bar_chart({
                    "Digit": [str(i) for i in model.classes_],
                    "Probability (%)": [float(p * 100) for p in probabilities],
                }, x="Digit", y="Probability (%)")
            st.caption("Confidence is an estimate, not a guarantee of correctness.")

with st.expander("Project details"):
    st.markdown("""
    **AI technique:** supervised machine learning using a Random Forest classifier.

    **Dataset:** scikit-learn's built-in handwritten digits dataset (8×8 grayscale images).

    **SDG 4 — Quality Education:** this project gives a hands-on demonstration of image classification and machine learning.

    **Limitation:** the dataset is small and may not represent all real-world handwriting.
    """)

st.divider()
st.caption("Class 12 CBSE AI Project • SDG 4: Quality Education")
