# Handwritten Digit Recognizer — Class 12 CBSE AI Project

A Streamlit app that recognizes digits drawn on an on-screen canvas using a neural network trained on MNIST.

## SDG connection
**SDG 4 — Quality Education.** This is a classroom demonstration of AI, image preprocessing, and supervised learning.

## Files
- `app.py` — Streamlit app. If `digit_model.keras` is absent, it trains a model automatically on first startup.
- `train_model.py` — optional script to train a model locally for five epochs.
- `requirements.txt` — pinned dependencies.

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `train_model.py`, `requirements.txt`, and `README.md` to your GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app, select your repository and `main` branch, and set main file path to `app.py`.
4. Choose Python 3.11 in advanced settings if available, then deploy.
5. The first startup may take a few minutes because the app downloads MNIST and trains the model if `digit_model.keras` is not present.
6. If it fails, open **Manage app → Logs** and read the final traceback.

## Run locally
Use Python 3.11:
```bash
python -m venv .venv
```
Windows:
```bat
.venv\Scripts\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```
Then:
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Method
1. Load the MNIST dataset and normalize pixel values.
2. Train a dense neural network with ten output classes.
3. Convert the drawing to grayscale, invert it, crop the digit, and center it in a 28×28 image.
4. Predict the digit and display the model's probability estimates.

## Limitations
The model can make mistakes, especially on handwriting unlike the MNIST examples. The confidence value is not a guarantee.
