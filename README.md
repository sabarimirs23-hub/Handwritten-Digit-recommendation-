# Handwritten Digit Recognizer — Class 12 CBSE AI Project

A Streamlit app where users draw a digit from 0 to 9 and a machine-learning model predicts it.

## Why this version is simpler to deploy
This version uses scikit-learn's built-in handwritten digits dataset and trains a small Random Forest model when the app starts. It does not need a separate `digit_model.keras` file or TensorFlow.

## SDG connection
**SDG 4 — Quality Education.** The app provides a hands-on demonstration of image classification and machine learning.

## Files
- `app.py` — complete Streamlit app, preprocessing, model training and prediction.
- `requirements.txt` — required libraries.

## Deploy on Streamlit Community Cloud
1. Upload `app.py` and `requirements.txt` to your GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**.
4. Select your repository, branch (`main`), and main file path `app.py`.
5. Deploy. The model trains from the built-in dataset on app startup.

## Run locally
Use Python 3.11:
```bash
python -m venv .venv
```
Windows:
```bat
.venv\\Scripts\\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```
Then:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Method
1. Load the built-in 8×8 digit dataset.
2. Split it into training and test samples.
3. Train a Random Forest classifier.
4. Invert, crop and resize the drawn digit to an 8×8 grayscale image.
5. Predict the digit and show an estimated class probability.

## Limitations
The dataset is small and uses 8×8 images. Predictions may be incorrect for unusual handwriting. Test accuracy on a held-out dataset is not a guarantee of accuracy on user drawings.
