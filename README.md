# Handwritten Digit Recognizer (Class 12 CBSE AI Project)

A Streamlit web application that recognizes handwritten digits from 0 to 9 using a neural network trained on the MNIST dataset.

## SDG connection

**SDG 4 — Quality Education.** This project demonstrates how AI can be used as an educational tool to explore pattern recognition and machine learning. It is a learning demonstration, not an official educational assessment system.

## Features

- Draw a digit on an on-screen canvas.
- Predict a digit from 0 to 9.
- Display the top prediction's confidence and probabilities for all digits.
- Clear the canvas and try another digit.

## Files

- `app.py` — Streamlit application and image preprocessing.
- `train_model.py` — trains and saves the neural network.
- `requirements.txt` — Python dependencies.
- `digit_model.keras` — generated trained model file (created by running the training script).

## Run locally

Use Python 3.11 for compatibility with the pinned TensorFlow version.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies and train the model:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
```

Start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## GitHub and Streamlit Community Cloud

1. Create a GitHub repository named `handwritten-digit-recognizer`.
2. Add `app.py`, `train_model.py`, `requirements.txt`, `README.md`, and `.gitignore`.
3. Run `python train_model.py` locally. This creates `digit_model.keras`.
4. Upload `digit_model.keras` to the repository too. It is required by the deployed app.
5. Open Streamlit Community Cloud at https://share.streamlit.io/ and sign in with GitHub.
6. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
7. In the app's advanced settings, choose Python 3.11 if the option is shown, then deploy.
8. Wait for the build to finish and open the app URL.

Do not upload your virtual environment or private credentials. If deployment fails, inspect the build logs and check that all required files, including `digit_model.keras`, are in the repository root.

## Methodology

1. Load the MNIST training and test sets.
2. Normalize pixel values to the range 0–1.
3. Train a dense neural network to classify ten digit classes.
4. Convert the drawing to grayscale, invert it to match MNIST's dark background, crop the ink, resize and center it on a 28×28 image.
5. Ask the trained model for class probabilities and show the highest-probability digit.

## Limitations

The model can make incorrect predictions. It was trained on MNIST examples and may not handle every writing style, very thick strokes, or unusual drawing positions. Its confidence value is not a guarantee of correctness.

## Responsible use

Use the app for learning and demonstration. Do not treat its output as proof of a person's identity, ability, or academic performance.

## Suggested project record sections

Abstract, introduction, problem statement, objectives, SDG 4 connection, tools and technologies, dataset, methodology, source code, testing, screenshots, limitations, conclusion, future scope, bibliography, and viva questions.
