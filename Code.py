import os
import csv
import random
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image, ImageDraw

MODEL_FILE, LOG_FILE = "digit_model.keras", "prediction_log.csv"
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp")
EPOCHS = 5
data = {}                                  # x_train, y_train, x_test, y_test
state = {"model": None, "name": "", "acc": 0.0}


# ------------------------------------------------------------ HELPERS
def get_int(prompt, low, high):
    """Ask until the user enters a whole number between low and high."""
    while True:
        try:
            n = int(input(prompt))
            if low <= n <= high:
                return n
            print(f"Enter a value between {low} and {high}.")
        except ValueError:
            print("Please enter a valid number.")


def show(rows, headers):
    """Print rows as a neat table."""
    if not rows:
        print("\n  No records found.")
        return
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "+" + "+".join("-" * (n + 2) for n in w) + "+"
    print(line)
    print("|" + "|".join(f" {str(h).upper():<{n}} " for h, n in zip(headers, w)) + "|")
    print(line)
    for r in rows:
        print("|" + "|".join(f" {str(v):<{n}} " for v, n in zip(r, w)) + "|")
    print(line)


# ------------------------------------------------------------ DATA AND MODELS
def load_data():
    """Load MNIST and scale the pixel values from 0-255 to 0-1."""
    print("Loading MNIST dataset ...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    data.update(x_train=x_train.astype("float32") / 255.0, y_train=y_train,
                x_test=x_test.astype("float32") / 255.0, y_test=y_test)
    print(f"Training images: {x_train.shape}   Test images: {x_test.shape}")


def build_model(kind):
    """Build an ANN (784-128-10) or a small CNN."""
    if kind == "ANN":
        start = [layers.Input(shape=(28, 28)), layers.Flatten(),
                 layers.Dense(128, activation="relu")]
    else:
        start = [layers.Input(shape=(28, 28, 1)),
                 layers.Conv2D(32, (3, 3), activation="relu"), layers.MaxPooling2D((2, 2)),
                 layers.Conv2D(64, (3, 3), activation="relu"), layers.MaxPooling2D((2, 2)),
                 layers.Flatten(), layers.Dropout(0.3), layers.Dense(64, activation="relu")]
    model = models.Sequential(start + [layers.Dense(10, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def shape_for(model, x):
    """Reshape images as the model expects: ANN (n,28,28), CNN (n,28,28,1)."""
    try:
        rank = len(model.input_shape)
    except Exception:                      # some Keras versions
        rank = len(model.inputs[0].shape)
    return x.reshape(-1, 28, 28, 1) if rank == 4 else x.reshape(-1, 28, 28)


def test_accuracy():
    """Accuracy of the current model on the 10,000 test images."""
    model = state["model"]
    return model.evaluate(shape_for(model, data["x_test"]), data["y_test"], verbose=0)[1]


def train_model(kind):
    """Train an 'ANN' or a 'CNN' and make it the current model."""
    model = build_model(kind)
    print(f"\nTraining the {kind} for {EPOCHS} epochs ...")
    model.fit(shape_for(model, data["x_train"]), data["y_train"], epochs=EPOCHS,
              validation_split=0.1, verbose=2)
    state["model"], state["name"] = model, kind
    state["acc"] = test_accuracy()
    print(f"\nTest accuracy: {state['acc'] * 100:.2f} %")


def save_model():
    """Save the current model to a file."""
    state["model"].save(MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")


def load_saved_model():
    """Load the saved model; return True if it worked."""
    if not os.path.exists(MODEL_FILE):
        print("No saved model found. Train and save a model first.")
        return False
    try:
        state["model"], state["name"] = models.load_model(MODEL_FILE), "Saved model"
        state["acc"] = test_accuracy()
    except Exception:
        print("The saved model could not be loaded.")
        return False
    print(f"Model loaded. Test accuracy: {state['acc'] * 100:.2f} %")
    return True


# ------------------------------------------------------------ PREPROCESSING
def prepare_image(source):
    """Convert a file name or a PIL image into the 28 x 28 MNIST format:
    grayscale, white digit on black, remove shadows, crop, shrink, centre."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    arr = np.array(img.convert("L"), dtype="float32")
    if arr.mean() > 127:                   # dark digit on light paper
        arr = 255 - arr                    # MNIST has a white digit on black
    low, high = arr.min(), arr.max()
    if high - low < 40:                    # almost one colour: nothing written
        raise ValueError("The image is blank.")
    arr = (arr - low) / (high - low) * 255          # stretch contrast to 0-255
    arr[arr < 80] = 0                      # remove paper shadows and noise
    ys, xs = np.where(arr > 0)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]     # crop to the digit
    scale = 20.0 / max(arr.shape)          # longest side becomes 20 pixels
    h, w = max(1, round(arr.shape[0] * scale)), max(1, round(arr.shape[1] * scale))
    small = Image.fromarray(arr.astype("uint8")).resize((w, h))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(small, ((28 - w) // 2, (28 - h) // 2))
    return (np.array(canvas, dtype="float32") / 255.0).reshape(1, 28, 28)


# ------------------------------------------------------------ PREDICTION
def predict(arr):
    """Return the predicted digit, its confidence in % and the three best digits."""
    model = state["model"]
    probs = model.predict(shape_for(model, arr), verbose=0)[0]
    digit = int(np.argmax(probs))
    best = ",  ".join(f"{int(d)} ({probs[d] * 100:.2f} %)"
                      for d in np.argsort(probs)[::-1][:3])
    return digit, float(probs[digit] * 100), best


def predict_random():
    """Predict a random test image and compare it with the true label."""
    i = random.randrange(len(data["x_test"]))
    digit, conf, best = predict(data["x_test"][i].reshape(1, 28, 28))
    true = int(data["y_test"][i])
    print(f"\nImage no. {i} from the test set")
    print(f"True digit      : {true}")
    print(f"Predicted digit : {digit}")
    print(f"Confidence      : {conf:.2f} %")
    print("Result          :", "CORRECT" if digit == true else "WRONG")
    log_prediction(f"test image {i}", digit, conf)
    plt.imshow(data["x_test"][i], cmap="gray")
    plt.title(f"True: {true}   Predicted: {digit}")
    plt.axis("off")
    plt.show()


def predict_file():
    """Predict the digit written in a picture file."""
    path = input("Enter image file name: ").strip()
    try:
        digit, conf, best = predict(prepare_image(path))
    except FileNotFoundError:
        print("File not found. Check the name and try again.")
    except ValueError as err:
        print(err)
    except OSError:
        print("This file is not a valid image.")
    else:
        print(f"Predicted digit : {digit}")
        print(f"Confidence      : {conf:.2f} %")
        print(f"Top 3           : {best}")
        log_prediction(os.path.basename(path), digit, conf)


def predict_folder():
    """Predict every picture in a folder and show the results in a table."""
    folder = input("Enter folder name: ").strip()
    if not os.path.isdir(folder):
        print("Folder not found.")
        return
    rows = []
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(IMAGE_TYPES):
            try:
                digit, conf, best = predict(prepare_image(os.path.join(folder, f)))
                rows.append((f, digit, f"{conf:.2f} %"))
                log_prediction(f, digit, conf)
            except (OSError, ValueError):
                rows.append((f, "-", "unreadable"))
    show(rows, ["File", "Digit", "Confidence"])


def drawing_pad():
    """Open a window where the user draws a digit with the mouse."""
    import tkinter as tk
    img = Image.new("L", (280, 280), 0)               # white strokes on black
    pen = ImageDraw.Draw(img)
    root = tk.Tk()
    root.title("Draw a digit")
    canvas = tk.Canvas(root, width=280, height=280, bg="black")
    canvas.pack()
    result = tk.StringVar(value="Draw a digit, then press Predict")
    tk.Label(root, textvariable=result, font=("Arial", 12)).pack(pady=4)

    def paint(e):
        canvas.create_oval(e.x - 10, e.y - 10, e.x + 10, e.y + 10, fill="white", outline="white")
        pen.ellipse([e.x - 10, e.y - 10, e.x + 10, e.y + 10], fill=255)

    def clear():
        canvas.delete("all")
        pen.rectangle([0, 0, 280, 280], fill=0)
        result.set("Draw a digit, then press Predict")

    def do_predict():
        try:
            digit, conf, best = predict(prepare_image(img))
        except ValueError:
            result.set("Please draw a digit first.")
            return
        result.set(f"Prediction: {digit}   ({conf:.1f} %)")
        log_prediction("drawing pad", digit, conf)

    canvas.bind("<B1-Motion>", paint)
    canvas.bind("<Button-1>", paint)
    row = tk.Frame(root)
    row.pack(pady=4)
    for text, cmd in (("Predict", do_predict), ("Clear", clear), ("Close", root.destroy)):
        tk.Button(row, text=text, width=10, command=cmd).pack(side="left")
    root.mainloop()


def open_pad():
    """Open the drawing pad; say so if this computer cannot show a window."""
    try:
        drawing_pad()
    except Exception:
        print("The drawing pad could not be opened on this computer.")


# ------------------------------------------------------------ PREDICTION LOG
def log_prediction(source, digit, conf):
    """Add one line to the CSV log file (the file is created if needed)."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "source", "digit", "confidence"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source, digit,
                         f"{conf:.2f}"])


def view_log():
    """Show the last ten predictions."""
    if not os.path.exists(LOG_FILE):
        print("\n  The log is empty.")
        return
    with open(LOG_FILE, newline="") as f:
        rows = list(csv.reader(f))[1:][-10:]
    show([(t, s, d, c + " %") for t, s, d, c in rows],
         ["Time", "Source", "Digit", "Confidence"])


# ------------------------------------------------------------ EVALUATION
def confusion_matrix():
    """10 x 10 table: rows = true digit, columns = predicted digit."""
    model = state["model"]
    preds = np.argmax(model.predict(shape_for(model, data["x_test"]), verbose=0), axis=1)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(data["y_test"], preds):
        cm[t][p] += 1
    return cm


def show_accuracy():
    """Print the accuracy of the current model."""
    print(f"\nModel         : {state['name']}")
    print(f"Test accuracy : {state['acc'] * 100:.2f} %")


def show_matrix():
    """Print the confusion matrix."""
    cm = confusion_matrix()
    print("\nConfusion matrix (rows = true digit, columns = predicted digit)")
    print("      " + "".join(f"{j:6d}" for j in range(10)))
    for i in range(10):
        print(f"{i:4d}  " + "".join(f"{cm[i][j]:6d}" for j in range(10)))


def show_report():
    """Print precision, recall and F1 score of every digit."""
    cm = confusion_matrix()
    print("\nDigit  Precision  Recall  F1-score  Support")
    ps, rs, fs = [], [], []
    for d in range(10):
        tp, col, row = cm[d][d], cm[:, d].sum(), cm[d, :].sum()
        p, r = (tp / col if col else 0), (tp / row if row else 0)
        f = 2 * p * r / (p + r) if p + r else 0
        ps.append(p)
        rs.append(r)
        fs.append(f)
        print(f"{d:^5}  {p:9.3f}  {r:6.3f}  {f:8.3f}  {row:7d}")
    print(f"\nMacro average : precision {np.mean(ps):.3f}, recall {np.mean(rs):.3f}, "
          f"F1 {np.mean(fs):.3f}")


# ------------------------------------------------------------ MENUS
def run_menu(title, options):
    """Run a sub-menu of (text, function) options; the last choice is Back."""
    while True:
        print("\n" + "=" * 44 + f"\n   {title}\n" + "=" * 44)
        for k, (text, _) in enumerate(options, 1):
            print(f"{k}. {text}")
        print(f"{len(options) + 1}. Back")
        ch = get_int("Choice: ", 1, len(options) + 1)
        if ch == len(options) + 1:
            return
        options[ch - 1][1]()


def main():
    """Load the data, prepare a model and run the main menu."""
    load_data()
    loaded = False
    if os.path.exists(MODEL_FILE) and \
            input("A saved model was found. Load it (y/n)? ").lower() == "y":
        loaded = load_saved_model()
    if not loaded:
        train_model("ANN")
    while True:
        print("\n" + "=" * 44 + "\n   HANDWRITTEN DIGIT RECOGNIZER\n" + "=" * 44)
        print(f"Model: {state['name']}  |  Test accuracy: {state['acc'] * 100:.2f} %")
        print("1. Predict a digit\n2. Evaluate the model\n3. Prediction log\n"
              "4. Model (train / save / load)\n5. Exit")
        ch = get_int("Choice: ", 1, 5)
        if ch == 1:
            run_menu("PREDICT MENU", [("Random test image", predict_random),
                                      ("Image file", predict_file),
                                      ("Folder of images", predict_folder),
                                      ("Drawing pad", open_pad)])
        elif ch == 2:
            run_menu("EVALUATION MENU", [("Accuracy", show_accuracy),
                                         ("Confusion matrix", show_matrix),
                                         ("Precision / recall / F1", show_report)])
        elif ch == 3:
            view_log()
        elif ch == 4:
            run_menu("MODEL MENU", [("Train ANN", lambda: train_model("ANN")),
                                    ("Train CNN", lambda: train_model("CNN")),
                                    ("Save model", save_model),
                                    ("Load saved model", load_saved_model)])
        else:
            print("Thank you. Goodbye!")
            break


if __name__ == "__main__":
    main()
