from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory

# =====================================================
# FLASK APP
# =====================================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# SETTINGS
# =====================================================

IMG_SIZE = (160, 160)

train_dir = r"C:\pd\PlantDisease_Subset\train"

# =====================================================
# LOAD CLASS NAMES
# =====================================================

train_ds = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=False
)

class_names = train_ds.class_names

print("Class names loaded successfully!")

# =====================================================
# LOAD MODEL
# =====================================================

model = load_model("models/best_model.keras")

print("Model loaded successfully!")

# =====================================================
# HOME PAGE
# =====================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    filename = None

    if request.method == "POST":

        file = request.files["image"]

        if file:

            filename = file.filename

            filepath = os.path.join(
                UPLOAD_FOLDER,
                filename
            )

            file.save(filepath)

            # Read image
            img = tf.io.read_file(filepath)

            img = tf.image.decode_image(
                img,
                channels=3,
                expand_animations=False
            )

            img = tf.image.resize(
                img,
                IMG_SIZE
            )

            img = tf.cast(
                img,
                tf.float32
            )

            img = tf.expand_dims(
                img,
                axis=0
            )

            # Prediction
            pred = model.predict(
                img,
                verbose=0
            )

            idx = np.argmax(pred)

            prediction = class_names[idx]

            confidence = float(
                pred[0][idx] * 100
            )

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        filename=filename
    )

# =====================================================
# RUN APP
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)