import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory

# =====================================================
# SETTINGS
# =====================================================

IMG_SIZE = (160, 160)

train_dir = r"C:\pd\PlantDisease_Subset\train"

# =====================================================
# LOAD CLASS NAMES
# =====================================================

print("Loading class names...")

train_ds = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=False
)

class_names = train_ds.class_names

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading trained model...")

model = load_model("models/best_model.keras")

print("Model loaded successfully!")

# =====================================================
# IMAGE PATH
# =====================================================

img_path = input("\nEnter image path: ").strip().strip('"')

# =====================================================
# LOAD IMAGE
# =====================================================

img = tf.io.read_file(img_path)
img = tf.image.decode_image(img, channels=3, expand_animations=False)
img = tf.image.resize(img, IMG_SIZE)
img = tf.cast(img, tf.float32)

img = tf.expand_dims(img, axis=0)

# =====================================================
# PREDICTION
# =====================================================

prediction = model.predict(img, verbose=0)

predicted_index = np.argmax(prediction[0])

confidence = prediction[0][predicted_index]

print("\n======================================")
print("Prediction Result")
print("======================================")
print("Predicted Disease :", class_names[predicted_index])
print(f"Confidence        : {confidence*100:.2f}%")

print("\nTop 5 Predictions:\n")

top5 = np.argsort(prediction[0])[-5:][::-1]

for i in top5:
    print(f"{class_names[i]:50s} {prediction[0][i]*100:.2f}%")