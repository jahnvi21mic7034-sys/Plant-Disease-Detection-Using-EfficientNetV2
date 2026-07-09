import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory

IMG_SIZE = (160,160)   # change only if your training used 224

valid_dir = r"C:\pd\PlantDisease_Subset\valid"

model = load_model("models/best_model.keras")

valid_ds = image_dataset_from_directory(
    valid_dir,
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=False
)

class_names = valid_ds.class_names

images, labels = next(iter(valid_ds))

pred = model.predict(images, verbose=0)

print("True class :", class_names[int(labels[0])])
print("Predicted  :", class_names[np.argmax(pred)])
print("Confidence :", np.max(pred))