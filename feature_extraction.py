import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.models import Model
from tensorflow.keras.utils import image_dataset_from_directory

# =====================================================
# SETTINGS
# =====================================================

IMG_SIZE = (160,160)
BATCH_SIZE = 16

train_dir = r"C:\pd\PlantDisease_Subset\train"
valid_dir = r"C:\pd\PlantDisease_Subset\valid"

FEATURE_DIR = "features"

os.makedirs(FEATURE_DIR, exist_ok=True)

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

print("="*60)
print("Loading Best EfficientNet Model")

print("="*60)

model = load_model("models/best_model.keras")

print("Model Loaded Successfully!")

# =====================================================
# BUILD FEATURE EXTRACTOR
# =====================================================
# =====================================================
# BUILD FEATURE EXTRACTOR
# =====================================================

# Get EfficientNet backbone
backbone = model.get_layer("efficientnetv2-b0")

# Build feature extractor from the backbone output
feature_extractor = tf.keras.Sequential([
    model.get_layer("sequential"),
    backbone,
    tf.keras.layers.GlobalAveragePooling2D()
])

print("Feature Extractor Ready!")

# ===============================================
# LOAD DATA 
# ===============================================

train_ds = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

valid_ds = image_dataset_from_directory(
    valid_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =====================================================
# EXTRACT FEATURES
# =====================================================

print("\nExtracting Training Features...")

X_train = feature_extractor.predict(train_ds, verbose=1)

y_train = np.concatenate(
    [labels.numpy() for _, labels in train_ds]
)

print("\nExtracting Validation Features...")

X_valid = feature_extractor.predict(valid_ds, verbose=1)

y_valid = np.concatenate(
    [labels.numpy() for _, labels in valid_ds]
)

# =====================================================
# RESHAPE FEATURES
# =====================================================

X_train = X_train.reshape(X_train.shape[0], -1)
X_valid = X_valid.reshape(X_valid.shape[0], -1)

print("Training Shape :", X_train.shape)
print("Validation Shape :", X_valid.shape)

# =====================================================
# SAVE FEATURES
# =====================================================

np.save(os.path.join(FEATURE_DIR,"X_train.npy"),X_train)
np.save(os.path.join(FEATURE_DIR,"y_train.npy"),y_train)

np.save(os.path.join(FEATURE_DIR,"X_valid.npy"),X_valid)
np.save(os.path.join(FEATURE_DIR,"y_valid.npy"),y_valid)

print("\nFeature Extraction Completed Successfully!")  