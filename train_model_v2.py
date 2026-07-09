import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.utils import image_dataset_from_directory
import os

# =====================================================
# SETTINGS
# =====================================================

IMG_SIZE = (160, 160)
BATCH_SIZE = 16
NUM_CLASSES = 38

train_dir = r"C:\pd\PlantDisease_Subset\train"

valid_dir = r"C:\pd\PlantDisease_Subset\valid"

os.makedirs("models", exist_ok=True)

# =====================================================
# LOAD DATASETS
# =====================================================

print("Loading training dataset...")

train_ds = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("\nLoading validation dataset...")

valid_ds = image_dataset_from_directory(
    valid_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names

print("\nNumber of classes:", len(class_names))
print("First class:", class_names[0])
print("Last class:", class_names[-1])

# =====================================================
# PERFORMANCE
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .cache()
    .prefetch(AUTOTUNE)
)

valid_ds = (
    valid_ds
    .cache()
    .prefetch(AUTOTUNE)
)

# =====================================================
# DATA AUGMENTATION
# =====================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.10)
])

print("\nDataset loaded successfully!")

# =====================================================
# BUILD MODEL
# =====================================================

base_model = EfficientNetV2B0(
    include_top=False,
    weights="imagenet",
    input_shape=(160,160,3)
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(160,160,3))

x = data_augmentation(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.BatchNormalization()(x)

x = layers.Dense(512, activation="relu")(x)

x = layers.Dropout(0.5)(x)

x = layers.Dense(256, activation="relu")(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

print("\nModel created successfully!")

# =====================================================
# COMPILE MODEL
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# CALLBACKS
# =====================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="models/best_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=4,
    min_lr=1e-7,
    verbose=1
)

print("\nCallbacks Created Successfully!")

# =====================================================
# PHASE 1 TRAINING
# =====================================================

print("\nStarting Phase 1 Training...\n")

history_phase1 = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=50,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]
)

# =====================================================
# SAVE MODEL
# =====================================================

model.save("models/phase1_model.keras")

print("\nPhase 1 Model Saved Successfully!")

# =====================================================
# TRAINING GRAPHS
# =====================================================

import matplotlib.pyplot as plt

os.makedirs("graphs", exist_ok=True)

# Accuracy
plt.figure(figsize=(8,5))
plt.plot(history_phase1.history['accuracy'], label='Training Accuracy')
plt.plot(history_phase1.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("graphs/accuracy.png")
plt.close()

# Loss
plt.figure(figsize=(8,5))
plt.plot(history_phase1.history['loss'], label='Training Loss')
plt.plot(history_phase1.history['val_loss'], label='Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("graphs/loss.png")
plt.close()

print("\nGraphs Saved Successfully!")