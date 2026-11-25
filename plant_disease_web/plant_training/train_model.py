
import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------
# STEP 1: Project Paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR.parent / "plant_dataset"

MODEL_DIR = BASE_DIR.parent / "plant_disease_web" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# STEP 2: Image Parameters
# --------------------------------

IMAGE_SIZE = (128, 128)

BATCH_SIZE = 32

EPOCHS = 10

# --------------------------------
# STEP 3: Load Training Dataset
# --------------------------------

train_dataset = keras.utils.image_dataset_from_directory(

    DATASET_PATH,

    validation_split=0.2,

    subset="training",

    seed=123,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE

)

# --------------------------------
# STEP 4: Load Validation Dataset
# --------------------------------

validation_dataset = keras.utils.image_dataset_from_directory(

    DATASET_PATH,

    validation_split=0.2,

    subset="validation",

    seed=123,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE

)

# --------------------------------
# STEP 5: Get Class Names
# --------------------------------

class_names = train_dataset.class_names

print("Disease Categories:")

print(class_names)

NUM_CLASSES = len(class_names)

# Save class names

with open(MODEL_DIR / "class_names.json", "w") as file:

    json.dump(class_names, file)

# --------------------------------
# STEP 6: Optimize Dataset Loading
# --------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)

# --------------------------------
# STEP 7: Create CNN Model
# --------------------------------

model = keras.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # Normalize pixel values
    layers.Rescaling(1./255),

    # First CNN Layer
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Second CNN Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Third CNN Layer
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Flatten
    layers.Flatten(),

    # Dense Layer
    layers.Dense(
        128,
        activation="relu"
    ),
    #overfitting avoid
    layers.Dropout(0.3),

    # Output Layer
    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )

])

# --------------------------------
# STEP 8: Compile Model
# --------------------------------

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# --------------------------------
# STEP 9: Train Model
# --------------------------------

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS

)

# --------------------------------
# STEP 10: Save Model
# --------------------------------

model.save(
    MODEL_DIR / "plant_disease_model.keras"
)

print("CNN Training Completed!")

print("Model Saved Successfully!")
