
import tensorflow as tf
import numpy as np
import json
import base64

from pathlib import Path
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from django.shortcuts import render


# --------------------------------
# STEP 1: Project Paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "plant_disease_web" / "models"

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"

CLASS_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (128, 128)


# --------------------------------
# STEP 2: Load CNN Model
# --------------------------------

model = None
class_names = None


def load_cnn_model():

    global model, class_names

    if model is None:

        print("Loading CNN Model...")

        print("Model Path:", MODEL_PATH)

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        if not CLASS_PATH.exists():
            raise FileNotFoundError(
                f"Class names file not found: {CLASS_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        with open(CLASS_PATH, "r") as file:
            class_names = json.load(file)

        print("CNN Model Loaded Successfully")

        print("Classes:", class_names)

        if model.output_shape[-1] != len(class_names):
            raise ValueError(
                "Model output count does not match class names."
            )

    return model, class_names


# --------------------------------
# STEP 3: Process Uploaded Image
# --------------------------------

def process_image(uploaded_file):

    print("Processing Uploaded Image")

    print("File Name:", uploaded_file.name)

    print("File Size:", uploaded_file.size)

    if uploaded_file.size == 0:
        raise ValueError("Uploaded image is empty.")

    if uploaded_file.size > 5 * 1024 * 1024:
        raise ValueError("Image must be smaller than 5 MB.")

    # Read uploaded image
    image_bytes = uploaded_file.read()

    # Open image using Pillow
    image = Image.open(BytesIO(image_bytes))

    # Load image data
    image.load()

    print("Image Format:", image.format)

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert to NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    print("Image Shape:", image_array.shape)

    return image, image_array


# --------------------------------
# STEP 4: Predict Disease
# --------------------------------

def predict_disease(image_array):

    cnn_model, labels = load_cnn_model()

    print("Starting Prediction...")

    prediction = cnn_model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(prediction))

    disease = labels[predicted_index]

    confidence = float(
        prediction[predicted_index] * 100
    )

    print("Prediction:", disease)

    print("Confidence:", confidence)

    return disease, confidence


# --------------------------------
# STEP 5: Django Home View
# --------------------------------

def home(request):

    context = {}

    if request.method == "POST":

        uploaded_file = request.FILES.get("image")

        if not uploaded_file:

            context["error"] = "Please select an image."

            return render(
                request,
                "classifier/index.html",
                context
            )

        # IMAGE PROCESSING
        try:

            image, image_array = process_image(
                uploaded_file
            )

        except (UnidentifiedImageError, OSError) as e:

            print("IMAGE PROCESSING ERROR:", repr(e))

            context["error"] = (
                "Cannot read this image. "
                "Please try another JPG or PNG image."
            )

            return render(
                request,
                "classifier/index.html",
                context
            )

        except ValueError as e:

            context["error"] = str(e)

            return render(
                request,
                "classifier/index.html",
                context
            )

        # CNN PREDICTION
        try:

            disease, confidence = predict_disease(
                image_array
            )

        except Exception as e:

            print("CNN MODEL ERROR:", repr(e))

            context["error"] = (
                "CNN prediction failed: " + str(e)
            )

            return render(
                request,
                "classifier/index.html",
                context
            )

        # IMAGE PREVIEW
        preview = BytesIO()

        image.save(
            preview,
            format="JPEG"
        )

        image_data = base64.b64encode(
            preview.getvalue()
        ).decode("utf-8")

        # Format result
        display_name = (
            disease.replace("___", " - ")
            .replace("_", " ")
        )

        context = {

            "result": display_name,

            "confidence": round(confidence, 2),

            "image_data": image_data

        }

    return render(
        request,
        "classifier/index.html",
        context
    )
