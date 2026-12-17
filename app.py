
from flask import Flask, render_template, request
import os
import uuid
import numpy as np

from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Upload folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained EfficientNetB0 model
MODEL_PATH = os.path.join(BASE_DIR, "brain_tumor_model_v6.keras")
model = load_model(MODEL_PATH)

# Class names (must match training folder order)
class_names = ["glioma", "meningioma", "notumor", "pituitary"]

# Allowed image extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_image(img_path):

    # Load image
    img = image.load_img(img_path, target_size=(224, 224))

    # Convert image into array
    img_array = image.img_to_array(img)

    # EfficientNet preprocessing
    img_array = preprocess_input(img_array)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array, verbose=0)

    predicted_index = int(np.argmax(prediction))

    display_names = {
        "glioma": "Glioma Tumor",
        "meningioma": "Meningioma Tumor",
        "notumor": "No Tumor Detected",
        "pituitary": "Pituitary Tumor"
    }

    predicted_class = display_names[class_names[predicted_index]]

    descriptions = {
        "Glioma Tumor":
            "Gliomas are tumors that originate from glial cells in the brain. The AI model detected features that may indicate a glioma. Please consult a neurologist or radiologist for further evaluation.",

        "Meningioma Tumor":
            "Meningiomas arise from the membranes surrounding the brain and spinal cord. Further clinical assessment and imaging are recommended.",

        "Pituitary Tumor":
            "Pituitary tumors develop in the pituitary gland. Most are benign, but diagnosis and treatment decisions should always be made by a qualified medical professional.",

        "No Tumor Detected":
            "The AI model did not detect signs of a brain tumor in the uploaded MRI image. However, this result should not be considered a final medical diagnosis."
    }

    description = descriptions[predicted_class]

    confidence = float(prediction[0][predicted_index]) * 100

    probabilities = {}

    for i, class_name in enumerate(class_names):
        probabilities[class_name] = round(
            float(prediction[0][i]) * 100, 2
        )

    return predicted_class, confidence, probabilities, description


@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction=None,
        confidence=None,
        probabilities={},
        description=None,
        image_path=None
    )


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]

    if file.filename == "":
        return "No selected file", 400

    if not allowed_file(file.filename):
        return "Please upload a JPG, JPEG or PNG image.", 400

    # Create a safe, unique filename
    original_filename = secure_filename(file.filename)
    extension = original_filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{extension}"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    try:
        predicted_class, confidence, probabilities, description = (
            predict_image(filepath)
        )

        image_path = f"static/uploads/{filename}"

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=round(confidence, 2),
            probabilities=probabilities,
            description=description,
            image_path=image_path
        )

    except Exception as e:
        app.logger.exception("Prediction failed")
        return "Unable to process the uploaded image.", 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
