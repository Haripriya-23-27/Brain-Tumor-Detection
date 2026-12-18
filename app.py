
from flask import Flask, render_template, request
import os
import uuid
import numpy as np

from PIL import Image
from werkzeug.utils import secure_filename
from ai_edge_litert.interpreter import Interpreter

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load TensorFlow Lite model
MODEL_PATH = os.path.join(
    BASE_DIR, "brain_tumor_model_v6.tflite"
)

interpreter = Interpreter(
    model_path=MODEL_PATH,
    num_threads=1
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_image(img_path):

    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224), resample=Image.Resampling.NEAREST)

    img_array = np.asarray(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    # EfficientNet preprocessing
    # Preserve the preprocessing used during model testing.

    input_data = img_array.astype(input_details["dtype"])

    if input_details["dtype"] in (np.int8, np.uint8):
        scale, zero_point = input_details["quantization"]
        input_data = np.round(
            img_array / scale + zero_point
        ).astype(input_details["dtype"])

    interpreter.set_tensor(
        input_details["index"], input_data
    )
    interpreter.invoke()

    prediction = interpreter.get_tensor(
        output_details["index"]
    )[0]

    if output_details["dtype"] in (np.int8, np.uint8):
        scale, zero_point = output_details["quantization"]
        prediction = (
            prediction.astype(np.float32) - zero_point
        ) * scale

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

    confidence = float(prediction[predicted_index]) * 100

    probabilities = {}

    for i, class_name in enumerate(class_names):
        probabilities[class_name] = round(
            float(prediction[i]) * 100, 2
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

    original_filename = secure_filename(file.filename)
    extension = original_filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{extension}"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"], filename
    )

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

    except Exception:
        app.logger.exception("Prediction failed")
        return "Unable to process the uploaded image.", 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
