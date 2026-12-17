import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained model
model = load_model("brain_tumor_model_v4.keras")

# Class labels
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

def predict_image(img_path):
    # Load image
    img = image.load_img(img_path, target_size=(224, 224))

    # Convert image to array
    img_array = image.img_to_array(img)

    # MobileNetV2 preprocessing
    img_array = preprocess_input(img_array)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array, verbose=0)

    print("\nPrediction probabilities:")
    for i, prob in enumerate(prediction[0]):
        print(f"{class_names[i]} : {prob * 100:.2f}%")

    predicted_index = np.argmax(prediction)
    confidence = prediction[0][predicted_index] * 100

    print(f"\nFinal Prediction : {class_names[predicted_index]}")
    print(f"Confidence       : {confidence:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    predict_image(sys.argv[1])