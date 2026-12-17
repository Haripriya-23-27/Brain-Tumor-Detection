import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Image size and batch size
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load the trained model
model = tf.keras.models.load_model("brain_tumor_model_v4.keras")
print("\nLoaded model summary:\n")
model.summary()

# Prepare test dataset
test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_generator = test_datagen.flow_from_directory(
    "dataset/Testing",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


# Evaluate the model
loss, accuracy = model.evaluate(test_generator)

print("\n==============================")
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy*100:.2f}%")
print("==============================")

# Predictions
predictions = model.predict(test_generator)
predicted_classes = np.argmax(predictions, axis=1)

true_classes = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# Classification Report
print("\nClassification Report:\n")
print(classification_report(
    true_classes,
    predicted_classes,
    target_names=class_labels
))

# Confusion Matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(true_classes, predicted_classes))