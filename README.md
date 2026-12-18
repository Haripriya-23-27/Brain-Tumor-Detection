# Brain Tumor Detection System – NeuroVision AI

## Project Overview

NeuroVision AI is an AI-powered web application that analyzes brain MRI images and predicts one of four categories using a deep learning model.

The application allows users to upload an MRI image and view:
- Predicted category
- Prediction confidence score
- Probability distribution across four classes
- Description of the predicted category

This project was developed for educational purposes.

## Features

- Upload brain MRI images in JPG, JPEG, and PNG formats
- AI-based image classification
- Prediction confidence display
- Class probability distribution
- Responsive Flask web interface
- TensorFlow Lite inference for lightweight deployment
- Cloud deployment using Render

## Tumor Classes

The model classifies MRI images into four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## Technologies Used

- Python 3.11
- TensorFlow and Keras
- EfficientNetB0
- TensorFlow Lite / LiteRT
- Flask
- NumPy
- Pillow
- HTML5
- CSS3
- Gunicorn
- Git and GitHub
- Render

## Model Information

- Architecture: EfficientNetB0
- Learning approach: Transfer Learning
- Input image size: 224 × 224 pixels
- Input channels: RGB (3)
- Number of output classes: 4
- Model used for deployment: brain_tumor_model_v6.tflite

The original trained Keras model was converted into TensorFlow Lite format to reduce model size and memory requirements during deployment.

## Dataset

The test dataset contains 1,600 brain MRI images distributed equally across four categories.

| Category | Test Images |
|---|---:|
| Glioma | 400 |
| Meningioma | 400 |
| No Tumor | 400 |
| Pituitary | 400 |
| **Total** | **1,600** |

## Model Evaluation

The original v6 Keras model was evaluated using all 1,600 test images.

| Metric | Result |
|---|---:|
| Test Accuracy | 86.62% |
| Test Loss | 0.4849 |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Glioma | 0.93 | 0.70 | 0.80 |
| Meningioma | 0.81 | 0.78 | 0.80 |
| No Tumor | 0.87 | 0.99 | 0.92 |
| Pituitary | 0.87 | 0.99 | 0.93 |

### Confusion Matrix

Class order: Glioma, Meningioma, No Tumor, Pituitary.

| Actual / Predicted | Glioma | Meningioma | No Tumor | Pituitary |
|---|---:|---:|---:|---:|
| Glioma | 282 | 68 | 40 | 10 |
| Meningioma | 17 | 313 | 21 | 49 |
| No Tumor | 2 | 2 | 396 | 0 |
| Pituitary | 1 | 4 | 0 | 395 |

Note: Glioma has a lower recall of 70%, which indicates that some glioma images were classified into other categories. This is an important limitation of the current model.

These evaluation results refer to the original v6 Keras model, not a separate full-dataset evaluation of the deployed TensorFlow Lite model.

## Project Workflow

1. Collect and organize brain MRI images.
2. Preprocess images to 224 × 224 RGB format.
3. Train the EfficientNetB0 transfer learning model.
4. Evaluate the trained model.
5. Convert the trained model into TensorFlow Lite format.
6. Build the Flask web application.
7. Accept MRI image uploads.
8. Process the uploaded image and run model inference.
9. Display the predicted category and confidence.
10. Deploy the application on Render.

## Live Deployment

The application is deployed using Render.

**Live Website:** https://brain-tumor-detection-eb8w.onrender.com

**GitHub Repository:** https://github.com/Haripriya-23-27/Brain-Tumor-Detection

Note: The free Render instance may take some time to respond after a period of inactivity.

---


## Project Structure

```text
Brain_Tumor_Project/
│
├── app.py
├── train.py
├── evaluate.py
├── requirements.txt
├── Procfile
├── README.md
├── .python-version
│
├── brain_tumor_model_v6.tflite
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   ├── images/
│   └── uploads/
│
├── screenshots/
│
├── accuracy_graph.png
└── loss_graph.png