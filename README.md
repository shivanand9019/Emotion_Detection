# Emotion & Stress Monitor

## Overview
This is a computer vision and deep learning project that monitors a subject's emotions in real-time and maps them to varying stress levels. It serves as an automated way to assess focus and stress states during monitored scenarios like online exams or high-intensity tasks.

The system captures your webcam feed using `opencv-python`, detects faces, and classifies the emotion of the captured face using a trained Convolutional Neural Network (such as ResNet50, MobileNetV2, EfficientNet, or a Custom CNN).

## Stress Level Mapping
The 5 standard detected emotions are mapped to the following stress indicators and color codes on-screen:
- **Angry & Sad**: 🔴 Stressed
- **Surprise**: 🟠 Elevated 
- **Happy**: 🔵 Low Stress
- **Neutral**: 🟢 Normal

## Project Structure
- `local_webcam_inference.py`: Main script handling the live OpenCV webcam feed, real-time face detection (using Haarcascades), and deep learning model predictions.
- `data_preprocessing.py`, `single_domain_preprocessing.py`: Modules for dataset restructuring, augmentation, and image preparations.
- `*_training.py`: Model definition and training pipelines for `custom_cnn`, `efficientnet`, `mobilenetv2`, and `resnet50`.
- `generate_metrics.py`: Analyzes and processes performance metrics (accuracy, loss) derived from training runs.
- `models/`: Directory meant for housing the trained Keras models (`.keras` format).
- `results/`: Directory where generated graphs and metrics are persisted.

*(Note: Pre-packaged datasets and trained heavy models are excluded from version control).*

## Dependencies
- Python 3.x
- NumPy
- OpenCV (`opencv-python`)
- TensorFlow / Keras

Install the dependencies:
```bash
pip install numpy opencv-python tensorflow
```

## Running the Application
1. Ensure your trained model is available in the `models/` folder (by default, `local_webcam_inference.py` attempts to load `models/resnet_model_1.keras`. Change the `MODEL_PATH` variable in the script if you're evaluating a different model).
2. Execute the application:
```bash
python local_webcam_inference.py
```
3. A window will spawn displaying the webcam feed overlaid with face bounding boxes, identified emotions, confidence percentages, and evaluated stress levels.
4. Press `q` to exit the application properly.

## Model Details
The scripts natively support altering the target image shapes before feeding into the predictor:
- Use `(224, 224)` images for **ResNet50**, **MobileNetV2**, and **EfficientNet** architectures.
- Use `(64, 64)` images if running on the base **Custom CNN** structure.
