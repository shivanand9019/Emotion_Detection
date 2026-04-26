import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# performance metrics generator
# 1. update this to whatever model you want to evaluate
MODEL_PATH = 'models/efficientnet_model.keras' 
VALID_DIR = 'data_ck_kdef/validation'

# 2. important: efficientnet and resnet use 224x224. custom cnn uses 64x64.
IMG_SIZE = (224, 224) 
BATCH_SIZE = 32
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']

print(f"Loading Model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

print(f"Loading Validation Data from: {VALID_DIR}")
# shuffle must be false otherwise the true labels won't match the predictions sequentially
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    class_names=CLASSES,
    label_mode='categorical'
)

# extract truth and generate predictions
print("Calculating predictions... this will take a moment.")
y_true = []
y_pred_probs = []

for images, labels in validation_dataset:
    # append the integer class indices instead of one-hot arrays
    y_true.extend(np.argmax(labels.numpy(), axis=1)) 
    
    # predict directly
    preds = model.predict(images, verbose=0)
    y_pred_probs.extend(preds)

y_pred = np.argmax(y_pred_probs, axis=1)

# metric 1: classification report (precision, recall, f1)
print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
report = classification_report(y_true, y_pred, target_names=CLASSES)
print(report)

# metric 2: confusion matrix
print("\nGenerating Confusion Matrix Plot...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASSES, 
            yticklabels=CLASSES)
plt.title(f'Confusion Matrix: {os.path.basename(MODEL_PATH)}')
plt.ylabel('True Emotion')
plt.xlabel('Predicted Emotion')
plt.tight_layout()

# save the plot securely to your folder
plot_filename = f"confusion_matrix_{os.path.basename(MODEL_PATH).replace('.keras', '')}.png"
plt.savefig(plot_filename, dpi=300)
print(f"SUCCESS! Confusion matrix saved as: {plot_filename}")
plt.show()
