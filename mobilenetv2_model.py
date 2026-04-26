import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os

# 1. setup & configuration
# important: before running this on colab, organize all your datasets
# (fer2013, ck+, kdef) into a single folder structure like this:
# dataset/
# ├── train/
# │   ├── angry/
# │   ├── happy/
# │   ├── neutral/
# │   ├── sad/
# │   └── surprise/
# └── validation/
# ├── angry/
# ...
# (fear and disgust images should be left out or deleted)

TRAIN_DIR = 'dataset_balanced/train'
VALID_DIR = 'dataset_balanced/validation'

BATCH_SIZE = 32
IMG_SIZE = (224, 224) # mobilenetv2 optimal size
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(CLASSES)

# 2. data preparation (with augmentation)
# by explicitly setting class_names, tensorflow will automatically ignore
# 'fear' and 'disgust' folders even if they still exist in the directory.
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    class_names=CLASSES,
    label_mode='categorical'
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    class_names=CLASSES,
    label_mode='categorical'
)

# configure datasets for performance
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# data augmentation layer (runs on gpu during training)
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal'),
  tf.keras.layers.RandomRotation(0.1),
  tf.keras.layers.RandomZoom(0.1),
])

# 3. model architecture
# preprocessing layer specific to mobilenetv2 (scales pixels to -1 to 1)
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

# load pre-trained mobilenetv2 (excluding the top classification layer)
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), 
                         include_top=False, 
                         weights='imagenet')

# freeze the base model layers
base_model.trainable = False

# build the final model
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x) # dropout to prevent overfitting
outputs = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs, outputs)

# compile model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 4. training with callbacks
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
    ModelCheckpoint('emotion_stress_model.h5', monitor='val_accuracy', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
]

print("\nStarting Phase 1 Training (Frozen Base Model)...")
history = model.fit(train_dataset,
                    epochs=15,
                    validation_data=validation_dataset,
                    callbacks=callbacks)

# 5. fine-tuning (optional but highly recommended)
print("\nStarting Phase 2: Fine-Tuning...")
base_model.trainable = True

# fine-tune from this layer onwards
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# re-compile with a much lower learning rate
model.compile(loss='categorical_crossentropy',
              optimizer=tf.keras.optimizers.RMSprop(learning_rate=1e-5),
              metrics=['accuracy'])

history_fine = model.fit(train_dataset,
                         epochs=15, # 15 more epochs
                         validation_data=validation_dataset,
                         callbacks=callbacks)

print("Training finished! Download 'emotion_stress_model.h5' to your local PC.")
