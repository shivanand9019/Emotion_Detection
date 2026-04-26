import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os

# 1. setup & configuration
# make sure your 'dataset_balanced.zip' is extracted in colab so you have:
# dataset_balanced/
# ├── train/
# │   ├── angry/
# │   ├── happy/
# │   ├── neutral/
# │   ├── sad/
# │   └── surprise/
# └── validation/

TRAIN_DIR = 'dataset_rafd_balanced/train'
VALID_DIR = 'dataset_rafd_balanced/validation'

BATCH_SIZE = 32
IMG_SIZE = (224, 224) 
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(CLASSES)

print("Loading Data...")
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

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# 2. heavy data augmentation
# to push accuracy past 70%, we need to force the model to learn
# hard features, not just lighting or zoom levels.
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal'),
  tf.keras.layers.RandomRotation(0.15),
  tf.keras.layers.RandomZoom(0.15),
  tf.keras.layers.RandomContrast(0.2),    # new: helps with diverse lighting
  tf.keras.layers.RandomBrightness(0.2),  # new: helps with dark/bright webcams
])

# 3. advanced architecture (resnet50v2)
# resnet50v2 is a massive, highly accurate network.
preprocess_input = tf.keras.applications.resnet_v2.preprocess_input

base_model = ResNet50V2(input_shape=IMG_SIZE + (3,), 
                        include_top=False, 
                        weights='imagenet')

# freeze the base model to train our new dense layers first
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)

# new: added a deep dense block with batchnormalization to maximize feature extraction
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

outputs = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs, outputs)

# 4. phase 1 training (frozen base)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
    ModelCheckpoint('resnet_model.keras', monitor='val_accuracy', save_best_only=True), # STRICTLY .keras
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6)
]

print("\n--- PHASE 1: Training Classification Head ---")
history = model.fit(train_dataset,
                    epochs=10,
                    validation_data=validation_dataset,
                    callbacks=callbacks)

# 5. phase 2 fine-tuning (unfrozen base)
print("\n--- PHASE 2: Deep Fine-Tuning ResNet50V2 ---")
# unfreeze the base model
base_model.trainable = True

# we want to fine-tune the top layers of resnet50.
# resnet50v2 has ~190 layers. we will unfreeze the top 90 layers deeper into the network.
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# recompile with an extremely small learning rate to prevent wrecking the pretrained weights
model.compile(loss='categorical_crossentropy',
              optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              metrics=['accuracy'])

history_fine = model.fit(train_dataset,
                         epochs=40, # pushed to 40 epochs for deeper fine-tuning
                         validation_data=validation_dataset,
                         callbacks=callbacks)

# force save one more time as .keras cleanly (earlystopping ensures these are the best weights)
model.save("resnet_model.keras")
print("\n==========================================")
print("SUCCESS: Best model weights have been securely restored and saved!")
print("==========================================")
print("Training Complete! Download 'resnet_model.keras' and place it in your local folder.")
