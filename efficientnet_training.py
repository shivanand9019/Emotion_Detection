import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2B2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# 1. setup & configuration
TRAIN_DIR = 'dataset_lab_pristine/train'
VALID_DIR = 'dataset_lab_pristine/validation'

BATCH_SIZE = 32
IMG_SIZE = (224, 224) 
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(CLASSES)

print("Loading dataset...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, shuffle=True, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    class_names=CLASSES, label_mode='categorical'
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR, shuffle=False, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    class_names=CLASSES, label_mode='categorical'
)

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# 2. heavy augmentation for efficientnet
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal'),
  tf.keras.layers.RandomRotation(0.15),
  tf.keras.layers.RandomZoom(0.2), # extra zoom because efficientnet handles scaling well
  tf.keras.layers.RandomContrast(0.2),
  tf.keras.layers.RandomBrightness(0.2),
])

# 3. efficientnet-v2 architecture
# note: efficientnetv2 automatically scales pixels internally, so we don't need a preprocess_input lambda layer
base_model = EfficientNetV2B2(input_shape=IMG_SIZE + (3,), 
                              include_top=False, 
                              weights='imagenet')

base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)

# main dense block for final calculations
# efficientnet pulls very tiny details from the face. a 512-node dense layer gives it room to map them.
x = Dense(512, activation='relu')(x)
# momentum=0.9 is crucial here; it allows edge-detection batches to adapt faster
x = BatchNormalization(momentum=0.9)(x)
x = Dropout(0.4)(x)

outputs = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs, outputs)

# 4. phase 1: warm-up (frozen base)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
    ModelCheckpoint('efficientnet_model.keras', monitor='val_accuracy', save_best_only=True), 
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-6)
]

print("\n--- PHASE 1: Warming up Dense layers ---")
model.fit(train_dataset, epochs=10, validation_data=validation_dataset, callbacks=callbacks)

# 5. phase 2: deep fine-tuning (unfrozen base)
print("\n--- PHASE 2: Unlocking EfficientNetV2 Deep Layers ---")
base_model.trainable = True

# we aggressively unfreeze the top 100 layers to maximize learning on the clean dataset
fine_tune_at = len(base_model.layers) - 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(loss='categorical_crossentropy',
              optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), # slightly higher lr than resnet for efficientnet
              metrics=['accuracy'])

# aggressive phase 2 training to aim for exactly 90%
model.fit(train_dataset, epochs=40, validation_data=validation_dataset, callbacks=callbacks)

model.save("efficientnet_model.keras")
print("\nTraining Complete! Download 'efficientnet_model.keras'")
