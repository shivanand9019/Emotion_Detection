import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# custom cnn model from scratch
# using combined dataset Folder

TRAIN_DIR = 'dataset_rafd_balanced/train'
VALID_DIR = 'dataset_rafd_balanced/validation'

BATCH_SIZE = 32
IMG_SIZE = (64, 64) # defining image size as 64x64
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']

print("Loading RAF-DB + CK+ + KDEF Dataset...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, shuffle=True, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    class_names=CLASSES, label_mode='categorical'
)
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR, shuffle=False, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    class_names=CLASSES, label_mode='categorical'
)

# standardize inputs to [0, 1] internally
normalization_layer = tf.keras.layers.Rescaling(1./255)

data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal'),
  tf.keras.layers.RandomRotation(0.1),
])

# building the cnn model
model = Sequential([
    # data augmentation and norm
    data_augmentation,
    normalization_layer,

    # block 1
    Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=IMG_SIZE + (3,)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # block 2
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    
    # block 3
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),

    # flattening and dense layer
    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(len(CLASSES), activation='softmax')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.build(input_shape=(None,) + IMG_SIZE + (3,))
model.summary()

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
    ModelCheckpoint('custom_cnn_model.keras', monitor='val_accuracy', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
]

print("\n--- Training Custom CNN ---")
history = model.fit(train_dataset,
                    epochs=50, # running for 50 epochs
                    validation_data=validation_dataset,
                    callbacks=callbacks)

print("\nTraining Complete! Download 'custom_cnn_model.keras' and run it locally!")
