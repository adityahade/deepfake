import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =============================
# SETTINGS
# =============================
img_size = 224
batch = 16
epochs = 40

# =============================
# DATASET
# =============================
train = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test = ImageDataGenerator(rescale=1./255)

train_data = train.flow_from_directory(
    '../dataset/train',
    target_size=(img_size, img_size),
    batch_size=batch,
    class_mode='binary',
    shuffle=True
)

test_data = test.flow_from_directory(
    '../dataset/test',
    target_size=(img_size, img_size),
    batch_size=batch,
    class_mode='binary',
    shuffle=True
)

# =============================
# CNN MODEL
# =============================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])

# =============================
# COMPILE
# =============================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =============================
# TRAIN
# =============================
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=epochs
)

# =============================
# SAVE MODEL
# =============================
model.save('../model/deepfake.h5')

print("Model Saved Successfully")