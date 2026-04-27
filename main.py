import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50

print("TensorFlow loaded successfully! Preparing data...")

# --- 1. DATA PREPARATION ---
batch_size = 32
img_height = 224
img_width = 224

train_dir = 'archive (1)/pcb-defect-dataset/train'
val_dir = 'archive (1)/pcb-defect-dataset/val'

train_ds = tf.keras.utils.image_dataset_from_directory(
  train_dir, 
  image_size=(img_height, img_width),
  batch_size=batch_size,
  label_mode='int')

val_ds = tf.keras.utils.image_dataset_from_directory(
  val_dir, 
  image_size=(img_height, img_width),
  batch_size=batch_size,
  label_mode='int')

normalization_layer = layers.Rescaling(1./255)
data_augmentation = tf.keras.Sequential([
  layers.RandomFlip("horizontal_and_vertical"),
  layers.RandomRotation(0.2),
  layers.RandomZoom(0.1),
  layers.RandomContrast(0.2) 
])

autotune = tf.data.AUTOTUNE
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=autotune)
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=autotune)
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=autotune)

train_ds = train_ds.prefetch(buffer_size=autotune)
val_ds = val_ds.prefetch(buffer_size=autotune)

# --- 2. ARCHITECTURE DESIGN ---
print("Building ResNet50 Architecture...")
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'), 
    layers.Dropout(0.5),
    layers.Dense(6, activation='softmax') 
])

# --- 3. COMPILATION & TRAINING ---
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Starting the training process...")
epochs = 10 

history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs
)

print("Training Complete!")

# Save the model after training is complete
model.save('model.keras')
print("Success! Your model has been saved as 'model.keras'.")