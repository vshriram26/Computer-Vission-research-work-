import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = Path("model.keras")


def load_trained_model(model_path: Path) -> tf.keras.Model:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. "
            "Train and save your model first (e.g., model.save('model.keras'))."
        )
    return tf.keras.models.load_model(model_path)

# 1. Load the Test Dataset (Unseen data as per the paper)
img_height, img_width = 224, 224
test_dir = 'archive (1)/pcb-defect-dataset/test'

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(img_height, img_width),
    batch_size=32,
    label_mode='int',
    shuffle=False,
)

# Normalize test data
normalization_layer = tf.keras.layers.Rescaling(1./255)
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# 2. Load your trained model (Assumes 'model' is still in memory or saved)
# If you didn't save it, run this immediately after your training script finishes
print("Evaluating model on test data...")
model = load_trained_model(MODEL_PATH)
y_true = np.concatenate([y for x, y in test_ds], axis=0)
y_pred_probs = model.predict(test_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

# 3. Generate Metrics (Accuracy, Precision, Recall, F1-score)
# As specified in the paper's results section [cite: 110, 128]
print("\n--- Performance Metrics ---")
print(classification_report(y_true, y_pred))

# 4. Create the Confusion Matrix 
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Semiconductor Fault Confusion Matrix')
plt.show()