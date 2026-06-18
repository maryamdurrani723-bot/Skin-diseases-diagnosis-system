import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tensorflow.keras.models import load_model

from data_loader import load_dataset
from preprocessing import normalize

TEST_PATH  = "data/raw/test"
MODEL_PATH = "models/saved/skin_model.h5"

# ── 1. Test data load karo ─────────────────────────
print("=== Loading Test Data ===")
images, labels, class_names = load_dataset(TEST_PATH)
images = normalize(images)

# ── 2. Model load karo ─────────────────────────────
model = load_model(MODEL_PATH)

# ── 3. Predictions lo ──────────────────────────────
print("=== Predicting ===")
predictions = model.predict(images)
predicted_labels = np.argmax(predictions, axis=1)

# ── 4. Report print karo ───────────────────────────
print("\n=== Classification Report ===")
print(classification_report(labels, predicted_labels, target_names=class_names))

# ── 5. Confusion Matrix ────────────────────────────
cm = confusion_matrix(labels, predicted_labels)
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=class_names,
            yticklabels=class_names,
            cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('reports/figures/confusion_matrix.png')
plt.show()
print("Confusion matrix saved!")
