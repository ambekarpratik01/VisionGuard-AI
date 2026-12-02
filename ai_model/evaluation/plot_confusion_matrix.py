
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import tensorflow as tf

from sklearn.metrics import confusion_matrix
from ai_model.dataset.prepare_data import load_dataset, label_encoder

X_test, y_test = load_dataset("test")

model = tf.keras.models.load_model(
    "ai_model/saved_models/visionguard_cnn.keras"
)

predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("VisionGuard AI - Confusion Matrix")

plt.tight_layout()
plt.show()
