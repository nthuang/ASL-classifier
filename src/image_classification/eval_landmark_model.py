import os, time
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, confusion_matrix

data = np.load("asl_landmarks_train.npz")
X = data["X"].astype(np.float32)
y = data["y"].astype(np.float32)
class_names = data["class_names"]

splits = np.load("asl_landmarks_split_indices.npz")
val_idx = splits["val_idx"]

X_val = X[val_idx]
y_val = y[val_idx]

model = tf.keras.models.load_model("asl_landmarks_model.keras")

# Predict
probs = model.predict(X_val, batch_size=256, verbose=0)
y_pred = np.argmax(probs, axis=1)

# Metrics
top1 = float(np.mean(y_pred == y_val))
macro_f1 = f1_score(y_val, y_pred, average="macro")
weighted_f1 = f1_score(y_val, y_pred, average="weighted")

top3 = np.argsort(probs, axis=1)[:, -3:]
top3_acc = float(np.mean([y_val[i] in top3[i] for i in range(len(y_val))]))

print(f"Classes:            {len(class_names)}")
print(f"Val samples:        {len(y_val)}")
print(f"VAL Top-1 Accuracy: {top1*100:.2f}%")
print(f"VAL Macro F1:       {macro_f1:.4f}")
print(f"VAL Weighted F1:    {weighted_f1:.4f}")
print(f"VAL Top-3 Accuracy: {top3_acc*100:.2f}%")

size_mb = os.path.getsize("asl_landmarks_model.keras") / 1e6
print(f"Model size:         {size_mb:.2f} MB")

# Latency
x = X_val[:1]
for _ in range(50):
    _ = model(x, training=False)

iters = 500
t0 = time.time()
for _ in range(iters):
    _ = model(x, training=False)
t1 = time.time()

ms = (t1 - t0) * 1000 / iters
fps = 1000.0 / ms
print(f"Inference:          {ms:.2f} ms/sample (~{fps:.1f} FPS) on this machine")
