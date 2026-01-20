import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

data = np.load('asl_landmarks_train.npz', allow_pickle=True)
X = data['X']
y = data['y']
class_names = data['class_names']
num_classes = len(class_names)

print('X shape:', X.shape)
print('Y shape:', y.shape)
print('Num Classes:', num_classes)

def mirror_landmarks_batch(X):
    """
    X: (N, 63) where each row is [x0,y0,z0,x1,y1,z1,...]
    Returns a mirrored copy (left/right flip) by negating all x coords.
    """
    X_mirror = X.copy()
    X_mirror[:, 0::3] *= -1   
    return X_mirror

num_samples = X.shape[0]
indices = np.arange(num_samples)
np.random.shuffle(indices)

split = int(.8 * num_samples)
train_idx, val_idx = indices[:split], indices[split:]

X_train, X_val = X[train_idx], X[val_idx]
y_train, y_val = y[train_idx], y[val_idx]

print('Train:',X_train.shape, y_train.shape)
print('Val:', X_val.shape, y_val.shape)

X_train_mirror = mirror_landmarks_batch(X_train)
y_train_mirror = y_train.copy()

X_train_aug = np.concatenate([X_train, X_train_mirror], axis=0)
y_train_aug = np.concatenate([y_train, y_train_mirror], axis=0)

idx_aug = np.arange(X_train_aug.shape[0])
np.random.shuffle(idx_aug)
X_train_aug = X_train_aug[idx_aug]
y_train_aug = y_train_aug[idx_aug]

print('Augmented Train:', X_train_aug.shape, y_train_aug.shape)

model = Sequential([
    layers.Input(shape=(X.shape[1],)),  
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax'),
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    )
]

epochs=15
history = model.fit(
  X_train_aug,
  y_train_aug,
  batch_size=256,
  validation_data=(X_val, y_val),
  epochs=epochs,
  callbacks=callbacks
)

#Visualize training results
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(len(acc))

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

val_loss, val_acc = model.evaluate(X_val, y_val, verbose=2)
print("Validation accuracy:", val_acc)

model.save("asl_landmarks_model.h5")  
model.save("asl_landmarks_model.keras")
np.save("asl_landmarks_classes.npy", class_names)
np.savez("asl_landmarks_split_indices.npz", train_idx=train_idx, val_idx=val_idx)