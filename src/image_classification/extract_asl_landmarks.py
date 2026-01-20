from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

train_dir = Path("data/asl_alphabet_train")

class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
class_to_idx = {name: i for i, name in enumerate(class_names)}

mp_hands = mp.solutions.hands

X = []
y = []

def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    wrist = lm[0]             
    lm_centered = lm - wrist   

    min_vals = lm_centered.min(axis=0)
    max_vals = lm_centered.max(axis=0)
    scale = np.linalg.norm(max_vals - min_vals)
    lm_norm = lm_centered / (scale + 1e-6)

    return lm_norm.flatten()

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands = 1,
    min_detection_confidence=.5) as hands:
    for class_name in class_names:
        class_folder = train_dir / class_name
        for img_path in class_folder.glob("*.jpg"):
            image = cv2.imread(str(img_path))
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if not results.multi_hand_landmarks:
                continue
            lm = results.multi_hand_landmarks[0].landmark 
            lm_array = np.array([[p.x, p.y, p.z] for p in lm])

            lm_flat = normalize_landmarks(lm_array)  # see below
            X.append(lm_flat)
            y.append(class_to_idx[class_name])

X = np.stack(X, axis=0)
y = np.array(y)

np.savez("asl_landmarks_train.npz", X=X, y=y, class_names=np.array(class_names))
