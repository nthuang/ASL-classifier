import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    """
    lm: (21, 3) array of hand landmarks (x,y,z)
    Returns: (63,) normalized flattened vector
    """
    wrist = lm[0]
    lm_centered = lm - wrist

    min_vals = lm_centered.min(axis=0)
    max_vals = lm_centered.max(axis=0)
    scale = np.linalg.norm(max_vals - min_vals)

    lm_norm = lm_centered / (scale + 1e-6)
    return lm_norm.flatten()

#img_model = tf.keras.models.load_model("asl_model_keras.keras")
lm_model = tf.keras.models.load_model("asl_landmarks_model.keras")
class_names = np.load("asl_landmarks_classes.npy", allow_pickle=True)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(frame_rgb)

        pred_text = "ASL: no hand"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
            )

            lm_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )

            lm_input = normalize_landmarks(lm_array)[np.newaxis, :]  

            probs = lm_model.predict(lm_input, verbose=0)[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])

            pred_text = f"ASL: {class_names[idx]} ({conf*100:.1f}%)"

        cv2.putText(
            frame,
            pred_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("ASL Landmark Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
