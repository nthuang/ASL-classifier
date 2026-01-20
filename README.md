# ASL Alphabet Classification (Image CNN + Landmark MLP + Web Demo)

A browser-based ASL alphabet demo that detects a hand with **MediaPipe**, extracts **21 hand landmarks**, runs a **landmark MLP classifier** (TensorFlow.js), and displays **Top-1 + Top-3** predictions live.

This repo also includes my earlier work training an **image CNN** on 128×128 hand crops (first approach), before switching to the lighter landmark model for deployment.

---

## Demo

- Runs fully in the browser (no server inference).
- Uses webcam → MediaPipe Hands → landmark normalization → TFJS model prediction.

---

## Models in this project

### 1) Image model (first attempt)

A CNN trained on hand images resized to **128×128** with augmentation.

### 2) Landmark model (deployed)

A small MLP trained on **63 features**:

- MediaPipe provides **21 hand landmarks**
- Each landmark has **(x, y, z)** → `21 × 3 = 63` features  
  MediaPipe landmark details: it returns 21 landmarks with normalized `x,y` and a depth `z`.

**Why landmarks (instead of images)?**

- **More reliable than the image CNN**: the image model was sensitive to lighting, camera color balance, and background differences (the Kaggle dataset images don’t perfectly match real webcam conditions).
- **Generalizes better “anywhere”**: landmarks capture **hand geometry/pose** instead of raw pixels, so performance is less affected by lighting and skin tone / color shifts.
- **Faster + smaller** than an image CNN and easier to run in real time in the browser.

---

## Dataset

This project uses the Kaggle “ASL Alphabet” dataset:

```text
https://www.kaggle.com/datasets/grassknoted/asl-alphabet
```
