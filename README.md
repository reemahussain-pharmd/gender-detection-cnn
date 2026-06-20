# Gender Detection using Deep Learning (CNN)
**Project Ref:** PRAICP-1001-GenderDetc · DataMites AI Capstone  
**Domain:** Computer Vision · Facial Recognition · Binary Image Classification  
**Framework:** TensorFlow / Keras · OpenCV

---

## Project Summary

Built an end-to-end CNN pipeline for binary gender classification (Male / Female) from facial images. The project demonstrates a complete production-quality deep learning workflow — from data exploration through training, evaluation, and model deployment.

---

## Results

| Metric | Male | Female | Overall |
|---|---|---|---|
| **Precision** | **0.98** | **0.98** | – |
| **Recall** | **0.98** | **0.98** | – |
| **F1-Score** | **0.98** | **0.98** | – |
| **Validation Accuracy** | – | – | **98.00%** |
| Support | 234 | 226 | 460 |

> **98% validation accuracy** on a balanced 460-image validation set. Near-perfect precision and recall across both classes — no systematic bias toward either gender.

---

## Dataset

- **Source:** DataMites Gender Detection Dataset (facial images)
- **Total images:** 2,307 (1,173 Male · 1,134 Female) — near-balanced classes
- **Split:** 80% train (1,847 images) · 20% validation (460 images)
- **Image variability:** Width 36–1,313 px, Height 46–1,639 px (diverse sizes → standardized to 64×64)

```
gender_dataset/Data/gender_dataset_face/
├── man/     (1,173 images)
└── woman/   (1,134 images)
```

---

## Model Architecture

3-block CNN with **BatchNormalization** — **2,420,257 trainable parameters**

```
Input: 64×64×3 RGB facial image
│
├── Block 1: Conv2D(32)×2 + BN + MaxPool(2×2) + Dropout(0.25)
├── Block 2: Conv2D(64)×2 + BN + MaxPool(2×2) + Dropout(0.25)
├── Block 3: Conv2D(128)×2 + BN + MaxPool(2×2) + Dropout(0.40)
│
├── Flatten
├── Dense(256, ReLU) + BN + Dropout(0.50)
├── Dense(128, ReLU) + Dropout(0.30)
└── Output: Dense(1, Sigmoid) → P(Female)
```

**Why BatchNormalization?** Stabilizes training, normalizes activations between layers, and allows higher learning rates — especially important with only 1,847 training images.

---

## Pipeline

```
Raw Facial Images (mixed sizes, varied lighting)
     ↓
ImageDataGenerator (rescale + augmentation)
     ↓
3-Block CNN with BatchNorm + Dropout
     ↓
EarlyStopping (patience=7) + ReduceLROnPlateau + ModelCheckpoint
     ↓
Evaluation: Accuracy · Classification Report · Confusion Matrix · ROC-AUC
     ↓
Saved Model (H5 + Keras format) + reusable predict_gender() function
```

---

## Data Augmentation Strategy

| Technique | Parameter | Purpose |
|---|---|---|
| Horizontal Flip | True | Mirrors faces |
| Rotation | ±15° | Handles tilted heads |
| Zoom | 15% | Different face distances |
| Width/Height Shift | 10% | Off-centre faces |
| Brightness Range | 0.8–1.2 | Lighting variation |

---

## Key Engineering Decisions

| Decision | Rationale |
|---|---|
| Input size 64×64 | Balances detail preservation with compute efficiency on CPU |
| BatchNormalization | Accelerates convergence, reduces internal covariate shift |
| Adam lr=0.001 | Fast convergence with adaptive per-parameter learning rates |
| 80/20 split (no fixed test set) | Small dataset — maximize training signal |
| `predict_gender()` function | Production-ready inference: load any image → get label + confidence |

---

## Reusable Inference Function

```python
result = predict_gender("path/to/face.jpg", model)
# Returns: {'label': 'Male', 'confidence': 97.3, 'raw_probability': 0.027}
```

---

## Technologies

`Python` · `TensorFlow 2.20` · `Keras 3.x` · `OpenCV 4.13` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn`

---

## Saved Outputs

| File | Description |
|---|---|
| `PRAICP_1001_GenderDetection.ipynb` | Full pipeline notebook |
| `gender_detection_cnn.h5` | Trained model (27.8 MB) |
| `gender_detection_cnn.keras` | Native Keras v3 format |
| `best_gender_model.h5` | Best checkpoint by val_accuracy |
| `class_labels.json` | `{"man": 0, "woman": 1}` |
| `training_curves.png` | Accuracy & loss curves |
| `confusion_matrix.png` | Count + normalized heatmaps |

---

## Future Improvements

| Enhancement | Expected Gain |
|---|---|
| Transfer Learning (VGG16/ResNet50) | +5–15% on harder datasets |
| Face Detection preprocessing (MTCNN) | Cleaner crops → better generalization |
| Larger input (128×128 or 224×224) | Richer feature extraction |
| Grad-CAM visualization | Explainability — what facial features drive the prediction |

---

*Project completed as part of the DataMites AI Capstone Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
