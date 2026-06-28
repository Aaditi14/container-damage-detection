# Container Damage Detection using Deep Learning

A binary image classification system that detects whether a container/cargo surface is **damaged or undamaged** using transfer learning with ResNet50.

Built as a portfolio project targeting **GTI (Gateway Terminals India) – APM Terminals Mumbai**, where digital gate cameras are already used for container OCR — damage detection is the direct next-step use case.

---

## Results

| Metric | Value |
|---|---|
| Final Validation Accuracy | 98.37% |
| Final Validation Loss | 0.0459 |
| F1-Score (both classes) | 0.98 |
| Precision (Damaged) | 1.00 |
| Recall (Undamaged) | 1.00 |
| Total Dataset Size | 4,000 images |
| Model Size | ~172 MB |

---

## Project Structure
container-damage-detection/

├── dataset/

│   ├── train/

│   │   ├── damaged/        (1600 images)

│   │   └── undamaged/      (1600 images)

│   └── val/

│       ├── damaged/        (400 images)

│       └── undamaged/      (400 images)

├── notebooks/

│   └── damage_detection_training.ipynb

├── models/

│   └── resnet50_container_damage.h5

├── outputs/

│   ├── accuracy_loss_curves.png

│   └── confusion_matrix.png

├── predict.py

└── README.md

---

## Dataset

- **Source:** Surface Crack Detection Dataset (Kaggle)
- **Total Images:** 4,000 (2,000 per class)
- **Class Mapping:**
  - `Positive/` → Damaged (surface cracks)
  - `Negative/` → Undamaged (clean surface)
- **Train/Val Split:** 80% / 20%
- **Balance:** Perfectly balanced (1:1 ratio)

---

## Model Architecture
Base Model : ResNet50 (pretrained on ImageNet, top removed)

↓

GlobalAveragePooling2D

↓

Dense(256, activation='relu')

↓

Dropout(0.4)

↓

Dense(1, activation='sigmoid')  ← binary output

**Training Strategy:**
- **Phase 1** (10 epochs): Base model frozen, only classification head trained
- **Phase 2** (10 epochs): Last 20 layers of ResNet50 unfrozen and fine-tuned

---

## Data Augmentation

Applied to training data only:
- Random rotation (±15°)
- Width/height shift (10%)
- Shear transformation (10%)
- Zoom (10%)
- Horizontal flip

---

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/container-damage-detection.git
cd container-damage-detection

# Install dependencies
pip install tensorflow numpy pillow
```

---

## Usage — Run Inference

```bash
python predict.py --image path/to/container.jpg
```

**Example Output:**
========================================

Image      : container.jpg

Prediction : DAMAGED

Confidence : 98.3%

---

## Tech Stack

- Python 3.x
- TensorFlow 2.x / Keras
- NumPy, Matplotlib, Seaborn
- scikit-learn
- Pillow (PIL)

---

## Business Context

GTI (Gateway Terminals India) at APM Terminals Mumbai currently uses digital gate cameras with OCR for automated container ID reading. This project demonstrates the next logical capability — **automated visual damage detection** at the same gate camera, enabling:

- Faster gate processing (no manual visual inspection)
- Consistent damage logging with confidence scores
- Dispute resolution with timestamped predictions
- Integration with existing terminal operating systems (TOS)

---

## Training Environment

- Platform: Google Colab (T4 GPU)
- Training Time: ~25 minutes total
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
