# predict.py
# Container Damage Detection — Inference Script
# Usage: python predict.py --image path/to/image.jpg

import argparse
import numpy as np
import sys
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF warnings

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_PATH = "models/resnet50_container_damage.h5"
IMG_SIZE   = (224, 224)
THRESHOLD  = 0.5

# Class mapping — matches training generator's alphabetical class_indices
# damaged=0, undamaged=1 (alphabetical order)
CLASS_NAMES = {0: "DAMAGED", 1: "UNDAMAGED"}
# ────────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(image_path):
    """Load an image, resize to 224x224, normalize to [0,1]."""
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at '{image_path}'")
        sys.exit(1)

    img   = load_img(image_path, target_size=IMG_SIZE)
    arr   = img_to_array(img) / 255.0          # normalize same as training
    arr   = np.expand_dims(arr, axis=0)        # add batch dimension → (1, 224, 224, 3)
    return arr

def predict(image_path):
    """Run inference on a single image and print result."""

    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at '{MODEL_PATH}'")
        print("   Make sure you are running this from the project root folder.")
        sys.exit(1)

    print("🔄 Loading model...")
    model = load_model(MODEL_PATH)

    # Preprocess image
    img_array = load_and_preprocess(image_path)

    # Predict
    prob = model.predict(img_array, verbose=0)[0][0]  # sigmoid output [0,1]

    # Interpret result
    # sigmoid > 0.5 → class 1 (undamaged), sigmoid < 0.5 → class 0 (damaged)
    if prob >= THRESHOLD:
        label      = "UNDAMAGED"
        confidence = prob * 100
    else:
        label      = "DAMAGED"
        confidence = (1 - prob) * 100

    # Print result
    image_name = os.path.basename(image_path)
    print("\n" + "="*40)
    print(f"  Image      : {image_name}")
    print(f"  Prediction : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print("="*40)

    return label, confidence

# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Container Damage Detection — Inference Script"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image (jpg, jpeg, png)"
    )
    args = parser.parse_args()
    predict(args.image)