# setup_folders.py
# Run this FIRST — creates the entire project structure
import os

folders = [
    "container-damage-detection/dataset/train/damaged",
    "container-damage-detection/dataset/train/undamaged",
    "container-damage-detection/dataset/val/damaged",
    "container-damage-detection/dataset/val/undamaged",
    "container-damage-detection/notebooks",
    "container-damage-detection/models",
    "container-damage-detection/outputs",
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"✅ Created: {folder}")

print("\n🎯 Project skeleton ready.")
print("📁 Now place your images into:")
print("   dataset/train/damaged/     ← damaged images for training")
print("   dataset/train/undamaged/   ← clean images for training")
print("   dataset/val/damaged/       ← damaged images for validation")
print("   dataset/val/undamaged/     ← clean images for validation")