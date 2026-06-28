# organize_dataset.py
# Surface Crack Detection dataset organizer
# Samples 2000 images per class, splits into train/val (80/20)

import os
import shutil
import random

# ── CONFIG ─────────────────────────────────────────────────────────────────────
RAW_DAMAGED   = r"raw_dataset\Positive"   # cracks   = damaged
RAW_UNDAMAGED = r"raw_dataset\Negative"   # clean    = undamaged

DEST_BASE     = "dataset"
IMAGES_PER_CLASS = 2000    # change to 4000 if you want more (slower training)
VAL_SPLIT     = 0.2        # 80% train, 20% val
SEED          = 42
# ────────────────────────────────────────────────────────────────────────────────

random.seed(SEED)
valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

def get_images(folder):
    """Return sorted list of valid image filenames from a folder."""
    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(valid_exts)
    ])

def organize_class(source_dir, class_name, dest_base, n_images, val_split, seed):
    """Sample n_images from source, split into train/val, copy to dest."""
    all_images = get_images(source_dir)

    if len(all_images) < n_images:
        print(f"  ⚠️  Only {len(all_images)} images found in {source_dir}, using all.")
        n_images = len(all_images)

    # Random sample
    random.seed(seed)
    sampled = random.sample(all_images, n_images)

    # Split into train/val
    split_idx   = int(n_images * (1 - val_split))
    train_imgs  = sampled[:split_idx]
    val_imgs    = sampled[split_idx:]

    # Copy to destination folders
    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        dest_dir = os.path.join(dest_base, split, class_name)
        os.makedirs(dest_dir, exist_ok=True)

        for img in imgs:
            src = os.path.join(source_dir, img)
            dst = os.path.join(dest_dir, img)
            shutil.copy(src, dst)

    print(f"  ✅ {class_name:<12} → train: {len(train_imgs):<5} val: {len(val_imgs)}")
    return len(train_imgs), len(val_imgs)

# ── Clear existing dataset folders first ───────────────────────────────────────
print("🧹 Clearing existing dataset folders...")
for split in ["train", "val"]:
    for cls in ["damaged", "undamaged"]:
        folder = os.path.join(DEST_BASE, split, cls)
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)

# ── Organize both classes ──────────────────────────────────────────────────────
print("\n📂 Organizing dataset...")
d_train, d_val = organize_class(RAW_DAMAGED,   "damaged",   DEST_BASE, IMAGES_PER_CLASS, VAL_SPLIT, SEED)
u_train, u_val = organize_class(RAW_UNDAMAGED, "undamaged", DEST_BASE, IMAGES_PER_CLASS, VAL_SPLIT, SEED)

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*52)
print("📊 DATASET SUMMARY")
print("="*52)
print(f"{'Split':<8} {'Damaged':>10} {'Undamaged':>12} {'Total':>8}")
print("-"*52)

for split_name, d, u in [("train", d_train, u_train), ("val", d_val, u_val)]:
    print(f"{split_name:<8} {d:>10} {u:>12} {d+u:>8}")

total_d = d_train + d_val
total_u = u_train + u_val
print("-"*52)
print(f"{'TOTAL':<8} {total_d:>10} {total_u:>12} {total_d+total_u:>8}")
print("="*52)
print("\n✅ Dataset ready. Proceed to Step 2: Training Notebook.")
print("📝 Record these numbers for your resume.")