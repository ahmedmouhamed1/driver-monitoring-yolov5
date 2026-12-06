import os
from pathlib import Path
import shutil

# Define paths
dataset_root = "data"
output_root = "yolov5_data"
classes = ["c0","c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11"]

# Create output directories
for split in ["train", "val"]:
    os.makedirs(Path(output_root) / split / "images", exist_ok=True)
    os.makedirs(Path(output_root) / split / "labels", exist_ok=True)

# Copy train files
for class_name in classes:
    train_dir = Path(dataset_root) / "train" / class_name
    for img_path in train_dir.glob("*.[jp][pn][gf]"):
        shutil.copy(img_path, Path(output_root) / "train" / "images" / img_path.name)
        label_path = img_path.with_suffix(".txt")
        if label_path.exists():
            shutil.copy(label_path, Path(output_root) / "train" / "labels" / label_path.name)

# Copy test files (val)
test_dir = Path(dataset_root) / "test"
for img_path in test_dir.glob("*.[jp][pn][gf]"):
    shutil.copy(img_path, Path(output_root) / "val" / "images" / img_path.name)
    label_path = img_path.with_suffix(".txt")
    if label_path.exists():
        shutil.copy(label_path, Path(output_root) / "val" / "labels" / label_path.name)

print("Dataset reorganized into yolov5_data/")
