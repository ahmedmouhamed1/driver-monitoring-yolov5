import os
from pathlib import Path

# Define dataset root and classes
dataset_root = "data"
classes = ["c0","c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11"]

# Create labels for train
for class_id, class_name in enumerate(classes):
    train_dir = Path(dataset_root) / "train" / class_name
    for img_path in train_dir.glob("*.[jp][pn][gf]"):  # Match .jpg, .png, etc.
        label_path = img_path.with_suffix(".txt")
        with open(label_path, "w") as f:
            f.write(f"{class_id} 0.5 0.5 0.8 0.8\n")  # class_id x_center y_center width height



test_dir = Path(dataset_root) / "test"
for img_path in test_dir.glob("*.[jp][pn][gf]"):
    img_name = img_path.name
    for class_id, class_name in enumerate(classes):
        if class_name in img_name:  # E.g., "c1" in "c1_test1.jpg"
            label_path = img_path.with_suffix(".txt")
            with open(label_path, "w") as f:
                f.write(f"{class_id} 0.5 0.5 0.8 0.8\n")
            break           

# For test, we need to know the class of each image
# If you have a way to determine the class (e.g., filename patterns), modify this
# For now, skipping test labels as class info is unclear
print("Train label files created! Test labels need class information.")
