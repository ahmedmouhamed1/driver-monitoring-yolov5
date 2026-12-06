import os
import subprocess
from pathlib import Path

# Paths
model_path = 'yolov5s.pt'  # Path to your YOLOv5 model
test_folder = 'data/test'      # Path to folder containing test images
data_yaml = 'data.yaml'   # Path to dataset configuration file

# Check if test folder and model exist
if not os.path.exists(test_folder):
    raise FileNotFoundError(f"Test folder {test_folder} does not exist.")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} does not exist.")

# Create a data.yaml file for the test dataset
data_yaml_content = f"""
path: {os.path.abspath(test_folder)}  # Root path to dataset
train: {os.path.abspath(test_folder)}  # Train images (not used)
val: {os.path.abspath(test_folder)}    # Validation images (test folder)
test: {os.path.abspath(test_folder)}   # Test images

# Number of classes and class names (modify based on your dataset)
nc: 80  # Number of classes (e.g., COCO has 80 classes)
names: ['person', 'car', 'dog', 'cat', 'bird', 'bottle', 'chair', 'table', 'book', 'phone', 'laptop', 'door', 'window', 'tree', 'road', 'sky', 'building', 'sign', 'fence', 'wall', 'floor', 'ceiling', 'light', 'lamp', 'tv', 'monitor', 'keyboard', 'mouse', 'pen', 'paper', 'cup', 'plate', 'spoon', 'fork', 'knife', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'pizza', 'cake', 'bed', 'pillow', 'blanket', 'sofa', 'mirror', 'sink', 'toilet', 'shower', 'bathtub', 'towel', 'clock', 'vase', 'flower', 'shoe', 'hat', 'bag', 'umbrella', 'glasses', 'watch', 'belt', 'tie', 'sock', 'shirt', 'pants', 'dress', 'jacket', 'coat', 'scarf', 'glove', 'ring', 'necklace', 'earring', 'bracelet', 'ball', 'bicycle', 'truck', 'bus', 'train', 'airplane']  # Replace with your class names
"""

# Save data.yaml
with open(data_yaml, 'w') as f:
    f.write(data_yaml_content)

# Run YOLOv5 validation and capture output
command = [
    'python', 'val.py',
    '--weights', model_path,
    '--data', data_yaml,
    '--img', '640',
    '--task', 'test',
    '--device', '0',  # Use 'cpu' if no GPU
    '--save-txt',
    '--save-conf'
]

try:
    # Execute command and capture output
    result = subprocess.run(command, capture_output=True, text=True, cwd='yolov5')
    output = result.stdout

    # Extract and convert mAP metrics to percentage
    found_metrics = False
    lines = output.splitlines()
    for line in lines:
        if 'mAP@.5' in line and not 'mAP@.5:.95' in line:
            map_05 = float(line.split()[-1]) * 100
            print(f"mAP@0.5: {map_05:.2f}%")
            found_metrics = True
        if 'mAP@.5:.95' in line:
            map_0595 = float(line.split()[-1]) * 100
            print(f"mAP@0.5:0.95: {map_0595:.2f}%")
            found_metrics = True

    if not found_metrics:
        print("No mAP metrics found. Check if annotations are provided and valid.")
except Exception as e:
    print(f"Error during validation: {e}")