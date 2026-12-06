import sys
import os
import subprocess
import time
import csv
import yaml
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path

# Define paths and parameters
input_dir = os.environ.get("INPUT_DIR", "to_test")
output_dir = os.environ.get("OUTPUT_DIR", "location_test")
weights_path = "last.pt"
img_size = 640
conf_thres = 0.1  # Lowered to capture more detections
python_exe = sys.executable
csv_path = os.path.join(output_dir, "results.csv")

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Initialize CSV file with headers if it doesn't exist
if not os.path.exists(csv_path):
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Image_Name", "Accuracy", "Statuses", "Timestamp"])

# Status translation map
status_map = {
    "c10": "sleeping",
    # Add other class-to-status mappings if needed
}

class ImageHandler(FileSystemEventHandler):
    def __init__(self):
        self.processed_files = set()

    def on_created(self, event):
        if event.is_directory:
            return

        image_extensions = {'.jpg', '.jpeg', '.png'}
        file_ext = os.path.splitext(event.src_path)[1].lower()
        if file_ext in image_extensions:
            time.sleep(2)  # Increased to avoid multiple triggers
            if event.src_path in self.processed_files:
                return
            self.processed_files.add(event.src_path)

            print(f"New image detected: {event.src_path}")
            self.run_detection(event.src_path)

    def run_detection(self, image_path):
        command = [
            python_exe, "detect.py",
            "--weights", weights_path,
            "--img", str(img_size),
            "--conf", str(conf_thres),
            "--source", image_path,
            "--project", output_dir,
            "--name", "exp",
            "--exist-ok",
            "--save-conf",
            "--save-txt"
        ]

        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"Image processed and saved to {output_dir}")
            print(f"Command output: {result.stdout}")

            # Load class names from data.yaml
            data_yaml = os.path.join(os.path.dirname(__file__), "data.yaml")
            class_names = ["Unknown"] * 12
            if os.path.exists(data_yaml):
                with open(data_yaml, 'r') as f:
                    data = yaml.safe_load(f)
                    loaded_names = data.get("names", {})
                    if isinstance(loaded_names, dict):
                        class_names = [loaded_names[i] for i in range(len(loaded_names))]
                    elif isinstance(loaded_names, list):
                        class_names = loaded_names
            print(f"Class names: {class_names}")

            # Read detection results
            txt_file = os.path.join(output_dir, "exp", "labels", os.path.basename(image_path).replace(".jpg", ".txt").replace(".jpeg", ".txt").replace(".png", ".txt"))
            print(f"Looking for txt file: {txt_file}")
            accuracies = []
            statuses = []

            if os.path.exists(txt_file):
                with open(txt_file, 'r') as f:
                    lines = f.readlines()
                    print(f"Text file content: {''.join(lines)}")
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 6:
                            detected_class_idx = int(parts[0])
                            confidence = float(parts[5])
                            print(f"Detected class index: {detected_class_idx}, confidence: {confidence}")
                            accuracies.append(confidence * 100)

                            # Map class index to name
                            status = class_names[detected_class_idx] if 0 <= detected_class_idx < len(class_names) else "Unknown"
                            translated_status = status_map.get(status, status)
                            statuses.append(translated_status)

            accuracy = max(accuracies) if accuracies else 0.0
            status = ", ".join(statuses) if statuses else "Unknown"
            print(f"Final Accuracy: {accuracy}, Statuses: {status}")

            # Write to CSV (avoid duplicates)
            entry = [os.path.basename(image_path), accuracy, status, time.ctime()]
            with open(csv_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                with open(csv_path, 'r') as read_file:
                    if entry not in [row for row in csv.reader(read_file)]:
                        writer.writerow(entry)

        except subprocess.CalledProcessError as e:
            print(f"Error running detect.py: {e}")
            print(f"stderr: {e.stderr}")

def start_monitoring():
    event_handler = ImageHandler()
    observer = Observer()
    observer.schedule(event_handler, path=input_dir, recursive=False)
    observer.start()
    print(f"Monitoring directory: {input_dir}")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        print("Monitoring stopped")
    observer.join()

if __name__ == "__main__":
    start_monitoring()
