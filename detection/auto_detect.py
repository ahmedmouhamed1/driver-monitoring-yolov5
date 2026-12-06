import sys
import os
import subprocess
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path

# Define paths and parameters
input_dir = os.environ.get("INPUT_DIR", "to_test")
output_dir = os.environ.get("OUTPUT_DIR", "location_test")
weights_path = "last.pt"
img_size = 640
conf_thres = 0.25
python_exe = sys.executable

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

class ImageHandler(FileSystemEventHandler):
    def __init__(self):
        self.processed_files = set()

    def on_created(self, event):
        if event.is_directory:
            return

        # Check if the new file is an image
        image_extensions = {'.jpg', '.jpeg', '.png'}
        file_ext = os.path.splitext(event.src_path)[1].lower()
        if file_ext in image_extensions:
            # Wait briefly to ensure the file is fully written
            time.sleep(1)
            
            # Avoid processing the same file multiple times
            if event.src_path in self.processed_files:
                return
            self.processed_files.add(event.src_path)

            print(f"New image detected: {event.src_path}")
            self.run_detection(event.src_path)

    def run_detection(self, image_path):
        # Construct and run the detect.py command
        command = [
            python_exe, "detect.py",
            "--weights", weights_path,
            "--img", str(img_size),
            "--conf", str(conf_thres),
            "--source", image_path,
            "--project", output_dir,
            "--name", "exp",
            "--exist-ok"
        ]

        try:
            subprocess.run(command, check=True)
            print(f"Image processed and saved to {output_dir}")
        except subprocess.CalledProcessError as e:
            print(f"Error running detect.py: {e}")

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