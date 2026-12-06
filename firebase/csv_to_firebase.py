import os
import csv
import time
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db

# Initialize Firebase with your service account key
service_account_path = os.environ.get("FIREBASE_CREDENTIALS", "firebase-service-account.json")  # never commit this file
if not os.path.exists(service_account_path):
    print(f"Service account key not found at {service_account_path}")
    exit(1)

cred = credentials.Certificate(service_account_path)
firebase_admin.initialize_app(cred, {
    'databaseURL': os.environ["FIREBASE_DATABASE_URL"]
})

# Define CSV path
csv_path = os.environ.get("RESULTS_CSV", "location_test/results.csv")

# Track processed entries to avoid duplicates
processed_entries = set()

def update_firebase():
    if not os.path.exists(csv_path):
        print(f"CSV file not found at {csv_path}")
        return

    with open(csv_path, mode='r', newline='') as file:
        reader = csv.reader(file)
        next(reader, None)  # Skip header row
        for row in reader:
            entry = tuple(row)  # Convert to tuple for hashable set
            if entry not in processed_entries:
                image_name, accuracy, statuses, timestamp = row
                # Update Firebase Realtime Database
                ref = db.reference('images')
                ref.child(image_name.replace('.', '_')).set({
                    'accuracy': float(accuracy) if accuracy else 0.0,
                    'status': statuses if statuses else 'Unknown',
                    'timestamp': timestamp
                })
                processed_entries.add(entry)
                print(f"Updated Firebase for {image_name}: {statuses}")

def main():
    print(f"Monitoring CSV file: {csv_path}")
    last_size = os.path.getsize(csv_path) if os.path.exists(csv_path) else 0

    while True:
        try:
            current_size = os.path.getsize(csv_path)
            if current_size != last_size:
                update_firebase()
                last_size = current_size
            time.sleep(1)  # Check every second
        except FileNotFoundError:
            print(f"Waiting for CSV file at {csv_path}")
            time.sleep(5)  # Wait longer if file is missing
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()