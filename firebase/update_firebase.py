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

def get_last_row():
    """Read only the last row from the CSV file."""
    if not os.path.exists(csv_path):
        print(f"CSV file not found at {csv_path}")
        return None

    try:
        with open(csv_path, mode='r', newline='') as file:
            reader = list(csv.reader(file))  # Read all rows into a list
            if len(reader) <= 1:  # Check if file has only header or is empty
                print("No data rows found in CSV")
                return None
            return reader[-1]  # Return the last row
    except csv.Error as e:
        print(f"CSV parsing error: {e}")
        return None

def update_firebase():
    last_row = get_last_row()
    if last_row is None:
        return

    try:
        entry = tuple(last_row)  # Convert to tuple for hashable set
        if entry not in processed_entries:
            image_name, accuracy, status, timestamp = last_row
            # Access the 'health' node
            ref = db.reference('health')
            # Create 'health' node if it doesn't exist
            if ref.get() is None:
                initial_data = {
                    'status': 'Unknown',
                    'accuracy': 0.0,
                    'timestamp': '2025-06-18 18:53:00'
                }
                ref.set(initial_data)
                print("Created health node with initial values")
            # Update the 'health' node
            update_data = {
                'status': status if status else 'Unknown',
                'accuracy': float(accuracy) if accuracy else 0.0,
                'timestamp': timestamp if timestamp else '2025-06-18 18:53:00'
            }
            ref.set(update_data)
            processed_entries.add(entry)
            print(f"Updated Firebase health node: {status}, {accuracy}, {timestamp}")
    except ValueError as e:
        print(f"Error processing row {last_row}: {e}")
    except Exception as e:
        print(f"Firebase update error: {e}")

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