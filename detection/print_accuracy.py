import os

# Path to val.py output (adjust 'exp' to match your run, e.g., 'exp2')
results_file = "runs/val/results.txt"

if os.path.exists(results_file):
    with open(results_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            if "all" in line:
                parts = line.split()
                map50 = float(parts[-2]) * 100  # mAP@0.5
                map50_95 = float(parts[-1]) * 100  # mAP@0.5:0.95
                precision = float(parts[-4]) * 100  # Precision
                recall = float(parts[-3]) * 100  # Recall
                print(f"Accuracy (mAP@0.5): {map50:.1f}%")
                print(f"mAP@0.5:0.95: {map50_95:.1f}%")
                print(f"Precision: {precision:.1f}%")
                print(f"Recall: {recall:.1f}%")
                break
else:
    print("Run val.py first to generate results!")