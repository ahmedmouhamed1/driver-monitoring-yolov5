import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from sklearn.metrics import precision_score, recall_score
from yolov5.utils.metrics import ap_per_class

# Configuration
WEIGHTS = 'last.pt'  # Path to model weights
DATA_DIR = 'data/test'  # Folder with images and labels (e.g., image1.jpg, image1.txt)
IMG_SIZE = 640  # Image size
CONF_THRES = 0.25  # Confidence threshold
CLASSES = ['c0', 'c1', 'c2', 'c3','c4','c5','c6','c7','c8','c9','c10','c11']  # Update with your class names
SAVE_DIR = 'runs/detect/exp9'  # Output directory

# Load model
model = torch.hub.load('ultralytics/yolov5', 'custom', path=WEIGHTS, force_reload=True)
model.conf = CONF_THRES
model.eval()

# Get list of images
data_dir = Path(DATA_DIR)
if not data_dir.exists():
    raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")
img_paths = list(data_dir.glob('*.[jJ][pP][gG]')) + list(data_dir.glob('*.[pP][nN][gG]'))
if not img_paths:
    raise FileNotFoundError(f"No images found in {DATA_DIR}")

# Initialize lists for metrics
all_detections = []
all_gt_labels = []
all_conf_scores = []
all_cls_names = []
class_stats = {cls: [] for cls in CLASSES}  # For per-class metrics

# Process each image
os.makedirs(SAVE_DIR, exist_ok=True)
for img_path in img_paths:
    print(f"\nProcessing: {img_path}")
    
    # Load and preprocess image
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Failed to load image: {img_path}")
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Perform inference
    results = model(img_resized, size=IMG_SIZE)
    detections = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, class]

    # Print detection results
    print(f"Detections for {img_path.name}:")
    img_conf_scores = []
    img_cls_names = []
    img_detections = []
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        cls_name = CLASSES[int(cls)] if int(cls) < len(CLASSES) else f'class{int(cls)}'
        print(f"Class: {cls_name}, Confidence: {conf:.3f}, BBox: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        img_conf_scores.append(conf)
        img_cls_names.append(cls_name)
        img_detections.append([int(cls), x1 / IMG_SIZE, y1 / IMG_SIZE, x2 / IMG_SIZE, y2 / IMG_SIZE, conf])
    all_conf_scores.extend(img_conf_scores)
    all_cls_names.extend(img_cls_names)
    all_detections.extend(img_detections)

    # Save output image with detections
    results.render()
    output_img = results.ims[0]
    output_path = str(Path(SAVE_DIR) / img_path.name)
    cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
    print(f"Output image saved to: {output_path}")

    # Load ground truth labels from same folder
    label_path = data_dir / f"{img_path.stem}.txt"
    img_gt_labels = []
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                try:
                    cls, x_center, y_center, width, height = map(float, line.split())
                    img_gt_labels.append([cls, x_center, y_center, width, height])
                except ValueError:
                    print(f"Invalid label format in {label_path}")
        all_gt_labels.extend(img_gt_labels)

    # Collect stats for mAP calculation
    if img_gt_labels and img_detections:
        for det in img_detections:
            cls, x1, y1, x2, y2, conf = det
            x_center, y_center = (x1 + x2) / 2, (y1 + y2) / 2
            width, height = x2 - x1, y2 - y1
            gt_match = [g for g in img_gt_labels if g[0] == cls]
            ious = []
            for g in gt_match:
                x1g, y1g, w_g, h_g = g[1] - g[3]/2, g[2] - g[4]/2, g[3], g[4]
                x1p, y1p, w_p, h_p = x_center - width/2, y_center - height/2, width, height
                xx1, yy1 = max(x1g, x1p), max(y1g, y1p)
                xx2, yy2 = min(x1g + w_g, x1p + w_p), min(y1g + h_g, y1p + h_p)
                inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                union = w_g * h_g + w_p * h_p - inter
                iou = inter / union if union > 0 else 0
                ious.append(iou)
            ious = np.array(ious) if ious else np.zeros(0)
            class_stats[CLASSES[int(cls)] if int(cls) < len(CLASSES) else f'class{int(cls)}'].append([conf, ious.max() if len(ious) > 0 else 0])

# Compute accuracy metrics
if all_gt_labels and all_detections:
    all_gt_labels = np.array(all_gt_labels)
    all_detections = np.array(all_detections)
    
    # Convert detections to YOLO format
    pred_labels = []
    for det in all_detections:
        cls, x1, y1, x2, y2, conf = det
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        pred_labels.append([cls, x_center, y_center, width, height, conf])
    pred_labels = np.array(pred_labels) if len(pred_labels) > 0 else np.zeros((0, 6))

    # Compute precision and recall
    gt_classes = all_gt_labels[:, 0].astype(int) if len(all_gt_labels) > 0 else np.array([])
    pred_classes = pred_labels[:, 0].astype(int) if len(pred_labels) > 0 else np.array([])
    if len(gt_classes) > 0 and len(pred_classes) > 0:
        precision = precision_score(gt_classes, pred_classes, average='weighted', zero_division=0)
        recall = recall_score(gt_classes, pred_classes, average='weighted', zero_division=0)
        print(f"\nAccuracy Metrics for Folder:")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")

        # Compute mAP per class
        stats = []
        for cls_name in class_stats:
            cls_id = CLASSES.index(cls_name) if cls_name in CLASSES else int(cls_name.replace('class', ''))
            for conf, iou in class_stats[cls_name]:
                stats.append([conf, cls_id, iou])
        stats = np.array(stats) if stats else np.zeros((0, 3))
        if len(stats) > 0:
            ap, ap_class = ap_per_class(stats[:, 0], stats[:, 1], stats[:, 2], list(range(len(CLASSES))))
            print(f"mAP@0.5: {np.mean(ap[0]):.3f}")
            print(f"mAP@0.5:0.95: {np.mean(ap):.3f}")
            for i, cls in enumerate(ap_class):
                cls_name = CLASSES[cls] if cls < len(CLASSES) else f'class{cls}'
                print(f"mAP@0.5 for {cls_name}: {ap[0][i]:.3f}")
    else:
        print("\nNo valid ground truth or predictions for accuracy metrics.")
else:
    print("\nNo ground truth labels or detections found. Skipping accuracy metrics.")

# Plot average confidence scores per class
if all_conf_scores:
    class_conf = {cls: [] for cls in CLASSES}
    for conf, cls_name in zip(all_conf_scores, all_cls_names):
        if cls_name in class_conf:
            class_conf[cls_name].append(conf)
    
    valid_classes = [cls for cls, confs in class_conf.items() if confs]
    valid_conf = [np.mean(confs) for confs in class_conf.values() if confs]
    
    if valid_conf:
        plt.figure(figsize=(8, 6))
        plt.bar(valid_classes, valid_conf, color=['#36A2EB', '#FF6384', '#FFCE56'][:len(valid_conf)])
        plt.xlabel('Classes')
        plt.ylabel('Average Confidence Score')
        plt.title('Average Confidence Scores per Class')
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{SAVE_DIR}/avg_confidence_plot.png')
        plt.close()
        print(f"\nConfidence plot saved to: {SAVE_DIR}/avg_confidence_plot.png")

# Plot mAP@0.5 per class
if all_gt_labels and all_detections and len(stats) > 0:
    plt.figure(figsize=(8, 6))
    plt.bar([CLASSES[cls] if cls < len(CLASSES) else f'class{cls}' for cls in ap_class], ap[0], color=['#36A2EB', '#FF6384', '#FFCE56'][:len(ap_class)])
    plt.xlabel('Classes')
    plt.ylabel('mAP@0.5')
    plt.title('mAP@0.5 per Class')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/map_per_class_plot.png')
    plt.close()
    print(f"mAP plot saved to: {SAVE_DIR}/map_per_class_plot.png")

# Generate Chart.js config for confidence scores
if valid_conf:
    chart_config = {
        "type": "bar",
        "data": {
            "labels": valid_classes,
            "datasets": [{
                "label": "Average Confidence Scores",
                "data": valid_conf,
                "backgroundColor": ["#36A2EB", "#FF6384", "#FFCE56"][:len(valid_conf)],
                "borderColor": ["#2A80B9", "#CC4B37", "#D4A017"][:len(valid_conf)],
                "borderWidth": 1
            }]
        },
        "options": {
            "scales": {
                "y": {
                    "beginAtZero": True,
                    "title": {"display": True, "text": "Average Confidence Score"},
                    "max": 1
                },
                "x": {
                    "title": {"display": True, "text": "Classes"}
                }
            },
            "plugins": {
                "legend": {"display": True},
                "title": {"display": True, "text": "Average Confidence Scores per Class"}
            }
        }
    }
    print("\nChart.js Config for Confidence Scores:")
    print(chart_config)

# Generate Chart.js config for mAP@0.5
if all_gt_labels and all_detections and len(stats) > 0:
    map_chart_config = {
        "type": "bar",
        "data": {
            "labels": [CLASSES[cls] if cls < len(CLASSES) else f'class{cls}' for cls in ap_class],
            "datasets": [{
                "label": "mAP@0.5",
                "data": ap[0].tolist(),
                "backgroundColor": ["#36A2EB", "#FF6384", "#FFCE56"][:len(ap_class)],
                "borderColor": ["#2A80B9", "#CC4B37", "#D4A017"][:len(ap_class)],
                "borderWidth": 1
            }]
        },
        "options": {
            "scales": {
                "y": {
                    "beginAtZero": True,
                    "title": {"display": True, "text": "mAP@0.5"},
                    "max": 1
                },
                "x": {
                    "title": {"display": True, "text": "Classes"}
                }
            },
            "plugins": {
                "legend": {"display": True},
                "title": {"display": True, "text": "mAP@0.5 per Class"}
            }
        }
    }
    print("\nChart.js Config for mAP@0.5:")
    print(map_chart_config)