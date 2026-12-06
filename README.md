# Driver Monitoring System — YOLOv5 (Graduation Project)

Real-time driver monitoring that detects distracted and dangerous driver states from an in-car camera.
A phone or webcam streams frames to a server, a custom-trained **YOLOv5** model classifies the driver
into **12 driver-condition classes**, and the results are logged and pushed to **Firebase** for a mobile
app and embedded alert hardware.

Graduation project, Faculty of Computer and Information Sciences, Ain Shams University (2025).

**Stack:** Python · PyTorch · YOLOv5 · OpenCV · Flask · Node.js/Express · Firebase Realtime Database ·
Flutter (mobile app) · embedded C (alerts over serial)

## How it works

```
Phone / webcam ──HTTPS──► streaming server (Flask or Express) ──► to_test/  (one frame every few seconds)
                                                                      │
                                         watchdog file watcher ◄──────┘
                                                   │
                                 YOLOv5 detect.py with custom weights (12 classes)
                                                   │
                       results.csv  (image, confidence, driver status, timestamp)
                                                   │
                              Firebase Realtime Database ──► mobile app + alert hardware
```

## Classes

| Class | Driver condition |
|---|---|
| c0 | Safe driving |
| c1 | Texting (right hand) |
| c2 | Talking on the phone (right hand) |
| c3 | Texting (left hand) |
| c4 | Talking on the phone (left hand) |
| c5 | Operating the radio |
| c6 | Drinking |
| c7 | Reaching behind |
| c8 | Hair and makeup |
| c9 | Talking to a passenger |
| c10 | Sleeping / drowsy |
| c11 | Fainting / unconscious |

c0–c9 follow the State Farm Distracted Driver dataset; c10 and c11 were added for this project with
extra collected and augmented images.

## Repository layout

```
detection/        watch a folder and run YOLOv5 on each new frame, log results; evaluation scripts
dataset_tools/    label generation, augmentation, dataset reorganisation, train/test split, resizing
firebase/         push the latest detection results to Firebase Realtime Database
streaming/
  flask_https/    HTTPS Flask server + browser page that captures camera frames on a phone
  node_service/   the same frame upload service in Node.js/Express
```

## Training data

Datasets are not stored in this repository (several GB):

- [State Farm Distracted Driver Detection](https://www.kaggle.com/c/state-farm-distracted-driver-detection) (Kaggle)
- Distracted Driving dataset (Roboflow, COCO format)
- Additional sleeping and fainting images, extended with the augmentation script in `dataset_tools/`

## Run it

1. Clone [ultralytics/yolov5](https://github.com/ultralytics/yolov5) and install its requirements, then copy
   the scripts from `detection/` and `detection/data.yaml` into the `yolov5` folder.
2. Put the trained weights (`last.pt`) in the `yolov5` folder. The weights are not committed because of their size.
3. Start the detector: `python auto_detect_with_logging.py` (set `INPUT_DIR` / `OUTPUT_DIR` to change folders).
4. Start a streaming server, for example `python streaming/flask_https/server.py` with `TLS_CERT` and
   `TLS_KEY` set to a local certificate (for example made with `mkcert`), and open it on the phone.
5. Optional: push results to Firebase with `firebase/update_firebase.py`, after setting
   `FIREBASE_CREDENTIALS` (path to your service account file) and `FIREBASE_DATABASE_URL`.

## Team

Built by a student team; my part covered the computer-vision pipeline (dataset preparation, YOLOv5
training and evaluation, real-time detection and the streaming services).
