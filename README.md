# Real-Time Detection (Ignite)

A real-time object detection system for your webcam, built with **YOLO** (Ultralytics) and **OpenCV**.

## Features
- Real-time webcam detection with on-screen FPS
- Pretrained YOLOv5 (COCO, 80 classes) out of the box
- Custom trained model support: drop your weights in `Ignite/lib/best.pt`
- Training script to fine-tune on your own dataset

## Installation

```bash
git clone https://github.com/ShehryarRaza09/real-time_detection.git
cd real-time_detection

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r Ignite/requirements.txt
```

## Run

```bash
python Ignite/ignite.py
```

Press **q** in the detection window to quit.

If `Ignite/lib/best.pt` contains trained weights they are used; otherwise the pretrained
`yolov5su.pt` model is downloaded automatically (~18 MB) on first run.

## Train a custom model

Prepare a dataset in YOLO format with a `data.yaml`, then:

```bash
python Ignite/train/train.py --data path/to/data.yaml --epochs 50
```

The best weights are copied to `Ignite/lib/best.pt`, and `ignite.py` will use them automatically.

## Project Structure

```
Ignite/
├── ignite.py            # Main loop: camera → detection → display
├── core/capture.py      # Webcam capture
├── core/detector.py     # YOLO model loading and inference
├── train/train.py       # Fine-tuning script
├── utils/config.py      # Load / save settings (lib/data/config/config.json)
└── lib/best.pt          # Your custom weights (optional)
```

## Tips
- Change the confidence threshold in `Detector(conf=...)` (default 0.45).
- Use a different camera with `ScreenCapture(camera_index=1)` in `ignite.py`.
