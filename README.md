# Real-Time Detection (Ignite)

A real-time object detection system for your webcam, built with **YOLO** (Ultralytics) and **OpenCV**.

## Features
- Smooth real-time webcam video: detection runs on a background thread, so the
  video stays at camera speed even on a slow CPU
- On-screen video FPS, detection FPS and object count
- **Held-object mode (default):** boxes only the object in your hand (at most one per hand),
  using hand positions from a pose model, so the rest of the room is ignored
- **Head-and-body person box:** built from pose keypoints, so it doesn't stretch when you
  move your arms or hold something
- Open-vocabulary YOLOE model that knows ~4,500 kinds of objects (`--fast` switches to
  YOLO11n with the 80 COCO objects)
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

Press **q** in the detection window (or close it) to quit. The window can be resized or maximized.

If `Ignite/lib/best.pt` contains trained weights they are used; otherwise the pretrained
`yoloe-11s-seg-pf.pt` (~28 MB) and `yolo11n-pose.pt` (~6 MB) models are downloaded automatically on first run.

Options:

| Option | Default | Meaning |
|---|---|---|
| `--imgsz` | `416` | Detection input size. `320` = fastest, `640` = finds smaller / farther objects but is slower |
| `--all-objects` | off | Show every detected object, not only the ones held in a hand |
| `--fast` | off | Use `yolo11n.pt` (80 COCO objects, ~3x faster) instead of YOLOE |
| `--no-body-box` | off | Use the plain person box (includes arms) instead of head-and-body |
| `--conf` | `0.35` | Minimum confidence to show a box (held objects use up to 0.25, since matching them to a hand already removes false boxes) |
| `--fallback` | `yoloe-11s-seg-pf.pt` | Pretrained model when there is no custom one |
| `--model` | `Ignite/lib/best.pt` | Custom weights |
| `--camera` | `0` | Camera index |

```bash
python Ignite/ignite.py --all-objects        # box everything in view
python Ignite/ignite.py --fast               # fastest, 80 common objects
```

On a laptop CPU (Intel i5-7200U) the video runs at camera speed (~25 FPS) and the boxes update
about 2 times per second with the default models (~6-8 times with `--fast`).
For held objects, keep your elbow and wrist in view - the hand position is estimated from them.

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
- Detection works best with good, even lighting - a bright light behind you makes you a dark silhouette.
- Use `--conf 0.25` to show more (less certain) detections, or `--conf 0.5` for fewer false boxes.
