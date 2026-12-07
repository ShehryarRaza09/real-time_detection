import os
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

# Pretrained models (downloaded automatically on first use)
EVERYTHING_MODEL = "yoloe-11s-seg-pf.pt"  # YOLOE prompt-free: ~4,500 kinds of objects (~28 MB)
FAST_MODEL = "yolo11n.pt"                 # COCO: 80 common objects, fastest (~5.4 MB)
POSE_MODEL = "yolo11n-pose.pt"            # people + body keypoints (~6 MB)
DEFAULT_MODEL = EVERYTHING_MODEL

# Labels that describe a person. When the pose model is on, people come from it
# (with a head-and-body box), so these labels are dropped from the object model.
PERSON_LABELS = {
    "person", "man", "woman", "boy", "girl", "child", "kid", "baby", "people",
    "adult", "lady", "gentleman", "guy", "teenager", "toddler", "student",
    "male", "female", "human", "human face", "face", "head", "portrait", "selfie",
}

# COCO keypoint indices (yolo11n-pose)
HEAD = [0, 1, 2, 3, 4]          # nose, eyes, ears
SHOULDERS = [5, 6]
TORSO_AND_LEGS = [5, 6, 11, 12, 13, 14, 15, 16]  # shoulders, hips, knees, ankles
KP_CONF = 0.5

# Boxes covering more than this share of the frame are scene tags from the
# open-vocabulary model ("studio shot", "hospital room", ...), not objects.
MAX_BOX_AREA = 0.6


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    conf: float


def body_box(kpts_xy, kpts_conf, frame_shape):
    """Box around the head and body only (arms and hands are ignored).

    Returns (x1, y1, x2, y2) or None if too few body keypoints are visible.
    """
    h_img, w_img = frame_shape[:2]
    visible = kpts_conf >= KP_CONF
    head = [i for i in HEAD if visible[i]]
    body = [i for i in TORSO_AND_LEGS if visible[i]]
    if not head and len(body) < 2:
        return None

    pts = kpts_xy[head + body]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)

    # Keypoints sit on the face, not the outline: grow the box to cover the
    # whole head and the width of the body.
    shoulders = [i for i in SHOULDERS if visible[i]]
    if head:
        head_pts = kpts_xy[head]
        face_w = max(head_pts[:, 0].max() - head_pts[:, 0].min(), 1.0)
        if shoulders:
            neck_y = kpts_xy[shoulders][:, 1].mean()
            head_h = max(neck_y - head_pts[:, 1].mean(), face_w)
        else:
            head_h = face_w * 1.5
        y1 -= 0.7 * head_h            # top of the head
        hx = 0.6 * face_w
        x1 = min(x1, head_pts[:, 0].min() - hx)
        x2 = max(x2, head_pts[:, 0].max() + hx)
        if not body:                  # only the face is visible
            y2 += 0.6 * head_h

    pad = 0.06 * (x2 - x1)
    x1, x2 = x1 - pad, x2 + pad
    if len(body) >= 2 and not any(visible[i] for i in [11, 12, 13, 14, 15, 16]):
        # Only shoulders visible (e.g. sitting at a desk): the body continues
        # below the frame edge or below the shoulders.
        y2 = max(y2, min(h_img, y2 + 1.2 * (x2 - x1) * 0.5))

    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w_img - 1, int(x2)), min(h_img - 1, int(y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


# Body parts / clothing that are always "at the hand" but are not held objects
NOT_HELD_LABELS = PERSON_LABELS | {
    "hand", "finger", "thumb", "arm", "wrist", "palm", "fist", "nail", "fingernail",
    "skin", "sleeve", "shirt", "dress shirt", "t-shirt", "neckline", "collar",
    "gesture", "sign language", "hand gesture", "elbow", "forearm", "body", "chest",
    "jacket", "sweater", "hoodie", "top", "plaid", "pattern", "stripe",
}

LEFT_ARM, RIGHT_ARM = (7, 9), (8, 10)   # (elbow, wrist) keypoint indices


def hand_points(kpts_xy, kpts_conf):
    """Estimate where each visible hand is: (x, y, radius) per hand.

    The hand sits a little beyond the wrist along the forearm; the radius scales
    with the forearm length so it works near and far from the camera.
    """
    hands = []
    for elbow, wrist in (LEFT_ARM, RIGHT_ARM):
        if kpts_conf[wrist] < KP_CONF:
            continue
        w = kpts_xy[wrist]
        if kpts_conf[elbow] >= KP_CONF:
            fore = w - kpts_xy[elbow]
            length = float(np.hypot(*fore))
            center = w + 0.4 * fore
        else:
            length = 80.0
            center = w
        hands.append((float(center[0]), float(center[1]), max(40.0, 0.8 * length)))
    return hands


def held_objects(objects, hands, frame_shape, max_area=0.35):
    """Keep only the best object at each hand."""
    frame_area = float(frame_shape[0] * frame_shape[1])
    kept = []
    for hx, hy, r in hands:
        best = None
        for d in objects:
            if d.label.lower() in NOT_HELD_LABELS:
                continue
            if (d.x2 - d.x1) * (d.y2 - d.y1) > max_area * frame_area:
                continue  # too big to be in a hand (wall, door, bed, ...)
            # distance from the hand to the box (0 if the hand is inside it)
            dx = max(d.x1 - hx, 0.0, hx - d.x2)
            dy = max(d.y1 - hy, 0.0, hy - d.y2)
            if np.hypot(dx, dy) > r:
                continue
            if best is None or d.conf > best.conf:
                best = d
        if best is not None and best not in kept:
            kept.append(best)
    return kept


def _load(weights):
    name = os.path.basename(str(weights)).lower()
    if name.startswith("yoloe"):
        from ultralytics import YOLOE
        return YOLOE(weights)
    return YOLO(weights)


class Detector:
    def __init__(self, model_path="lib/best.pt", conf=0.35, iou=0.45, imgsz=416,
                 fallback=DEFAULT_MODEL, body_boxes=True, pose_imgsz=320,
                 held_only=True):
        # Use the custom-trained model if a real weights file exists,
        # otherwise fall back to a pretrained model.
        if model_path and os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
            weights = model_path
        else:
            if model_path:
                print(f"[IGNITE] No custom model at {model_path} - using pretrained {fallback}")
            weights = fallback

        print(f"[IGNITE] Loading object model ({weights}, imgsz={imgsz})...")
        self.model = _load(weights)
        print(f"[IGNITE] Object model knows {len(self.model.names)} kinds of objects")
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz            # smaller = faster on CPU (multiple of 32)
        self.body_boxes = body_boxes
        self.held_only = held_only

        self.pose = None
        self.pose_imgsz = pose_imgsz
        if body_boxes or held_only:
            print(f"[IGNITE] Loading pose model ({POSE_MODEL}) for person boxes and hand positions...")
            self.pose = YOLO(POSE_MODEL)
        if held_only:
            print("[IGNITE] Showing only objects held in a hand (use --all-objects to show everything)")
        print("[IGNITE] Models loaded successfully")

    def _people(self, frame):
        """Return [(person_conf, keypoints_xy, keypoints_conf), ...] from the pose model."""
        pr = self.pose(frame, conf=0.4, imgsz=self.pose_imgsz, verbose=False)[0]
        if pr.keypoints is None or not len(pr.boxes):
            return []
        kxy = pr.keypoints.xy.cpu().numpy()
        kcf = (pr.keypoints.conf.cpu().numpy() if pr.keypoints.conf is not None
               else np.ones(kxy.shape[:2]))
        return [(p, kxy[i], kcf[i]) for i, p in enumerate(pr.boxes.conf.tolist())]

    def detect(self, frame):
        """Return a list of Detection for one BGR frame."""
        people = self._people(frame) if self.pose is not None else []
        hands = [hp for _, kxy, kcf in people for hp in hand_points(kxy, kcf)]

        dets = []
        if not (self.held_only and not hands):   # no visible hand -> nothing is held
            # Held objects are matched to a hand, which removes most false boxes,
            # so a lower confidence is safe there.
            conf = min(self.conf, 0.25) if self.held_only else self.conf
            res = self.model(frame, conf=conf, iou=self.iou, imgsz=self.imgsz,
                             verbose=False, retina_masks=False)[0]
            names = res.names
            frame_area = float(frame.shape[0] * frame.shape[1])
            objects = []
            for (x1, y1, x2, y2), c, p in zip(res.boxes.xyxy.tolist(),
                                              res.boxes.cls.tolist(),
                                              res.boxes.conf.tolist()):
                label = str(names[int(c)])
                if self.pose is not None and label.lower() in PERSON_LABELS:
                    continue
                if (x2 - x1) * (y2 - y1) > MAX_BOX_AREA * frame_area and len(names) > 80:
                    continue  # whole-scene tag, not an object
                objects.append(Detection(int(x1), int(y1), int(x2), int(y2), label, float(p)))
            dets += held_objects(objects, hands, frame.shape) if self.held_only else objects

        if self.body_boxes:
            for p, kxy, kcf in people:
                box = body_box(kxy, kcf, frame.shape)
                if box is not None:
                    dets.append(Detection(*box, "person", float(p)))
        return dets

    def predict(self, frame):
        dets = self.detect(frame)
        return dets, self.draw(dets, frame.copy())

    @staticmethod
    def color(label):
        h = zlib.crc32(label.encode())
        if label == "person":
            return (0, 255, 0)
        return (60 + h % 196, 60 + (h >> 8) % 196, 60 + (h >> 16) % 196)

    @staticmethod
    def draw(dets, frame):
        """Draw detections (possibly from a slightly older frame) onto ``frame``."""
        if not dets:
            return frame
        for d in sorted(dets, key=lambda d: (d.x2 - d.x1) * (d.y2 - d.y1), reverse=True):
            col = Detector.color(d.label)
            cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), col, 2)
            text = f"{d.label} {d.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(d.y1, th + 6)
            cv2.rectangle(frame, (d.x1, ty - th - 6), (d.x1 + tw + 6, ty), col, -1)
            cv2.putText(frame, text, (d.x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return frame
