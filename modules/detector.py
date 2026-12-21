"""YOLO + OpenCV road-user detection module for Phase 2.

Detects cars, motorcycles, bicycles, and pedestrians frame by frame
using a lightweight pretrained YOLOv8n model.

Note: Phase 2 performs detection only — no object tracking,
collision prediction, or risk calculations are implemented here.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np

# COCO class IDs used by pretrained YOLOv8 models
TARGET_CLASSES: Dict[int, str] = {
    0: "Pedestrian",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
}

VEHICLE_CLASS_IDS = {1, 2, 3}
PEDESTRIAN_CLASS_ID = 0

# Optimized processing defaults for real-time speed
PROCESS_WIDTH = 640
PROCESS_HEIGHT = 360
DEFAULT_IMGSZ = 416

# BGR bounding-box colors matched to a clean blue/dark-blue dashboard theme
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (61, 163, 22),    # Pedestrian - Green (#16A34A)
    1: (8, 179, 234),    # Bicycle    - Amber (#EAB308)
    2: (235, 99, 37),    # Car        - Blue  (#2563EB)
    3: (116, 42, 11),    # Motorcycle - Dark Blue (#0B2A74)
}

DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "yolov8n.pt")
_MODEL_CACHE: Dict[str, Any] = {}


def load_yolo_model(model_path: str = DEFAULT_MODEL_PATH) -> Any:
    """Load and cache a pretrained lightweight YOLOv8n model for reuse."""
    resolved = str(Path(model_path).resolve())
    cached = _MODEL_CACHE.get(resolved)
    if cached is not None:
        return cached

    from ultralytics import YOLO

    model = YOLO(resolved)
    _MODEL_CACHE[resolved] = model
    return model


def resize_for_processing(
    frame_bgr: np.ndarray,
    target_width: int = PROCESS_WIDTH,
    target_height: int = PROCESS_HEIGHT,
) -> np.ndarray:
    """Resize a BGR frame to the target processing resolution (default 640x360)."""
    height, width = frame_bgr.shape[:2]
    if width == target_width and height == target_height:
        return frame_bgr
    return cv2.resize(
        frame_bgr,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )


def detect_frame(
    frame_bgr: np.ndarray,
    model: Any,
    confidence: float = 0.35,
    imgsz: int = DEFAULT_IMGSZ,
    copy_frame: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Run single-frame YOLO detection and draw boxes, labels, and scores.

    Args:
        frame_bgr: Input video frame in OpenCV BGR format.
        model: Loaded ultralytics YOLO model instance.
        confidence: Minimum detection confidence threshold (0.0 to 1.0).
        imgsz: Inference image size passed to YOLO (default 416).
        copy_frame: Set False to annotate in place and avoid an extra frame copy.

    Returns:
        A tuple of (annotated_frame_bgr, counts_dict).
    """
    annotated = frame_bgr.copy() if copy_frame else frame_bgr
    counts: Dict[str, int] = {
        "vehicles": 0,
        "pedestrians": 0,
        "cars": 0,
        "motorcycles": 0,
        "bicycles": 0,
    }

    results = model.predict(
        source=frame_bgr,
        classes=list(TARGET_CLASSES.keys()),
        conf=confidence,
        imgsz=imgsz,
        verbose=False,
    )

    if not results:
        return annotated, counts

    result = results[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return annotated, counts

    height, width = annotated.shape[:2]
    scale = max(width, height) / 1000.0
    box_thickness = max(2, int(round(2.5 * scale)))
    font_scale = max(0.45, min(0.85, 0.55 * scale))
    font_thickness = max(1, int(round(1.6 * scale)))

    xyxy_list = boxes.xyxy.cpu().numpy()
    cls_list = boxes.cls.cpu().numpy().astype(int)
    conf_list = boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), cls_id, conf in zip(xyxy_list, cls_list, conf_list):
        if cls_id not in TARGET_CLASSES:
            continue

        x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
        color = CLASS_COLORS_BGR.get(cls_id, (216, 78, 29))
        label_name = TARGET_CLASSES[cls_id]
        label_text = f"{label_name} {conf:.2f}"

        # Count detected road users by category
        if cls_id == PEDESTRIAN_CLASS_ID:
            counts["pedestrians"] += 1
        elif cls_id in VEHICLE_CLASS_IDS:
            counts["vehicles"] += 1
            if cls_id == 2:
                counts["cars"] += 1
            elif cls_id == 3:
                counts["motorcycles"] += 1
            elif cls_id == 1:
                counts["bicycles"] += 1

        # Draw bounding box
        cv2.rectangle(annotated, (x1_i, y1_i), (x2_i, y2_i), color, box_thickness)

        # Draw readable label tag above the box (or inside top edge if near ceiling)
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad_x, pad_y = 6, 4
        tag_top = y1_i - text_h - baseline - pad_y * 2
        if tag_top < 0:
            tag_top = y1_i
        tag_bottom = tag_top + text_h + baseline + pad_y * 2
        tag_right = min(width - 1, x1_i + text_w + pad_x * 2)

        cv2.rectangle(annotated, (x1_i, tag_top), (tag_right, tag_bottom), color, -1)
        cv2.putText(
            annotated,
            label_text,
            (x1_i + pad_x, tag_bottom - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated, counts


def open_video_capture(video_path: str) -> cv2.VideoCapture:
    """Open a video file using OpenCV and verify it is readable."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video file: {video_path}")
    return cap


def get_video_metadata(cap: cv2.VideoCapture) -> Dict[str, float]:
    """Return basic metadata for an opened OpenCV VideoCapture."""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    return {
        "fps": fps if fps > 0 else 25.0,
        "frame_count": frame_count,
        "width": width,
        "height": height,
    }
