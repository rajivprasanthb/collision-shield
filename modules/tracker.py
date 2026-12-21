"""ByteTrack object tracking and movement analysis module for Phase 3.

Reuses the Phase 2 YOLO class definitions, colors, and model loader
from `modules.detector`. Assigns persistent tracking IDs across frames,
records previous and current object positions, estimates movement
direction (Left, Right, Approaching, Moving Away, or Stationary), and
renders annotated bounding boxes with tracking IDs and direction.

Note: Phase 3 performs tracking and movement analysis only —
no collision prediction or risk calculations are implemented here.
"""

from collections import deque
from typing import Any, Deque, Dict, List, Tuple

import cv2
import numpy as np

from modules.detector import (
    CLASS_COLORS_BGR,
    DEFAULT_IMGSZ,
    PEDESTRIAN_CLASS_ID,
    TARGET_CLASSES,
    VEHICLE_CLASS_IDS,
)

# ByteTrack parameters tuned for 640x360 frames processed with frame skipping
BYTETRACK_TUNING: Dict[str, Any] = {
    "track_high_thresh": 0.30,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.35,
    "track_buffer": 45,
    "match_thresh": 0.85,
    "fuse_score": True,
}

DIRECTION_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Left": (235, 99, 37),         # Blue
    "Right": (116, 42, 11),        # Dark Blue
    "Approaching": (38, 38, 220),  # Red-orange highlight for visual clarity only
    "Moving Away": (61, 163, 22),  # Green
    "Stationary": (120, 113, 108), # Neutral slate
    "Tracking": (180, 130, 70),    # Initial frame before motion exists
}


def configure_bytetrack(model: Any, overrides: Dict[str, Any] = BYTETRACK_TUNING) -> None:
    """Apply ID-consistency tuning directly to attached ByteTrack instances."""
    predictor = getattr(model, "predictor", None)
    if predictor is None or not hasattr(predictor, "trackers"):
        return
    for tracker in predictor.trackers:
        args = getattr(tracker, "args", None)
        if args is not None:
            for key, value in overrides.items():
                if hasattr(args, key):
                    setattr(args, key, value)
        if "track_buffer" in overrides and hasattr(tracker, "max_frames_lost"):
            tracker.max_frames_lost = int(overrides["track_buffer"])


def reset_model_tracker(model: Any) -> None:
    """Reset and tune Ultralytics internal ByteTrack state before a new video run."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "trackers"):
        for tracker in predictor.trackers:
            if hasattr(tracker, "reset"):
                tracker.reset()
        configure_bytetrack(model)


def estimate_movement_direction(
    prev_pos: Tuple[float, float],
    curr_pos: Tuple[float, float],
    prev_area: float,
    curr_area: float,
    frame_width: int,
    frame_height: int,
) -> str:
    """Estimate object movement direction from consecutive bounding boxes.

    Uses both bounding-box center displacement (dx, dy) and relative box
    area change to classify motion into: Left, Right, Approaching,
    Moving Away, or Stationary.
    """
    dx = curr_pos[0] - prev_pos[0]
    dy = curr_pos[1] - prev_pos[1]
    area_ratio = (curr_area - prev_area) / max(prev_area, 1.0)

    move_thresh_x = max(2.5, frame_width * 0.004)
    move_thresh_y = max(2.5, frame_height * 0.004)
    area_thresh = 0.05

    # Strong apparent size change indicates depth motion relative to camera
    if area_ratio >= area_thresh and abs(dx) <= abs(dy) * 1.5 + move_thresh_x:
        return "Approaching"
    if area_ratio <= -area_thresh and abs(dx) <= abs(dy) * 1.5 + move_thresh_x:
        return "Moving Away"

    # Compare horizontal vs. vertical center displacement
    if abs(dx) >= move_thresh_x and abs(dx) >= abs(dy):
        return "Right" if dx > 0 else "Left"
    if abs(dy) >= move_thresh_y:
        return "Approaching" if dy > 0 else "Moving Away"

    # Fall back to subtle size trend if center barely shifted
    if area_ratio >= area_thresh:
        return "Approaching"
    if area_ratio <= -area_thresh:
        return "Moving Away"

    return "Stationary"


class MovementTracker:
    """Maintains per-ID position history, directions, and unique counts."""

    def __init__(
        self,
        max_trail_length: int = 10,
        tracker_config: str = "bytetrack.yaml",
        max_stale_frames: int = 90,
    ) -> None:
        self.max_trail_length = max_trail_length
        self.tracker_config = tracker_config
        self.max_stale_frames = max_stale_frames
        self.reset()

    def reset(self) -> None:
        """Clear all stored tracks, trails, and unique ID sets."""
        self.track_history: Dict[int, Dict[str, Any]] = {}
        self.unique_vehicle_ids: set = set()
        self.unique_pedestrian_ids: set = set()
        self.unique_car_ids: set = set()
        self.unique_motorcycle_ids: set = set()
        self.unique_bicycle_ids: set = set()
        self._step_count: int = 0
        self._tracker_tuned: bool = False

    def _prune_stale_tracks(self) -> None:
        """Remove inactive track histories to keep memory bounded on long videos."""
        cutoff = self._step_count - self.max_stale_frames
        if cutoff <= 0:
            return
        stale_ids = [
            tid for tid, state in self.track_history.items() if state.get("last_seen", 0) < cutoff
        ]
        for tid in stale_ids:
            del self.track_history[tid]

    def _update_track_state(
        self,
        track_id: int,
        cls_id: int,
        center: Tuple[float, float],
        area: float,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[Tuple[float, float], str, Deque[Tuple[int, int]]]:
        """Record previous/current position and return (prev_pos, direction, trail)."""
        if track_id not in self.track_history:
            trail: Deque[Tuple[int, int]] = deque(maxlen=self.max_trail_length)
            trail.append((int(round(center[0])), int(round(center[1]))))
            self.track_history[track_id] = {
                "prev_pos": center,
                "curr_pos": center,
                "prev_area": area,
                "curr_area": area,
                "direction": "Tracking",
                "cls_id": cls_id,
                "trail": trail,
                "last_seen": self._step_count,
            }
            return center, "Tracking", trail

        state = self.track_history[track_id]
        prev_pos = state["curr_pos"]
        prev_area = state["curr_area"]
        direction = estimate_movement_direction(
            prev_pos=prev_pos,
            curr_pos=center,
            prev_area=prev_area,
            curr_area=area,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        state["prev_pos"] = prev_pos
        state["curr_pos"] = center
        state["prev_area"] = prev_area
        state["curr_area"] = area
        state["direction"] = direction
        state["cls_id"] = cls_id
        state["last_seen"] = self._step_count
        state["trail"].append((int(round(center[0])), int(round(center[1]))))

        return prev_pos, direction, state["trail"]

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        model: Any,
        confidence: float = 0.35,
        imgsz: int = DEFAULT_IMGSZ,
        copy_frame: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run ByteTrack on a single frame and annotate IDs, boxes, and directions.

        Args:
            frame_bgr: Input OpenCV frame in BGR format.
            model: Loaded ultralytics YOLO model instance.
            confidence: Minimum detection confidence threshold.
            imgsz: Inference image size passed to YOLO (default 416).
            copy_frame: Set False to annotate in place and avoid an extra frame copy.

        Returns:
            Tuple of (annotated_frame_bgr, tracking_counts_dict).
        """
        self._step_count += 1
        annotated = frame_bgr.copy() if copy_frame else frame_bgr
        direction_counts: Dict[str, int] = {
            "Left": 0,
            "Right": 0,
            "Approaching": 0,
            "Moving Away": 0,
            "Stationary": 0,
        }
        active_tracks: List[Dict[str, Any]] = []

        counts: Dict[str, Any] = {
            "vehicles": 0,
            "pedestrians": 0,
            "cars": 0,
            "motorcycles": 0,
            "bicycles": 0,
            "unique_vehicles": len(self.unique_vehicle_ids),
            "unique_pedestrians": len(self.unique_pedestrian_ids),
            "directions": direction_counts,
            "active_tracks": active_tracks,
        }

        results = model.track(
            source=frame_bgr,
            classes=list(TARGET_CLASSES.keys()),
            conf=confidence,
            imgsz=imgsz,
            tracker=self.tracker_config,
            persist=True,
            verbose=False,
        )

        if not self._tracker_tuned:
            configure_bytetrack(model)
            self._tracker_tuned = True

        if self._step_count % 30 == 0:
            self._prune_stale_tracks()

        if not results:
            return annotated, counts

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return annotated, counts

        height, width = annotated.shape[:2]
        scale = max(width, height) / 1000.0
        box_thickness = max(2, int(round(2.5 * scale)))
        font_scale = max(0.45, min(0.80, 0.52 * scale))
        font_thickness = max(1, int(round(1.5 * scale)))
        trail_thickness = max(2, int(round(2.0 * scale)))

        xyxy_list = boxes.xyxy.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)
        conf_list = boxes.conf.cpu().numpy()
        id_list = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else [None] * len(xyxy_list)
        )

        for (x1, y1, x2, y2), cls_id, conf, track_id in zip(
            xyxy_list, cls_list, conf_list, id_list
        ):
            if cls_id not in TARGET_CLASSES:
                continue

            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
            box_w = max(1.0, float(x2 - x1))
            box_h = max(1.0, float(y2 - y1))
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            area = box_w * box_h

            color = CLASS_COLORS_BGR.get(cls_id, (216, 78, 29))
            label_name = TARGET_CLASSES[cls_id]

            # Update per-frame counts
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

            # Update unique tracked ID sets and motion direction when ByteTrack assigns an ID
            if track_id is not None:
                tid = int(track_id)
                if cls_id == PEDESTRIAN_CLASS_ID:
                    self.unique_pedestrian_ids.add(tid)
                elif cls_id in VEHICLE_CLASS_IDS:
                    self.unique_vehicle_ids.add(tid)
                    if cls_id == 2:
                        self.unique_car_ids.add(tid)
                    elif cls_id == 3:
                        self.unique_motorcycle_ids.add(tid)
                    elif cls_id == 1:
                        self.unique_bicycle_ids.add(tid)

                prev_pos, direction, trail = self._update_track_state(
                    track_id=tid,
                    cls_id=cls_id,
                    center=center,
                    area=area,
                    frame_width=width,
                    frame_height=height,
                )

                if direction in direction_counts:
                    direction_counts[direction] += 1

                active_tracks.append(
                    {
                        "id": tid,
                        "label": label_name,
                        "direction": direction,
                        "prev_pos": (int(round(prev_pos[0])), int(round(prev_pos[1]))),
                        "curr_pos": (int(round(center[0])), int(round(center[1]))),
                        "bbox": (x1_i, y1_i, x2_i, y2_i),
                    }
                )

                # Draw motion trail and center points (previous -> current)
                if len(trail) >= 2:
                    pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(annotated, [pts], False, color, trail_thickness, cv2.LINE_AA)
                cv2.circle(
                    annotated,
                    (int(round(prev_pos[0])), int(round(prev_pos[1]))),
                    max(2, int(round(3 * scale))),
                    (255, 255, 255),
                    -1,
                )
                cv2.circle(
                    annotated,
                    (int(round(center[0])), int(round(center[1]))),
                    max(3, int(round(4 * scale))),
                    color,
                    -1,
                )

                label_text = f"ID #{tid} {label_name} {conf:.2f} | {direction}"
            else:
                label_text = f"{label_name} {conf:.2f}"

            # Draw bounding box
            cv2.rectangle(annotated, (x1_i, y1_i), (x2_i, y2_i), color, box_thickness)

            # Draw readable label tag above the box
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

        counts["unique_vehicles"] = len(self.unique_vehicle_ids)
        counts["unique_pedestrians"] = len(self.unique_pedestrian_ids)
        return annotated, counts
