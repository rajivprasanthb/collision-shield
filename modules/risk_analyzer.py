"""Lightweight collision risk analysis module for Phase 4.

Uses pure Python geometry on ByteTrack outputs from `modules.tracker` to:
- Estimate vehicle and pedestrian movement speeds (px/s)
- Estimate relative distances (px) between vehicle-pedestrian pairs
- Identify potential short-horizon path intersections
- Estimate basic time-to-collision (TTC) in seconds where closing occurs
- Compute an experimental risk score (0-100) classified as:
  SAFE (0-34), CAUTION (35-64), HIGH RISK (65-100)

Note: No deep-learning models, hardware, database, cloud services, or
Phase 5 alert dispatch logic are included here.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

VEHICLE_LABELS = {"Car", "Motorcycle", "Bicycle"}
PEDESTRIAN_LABEL = "Pedestrian"

SAFE_THRESHOLD = 35
HIGH_RISK_THRESHOLD = 65

RISK_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "SAFE": (61, 163, 22),       # Green  (#16A34A)
    "CAUTION": (8, 179, 234),    # Yellow (#EAB308)
    "HIGH RISK": (38, 38, 220),  # Red    (#DC2626)
}


def empty_risk_result() -> Dict[str, Any]:
    """Return a clean baseline SAFE risk dictionary."""
    return {
        "score": 0,
        "level": "SAFE",
        "min_distance_px": None,
        "min_ttc": None,
        "max_speed_px_s": 0.0,
        "path_intersections": 0,
        "pairs_evaluated": 0,
        "highest_pair": None,
        "pair_risks": [],
    }


def classify_risk_score(score: int) -> str:
    """Classify a numeric risk score (0-100) into SAFE, CAUTION, or HIGH RISK."""
    clamped = max(0, min(100, int(score)))
    if clamped >= HIGH_RISK_THRESHOLD:
        return "HIGH RISK"
    if clamped >= SAFE_THRESHOLD:
        return "CAUTION"
    return "SAFE"


def _compute_velocity(track: Dict[str, Any], fps: float) -> Tuple[float, float, float]:
    """Return (vx_px_s, vy_px_s, speed_px_s) for a track."""
    prev_x, prev_y = track["prev_pos"]
    curr_x, curr_y = track["curr_pos"]
    vx = (float(curr_x) - float(prev_x)) * fps
    vy = (float(curr_y) - float(prev_y)) * fps
    return vx, vy, math.hypot(vx, vy)


def _boxes_overlap(box_a: Optional[Tuple[int, int, int, int]], box_b: Optional[Tuple[int, int, int, int]]) -> bool:
    """Check whether two (x1, y1, x2, y2) bounding boxes intersect."""
    if not box_a or not box_b:
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def evaluate_pair_risk(
    vehicle: Dict[str, Any],
    pedestrian: Dict[str, Any],
    frame_width: int,
    frame_height: int,
    fps: float = 25.0,
    horizon_s: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate relative distance, speed, TTC, path intersection, and risk score."""
    diag = max(1.0, math.hypot(frame_width, frame_height))

    vx_pos, vy_pos = float(vehicle["curr_pos"][0]), float(vehicle["curr_pos"][1])
    px_pos, py_pos = float(pedestrian["curr_pos"][0]), float(pedestrian["curr_pos"][1])

    vvx, vvy, v_speed = _compute_velocity(vehicle, fps)
    pvx, pvy, p_speed = _compute_velocity(pedestrian, fps)

    dx = px_pos - vx_pos
    dy = py_pos - vy_pos
    distance_px = math.hypot(dx, dy)
    norm_dist = distance_px / diag

    # Relative velocity of pedestrian with respect to vehicle
    rvx = pvx - vvx
    rvy = pvy - vvy
    rv_sq = rvx * rvx + rvy * rvy

    # Closing speed along the line of sight (positive = moving closer)
    if distance_px > 1e-6:
        closing_speed = -(dx * rvx + dy * rvy) / distance_px
    else:
        closing_speed = 0.0

    # Time-to-collision estimation (only when actively closing)
    min_closing_px_s = diag * 0.01
    ttc: Optional[float] = None
    if distance_px <= 1e-6:
        ttc = 0.0
    elif closing_speed > min_closing_px_s:
        ttc = distance_px / closing_speed

    # Short-horizon closest point of approach (CPA) for path intersection check
    if rv_sq > 1e-3:
        t_cpa = _clamp(-(dx * rvx + dy * rvy) / rv_sq, 0.0, horizon_s)
    else:
        t_cpa = 0.0

    cpa_dist = math.hypot(dx + rvx * t_cpa, dy + rvy * t_cpa)
    norm_cpa = cpa_dist / diag

    overlapping = _boxes_overlap(vehicle.get("bbox"), pedestrian.get("bbox"))
    path_intersection = overlapping or (t_cpa > 0.0 and norm_cpa < 0.12)

    # 1. Proximity component (0-40 points)
    prox_ratio = _clamp((0.40 - norm_dist) / (0.40 - 0.06))
    prox_points = prox_ratio * 40.0

    # 2. Time-to-collision component (0-35 points)
    if ttc is None:
        ttc_points = 0.0
    elif ttc <= 1.2:
        ttc_points = 35.0
    elif ttc <= 3.5:
        ttc_points = 14.0 + ((3.5 - ttc) / 2.3) * 21.0
    elif ttc <= 6.0:
        ttc_points = ((6.0 - ttc) / 2.5) * 14.0
    else:
        ttc_points = 0.0

    # 3. Path intersection & approach bonus (0-25 points)
    if overlapping or norm_dist < 0.08:
        path_points = 25.0
    elif path_intersection and t_cpa <= 1.8 and norm_cpa < 0.06:
        path_points = 25.0
    elif path_intersection:
        path_points = 12.0
    elif vehicle.get("direction") == "Approaching" and norm_dist < 0.28:
        path_points = 8.0
    else:
        path_points = 0.0

    score = int(round(_clamp(prox_points + ttc_points + path_points, 0.0, 100.0)))
    level = classify_risk_score(score)

    return {
        "vehicle_id": vehicle["id"],
        "pedestrian_id": pedestrian["id"],
        "vehicle_label": vehicle["label"],
        "vehicle_pos": (int(round(vx_pos)), int(round(vy_pos))),
        "pedestrian_pos": (int(round(px_pos)), int(round(py_pos))),
        "distance_px": round(distance_px, 1),
        "vehicle_speed_px_s": round(v_speed, 1),
        "pedestrian_speed_px_s": round(p_speed, 1),
        "closing_speed_px_s": round(closing_speed, 1),
        "ttc": round(ttc, 2) if ttc is not None else None,
        "path_intersection": path_intersection,
        "score": score,
        "level": level,
    }


def analyze_collision_risk(
    active_tracks: List[Dict[str, Any]],
    frame_width: int,
    frame_height: int,
    fps: float = 25.0,
) -> Dict[str, Any]:
    """Compute overall frame collision risk across all vehicle-pedestrian pairs."""
    if not active_tracks:
        return empty_risk_result()

    vehicles = [t for t in active_tracks if t.get("label") in VEHICLE_LABELS]
    pedestrians = [t for t in active_tracks if t.get("label") == PEDESTRIAN_LABEL]

    max_speed = 0.0
    for track in active_tracks:
        _, _, spd = _compute_velocity(track, fps)
        if spd > max_speed:
            max_speed = spd

    if not vehicles or not pedestrians:
        result = empty_risk_result()
        result["max_speed_px_s"] = round(max_speed, 1)
        return result

    pair_risks: List[Dict[str, Any]] = []
    min_distance: Optional[float] = None
    min_ttc: Optional[float] = None
    intersections = 0

    for vehicle in vehicles:
        for pedestrian in pedestrians:
            pair = evaluate_pair_risk(
                vehicle=vehicle,
                pedestrian=pedestrian,
                frame_width=frame_width,
                frame_height=frame_height,
                fps=fps,
            )
            pair_risks.append(pair)

            if min_distance is None or pair["distance_px"] < min_distance:
                min_distance = pair["distance_px"]
            if pair["ttc"] is not None and (min_ttc is None or pair["ttc"] < min_ttc):
                min_ttc = pair["ttc"]
            if pair["path_intersection"]:
                intersections += 1

    pair_risks.sort(key=lambda item: item["score"], reverse=True)
    highest_pair = pair_risks[0]
    overall_score = highest_pair["score"]

    return {
        "score": overall_score,
        "level": classify_risk_score(overall_score),
        "min_distance_px": round(min_distance, 1) if min_distance is not None else None,
        "min_ttc": round(min_ttc, 2) if min_ttc is not None else None,
        "max_speed_px_s": round(max_speed, 1),
        "path_intersections": intersections,
        "pairs_evaluated": len(pair_risks),
        "highest_pair": highest_pair,
        "pair_risks": pair_risks,
    }


def draw_risk_overlay(frame_bgr: np.ndarray, risk_result: Dict[str, Any]) -> np.ndarray:
    """Draw proximity/TTC connectors for CAUTION and HIGH RISK pairs on the frame."""
    pair_risks = risk_result.get("pair_risks", [])
    if not pair_risks:
        return frame_bgr

    height, width = frame_bgr.shape[:2]
    scale = max(width, height) / 1000.0
    line_thickness = max(2, int(round(2.5 * scale)))
    font_scale = max(0.45, min(0.75, 0.50 * scale))
    font_thickness = max(1, int(round(1.5 * scale)))

    for pair in pair_risks:
        level = pair["level"]
        if level == "SAFE":
            continue

        color = RISK_COLORS_BGR.get(level, (8, 179, 234))
        p1 = pair["vehicle_pos"]
        p2 = pair["pedestrian_pos"]
        cv2.line(frame_bgr, p1, p2, color, line_thickness, cv2.LINE_AA)

        mid_x = int((p1[0] + p2[0]) / 2)
        mid_y = int((p1[1] + p2[1]) / 2)
        ttc_str = f" | TTC {pair['ttc']:.1f}s" if pair["ttc"] is not None else ""
        tag = f"{level} {pair['score']}{ttc_str}"

        (tw, th), baseline = cv2.getTextSize(
            tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad_x, pad_y = 6, 4
        x1 = max(0, min(width - tw - pad_x * 2 - 1, mid_x - tw // 2 - pad_x))
        y1 = max(0, min(height - th - baseline - pad_y * 2 - 1, mid_y - th // 2 - pad_y))
        cv2.rectangle(
            frame_bgr,
            (x1, y1),
            (x1 + tw + pad_x * 2, y1 + th + baseline + pad_y * 2),
            color,
            -1,
        )
        cv2.putText(
            frame_bgr,
            tag,
            (x1 + pad_x, y1 + th + pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return frame_bgr
