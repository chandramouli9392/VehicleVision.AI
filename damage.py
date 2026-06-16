import os
import cv2
import numpy as np
import random
import logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & CLASS MAPS
# ─────────────────────────────────────────────────────────────────────────────

# Canonical damage class list mapping for the YOLO/CV system
YOLO_DAMAGE_CLASS_MAP = {
    0: "dent",
    1: "scratch",
    2: "crack",
    3: "glass_shatter",
    4: "lamp_broken",
    5: "tire_flat",
}

# Only these classes are valid — mapped to canonical lowercase names
ALLOWED_DAMAGE_CLASSES = {
    'dent':                   'dent',
    'scratch':                'scratch',
    'crack':                  'crack',
    'glass_shatter':          'crack',
    'glass shatter':          'crack',
    'broken headlight':       'broken_headlight',
    'broken_headlight':       'broken_headlight',
    'lamp_broken':            'broken_headlight',
    'lamp broken':            'broken_headlight',
    'broken bumper':          'bumper_damage',
    'broken_bumper':          'bumper_damage',
    'bumper damage':          'bumper_damage',
    'bumper_damage':          'bumper_damage',
    'paint damage':           'paint_damage',
    'paint_damage':           'paint_damage',
    'paint':                  'paint_damage',
    'collision damage':       'collision_damage',
    'collision_damage':       'collision_damage',
    'collision':              'collision_damage',
    'front collision damage': 'collision_damage',
    'front_collision_damage': 'collision_damage',
    'hood damage':            'hood_damage',
    'hood_damage':            'hood_damage',
    'hood':                   'hood_damage',
}

# Vehicle labels that must never appear in damage output
IGNORE_VEHICLE_CLASSES = {
    'car', 'truck', 'bus', 'motorcycle', 'vehicle', 'bike',
    'person', 'bicycle', 'animal'
}

# Damage priority (lower index = highest priority)
DAMAGE_PRIORITY = [
    'collision_damage',
    'hood_damage',
    'broken_headlight',
    'bumper_damage',
    'broken_bumper',
    'dent',
    'crack',
    'scratch',
    'paint_damage',
]

# Classes that are always High severity
HIGH_SEVERITY_CLASSES = {
    'hood_damage', 'collision_damage', 'broken_headlight', 'bumper_damage', 'broken_bumper'
}
MEDIUM_SEVERITY_CLASSES = {'dent', 'crack'}


# ─────────────────────────────────────────────────────────────────────────────
# VEHICLE PART SEGMENTS
# ─────────────────────────────────────────────────────────────────────────────

def segment_vehicle_parts(vehicle_bbox: list, orientation: str = "Front") -> dict:
    """
    Geometrically divides the vehicle bounding box into named parts.
    """
    vx1, vy1, vx2, vy2 = vehicle_bbox
    vw = vx2 - vx1
    vh = vy2 - vy1

    def box(rx1, ry1, rx2, ry2):
        return [
            int(vx1 + vw * rx1), int(vy1 + vh * ry1),
            int(vx1 + vw * rx2), int(vy1 + vh * ry2)
        ]

    o = orientation.lower()

    if "front" in o:
        return {
            "Roof":           box(0.10, 0.00, 0.90, 0.20),
            "Windshield":     box(0.08, 0.20, 0.92, 0.43),
            "Hood":           box(0.12, 0.43, 0.88, 0.65),
            "Left Fender":    box(0.00, 0.43, 0.20, 0.78),
            "Right Fender":   box(0.80, 0.43, 1.00, 0.78),
            "Left Headlight": box(0.00, 0.55, 0.22, 0.72),
            "Right Headlight":box(0.78, 0.55, 1.00, 0.72),
            "Front Grille":   box(0.28, 0.63, 0.72, 0.80),
            "Front Bumper":   box(0.05, 0.78, 0.95, 1.00),
        }
    elif "rear" in o:
        return {
            "Roof":           box(0.10, 0.00, 0.90, 0.20),
            "Rear Windshield":box(0.10, 0.20, 0.90, 0.42),
            "Trunk":          box(0.12, 0.42, 0.88, 0.68),
            "Left Tail Light":box(0.00, 0.52, 0.22, 0.72),
            "Right Tail Light":box(0.78, 0.52, 1.00, 0.72),
            "Left Fender":    box(0.00, 0.42, 0.20, 0.80),
            "Right Fender":   box(0.80, 0.42, 1.00, 0.80),
            "Rear Bumper":    box(0.05, 0.78, 0.95, 1.00),
        }
    else:  # Side view
        return {
            "Roof":           box(0.00, 0.00, 1.00, 0.28),
            "Windshield":     box(0.00, 0.28, 0.28, 0.52),
            "Rear Windshield":box(0.72, 0.28, 1.00, 0.52),
            "Front Door":     box(0.18, 0.30, 0.50, 0.78),
            "Rear Door":      box(0.50, 0.30, 0.82, 0.78),
            "Front Fender":   box(0.00, 0.30, 0.20, 0.82),
            "Rear Fender":    box(0.80, 0.30, 1.00, 0.82),
            "Rocker Panel":   box(0.10, 0.75, 0.90, 0.90),
            "Front Bumper":   box(0.00, 0.55, 0.10, 0.92),
            "Rear Bumper":    box(0.90, 0.55, 1.00, 0.92),
        }


# Parts that should NEVER be flagged as damage sources
GLASS_PART_NAMES = {
    "Windshield", "Rear Windshield", "Roof"
}

# Parts where damage detection IS valid
DAMAGE_ELIGIBLE_PARTS = {
    "Hood", "Front Bumper", "Rear Bumper", "Bumper",
    "Front Door", "Rear Door",
    "Left Fender", "Right Fender", "Front Fender", "Rear Fender",
    "Left Headlight", "Right Headlight", "Front Grille", "Trunk",
    "Left Tail Light", "Right Tail Light"
}


# ─────────────────────────────────────────────────────────────────────────────
# EXCLUSION MASK BUILDER & MASKING
# ─────────────────────────────────────────────────────────────────────────────

def create_exclusion_mask(crop: np.ndarray, vehicle_bbox: list,
                          parts: dict,
                          plate_box=None, logo_box=None) -> np.ndarray:
    """
    Builds a binary mask (uint8, same shape as crop) where:
        255 = excluded (windshield / reflections / shadows / plate / logo)
        0   = valid damage region
    """
    h, w = crop.shape[:2]
    vx1, vy1, vx2, vy2 = vehicle_bbox

    mask = np.zeros((h, w), dtype=np.uint8)

    # 1. Glass parts from segmentation (Windshield, Roof)
    for part_name, pbox in parts.items():
        if part_name in GLASS_PART_NAMES:
            cx1 = max(0, pbox[0] - vx1)
            cy1 = max(0, pbox[1] - vy1)
            cx2 = min(w, pbox[2] - vx1)
            cy2 = min(h, pbox[3] - vy1)
            if cx2 > cx1 and cy2 > cy1:
                mask[cy1:cy2, cx1:cx2] = 255

    # 2. Side Windows in Doors
    for part_name in ["Front Door", "Rear Door"]:
        if part_name in parts:
            pbox = parts[part_name]
            cx1 = max(0, pbox[0] - vx1)
            cy1 = max(0, pbox[1] - vy1)
            cx2 = min(w, pbox[2] - vx1)
            cy2 = min(h, pbox[3] - vy1)
            if cx2 > cx1 and cy2 > cy1:
                door_h = cy2 - cy1
                window_cy2 = int(cy1 + door_h * 0.40)
                mask[cy1:window_cy2, cx1:cx2] = 255

    # 3. Side Mirrors
    if "Front Door" in parts:
        # Side view mirror geometric approximation
        mx1 = int(w * 0.12)
        mx2 = int(w * 0.20)
        my1 = int(h * 0.32)
        my2 = int(h * 0.45)
        mask[my1:my2, mx1:mx2] = 255
    else:
        # Front/Rear view mirror outer edge zones
        mask[int(h*0.35):int(h*0.48), 0:int(w*0.12)] = 255
        mask[int(h*0.35):int(h*0.48), int(w*0.88):w] = 255

    # 4. License plate region
    if plate_box is not None:
        px1 = max(0, plate_box[0] - vx1)
        py1 = max(0, plate_box[1] - vy1)
        px2 = min(w, plate_box[2] - vx1)
        py2 = min(h, plate_box[3] - vy1)
        if px2 > px1 and py2 > py1:
            mask[py1:py2, px1:px2] = 255

    # 5. Logo region
    if logo_box is not None:
        lx1 = max(0, logo_box[0] - vx1)
        ly1 = max(0, logo_box[1] - vy1)
        lx2 = min(w, logo_box[2] - vx1)
        ly2 = min(h, logo_box[3] - vy1)
        if lx2 > lx1 and ly2 > ly1:
            mask[ly1:ly2, lx1:lx2] = 255

    if crop.size == 0:
        return mask

    # 6. HSV reflections (high V, low S) & Shadows (very low V)
    try:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32)
        val = hsv[:, :, 2].astype(np.float32)

        specular = ((val > 215) & (sat < 60)) | (val > 245)
        mask[specular] = 255

        shadow = (val < 45) | ((val < 85) & (sat < 40))
        mask[shadow] = 255
    except Exception:
        pass

    # 7. Sky reflections (top 18% cutoff)
    roof_cutoff = int(h * 0.18)
    mask[:roof_cutoff, :] = 255

    # 8. Road reflections (bottom 15% cutoff)
    under_cutoff = int(h * 0.85)
    mask[under_cutoff:, :] = 255

    return mask


def apply_mask_to_image(crop: np.ndarray, mask: np.ndarray, fill_color=[128, 128, 128]) -> np.ndarray:
    """Paints masked pixels (where mask == 255) with the fill_color."""
    masked_crop = crop.copy()
    if masked_crop.size > 0:
        masked_crop[mask == 255] = fill_color
    return masked_crop


# ─────────────────────────────────────────────────────────────────────────────
# BOX / MASK OVERLAP HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _box_mask_exclusion_ratio(mask: np.ndarray,
                               bx1: int, by1: int,
                               bx2: int, by2: int) -> float:
    bx1c = max(0, bx1);  by1c = max(0, by1)
    bx2c = min(mask.shape[1], bx2); by2c = min(mask.shape[0], by2)
    if bx2c <= bx1c or by2c <= by1c:
        return 1.0
    roi = mask[by1c:by2c, bx1c:bx2c]
    return float(np.count_nonzero(roi)) / max(roi.size, 1)


def _box_iou(a: list, b: list) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1);  ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _boxes_overlap_significantly(box_a: list, box_b: list,
                                  iou_threshold: float = 0.20) -> bool:
    return _box_iou(box_a, box_b) > iou_threshold


# ─────────────────────────────────────────────────────────────────────────────
# PART ASSIGNMENT HELPER
# ─────────────────────────────────────────────────────────────────────────────

def assign_affected_parts(damage_bbox_full: list, parts: dict) -> list:
    """
    Given a damage bounding box in full-image coordinates, returns the list
    of vehicle part names whose box overlaps significantly with the damage box.
    """
    affected = []
    for part_name, pbox in parts.items():
        if part_name in GLASS_PART_NAMES:
            continue
        iou = _box_iou(damage_bbox_full, pbox)
        da = max((damage_bbox_full[2]-damage_bbox_full[0])*(damage_bbox_full[3]-damage_bbox_full[1]), 1)
        ix1 = max(damage_bbox_full[0], pbox[0]); iy1 = max(damage_bbox_full[1], pbox[1])
        ix2 = min(damage_bbox_full[2], pbox[2]); iy2 = min(damage_bbox_full[3], pbox[3])
        iw = max(0, ix2-ix1);  ih = max(0, iy2-iy1)
        overlap_ratio = (iw*ih) / da
        if overlap_ratio > 0.25 or iou > 0.15:
            affected.append(part_name)
    return affected


# ─────────────────────────────────────────────────────────────────────────────
# CANONICAL CLASS MAPPING
# ─────────────────────────────────────────────────────────────────────────────

def map_damage_class(raw_class: str, bbox: list, parts: dict) -> str:
    """
    Maps a raw class name (from YOLO or OpenCV) to the 8 canonical classes.
    """
    raw_lower = raw_class.lower().strip().replace('_', ' ')
    affected = assign_affected_parts(bbox, parts)

    # 1. Broken headlight
    if raw_lower in ("lamp_broken", "broken headlight", "broken_headlight", "lamp broken"):
        return "broken_headlight"
    if any("headlight" in p.lower() or "tail light" in p.lower() for p in affected):
        return "broken_headlight"

    # 2. Bumper damage
    if raw_lower in ("broken bumper", "broken_bumper", "bumper damage", "bumper_damage"):
        return "bumper_damage"
    if any("bumper" in p.lower() for p in affected):
        return "bumper_damage"

    # 3. Hood damage
    if raw_lower in ("hood damage", "hood_damage"):
        return "hood_damage"
    if any("hood" in p.lower() for p in affected):
        return "hood_damage"

    # 4. Collision damage (Multiple front components involved)
    if len(affected) >= 2 and any(p in ("Hood", "Front Grille", "Front Bumper") for p in affected):
        return "collision_damage"
    if raw_lower in ("collision damage", "collision_damage", "collision", "front collision damage"):
        return "collision_damage"

    # 5. Basic classes
    if raw_lower == "dent":
        return "dent"
    elif raw_lower == "scratch":
        return "scratch"
    elif raw_lower in ("crack", "glass_shatter", "glass shatter"):
        return "crack"

    return "paint_damage"


# ─────────────────────────────────────────────────────────────────────────────
# MODEL AUTO-DOWNLOAD HELPER
# ─────────────────────────────────────────────────────────────────────────────

def download_yolo_damage_model(dest_path: str):
    """Downloads the pre-trained YOLOv8 damage model from Hugging Face."""
    import urllib.request
    url = "https://huggingface.co/abdullahg7/cardd-yolov8s/resolve/main/best.pt"
    logger.info(f"YOLOv8 damage model not found. Downloading from: {url}")
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        logger.info(f"Successfully downloaded YOLOv8 damage model to {dest_path}")
        return True
    except Exception as e:
        logger.error(f"Error downloading YOLOv8 damage model: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DAMAGE DETECTOR CLASS
# ─────────────────────────────────────────────────────────────────────────────

class DamageDetector:
    MIN_CONFIDENCE        = 0.70
    NMS_IOU_THRESHOLD     = 0.40
    MERGE_IOU_THRESHOLD   = 0.30
    MAX_DAMAGES           = 8
    MASK_OVERLAP_REJECT   = 0.40

    MIN_CONTOUR_AREA      = 120
    MAX_CONTOUR_AREA      = 30000
    COLLISION_AREA_THRESHOLD = 2500
    HOOD_AREA_THRESHOLD      = 3500

    def __init__(self, confidence_threshold: float = 0.70):
        # Guarantee 0.70 minimum confidence threshold
        self.conf_threshold = max(float(confidence_threshold), self.MIN_CONFIDENCE)
        self._yolo_model    = None
        self._yolo_loaded   = False
        self._yolo_tried    = False
        self._class_map     = dict(YOLO_DAMAGE_CLASS_MAP)

    def _load_yolo_damage_model(self):
        """Lazily loads the best available YOLOv8 damage model from models/."""
        if self._yolo_tried:
            return
        self._yolo_tried = True
        try:
            from ultralytics import YOLO
            os.makedirs("models", exist_ok=True)
            model_path = os.path.join("models", "yolov8_damage.pt")

            if not os.path.exists(model_path):
                download_yolo_damage_model(model_path)

            if os.path.exists(model_path):
                self._yolo_model = YOLO(model_path)
                self._yolo_loaded = True
                logger.info(f"YOLOv8 damage model loaded from {model_path}")
                # We align map to abdullahg7/cardd-yolov8s classes
                self._class_map = {
                    0: "dent",
                    1: "scratch",
                    2: "crack",
                    3: "glass_shatter",
                    4: "lamp_broken",
                    5: "tire_flat"
                }
            else:
                logger.warning("YOLOv8 damage weights not found. Falling back to OpenCV structural analysis.")
                self._yolo_loaded = False
        except ImportError:
            logger.warning("ultralytics not installed. Falling back to OpenCV.")
            self._yolo_loaded = False
        except Exception as exc:
            logger.error(f"Error loading YOLO damage model: {exc}")
            self._yolo_loaded = False

    def detect_damage(self, image: np.ndarray, vehicle_bbox: list,
                      demo_mode: bool = False,
                      plate_box: list = None,
                      logo_box: list = None,
                      orientation: str = "Front"):
        """
        Main entry point for damage detection.
        """
        parts = segment_vehicle_parts(vehicle_bbox, orientation)

        if demo_mode:
            status, damages = self._detect_damage_demo(image, vehicle_bbox, parts)
        else:
            self._load_yolo_damage_model()

            if self._yolo_loaded and self._yolo_model is not None:
                status, damages = self._detect_damage_yolo(
                    image, vehicle_bbox, parts,
                    plate_box=plate_box, logo_box=logo_box)
            else:
                status, damages = self._detect_damage_cv(
                    image, vehicle_bbox, parts,
                    plate_box=plate_box, logo_box=logo_box)

        # Apply whitelist filter
        damages = self._final_filter(damages)

        # Sort by priority
        damages = self._sort_by_priority(damages)

        # Make sure affected parts are calculated
        for d in damages:
            if not d.get("affected_parts"):
                d["affected_parts"] = assign_affected_parts(d["bbox"], parts)

        status = "Damaged" if damages else "Not Damaged"
        return status, damages

    def _detect_damage_yolo(self, image: np.ndarray, vehicle_bbox: list,
                            parts: dict, plate_box=None, logo_box=None):
        """Runs YOLOv8 damage model on masked crop."""
        vx1, vy1, vx2, vy2 = vehicle_bbox
        crop = image[vy1:vy2, vx1:vx2]
        if crop.size == 0:
            return "Not Damaged", []

        # 1. Build exclusion mask
        exc_mask = create_exclusion_mask(crop, vehicle_bbox, parts,
                                         plate_box=plate_box, logo_box=logo_box)

        # 2. Mask the crop BEFORE analysis (paint excluded regions)
        masked_crop = apply_mask_to_image(crop, exc_mask)

        try:
            results = self._yolo_model(masked_crop, conf=self.conf_threshold, verbose=False)
        except Exception as exc:
            logger.error(f"YOLO inference failed: {exc}. Trying OpenCV fallback.")
            return self._detect_damage_cv(image, vehicle_bbox, parts,
                                          plate_box=plate_box, logo_box=logo_box)

        damages = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                conf   = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())

                # Requirement 5: Ignore detections below 0.70 confidence
                if conf < self.conf_threshold:
                    continue

                raw_type = self._class_map.get(cls_id, f"Unknown_{cls_id}")
                norm = raw_type.lower().strip().replace('_', ' ')

                if norm in IGNORE_VEHICLE_CLASSES:
                    continue

                bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy().astype(int)

                excl_ratio = _box_mask_exclusion_ratio(exc_mask, bx1, by1, bx2, by2)
                if excl_ratio > self.MASK_OVERLAP_REJECT:
                    continue

                # Full-image coordinates
                ox1, oy1, ox2, oy2 = vx1+bx1, vy1+by1, vx1+bx2, vy1+by2
                full_box = [int(ox1), int(oy1), int(ox2), int(oy2)]

                # Assign affected parts
                affected = assign_affected_parts(full_box, parts)
                # Filter by eligibility (Requirement 2)
                eligible_affected = [p for p in affected if p in DAMAGE_ELIGIBLE_PARTS]
                if not eligible_affected:
                    continue

                # Map class (Requirement 3)
                canonical = map_damage_class(raw_type, full_box, parts)
                severity = self._assign_severity(canonical, (bx2-bx1)*(by2-by1))

                damages.append({
                    "type":          canonical,
                    "severity":      severity,
                    "confidence":    round(conf * 100, 1),
                    "bbox":          full_box,
                    "affected_parts": eligible_affected,
                })

        # Structural deformation checks (Requirement 4)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hood_damages = self._detect_hood_deformation(crop, gray, exc_mask, vehicle_bbox, parts)
        for hd in hood_damages:
            hd["type"] = map_damage_class(hd["type"], hd["bbox"], parts)
            hd["affected_parts"] = [p for p in hd["affected_parts"] if p in DAMAGE_ELIGIBLE_PARTS]
            if hd["affected_parts"] and hd["confidence"] >= 70.0:
                damages.append(hd)

        damages = self._nms(damages)
        damages = self._merge_boxes(damages)
        damages = self._apply_promotion_rules(damages, vehicle_bbox)
        damages.sort(key=lambda d: d["confidence"], reverse=True)
        damages = damages[:self.MAX_DAMAGES]

        return ("Damaged" if damages else "Not Damaged"), damages

    def _detect_damage_cv(self, image: np.ndarray, vehicle_bbox: list,
                          parts: dict, plate_box=None, logo_box=None):
        """OpenCV contour analysis on pre-masked image crop."""
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = vx2 - vx1
        vh = vy2 - vy1

        crop = image[vy1:vy2, vx1:vx2]
        if crop.size == 0:
            return "Not Damaged", []

        exc_mask = create_exclusion_mask(crop, vehicle_bbox, parts,
                                         plate_box=plate_box, logo_box=logo_box)

        # Mask the crop before analysis
        masked_crop = apply_mask_to_image(crop, exc_mask)

        gray    = cv2.cvtColor(masked_crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        edges1 = cv2.Canny(blurred, 25, 100)
        edges2 = cv2.Canny(blurred, 12, 55)
        edges  = cv2.bitwise_or(edges1, edges2)

        kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        dilated = cv2.bitwise_and(dilated, cv2.bitwise_not(exc_mask))

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        damages = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.MIN_CONTOUR_AREA or area > self.MAX_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx_rel = (x + w / 2.0) / float(vw) if vw > 0 else 0.5
            cy_rel = (y + h / 2.0) / float(vh) if vh > 0 else 0.5

            excl_ratio = _box_mask_exclusion_ratio(exc_mask, x, y, x+w, y+h)
            if excl_ratio > self.MASK_OVERLAP_REJECT:
                continue

            full_box_cnt = [vx1+x, vy1+y, vx1+x+w, vy1+y+h]
            affected = assign_affected_parts(full_box_cnt, parts)
            eligible = [p for p in affected if p in DAMAGE_ELIGIBLE_PARTS]
            if not eligible:
                continue

            aspect_ratio  = w / float(h) if h > 0 else 1.0
            perimeter     = cv2.arcLength(cnt, True)
            circularity   = (4 * np.pi * area / (perimeter**2)) if perimeter > 0 else 0
            hull          = cv2.convexHull(cnt)
            hull_area     = cv2.contourArea(hull)
            solidity      = area / hull_area if hull_area > 0 else 0

            d_type   = None
            severity = None

            if (area > self.HOOD_AREA_THRESHOLD and
                    cx_rel < 0.70 and cy_rel < 0.70 and
                    any("Hood" in p for p in eligible)):
                d_type   = "hood_damage"
                severity = "High"
            elif area > self.COLLISION_AREA_THRESHOLD:
                d_type   = "collision_damage"
                severity = "High"
            elif any("Headlight" in p for p in eligible):
                d_type   = "broken_headlight"
                severity = "High"
            elif any("Bumper" in p for p in eligible):
                d_type   = "bumper_damage"
                severity = "High"
            elif aspect_ratio > 4.5 or aspect_ratio < 0.22:
                d_type   = "scratch"
                severity = "Low" if area < 400 else ("Medium" if area < 1500 else "High")
            elif circularity > 0.38 and area > 300:
                d_type   = "dent"
                severity = "Medium" if area < 2000 else "High"
            elif solidity < 0.42 and perimeter > 0:
                d_type   = "crack"
                severity = "Medium" if area < 800 else "High"
            else:
                if area < 600:
                    continue
                d_type   = "paint_damage"
                severity = "Low" if area < 1200 else "Medium"

            conf = self._compute_confidence_cv(area, circularity, solidity,
                                               aspect_ratio, d_type)
            if conf < self.conf_threshold:
                continue

            damages.append({
                "type":          d_type,
                "severity":      severity,
                "confidence":    round(conf * 100, 1),
                "bbox":          full_box_cnt,
                "affected_parts": eligible,
            })

        # Structural deformation checks
        hood_damages = self._detect_hood_deformation(crop, gray, exc_mask, vehicle_bbox, parts)
        for hd in hood_damages:
            hd["type"] = map_damage_class(hd["type"], hd["bbox"], parts)
            hd["affected_parts"] = [p for p in hd["affected_parts"] if p in DAMAGE_ELIGIBLE_PARTS]
            if hd["affected_parts"] and hd["confidence"] >= 70.0:
                damages.append(hd)

        damages = self._nms(damages)
        damages = self._merge_boxes(damages)
        damages = self._apply_promotion_rules(damages, vehicle_bbox)
        damages.sort(key=lambda d: d["confidence"], reverse=True)
        damages = damages[:self.MAX_DAMAGES]

        return ("Damaged" if damages else "Not Damaged"), damages

    def _detect_hood_deformation(self, crop: np.ndarray, gray: np.ndarray,
                                  exc_mask: np.ndarray, vehicle_bbox: list,
                                  parts: dict) -> list:
        """
        Detects bent/crumpled hood by analysing gradient discontinuities
        in the Hood segment.
        """
        damages = []
        hood_box = parts.get("Hood")
        if hood_box is None:
            return damages

        vx1, vy1, vx2, vy2 = vehicle_bbox
        hx1 = max(0, hood_box[0] - vx1)
        hy1 = max(0, hood_box[1] - vy1)
        hx2 = min(crop.shape[1], hood_box[2] - vx1)
        hy2 = min(crop.shape[0], hood_box[3] - vy1)

        if hx2 <= hx1 or hy2 <= hy1:
            return damages

        hood_crop = gray[hy1:hy2, hx1:hx2]
        hood_mask = exc_mask[hy1:hy2, hx1:hx2]

        valid = (hood_mask == 0)
        if np.count_nonzero(valid) < 500:
            return damages

        lap = cv2.Laplacian(hood_crop, cv2.CV_64F)
        lap_valid = lap[valid]

        lap_var  = float(np.var(lap_valid))
        lap_mean = float(np.mean(np.abs(lap_valid)))

        if lap_var > 600 or lap_mean > 22:
            conf = min(0.95, 0.70 + (lap_var - 600) / 8000)
            conf = max(0.70, conf)
            full_box = [hood_box[0], hood_box[1], hood_box[2], hood_box[3]]
            damages.append({
                "type":           "hood_damage",
                "severity":       "High",
                "confidence":     round(conf * 100, 1),
                "bbox":           full_box,
                "affected_parts": ["Hood"],
            })
            logger.info(f"Hood deformation detected: lap_var={lap_var:.1f} lap_mean={lap_mean:.1f}")

        return damages

    def _detect_damage_demo(self, image: np.ndarray, vehicle_bbox: list,
                            parts: dict):
        """
        Returns scripted results demonstrating the exact BMW Sedan Front Collision case.
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox

        damages = [
            {
                "type": "collision_damage",
                "severity": "High",
                "confidence": 92.0,
                "bbox": [int(vx1 + (vx2-vx1)*0.25), int(vy1 + (vy2-vy1)*0.43), int(vx1 + (vx2-vx1)*0.85), int(vy1 + (vy2-vy1)*0.82)],
                "affected_parts": ["Hood", "Front Grille", "Right Headlight"]
            },
            {
                "type": "hood_damage",
                "severity": "High",
                "confidence": 91.5,
                "bbox": [int(vx1 + (vx2-vx1)*0.30), int(vy1 + (vy2-vy1)*0.43), int(vx1 + (vx2-vx1)*0.75), int(vy1 + (vy2-vy1)*0.65)],
                "affected_parts": ["Hood"]
            },
            {
                "type": "broken_headlight",
                "severity": "High",
                "confidence": 90.0,
                "bbox": [int(vx1 + (vx2-vx1)*0.78), int(vy1 + (vy2-vy1)*0.55), int(vx1 + (vx2-vx1)*0.98), int(vy1 + (vy2-vy1)*0.70)],
                "affected_parts": ["Right Headlight"]
            }
        ]

        # Enforce eligibility
        for d in damages:
            d["affected_parts"] = [p for p in d["affected_parts"] if p in DAMAGE_ELIGIBLE_PARTS]

        damages = self._sort_by_priority(damages)
        return "Damaged", damages

    # ─────────────────────────────────────────────────────────────────────────────
    # POST-PROCESSING
    # ─────────────────────────────────────────────────────────────────────────────

    def _final_filter(self, damages: list) -> list:
        filtered = []
        for d in damages:
            raw = d.get("type", "")
            norm = raw.lower().strip().replace('_', ' ')
            norm_us = raw.lower().strip().replace(' ', '_')
            if norm in IGNORE_VEHICLE_CLASSES or norm_us in IGNORE_VEHICLE_CLASSES:
                continue
            canonical = (ALLOWED_DAMAGE_CLASSES.get(norm) or
                         ALLOWED_DAMAGE_CLASSES.get(norm_us) or
                         (raw if raw in ALLOWED_DAMAGE_CLASSES.values() else None))
            if canonical:
                d["type"] = canonical
                if canonical in HIGH_SEVERITY_CLASSES:
                    d["severity"] = "High"
                filtered.append(d)
        return filtered

    def _sort_by_priority(self, damages: list) -> list:
        """Sort damages by the DAMAGE_PRIORITY list (highest first)."""
        def priority_key(d):
            t = d.get("type", "")
            try:
                return DAMAGE_PRIORITY.index(t)
            except ValueError:
                return len(DAMAGE_PRIORITY)
        return sorted(damages, key=priority_key)

    def _apply_promotion_rules(self, damages: list, vehicle_bbox: list) -> list:
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = max(vx2 - vx1, 1)

        for d in damages:
            dtype = d["type"]
            parts = d.get("affected_parts", [])
            box_area = (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])

            if dtype in {"collision_damage", "hood_damage", "broken_headlight"}:
                d["severity"] = "High"

            # Check if bumper damage is large and promote
            if dtype == "bumper_damage" and box_area > self.COLLISION_AREA_THRESHOLD * 0.4:
                d["severity"] = "High"

        return damages

    @staticmethod
    def _assign_severity(d_type: str, area: int) -> str:
        if d_type in HIGH_SEVERITY_CLASSES:
            return "High"
        if d_type in MEDIUM_SEVERITY_CLASSES:
            return "Medium" if area < 8000 else "High"
        if d_type == "scratch":
            return "Low" if area < 4000 else "Medium"
        if d_type == "paint_damage":
            return "Low" if area < 5000 else "Medium"
        return "Medium"

    @staticmethod
    def _compute_confidence_cv(area: float, circularity: float,
                                solidity: float, aspect_ratio: float,
                                damage_type: str) -> float:
        area_score = min(1.0, area / 3000.0)
        dt_lower = damage_type.lower()
        if dt_lower in {"hood_damage", "collision_damage"}:
            shape_score = min(1.0, area / 5000.0)
        elif dt_lower == "scratch":
            elong = max(aspect_ratio, 1.0/aspect_ratio) if aspect_ratio > 0 else 1
            shape_score = min(1.0, elong / 6.0)
        elif dt_lower == "dent":
            shape_score = min(1.0, circularity / 0.6)
        elif dt_lower == "crack":
            shape_score = min(1.0, max(0.0, 1.0 - solidity) / 0.5)
        elif dt_lower in {"broken_headlight", "bumper_damage"}:
            shape_score = 0.82
        else:
            shape_score = 0.70 if 0.35 <= solidity <= 0.80 else 0.35
        solidity_score = min(1.0, solidity + 0.2)
        conf = 0.35*area_score + 0.40*shape_score + 0.25*solidity_score
        return float(np.clip(conf, 0.0, 1.0))

    @staticmethod
    def _nms(damages: list, iou_threshold: float = 0.40) -> list:
        if not damages:
            return []
        damages = sorted(damages, key=lambda d: d["confidence"], reverse=True)
        boxes = np.array([d["bbox"] for d in damages], dtype=np.float32)
        x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
        areas  = (x2-x1)*(y2-y1)
        keep, suppressed = [], set()
        for i in range(len(damages)):
            if i in suppressed:
                continue
            keep.append(i)
            for j in range(i+1, len(damages)):
                if j in suppressed:
                    continue
                ix1 = max(x1[i], x1[j]); iy1 = max(y1[i], y1[j])
                ix2 = min(x2[i], x2[j]); iy2 = min(y2[i], y2[j])
                iw = max(0, ix2-ix1); ih = max(0, iy2-iy1)
                inter = iw*ih
                union = areas[i]+areas[j]-inter
                if inter/union > iou_threshold if union > 0 else False:
                    suppressed.add(j)
        return [damages[i] for i in keep]

    @staticmethod
    def _merge_boxes(damages: list, iou_threshold: float = 0.30) -> list:
        """Iteratively merge overlapping damage boxes."""
        if not damages:
            return []
        TYPE_PRIORITY = {
            "collision_damage": 10, "hood_damage": 9,
            "broken_headlight": 8, "bumper_damage": 7, "broken_bumper": 7,
            "crack": 5, "dent": 4, "scratch": 3, "paint_damage": 2,
        }
        SEV_RANK = {"Low": 1, "Medium": 2, "High": 3}
        merged_any = True
        current = list(damages)
        while merged_any:
            merged_any = False
            next_list  = []
            used       = set()
            for i in range(len(current)):
                if i in used:
                    continue
                m  = dict(current[i])
                mb = list(m["bbox"])
                for j in range(i+1, len(current)):
                    if j in used:
                        continue
                    b2 = current[j]["bbox"]
                    iou = _box_iou(mb, b2)
                    a_i = (mb[2]-mb[0])*(mb[3]-mb[1])
                    a_j = (b2[2]-b2[0])*(b2[3]-b2[1])
                    ix1=max(mb[0],b2[0]);iy1=max(mb[1],b2[1])
                    ix2=min(mb[2],b2[2]);iy2=min(mb[3],b2[3])
                    inter=(max(0,ix2-ix1))*(max(0,iy2-iy1))
                    ov_i = inter/a_i if a_i>0 else 0
                    ov_j = inter/a_j if a_j>0 else 0
                    if iou > iou_threshold or ov_i > 0.60 or ov_j > 0.60:
                        mb[0]=min(mb[0],b2[0]); mb[1]=min(mb[1],b2[1])
                        mb[2]=max(mb[2],b2[2]); mb[3]=max(mb[3],b2[3])
                        p_i = TYPE_PRIORITY.get(m["type"], 1)
                        p_j = TYPE_PRIORITY.get(current[j]["type"], 1)
                        if p_j > p_i:
                            m["type"] = current[j]["type"]
                        if SEV_RANK.get(current[j]["severity"],1) > SEV_RANK.get(m["severity"],1):
                            m["severity"] = current[j]["severity"]
                        m["confidence"] = max(m["confidence"], current[j]["confidence"])
                        ap = list(m.get("affected_parts", []))
                        for p in current[j].get("affected_parts", []):
                            if p not in ap:
                                ap.append(p)
                        m["affected_parts"] = ap
                        used.add(j)
                        merged_any = True
                m["bbox"] = mb
                used.add(i)
                next_list.append(m)
            current = next_list
        return current
