import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

import os

# Known brand names for OCR matching on logo region
BRAND_OCR_KEYWORDS = {
    "BMW": "BMW",
    "MERCEDES": "Mercedes",
    "BENZ": "Mercedes",
    "AUDI": "Audi",
    "TOYOTA": "Toyota",
    "HONDA": "Honda",
    "HYUNDAI": "Hyundai",
    "KIA": "Kia",
    "TATA": "Tata",
    "MAHINDRA": "Mahindra",
    "FORD": "Ford",
    "CHEVROLET": "Chevrolet",
    "NISSAN": "Nissan",
    "VOLKSWAGEN": "Volkswagen",
    "VW": "Volkswagen",
    "VOLVO": "Volvo",
    "SUZUKI": "Maruti Suzuki",
    "MARUTI": "Maruti Suzuki",
    "RENAULT": "Renault",
    "SKODA": "Skoda",
    "JEEP": "Jeep",
}

# Vehicle type sub-classification keywords
VEHICLE_TYPE_KEYWORDS = {
    "Sedan": ["sedan", "3 series", "5 series", "c-class", "e-class", "city", "civic", "verna", "a4", "a6"],
    "SUV": ["suv", "x5", "x3", "x1", "glc", "gle", "q5", "q7", "creta", "tucson", "thar", "scorpio", "xuv"],
    "Hatchback": ["hatchback", "i20", "i10", "swift", "baleno", "polo", "jazz"],
    "Truck": ["truck", "prima", "bolero"],
    "Bus": ["bus", "coach"],
}

class VehicleDetector:
    def __init__(self, confidence_threshold=0.25):
        self.conf_threshold = confidence_threshold
        self.model = None
        self.yolo_loaded = False
        self._tried_loading = False

    def _load_yolo_model(self):
        """
        Lazily loads YOLOv8 when needed.
        """
        if self._tried_loading:
            return
        self._tried_loading = True
        
        try:
            from ultralytics import YOLO
            # Ensure models directory exists
            os.makedirs("models", exist_ok=True)
            model_path = os.path.join("models", "yolov8n.pt")
            self.model = YOLO(model_path)
            self.yolo_loaded = True
            logger.info(f"YOLOv8 vehicle detector loaded successfully from {model_path}.")
        except ImportError:
            logger.warning("ultralytics package not found. Using OpenCV fallback for vehicle detection.")
            self.yolo_loaded = False
        except Exception as e:
            logger.error(f"Error loading YOLOv8 model: {e}. Falling back to OpenCV.")
            self.yolo_loaded = False

    def detect_vehicle(self, image: np.ndarray):
        """
        Detects vehicle in the image.
        Returns:
            - bbox: [x1, y1, x2, y2] of the vehicle
            - vehicle_type: Car, SUV, Truck, Bike, Bus, or Unknown
            - confidence: float score
        """
        self._load_yolo_model()
        height, width = image.shape[:2]
        
        if self.yolo_loaded and self.model is not None:
            try:
                # Class IDs for vehicles in COCO:
                # 2: car, 3: motorcycle (Bike), 5: bus, 7: truck
                results = self.model(image, conf=self.conf_threshold, verbose=False)
                best_box = None
                best_conf = 0.0
                best_cls = -1
                
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        cls = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        
                        # Check if class is a vehicle type
                        if cls in [2, 3, 5, 7]:
                            if conf > best_conf:
                                best_conf = conf
                                best_box = box.xyxy[0].cpu().numpy().astype(int)
                                best_cls = cls
                
                if best_box is not None:
                    # Map COCO classes to app types
                    type_mapping = {
                        2: "Car",  # We can also classify SUV under Car, or distinguish based on aspect ratio
                        3: "Bike",
                        5: "Bus",
                        7: "Truck"
                    }
                    v_type = type_mapping.get(best_cls, "Car")
                    
                    # Distinguish between Sedan/Car and SUV based on bounding box height-to-width ratio if class is 2
                    if best_cls == 2:
                        w = best_box[2] - best_box[0]
                        h = best_box[3] - best_box[1]
                        aspect_ratio = w / float(h) if h > 0 else 1
                        if aspect_ratio < 1.35 and h > 150: # SUV is taller relative to width
                            v_type = "SUV"
                            
                    return list(best_box), v_type, best_conf
            except Exception as e:
                logger.error(f"Error running YOLOv8 prediction: {e}. Trying OpenCV fallback.")
        
        # OpenCV Fallback
        # We assume the vehicle is the largest foreground object in the center
        return self._detect_vehicle_cv_fallback(image)

    def _detect_vehicle_cv_fallback(self, image: np.ndarray):
        """
        Uses contour detection to find the largest vehicle-like contour in the image.
        """
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian Blur to smooth out noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Morphological close to join adjacent edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_bbox = [0, 0, width, height] # Default to full image
        max_area = 0
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect_ratio = w / float(h) if h > 0 else 1
            
            # Vehicles typically occupy a reasonable portion of the image and have aspect ratio > 0.6
            if area > (width * height * 0.08) and area < (width * height * 0.98):
                if 0.5 < aspect_ratio < 3.0:
                    if area > max_area:
                        max_area = area
                        best_bbox = [x, y, x + w, y + h]
                        
        # Default vehicle type is Car, or SUV/Truck based on aspect ratio
        w = best_bbox[2] - best_bbox[0]
        h = best_bbox[3] - best_bbox[1]
        aspect_ratio = w / float(h) if h > 0 else 1
        
        if aspect_ratio > 1.8:
            v_type = "Truck"
        elif aspect_ratio < 1.3:
            v_type = "SUV"
        else:
            v_type = "Car"
            
        # If no significant contour found, default to full image
        conf = 0.5 if max_area > 0 else 0.3
        return best_bbox, v_type, conf

    def detect_color(self, image: np.ndarray, bbox: list) -> str:
        """
        Extracts the dominant color of the vehicle using a crop and HSV color histogram.
        """
        x1, y1, x2, y2 = bbox
        # Crop the center region of the vehicle to avoid background pixels
        h = y2 - y1
        w = x2 - x1
        crop = image[int(y1 + h*0.2):int(y2 - h*0.2), int(x1 + w*0.2):int(x2 - w*0.2)]
        
        if crop.size == 0:
            return "Unknown"
            
        # Convert crop to HSV
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # Flatten HSV values
        h_vals = hsv[:, :, 0].flatten()
        s_vals = hsv[:, :, 1].flatten()
        v_vals = hsv[:, :, 2].flatten()
        
        # Calculate mean saturation and value to detect grayscale colors
        mean_s = np.mean(s_vals)
        mean_v = np.mean(v_vals)
        
        if mean_s < 35:
            if mean_v > 200:
                return "White"
            elif mean_v < 60:
                return "Black"
            else:
                return "Silver/Gray"
                
        # Hue based classification
        # Histogram of hues
        hist, bin_edges = np.histogram(h_vals, bins=18, range=(0, 180))
        dominant_hue_bin = np.argmax(hist)
        hue = (bin_edges[dominant_hue_bin] + bin_edges[dominant_hue_bin + 1]) / 2.0
        
        # Hue ranges in OpenCV (0-180)
        # Red: 0-10 or 170-180
        # Orange: 10-25
        # Yellow: 25-35
        # Green: 35-85
        # Blue: 85-135
        # Purple/Violet: 135-160
        # Magenta: 160-170
        if hue < 10 or hue >= 170:
            return "Red"
        elif 10 <= hue < 22:
            return "Orange"
        elif 22 <= hue < 38:
            return "Yellow"
        elif 38 <= hue < 85:
            return "Green"
        elif 85 <= hue < 135:
            return "Blue"
        elif 135 <= hue < 160:
            return "Purple"
        else:
            return "Red" # fallback / high end magenta

    def detect_logo_box(self, image: np.ndarray, vehicle_bbox: list):
        """
        Finds candidate bounding box for the vehicle logo/badge inside the vehicle box.
        Logos are typically in the center-middle band of the vehicle.
        Returns:
            - logo_bbox: [x1, y1, x2, y2] relative to original image, or None if not found
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vh = vy2 - vy1
        vw = vx2 - vx1
        
        # Upper-middle and center region of the vehicle is typical for a front/rear badge
        crop_y1 = int(vy1 + vh * 0.18)
        crop_y2 = int(vy1 + vh * 0.58)
        crop_x1 = int(vx1 + vw * 0.33)
        crop_x2 = int(vx1 + vw * 0.67)
        
        height, width = image.shape[:2]
        crop_y1 = max(0, crop_y1)
        crop_y2 = min(height, crop_y2)
        crop_x1 = max(0, crop_x1)
        crop_x2 = min(width, crop_x2)
        
        crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None
            
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            
            # Logos are small: 40px^2 to 4000px^2 (within the cropped region)
            if 40 < area < 4000:
                aspect = w / float(h) if h > 0 else 1
                perimeter = cv2.arcLength(cnt, True)
                circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0
                
                # Near-square aspect ratio and reasonable circularity/symmetry
                if 0.5 < aspect < 2.0 and circularity > 0.35:
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    # Distance to horizontal center
                    center_dist = abs(cx - (crop.shape[1] / 2.0))
                    # Score favoring centered and circular contours
                    score = center_dist - circularity * 100
                    candidates.append((score, [crop_x1 + x, crop_y1 + y, crop_x1 + x + w, crop_y1 + y + h]))
                    
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
            
        # Default fallback: a small region in the absolute center-upper of vehicle box
        return [int(crop_x1 + (crop_x2 - crop_x1)*0.35), int(crop_y1 + (crop_y2 - crop_y1)*0.35),
                int(crop_x1 + (crop_x2 - crop_x1)*0.65), int(crop_y1 + (crop_y2 - crop_y1)*0.65)]

    def detect_license_plate_box(self, image: np.ndarray, vehicle_bbox: list):
        """
        Finds candidate bounding box for the license plate inside the vehicle box.
        Steps:
        1. Crop the vehicle region.
        2. Detect rectangular contours that fit plate dimensions.
        3. Prioritize lower-middle (typical front plate) or center areas of vehicle.
        Returns:
            - plate_bbox: [x1, y1, x2, y2] relative to original image, or None if not found
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vh = vy2 - vy1
        vw = vx2 - vx1
        
        # License plates are generally in the lower half of the vehicle crop
        crop_y1 = int(vy1 + vh * 0.4)
        crop_y2 = int(vy2 - vh * 0.05)
        crop_x1 = int(vx1 + vw * 0.15)
        crop_x2 = int(vx2 - vw * 0.15)
        
        # Ensure coordinates are within image boundaries
        height, width = image.shape[:2]
        crop_y1 = max(0, crop_y1)
        crop_y2 = min(height, crop_y2)
        crop_x1 = max(0, crop_x1)
        crop_x2 = min(width, crop_x2)
        
        crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None
            
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur and Sobel filter to find vertical edges (common in plates)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Morphological opening/closing to isolate horizontal rectangular blocks
        # Sobel X-gradient
        gradX = cv2.Sobel(blurred, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        gradX = np.absolute(gradX)
        (minVal, maxVal) = (np.min(gradX), np.max(gradX))
        if maxVal > minVal:
            gradX = (255 * ((gradX - minVal) / (maxVal - minVal))).astype("uint8")
        else:
            gradX = gradX.astype("uint8")
            
        # Apply morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        closed = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, kernel)
        thresholded = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Cleanup
        thresholded = cv2.erode(thresholded, None, iterations=2)
        thresholded = cv2.dilate(thresholded, None, iterations=2)
        
        contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h) if h > 0 else 1
            area = w * h
            
            # Plates have aspect ratios typically between 2.2 and 5.5
            if 2.0 < aspect_ratio < 6.0 and 800 < area < 40000:
                # Calculate scores based on center alignment and height position
                center_dist = abs((x + w/2) - (crop.shape[1] / 2))
                # Lower score is better
                score = center_dist + (y * 0.5) 
                candidates.append((score, [crop_x1 + x, crop_y1 + y, crop_x1 + x + w, crop_y1 + y + h]))
                
        if candidates:
            # Return box with the best alignment score
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
            
        # Secondary fallback: find contours in grayscale image with edge detection
        edges = cv2.Canny(gray, 75, 200)
        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
        closed2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel2)
        contours, _ = cv2.findContours(closed2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h) if h > 0 else 1
            area = w * h
            if 2.2 < aspect_ratio < 5.5 and 1000 < area < 30000:
                candidates.append((abs((x + w/2) - (crop.shape[1]/2)), [crop_x1 + x, crop_y1 + y, crop_x1 + x + w, crop_y1 + y + h]))
                
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
            
        return None

    def detect_logo_box(self, image: np.ndarray, vehicle_bbox: list):
        """
        Estimates the manufacturer logo bounding box on a vehicle.

        Strategy:
          1. Crop the front-centre zone of the vehicle (typical badge area).
          2. Use circular Hough transform to detect circular/oval logo badges.
          3. Fall back to a heuristic centre-top box if nothing is found.

        Returns:
            [x1, y1, x2, y2] in full-image coords, or None.
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = vx2 - vx1
        vh = vy2 - vy1

        # Candidate search zone: centre-top 30 % of vehicle width, top 50 % height
        zone_x1 = int(vx1 + vw * 0.30)
        zone_x2 = int(vx1 + vw * 0.70)
        zone_y1 = vy1
        zone_y2 = int(vy1 + vh * 0.50)

        crop = image[zone_y1:zone_y2, zone_x1:zone_x2]
        if crop.size == 0:
            return None

        gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

        # Hough circles for round badge detection
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(10, min(crop.shape[:2]) // 4),
            param1=80, param2=28,
            minRadius=max(5, int(vw * 0.02)),
            maxRadius=int(vw * 0.12)
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            # Pick the circle closest to horizontal centre of crop
            crop_cx = crop.shape[1] / 2.0
            best    = min(circles, key=lambda c: abs(c[0] - crop_cx))
            cx, cy, r = best
            pad  = int(r * 0.35)
            lx1  = zone_x1 + max(0, cx - r - pad)
            ly1  = zone_y1 + max(0, cy - r - pad)
            lx2  = zone_x1 + min(crop.shape[1], cx + r + pad)
            ly2  = zone_y1 + min(crop.shape[0], cy + r + pad)
            return [lx1, ly1, lx2, ly2]

        # Heuristic fallback: small centre box in upper-front area
        cx    = (vx1 + vx2) // 2
        cy    = int(vy1 + vh * 0.22)
        half  = int(vw * 0.07)
        return [cx - half, cy - half, cx + half, cy + half]
