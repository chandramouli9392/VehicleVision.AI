import re
import os
import cv2
import numpy as np
import logging
from utils import preprocess_for_ocr

logger = logging.getLogger(__name__)

PYTESSERACT_AVAILABLE = False
pytesseract = None

# Common Windows installation paths for Tesseract OCR
TESSERACT_COMMON_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\chand\AppData\Local\Tesseract-OCR\tesseract.exe" # local app data
]

# Map of India State Codes
STATE_CODE_MAP = {
    "AN": ("Andhra Pradesh", "Andaman & Nicobar"), # Handled specifically or mapped
    "AP": ("Andhra Pradesh", "India"),
    "AR": ("Arunachal Pradesh", "India"),
    "AS": ("Assam", "India"),
    "BR": ("Bihar", "India"),
    "CG": ("Chhattisgarh", "India"),
    "CH": ("Chandigarh", "India"),
    "DD": ("Daman & Diu", "India"),
    "DL": ("Delhi", "India"),
    "DN": ("Dadra & Nagar Haveli", "India"),
    "GA": ("Goa", "India"),
    "GJ": ("Gujarat", "India"),
    "HR": ("Haryana", "India"),
    "HP": ("Himachal Pradesh", "India"),
    "JK": ("Jammu & Kashmir", "India"),
    "JH": ("Jharkhand", "India"),
    "KA": ("Karnataka", "India"),
    "KL": ("Kerala", "India"),
    "LA": ("Ladakh", "India"),
    "LD": ("Lakshadweep", "India"),
    "MH": ("Maharashtra", "India"),
    "ML": ("Meghalaya", "India"),
    "MN": ("Manipur", "India"),
    "MP": ("Madhya Pradesh", "India"),
    "MZ": ("Mizoram", "India"),
    "NL": ("Nagaland", "India"),
    "OD": ("Odisha", "India"),
    "OR": ("Odisha", "India"), # Older code
    "PB": ("Punjab", "India"),
    "PY": ("Puducherry", "India"),
    "RJ": ("Rajasthan", "India"),
    "SK": ("Sikkim", "India"),
    "TN": ("Tamil Nadu", "India"),
    "TS": ("Telangana", "India"),
    "TR": ("Tripura", "India"),
    "UK": ("Uttarakhand", "India"),
    "UA": ("Uttarakhand", "India"), # Older code
    "UP": ("Uttar Pradesh", "India"),
    "WB": ("West Bengal", "India")
}

def setup_tesseract(custom_path=None):
    """
    Sets up the pytesseract path. Tries custom path first, then common installation paths.
    """
    global PYTESSERACT_AVAILABLE, pytesseract
    if pytesseract is None:
        try:
            import pytesseract as pt
            pytesseract = pt
            PYTESSERACT_AVAILABLE = True
        except ImportError:
            PYTESSERACT_AVAILABLE = False
            logger.warning("pytesseract package not found. Will use simulated OCR.")
            return False
            
    if custom_path and os.path.exists(custom_path):
        pytesseract.pytesseract.tesseract_cmd = custom_path
        logger.info(f"Tesseract path set to: {custom_path}")
        return True
        
    # Check common paths
    for path in TESSERACT_COMMON_PATHS:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            logger.info(f"Tesseract found and configured at: {path}")
            return True
            
    # Try calling 'tesseract' directly (relying on system PATH)
    try:
        pytesseract.get_tesseract_version()
        logger.info("Tesseract is available in system PATH.")
        return True
    except Exception:
        pass
        
    logger.warning("Tesseract OCR executable not found on the system. OCR functionality will fall back to simulation.")
    return False

def clean_ocr_text(text: str) -> str:
    """Strips formatting and retains alphanumeric characters."""
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def is_valid_indian_plate(cleaned_text: str) -> bool:
    """
    Checks if the cleaned plate format is valid for Indian registration.
    First 2 letters must be a known Indian state code.
    Followed by standard digit and series variations:
      - MH12AB1234 (standard 10 character)
      - MH121234 (standard 8 character, no series letters)
      - DL3C1234 (standard 8 character with 1 digit RTO and 1 series letter)
      - DL3CAF1234 (standard 10 character with 1 digit RTO and 3 series letters - e.g. private EV/other codes)
      - Old registrations: MH12A123 or MH12123 (ends in 3 digits)
    Strictly avoids mapping European or US formats like LSW48062.
    """
    if not cleaned_text or len(cleaned_text) < 6 or len(cleaned_text) > 10:
        return False
        
    state_code = cleaned_text[:2]
    if state_code not in STATE_CODE_MAP:
        return False
        
    # Valid Indian formats:
    # 1. State(2) + RTO(1-2 digits) + Series(1-3 letters) + Number(4 digits)
    p1 = r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'
    # 2. State(2) + RTO(1-2 digits) + Number(4 digits) (no series letters)
    p2 = r'^[A-Z]{2}[0-9]{1,2}[0-9]{4}$'
    # 3. State(2) + RTO(1-2 digits) + Series(1-2 letters) + Number(3 digits) (Older)
    p3 = r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{3}$'
    # 4. State(2) + RTO(1-2 digits) + Number(3 digits) (Older)
    p4 = r'^[A-Z]{2}[0-9]{1,2}[0-9]{3}$'
    
    for pattern in [p1, p2, p3, p4]:
        if re.match(pattern, cleaned_text):
            return True
            
    return False


def classify_plate_format(cleaned_text: str) -> str:
    """
    Classifies a cleaned (uppercase, alphanumeric-only) plate string into one of:
      'Indian', 'European', 'US', or 'Unknown'.
    """
    if not cleaned_text or len(cleaned_text) < 3:
        return "Unknown"

    # 1. Indian
    if is_valid_indian_plate(cleaned_text):
        return "Indian"

    # 2. European
    european_country_prefixes = {
        "GB", "NL", "BE", "DE", "FR", "IT", "ES", "PT", "AT", "CH",
        "SE", "NO", "DK", "FI", "PL", "CZ", "SK", "HU", "RO", "BG",
        "HR", "SI", "LT", "LV", "EE", "IE", "LU", "MC", "MT", "CY",
    }
    single_letter_euro = {"D", "F", "I", "E", "S", "N", "P", "L", "B", "A"}

    prefix2 = cleaned_text[:2]
    prefix1 = cleaned_text[0]

    # 2a) starts with a known European country prefix
    if prefix2 in european_country_prefixes:
        return "European"
    if prefix1 in single_letter_euro and len(cleaned_text) >= 4:
        return "European"

    # 2b) 1-3 letters then 1-5 digits (common EU pattern like LSW48062)
    if re.match(r'^[A-Z]{1,3}[0-9]{1,5}$', cleaned_text) and len(cleaned_text) >= 4:
        return "European"

    # 2c) digits then letters then digits (some EU countries, e.g. 12AB345)
    if re.match(r'^[0-9]{1,4}[A-Z]{1,3}[0-9]{1,4}$', cleaned_text):
        return "European"

    # 3. US
    # US plates are typically 5-8 alphanumeric chars with at least one letter and one digit.
    if 5 <= len(cleaned_text) <= 8:
        has_letter = bool(re.search(r'[A-Z]', cleaned_text))
        has_digit = bool(re.search(r'[0-9]', cleaned_text))
        if has_letter and has_digit:
            return "US"

    return "Unknown"


def parse_registration_number(text: str):
    """
    Parses a string for vehicle registration plate patterns.
    """
    cleaned = clean_ocr_text(text)

    if len(cleaned) < 4:
        return None

    # Check if Indian format
    if is_valid_indian_plate(cleaned):
        # Extract state code (first 2 letters)
        state_code = cleaned[:2]
        state_name, country = STATE_CODE_MAP[state_code]
        return {
            "Vehicle Number": cleaned,
            "State Code": state_code,
            "State Name": state_name,
            "State": state_name,
            "Country": country,
            "Plate Type": "Indian"
        }

    # Not Indian – classify into European / US / Unknown
    plate_type = classify_plate_format(cleaned)
    return {
        "Vehicle Number": cleaned,
        "State Code": "Not Applicable",
        "State Name": "Not Applicable",
        "State": "Not Applicable",
        "Country": "Unknown",
        "Plate Type": plate_type
    }



class VehicleOCR:
    def __init__(self, tesseract_path=None):
        self.tesseract_ok = setup_tesseract(tesseract_path)

    def update_tesseract_path(self, custom_path):
        """Allows dynamic path updates from Streamlit UI."""
        self.tesseract_ok = setup_tesseract(custom_path)
        return self.tesseract_ok

    def extract_license_plate_text(self, plate_crop: np.ndarray):
        """
        Runs OCR on the license plate crop and attempts to parse it.

        Returns a dict with at least:
          - Vehicle Number
          - State Code / State Name / Country  (meaningful for Indian plates)
          - Plate Type  ('Indian', 'European', 'US', or 'Unknown')
        or None if OCR is unavailable or the text is too short.
        """
        if not self.tesseract_ok or not PYTESSERACT_AVAILABLE:
            return None
            
        try:
            # Preprocess crop (resize, adaptive threshold)
            preprocessed = preprocess_for_ocr(plate_crop)
            
            # Configure Tesseract specifically for alphanumeric codes with single line
            # --psm 7: Treat the image as a single text line.
            # --oem 3: Default OCR Engine Mode.
            custom_config = r'--oem 3 --psm 7'
            
            ocr_text = pytesseract.image_to_string(preprocessed, config=custom_config)
            ocr_text = ocr_text.strip()
            
            logger.info(f"Raw plate OCR: {ocr_text}")
            
            # ── First pass: try parsing the raw text ───────────────────
            parsed = parse_registration_number(ocr_text)
            if parsed and parsed.get("Plate Type") == "Indian":
                return parsed

            # ── Second pass: clean and retry ───────────────────────────
            cleaned = clean_ocr_text(ocr_text)
            if len(cleaned) >= 4:
                parsed = parse_registration_number(cleaned)
                if parsed:
                    return parsed

            # ── Fallback: if we have ≥4 alphanumeric chars, classify ──
            if len(cleaned) >= 4:
                plate_type = classify_plate_format(cleaned)
                return {
                    "Vehicle Number": cleaned,
                    "State Code": "Not Applicable",
                    "State Name": "Not Applicable",
                    "Country": "Unknown",
                    "Plate Type": plate_type
                }

        except Exception as e:
            logger.error(f"Error during license plate OCR: {e}")
            
        return None

    def extract_general_text(self, image: np.ndarray, vehicle_bbox: list = None):
        """
        Runs OCR on the vehicle body or entire image to detect stickers, company names, etc.
        """
        if not self.tesseract_ok or not PYTESSERACT_AVAILABLE:
            return ["No readable text detected."]
            
        try:
            # If vehicle bbox is provided, crop it. Otherwise use entire image
            if vehicle_bbox:
                x1, y1, x2, y2 = vehicle_bbox
                crop = image[y1:y2, x1:x2]
            else:
                crop = image
                
            if crop.size == 0:
                return ["No readable text detected."]
                
            # Preprocess for general reading
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Resize slightly if too large to speed up
            h, w = gray.shape[:2]
            if w > 1000:
                gray = cv2.resize(gray, (1000, int(h * 1000 / w)))
                
            # Thresholding not strictly required for general OCR, let Tesseract handle it or blur slightly
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            
            # Run OCR
            ocr_text = pytesseract.image_to_string(blurred)
            
            # Split and clean lines
            lines = [line.strip() for line in ocr_text.split('\n') if len(line.strip()) > 3]
            
            # Filter out lines that are purely garbage characters (keep lines with word characters)
            filtered_lines = []
            for line in lines:
                if re.search(r'[A-Za-z0-9]', line):
                    # Clean punctuation at ends
                    clean_line = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9]+$', '', line)
                    if len(clean_line) > 3:
                        filtered_lines.append(clean_line)
                        
            if filtered_lines:
                return filtered_lines
        except Exception as e:
            logger.error(f"Error during general OCR: {e}")
            
        return ["No readable text detected."]
