import os
import cv2
import numpy as np
from PIL import Image

def ensure_dir(directory_path: str):
    """Ensures that a directory exists, creating it if necessary."""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)

def enhance_image(image: np.ndarray) -> np.ndarray:
    """
    Applies image enhancement techniques to improve readability:
    1. Converts to grayscale if it is in color.
    2. Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve contrast.
    3. Performs bilateral filtering for noise reduction while keeping edges sharp.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Bilateral filter to remove noise but keep edges crisp
    denoised = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)
    
    return denoised

def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Specifically prepares a license plate crop or text region for Tesseract OCR.
    Steps:
    1. Convert to grayscale.
    2. Resize to double the size to help with small character OCR.
    3. Apply Otsu's thresholding to binarize.
    4. Remove noise using median blur.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # Resize image to improve OCR accuracy
    resized = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    # Binarization
    thresholded = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # Dilate/Erode slightly if text is thin (optional, keeping it simple first)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)
    
    return cleaned

def save_image_pil(image_pil: Image.Image, filepath: str):
    """Saves a PIL Image, ensuring directories are created."""
    ensure_dir(os.path.dirname(filepath))
    image_pil.save(filepath, format="JPEG", quality=95)

def save_image_cv(image_cv: np.ndarray, filepath: str):
    """Saves an OpenCV Image, ensuring directories are created."""
    ensure_dir(os.path.dirname(filepath))
    cv2.imwrite(filepath, image_cv)

def get_repair_recommendation(damages: list, vehicle_type: str) -> dict:
    """
    Computes a smart repair recommendation based on damage severity,
    number of components, and estimated repair complexity.
    """
    if not damages:
        return {
            "severity": "None",
            "recommendation": "No Repair Needed",
            "message": "No visible body damage was detected on the vehicle.",
            "reason": "No damage detected.",
            "next_steps": ["No actions required."],
            "estimated_actions": [],
            "marketplace_resources": [],
            "repair_resources": [
                "Local Body Shop",
                "Authorized Service Center",
                "Insurance Claim Assistance"
            ]
        }

    # Extract distinct damage types
    damage_types = [d["type"].lower() for d in damages]
    num_components = len(damages)
    
    # Check individual damage severities
    has_high_severity = any(d.get("severity") == "High" for d in damages)
    has_medium_severity = any(d.get("severity") == "Medium" for d in damages)
    
    # Check for specific structural or complex components
    has_hood_damage = "hood damage" in damage_types or "hood" in damage_types
    has_collision_damage = any(t in damage_types for t in ["collision damage", "front collision damage", "collision"])
    has_broken_headlight = "broken headlight" in damage_types
    has_broken_bumper = "broken bumper" in damage_types or "bumper damage" in damage_types
    has_multiple_dents = damage_types.count("dent") >= 2
    
    # ── Complexity & Overall Severity Determination ────────────────────────
    # High Damage: Severe front collision, Crumpled hood, Structural deformation, Multiple major damaged components
    if has_high_severity or has_collision_damage or has_hood_damage or num_components >= 3:
        overall_severity = "High"
    # Medium Damage: Multiple dents, Broken bumper, Moderate panel deformation
    elif has_medium_severity or has_broken_bumper or has_multiple_dents or num_components >= 2:
        overall_severity = "Medium"
    # Low Damage: Minor scratch, Small dent, Minor paint damage
    else:
        overall_severity = "Low"

    if overall_severity == "Low":
        recommendation = {
            "severity": "Low",
            "recommendation": "Repair Recommended",
            "message": "The vehicle has minor damage and can likely be repaired economically. Purchasing a replacement vehicle is generally unnecessary.",
            "reason": f"Minor {', '.join(sorted(list(set(d['type'].lower() for d in damages))))} detected.",
            "estimated_actions": ["Dent repair", "Paint correction", "Scratch repair"],
            "next_steps": [
                "Schedule minor body work",
                "Obtain repair estimate"
            ],
            "repair_resources": [
                "Local Body Shop",
                "Authorized Service Center",
                "Insurance Claim Assistance"
            ]
        }
    elif overall_severity == "Medium":
        recommendation = {
            "severity": "Medium",
            "recommendation": "Professional Inspection Recommended",
            "message": "The vehicle appears repairable, but repair costs may be significant. Obtain repair estimates before making a replacement decision.",
            "reason": f"Moderate damage including {', '.join(sorted(list(set(d['type'].lower() for d in damages))))} detected.",
            "estimated_actions": ["Panel adjustment", "Bumper replacement/repair", "Paint touch-up"],
            "next_steps": [
                "Obtain professional repair estimates",
                "Consult local body shops for panel repair",
                "Compare repair quotes"
            ],
            "repair_resources": [
                "Local Body Shop",
                "Authorized Service Center",
                "Insurance Claim Assistance"
            ]
        }
    else:  # High
        # Reason generator
        # Prompt requires: "Reason: Severe hood deformation and front-end collision damage detected."
        reason = ""
        if has_hood_damage and (has_collision_damage or has_broken_bumper or has_broken_headlight):
            reason = "Severe hood deformation and front-end collision damage detected."
        else:
            reason_parts = []
            if has_hood_damage:
                reason_parts.append("severe hood deformation")
            if has_collision_damage:
                reason_parts.append("front-end collision damage")
            if not reason_parts:
                reason_parts.append(f"multiple major damages ({', '.join(sorted(list(set(d['type'].lower() for d in damages))))})")
            reason = f"{', and '.join(reason_parts).capitalize()} detected."

        recommendation = {
            "severity": "High",
            "recommendation": "Evaluate Repair vs Replacement",
            "message": "The vehicle has substantial damage. Compare repair costs with the vehicle's market value before proceeding.",
            "reason": reason,
            "estimated_actions": ["Structural realignment", "Major panel replacements", "System diagnostics"],
            "next_steps": [
                "Obtain repair estimate",
                "Consult insurance provider",
                "Compare repair cost with vehicle value"
            ],
            "marketplace_resources": [
                "AutoTrader",
                "Cars.com",
                "Carvana",
                "CarGurus"
            ],
            "repair_resources": [
                "Certified Body Shop",
                "Authorized Service Center"
            ]
        }

    return recommendation

def get_suggested_vehicle_categories(vehicle_type: str) -> list:
    """
    Returns suggested vehicle categories from ["Sedan", "SUV", "Hatchback", "Electric Vehicle"]
    based on the detected vehicle type.
    """
    if not vehicle_type:
        return ["Sedan", "SUV", "Hatchback", "Electric Vehicle"]
        
    v_type = vehicle_type.lower()
    
    if "suv" in v_type:
        return ["SUV", "Electric Vehicle", "Sedan"]
    elif "hatchback" in v_type:
        return ["Hatchback", "Electric Vehicle", "Sedan"]
    elif "sedan" in v_type or "car" in v_type:
        return ["Sedan", "Electric Vehicle", "Hatchback"]
    else:
        return ["SUV", "Sedan", "Electric Vehicle"]

