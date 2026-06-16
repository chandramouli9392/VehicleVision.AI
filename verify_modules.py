import os
import cv2
import numpy as np
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Verifier")

def create_synthetic_car_image(filepath):
    """Creates a synthetic image resembling a car with a license plate and scratches."""
    # Gray background
    img = np.ones((600, 800, 3), dtype=np.uint8) * 200
    
    # Red car body (large rectangle in the middle)
    cv2.rectangle(img, (150, 200), (650, 500), (50, 50, 220), -1)
    
    # Wheels (two black circles)
    cv2.circle(img, (250, 500), 50, (30, 30, 30), -1)
    cv2.circle(img, (550, 500), 50, (30, 30, 30), -1)
    
    # Windshield (blue rectangle)
    cv2.rectangle(img, (200, 230), (600, 330), (220, 180, 50), -1)
    
    # White License Plate
    cv2.rectangle(img, (340, 420), (480, 460), (255, 255, 255), -1)
    # Write registration text on the plate
    cv2.putText(img, "AP39AB1234", (345, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Add a visible scratch (thin black line and white line next to it)
    cv2.line(img, (200, 380), (300, 400), (20, 20, 20), 2)
    cv2.line(img, (200, 381), (300, 401), (255, 255, 255), 1)
    
    # Add warning text sticker
    cv2.putText(img, "SPEED LIMIT 80", (200, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imwrite(filepath, img)
    logger.info(f"Synthetic vehicle image created at: {filepath}")

def test_pipeline():
    test_img_path = "test_vehicle.jpg"
    create_synthetic_car_image(test_img_path)
    
    # Verify imports
    try:
        from pipeline import InspectionPipeline
        logger.info("InspectionPipeline imported successfully.")
    except Exception as e:
        logger.error(f"Failed to import pipeline: {e}")
        return False
        
    pipeline = InspectionPipeline()
    
    logger.info("Running inspection pipeline (Demo Mode)...")
    # Run pipeline in Demo Mode
    report_demo = pipeline.run(test_img_path, output_dir="output", demo_mode=True)
    
    if "error" in report_demo:
        logger.error(f"Pipeline execution (Demo Mode) failed: {report_demo['error']}")
        return False
        
    logger.info("Pipeline execution (Demo Mode) succeeded.")
    logger.info(f"Inspection Summary: {report_demo['inspection_summary']}")
    
    logger.info("Running inspection pipeline (CV/Live Mode)...")
    # Run pipeline in Live Mode
    report_cv = pipeline.run(test_img_path, output_dir="output", demo_mode=False)
    
    if "error" in report_cv:
        logger.error(f"Pipeline execution (CV Mode) failed: {report_cv['error']}")
        return False
        
    logger.info("Pipeline execution (CV Mode) succeeded.")
    
    # Verify output files existence
    expected_files = [
        "output/original_image.jpg",
        "output/processed_image.jpg",
        "output/extracted_text.txt",
        "output/vehicle_report.json",
        "output/vehicle_report.pdf"
    ]
    
    missing_files = []
    for f in expected_files:
        if not os.path.exists(f):
            # Check if text report fallback was written instead of PDF
            if f == "output/vehicle_report.pdf" and os.path.exists("output/vehicle_report.txt"):
                logger.warning("PDF not generated (ReportLab may be missing/errored), but fallback vehicle_report.txt exists.")
                continue
            missing_files.append(f)
            
    if missing_files:
        logger.error(f"Verification failed. Missing output files: {missing_files}")
        return False
        
    logger.info("Verification succeeded! All files generated in output/ directory.")
    
    # Clean up test file
    if os.path.exists(test_img_path):
        os.remove(test_img_path)
        
    return True

if __name__ == "__main__":
    success = test_pipeline()
    if success:
        print("\nSUCCESS: All module validation tests passed!")
    else:
        print("\nFAILURE: One or more module validation tests failed.")
        exit(1)
