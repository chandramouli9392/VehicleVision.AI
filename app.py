import streamlit as st
import os
import json
from datetime import datetime

# Set page config at the very beginning
st.set_page_config(
    page_title="VehicleVision AI – Smart Vehicle Inspection & Damage Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Startup Diagnostics removed

# Verify core files exist
for file in ["pipeline.py", "utils.py"]:
    if not os.path.exists(file):
        st.error(f"Critical error: File '{file}' was not found in the application directory.")

# Verify folders exist or create them
for folder in ["models", "output"]:
    if not os.path.exists(folder):
        try:
            os.makedirs(folder, exist_ok=True)
        except Exception as e:
            st.error(f"Failed to create folder '{folder}': {e}")

# Try loading processing libraries
Image = None
np = None
pd = None
try:
    from PIL import Image
    import numpy as np
    import pandas as pd
except Exception as e:
    st.error(f"Error importing core libraries (PIL/numpy/pandas): {e}")

# Try importing pipeline and utils
InspectionPipeline = None
ensure_dir = None
get_repair_recommendation = None
get_suggested_vehicle_categories = None
try:
    from pipeline import InspectionPipeline
    from utils import ensure_dir, get_repair_recommendation, get_suggested_vehicle_categories
    # Pipeline import diagnostics removed
except Exception as e:
    st.error(f"Failed to import pipeline/utils modules: {e}")
    import traceback
    st.error(traceback.format_exc())

# Initialize session state for analysis history
if "history" not in st.session_state:
    st.session_state["history"] = []

if "current_report" not in st.session_state:
    st.session_state["current_report"] = None

if "selected_history_index" not in st.session_state:
    st.session_state["selected_history_index"] = None

# Custom CSS for high-end styling
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

/* Apply modern font */
html, body, [class*="css"], .stText, .stMarkdown {
    font-family: 'Outfit', sans-serif !important;
}

/* App Title Styling */
.title-container {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}

.title-container h1 {
    font-weight: 700;
    margin: 0;
    color: #ffffff !important;
}

.title-container p {
    font-weight: 300;
    margin-top: 0.5rem;
    font-size: 1.1rem;
    opacity: 0.9;
}

/* Card Styling */
.custom-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    transition: transform 0.2s, box-shadow 0.2s;
}

.custom-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
}

.card-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #1e293b;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.5rem;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Status Badges */
.badge {
    padding: 0.25rem 0.6rem;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 600;
    display: inline-block;
}

.badge-success {
    background-color: #d1fae5;
    color: #065f46;
}

.badge-danger {
    background-color: #fee2e2;
    color: #991b1b;
}

.badge-warning {
    background-color: #fef3c7;
    color: #92400e;
}

.badge-info {
    background-color: #e0f2fe;
    color: #075985;
}

/* Styled Table for Attributes */
.attr-table {
    width: 100%;
    border-collapse: collapse;
}

.attr-table td {
    padding: 0.6rem 0.4rem;
    border-bottom: 1px solid #f1f5f9;
}

.attr-label {
    font-weight: 600;
    color: #475569;
    width: 40%;
}

.attr-value {
    color: #0f172a;
    font-weight: 500;
}

/* OCR Results Scrollbox */
.ocr-scrollbox {
    max-height: 150px;
    overflow-y: auto;
    background-color: #1e293b;
    color: #38bdf8;
    padding: 1rem;
    border-radius: 8px;
    font-family: 'Courier New', Courier, monospace;
    font-size: 0.9rem;
    border: 1px solid #334155;
}

/* Summary Box */
.summary-container {
    background-color: #eff6ff;
    border-left: 5px solid #2563eb;
    padding: 1rem;
    border-radius: 0 8px 8px 0;
    margin-top: 1rem;
}

.summary-title {
    font-weight: 600;
    color: #1e40af;
    margin-bottom: 0.3rem;
}

.summary-text {
    color: #1e293b;
    line-height: 1.5;
    font-size: 0.95rem;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Main title block
st.markdown("""
<div class="title-container">
    <h1>VehicleVision AI</h1>
    <p>Smart Vehicle Information & Damage Detection System</p>
</div>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
st.sidebar.markdown("### 🛠️ Configuration & Upload")

# Image Uploader
uploaded_file = st.sidebar.file_uploader(
    "Choose a vehicle image...", 
    type=["jpg", "jpeg", "png"],
    help="Upload an image of a vehicle (Front, Rear, or Side view)"
)

# Expandable Settings
with st.sidebar.expander("⚙️ Advanced Settings", expanded=False):
    tesseract_path = st.text_input(
        "Tesseract Executable Path",
        value=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        help="Specify the absolute path to your Tesseract binary if it is not in the system PATH."
    )
    
    detection_mode = st.radio(
        "Detection Engine",
        ["Auto (Computer Vision / YOLO)", "Demo Simulation Mode"],
        index=0,
        help="Demo mode generates a rich report for presentation purposes."
    )
    
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Minimum confidence score for detections."
    )

    st.markdown("#### 🔗 Vehicle Marketplace Links")
    autotrader_url = st.text_input("AutoTrader URL", value="https://www.autotrader.com")
    cars_url = st.text_input("Cars.com URL", value="https://www.cars.com")
    carvana_url = st.text_input("Carvana URL", value="https://www.carvana.com")
    cargurus_url = st.text_input("CarGurus URL", value="https://www.cargurus.com")
    
    st.markdown("#### 🛠️ Repair Resource Settings")
    local_body_shops = st.text_input("Local Body Shops Config", value="Certified Body Shop")
    auth_service_centers = st.text_input("Authorized Service Centers Config", value="Authorized Service Center")
    insurance_assistance = st.text_input("Insurance Claim Assistance Config", value="Insurance Provider Claim Assistance")

# Pack resource configuration
resource_config = {
    "marketplace": {
        "AutoTrader": autotrader_url,
        "Cars.com": cars_url,
        "Carvana": carvana_url,
        "CarGurus": cargurus_url
    },
    "repair": {
        "Local Body Shops": local_body_shops,
        "Authorized Service Centers": auth_service_centers,
        "Insurance Claim Assistance": insurance_assistance
    }
}

demo_mode = (detection_mode == "Demo Simulation Mode")

# Analysis Action Button
analyze_clicked = False
if uploaded_file is not None:
    analyze_clicked = st.sidebar.button(
        "🔍 Analyze Vehicle", 
        type="primary", 
        use_container_width=True
    )
else:
    st.sidebar.button(
        "🔍 Analyze Vehicle", 
        type="primary", 
        use_container_width=True,
        disabled=True
    )

# ----------------- PIPELINE EXECUTION -----------------
if analyze_clicked and uploaded_file is not None:
    if InspectionPipeline is None:
        st.error("Cannot run vehicle inspection pipeline: InspectionPipeline module failed to import.")
    else:
        with st.spinner("Processing image and running AI inspection..."):
            try:
                # Load bytes
                image_bytes = uploaded_file.read()
                
                # Setup pipeline
                pipeline = InspectionPipeline(
                    tesseract_path=tesseract_path, 
                    confidence_threshold=conf_threshold
                )
                
                # Run pipeline
                report = pipeline.run(
                    image_input=image_bytes,
                    output_dir="output",
                    demo_mode=demo_mode,
                    custom_tesseract_path=tesseract_path,
                    resource_config=resource_config
                )
                
                if "error" in report:
                    st.error(report["error"])
                else:
                    st.session_state["current_report"] = report
                    
                    # Save to history list
                    hist_item = {
                        "timestamp": report["timestamp"],
                        "brand": report["vehicle_info"]["Brand"],
                        "model": report["vehicle_info"]["Model"],
                        "type": report["vehicle_info"]["Type"],
                        "plate": report["registration_info"]["Vehicle Number"],
                        "damage_status": report["damage_analysis"]["status"],
                        "report_data": report
                    }
                    
                    # Prepend to history so latest is first
                    st.session_state["history"].insert(0, hist_item)
                    st.session_state["selected_history_index"] = 0
                    st.success("Analysis completed successfully!")
                    
            except Exception as e:
                st.error(f"An unexpected error occurred during processing: {e}")
                import traceback
                st.error(traceback.format_exc())

# Load report from history if a user selects one
def select_history(idx):
    st.session_state["selected_history_index"] = idx
    st.session_state["current_report"] = st.session_state["history"][idx]["report_data"]

# Display analysis history in sidebar
if st.session_state["history"]:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Analysis History")
    
    for i, item in enumerate(st.session_state["history"]):
        plate_str = item["plate"] if item["plate"] != "Not Visible" else "No Plate"
        status_emoji = "🔴" if item["damage_status"] == "Damaged" else "🟢"
        
        btn_label = f"{status_emoji} {item['brand']} {item['model']} ({plate_str})"
        
        # Highlight selected history item
        if st.session_state["selected_history_index"] == i:
            st.sidebar.button(
                f"👉 {btn_label}", 
                key=f"hist_{i}", 
                use_container_width=True, 
                on_click=select_history, 
                args=(i,)
            )
        else:
            st.sidebar.button(
                btn_label, 
                key=f"hist_{i}", 
                use_container_width=True, 
                on_click=select_history, 
                args=(i,)
            )

# ----------------- MAIN LAYOUT -----------------
# Setup two columns
col_left, col_right = st.columns([1, 1], gap="large")

report = st.session_state["current_report"]

if report is not None:
    # ----------------- LEFT PANEL: IMAGES -----------------
    with col_left:
        st.markdown("### 🖼️ Visual Diagnostics")
        
        # Display images in tabs or nice stacks
        image_tab1, image_tab2 = st.tabs(["Processed (AI Detections)", "Original Upload"])
        
        with image_tab1:
            proc_path = report.get("processed_image_path", "output/processed_image.jpg")
            if os.path.exists(proc_path):
                st.image(
                    proc_path, 
                    caption="Processed Image: Green=Vehicle, Blue=Number Plate, Red/Orange=Damage",
                    use_container_width=True
                )
            else:
                st.info("Processed image not found.")
                
        with image_tab2:
            orig_path = report.get("original_image_path", "output/original_image.jpg")
            if os.path.exists(orig_path):
                st.image(
                    orig_path, 
                    caption="Original Uploaded Image", 
                    use_container_width=True
                )
            else:
                st.info("Original image not found.")
                
        # Sidebar download triggers (updated dynamically from current report)
        pdf_path = report.get("pdf_path", "output/vehicle_report.pdf")
        if os.path.exists(pdf_path):
            with open(pdf_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()
            st.sidebar.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name=f"VehicleVision_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
            
        json_path = "output/vehicle_report.json"
        if os.path.exists(json_path):
            with open(json_path, "r") as json_file:
                json_bytes = json_file.read()
            st.sidebar.download_button(
                label="📥 Download JSON Data",
                data=json_bytes,
                file_name=f"VehicleVision_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )
            
        summary_txt_path = report.get("summary_txt_path", "output/vehicle_summary.txt")
        if os.path.exists(summary_txt_path):
            with open(summary_txt_path, "r") as summary_file:
                summary_bytes = summary_file.read()
            st.sidebar.download_button(
                label="📥 Download Summary Text",
                data=summary_bytes,
                file_name=f"VehicleVision_Summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

    # ----------------- RIGHT PANEL: DATA -----------------
    with col_right:
        st.markdown("### 📊 Inspection Analysis & Summary")
        
        # Get data fields
        v_info = report["vehicle_info"]
        r_info = report["registration_info"]
        ocr_results = report["ocr_results"]
        damage_data = report["damage_analysis"]
        summary_text = report["inspection_summary"]
        
        # 1. Vehicle Information
        st.markdown(f"""
        <div class="custom-card">
            <div class="card-title">🚗 Vehicle Information</div>
            <table class="attr-table">
                <tr>
                    <td class="attr-label">Brand</td>
                    <td class="attr-value">{v_info.get('Brand', 'Unknown')}</td>
                </tr>
                <tr>
                    <td class="attr-label">Model</td>
                    <td class="attr-value">{v_info.get('Model', 'Unknown')}</td>
                </tr>
                <tr>
                    <td class="attr-label">Type</td>
                    <td class="attr-value">{v_info.get('Type', 'Unknown')}</td>
                </tr>
                <tr>
                    <td class="attr-label">Color</td>
                    <td class="attr-value">{v_info.get('Color', 'Unknown')}</td>
                </tr>
                <tr>
                    <td class="attr-label">View Orientation</td>
                    <td class="attr-value">{v_info.get('Orientation', 'Unknown')}</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Registration Information
        is_plate_visible = r_info.get("Vehicle Number") not in [None, "Not Visible"]
        badge_class = "badge-success" if is_plate_visible else "badge-danger"
        status_label = "Detected" if is_plate_visible else "Not Visible"
        
        st.markdown(f"""
        <div class="custom-card">
            <div class="card-title">
                📝 Registration Information 
                <span class="badge {badge_class}">{status_label}</span>
            </div>
            <table class="attr-table">
                <tr>
                    <td class="attr-label">Vehicle Number</td>
                    <td class="attr-value" style="font-family: monospace; font-size:1.1rem; letter-spacing:1px;">
                        <b>{r_info.get('Vehicle Number', 'Not Visible')}</b>
                    </td>
                </tr>
                <tr>
                    <td class="attr-label">Plate Type</td>
                    <td class="attr-value">{r_info.get('Plate Type', 'Unknown')}</td>
                </tr>
                <tr>
                    <td class="attr-label">State</td>
                    <td class="attr-value">{r_info.get('State', r_info.get('State Name', 'Not Available'))}</td>
                </tr>
                <tr>
                    <td class="attr-label">Country</td>
                    <td class="attr-value">{r_info.get('Country', 'Not Available')}</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
        
        # 3. Damage Analysis
        is_damaged = damage_data.get("status") == "Damaged"
        damage_badge_class  = "badge-danger" if is_damaged else "badge-success"
        damage_status_label = "Damaged" if is_damaged else "Not Damaged"

        primary_damage     = damage_data.get("primary_damage", "None")
        primary_severity   = damage_data.get("primary_severity", "None")
        primary_confidence = damage_data.get("primary_confidence", 0)
        affected_parts     = damage_data.get("affected_parts", [])

        sev_color_primary = (
            "#991b1b" if primary_severity == "High" else
            "#92400e" if primary_severity == "Medium" else
            "#075985"
        )

        # Primary damage summary block
        primary_block = ""
        if is_damaged and primary_damage != "None":
            parts_html = "".join(
                f"<span style='display:inline-block;background:#e0f2fe;color:#075985;"
                f"border-radius:4px;padding:1px 7px;margin:2px;font-size:0.82rem;"
                f"font-weight:600;'>{p}</span>"
                for p in affected_parts
            ) or "<span style='color:#475569;'>None identified</span>"

            primary_block = f"""
            <div style="background:#fff7ed;border-left:4px solid {sev_color_primary};
                        padding:10px 12px;border-radius:0 8px 8px 0;margin-bottom:10px;">
              <div style="font-size:0.78rem;color:#64748b;font-weight:600;
                          letter-spacing:.04em;text-transform:uppercase;margin-bottom:4px;">
                Primary Damage
              </div>
              <div style="font-size:1.05rem;font-weight:700;color:{sev_color_primary};">
                {primary_damage}
              </div>
              <div style="margin-top:6px;font-size:0.82rem;color:#475569;">
                <b>Severity:</b>
                <span style="color:{sev_color_primary};font-weight:700;">{primary_severity}</span>
                &nbsp;&nbsp;
                <b>Confidence:</b> {primary_confidence}%
              </div>
              <div style="margin-top:8px;font-size:0.82rem;color:#475569;font-weight:600;">
                Affected Parts:
              </div>
              <div style="margin-top:4px;">{parts_html}</div>
            </div>
            """

        # All-detections table
        damage_details_html = ""
        if is_damaged and damage_data.get("damages"):
            damage_details_html += """
            <table class="attr-table" style="margin-top:6px;font-size:0.88rem;">
                <tr style="background-color:#f1f5f9;">
                    <th style="text-align:left;padding:5px 4px;">Type</th>
                    <th style="text-align:left;padding:5px 4px;">Parts</th>
                    <th style="text-align:left;padding:5px 4px;">Sev.</th>
                    <th style="text-align:left;padding:5px 4px;">Conf.</th>
                </tr>
            """
            for d in damage_data["damages"]:
                sev_color = (
                    "#991b1b" if d['severity'] == "High" else
                    "#92400e" if d['severity'] == "Medium" else "#075985"
                )
                d_parts = ", ".join(d.get("affected_parts", [])) or "—"
                damage_details_html += f"""
                <tr>
                    <td style="padding:5px 4px;font-weight:600;">{d['type']}</td>
                    <td style="padding:5px 4px;font-size:0.8rem;color:#475569;">{d_parts}</td>
                    <td style="padding:5px 4px;color:{sev_color};font-weight:700;">{d['severity']}</td>
                    <td style="padding:5px 4px;">{d['confidence']}%</td>
                </tr>
                """
            damage_details_html += "</table>"
        else:
            damage_details_html = (
                "<div style='color:#475569;padding-top:5px;'>"
                "✅ No physical damage detected on the vehicle body.</div>"
            )

        st.markdown(f"""
        <div class="custom-card">
            <div class="card-title">
                ⚠️ Damage Analysis
                <span class="badge {damage_badge_class}">{damage_status_label}</span>
            </div>
            {primary_block}
            {damage_details_html}
        </div>
        """, unsafe_allow_html=True)
        
        # 3.5. Repair Recommendation Card
        rec = get_repair_recommendation(damage_data.get("damages", []), v_info.get("Type", ""))
        
        # Color coding for severity
        rec_badge_class = "badge-info"
        if rec["severity"] == "High":
            rec_badge_class = "badge-danger"
        elif rec["severity"] == "Medium":
            rec_badge_class = "badge-warning"
        elif rec["severity"] == "Low":
            rec_badge_class = "badge-success"
            
        # Repair resources list
        repair_res_list = []
        if rec["severity"] == "High":
            repair_res_list = ["Certified Body Shop", "Authorized Service Center"]
        else:
            repair_res_list = [local_body_shops, auth_service_centers, insurance_assistance]
            
        repair_resources_html = "".join([f"<li>{r}</li>" for r in repair_res_list if r])
        
        # Next steps / Estimated actions
        next_steps_bullets = ""
        if rec["severity"] == "Low":
            next_steps_bullets = "".join([f"<li>{item}</li>" for item in rec["estimated_actions"]])
        else:
            next_steps_bullets = "".join([f"<li>{item}</li>" for item in rec["next_steps"]])
            
        # Marketplace section (only for High severity)
        marketplace_html = ""
        if rec["severity"] == "High":
            # Categories based on type
            sug_cats = get_suggested_vehicle_categories(v_info.get("Type", ""))
            sug_cats_html = ", ".join(sug_cats)
            
            marketplace_html = f"""
            <div style="margin-top: 12px; font-weight: 600; color: #1e293b;">Marketplace Resources:</div>
            <ul style="margin-top: 4px; margin-bottom: 8px; padding-left: 20px; color: #475569;">
                <li><a href="{autotrader_url}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: 500;">AutoTrader</a></li>
                <li><a href="{cars_url}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: 500;">Cars.com</a></li>
                <li><a href="{carvana_url}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: 500;">Carvana</a></li>
                <li><a href="{cargurus_url}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: 500;">CarGurus</a></li>
            </ul>
            <div style="margin-top: 8px; font-size: 0.9rem; color: #475569;">
                <b>Suggested Vehicle Categories:</b> {sug_cats_html}
            </div>
            """
            
        # Location logic
        location_msg = "Consult a certified repair facility for a detailed inspection."
        state_name = r_info.get("State", r_info.get("State Name", "Not Available"))
        if state_name and state_name not in ["Not Available", "Unknown", "Not Applicable"]:
            location_msg = f"Consult a certified repair facility in {state_name} for a detailed inspection."

        st.markdown(f"""
        <div class="custom-card">
            <div class="card-title">
                🔧 Repair Recommendation
                <span class="badge {rec_badge_class}">{rec["severity"]}</span>
            </div>
            <table class="attr-table">
                <tr>
                    <td class="attr-label">Recommendation</td>
                    <td class="attr-value" style="font-weight: bold; color: {'#991b1b' if rec['severity'] == 'High' else ('#92400e' if rec['severity'] == 'Medium' else '#065f46')};">
                        {rec["recommendation"]}
                    </td>
                </tr>
                <tr>
                    <td class="attr-label">Reason</td>
                    <td class="attr-value">{rec["reason"]}</td>
                </tr>
            </table>
            
            <div style="margin-top: 12px; font-weight: 600; color: #1e293b;">
                { 'Estimated Action:' if rec["severity"] == "Low" else 'Next Steps:' }
            </div>
            <ul style="margin-top: 4px; margin-bottom: 8px; padding-left: 20px; color: #475569;">
                {next_steps_bullets}
            </ul>
            
            {marketplace_html}
            
            <div style="margin-top: 12px; font-weight: 600; color: #1e293b;">Repair Resources:</div>
            <ul style="margin-top: 4px; margin-bottom: 8px; padding-left: 20px; color: #475569;">
                {repair_resources_html}
            </ul>
            
            <div style="margin-top: 10px; font-size: 0.85rem; font-style: italic; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 6px;">
                ⚠️ {location_msg}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        
        # 4. OCR Results
        ocr_lines_html = ""
        cleaned_ocr = [line for line in ocr_results if line != "No readable text detected."]
        if cleaned_ocr:
            ocr_lines_html = "<div class='ocr-scrollbox'>"
            for line in cleaned_ocr:
                ocr_lines_html += f"{line}<br/>"
            ocr_lines_html += "</div>"
        else:
            ocr_lines_html = "<div style='color: #475569; font-style: italic;'>No general text detected in the image.</div>"
            
        st.markdown(f"""
        <div class="custom-card">
            <div class="card-title">🔍 OCR Extracted Texts</div>
            {ocr_lines_html}
        </div>
        """, unsafe_allow_html=True)
        
        # 5. Inspection Summary Narrative
        st.markdown(f"""
        <div class="summary-container">
            <div class="summary-title">📝 Inspection Summary</div>
            <div class="summary-text">{summary_text}</div>
        </div>
        """, unsafe_allow_html=True)

else:
    # ----------------- WELCOME SCREEN (No image uploaded yet) -----------------
    with col_left:
        st.markdown("### 📋 Upload vehicle image to begin")
        st.info("Please upload an image of a vehicle via the sidebar to start the AI inspection.")
        
        # Add visual aesthetic element (placeholder description of system)
        st.markdown("""
        #### How it works:
        1. **Vehicle Localization:** Integrates YOLOv8 & OpenCV contours to identify the vehicle.
        2. **Attribute Detection:** Identifies type (Car, SUV, etc.), dominant color, and viewpoint.
        3. **OCR Text Recognition:** Scans the plate and vehicle surface for alphanumeric text using Tesseract OCR.
        4. **Damage Localization:** Scans the chassis for scratches, dents, cracks, and highlights them.
        5. **Report Compilation:** Compiles all detections into a secure JSON schema and generates a ReportLab PDF document.
        """)
        
    with col_right:
        st.markdown("### 🚀 Real-time Diagnostics Dashboard")
        st.markdown("""
        All detected stats (registration information, damage lists, state coding, bounding box values, and summary text) will be rendered here dynamically once the vehicle is analyzed.
        """)
        
        # Present a clean visual mock mockup card to show the dashboard style
        st.markdown("""
        <div class="custom-card" style="opacity: 0.6;">
            <div class="card-title">🚗 Demo Vehicle Information (Example)</div>
            <table class="attr-table">
                <tr><td class="attr-label">Brand</td><td class="attr-value">Toyota</td></tr>
                <tr><td class="attr-label">Model</td><td class="attr-value">Innova</td></tr>
                <tr><td class="attr-label">Type</td><td class="attr-value">SUV</td></tr>
            </table>
        </div>
        <div class="custom-card" style="opacity: 0.6;">
            <div class="card-title">📝 Registration Information (Example)</div>
            <table class="attr-table">
                <tr><td class="attr-label">Vehicle Number</td><td class="attr-value">AP39AB1234</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

# UI render diagnostics removed
