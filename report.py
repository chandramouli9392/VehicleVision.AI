import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# ReportLab is lazy loaded inside generate_pdf to avoid import overhead at startup.

class ReportGenerator:
    def __init__(self):
        pass

    def generate_pdf(self, 
                     original_img_path: str, 
                     processed_img_path: str, 
                     vehicle_info: dict, 
                     registration_info: dict, 
                     ocr_lines: list, 
                     damage_status: str, 
                     damage_list: list, 
                     summary_text: str, 
                     output_pdf_path: str,
                     repair_recommendation: dict = None,
                     resource_config: dict = None) -> bool:
        """
        Generates a professional PDF inspection report using ReportLab.
        """
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.lib.units import inch
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        except ImportError:
            logger.error("Cannot generate PDF: reportlab package is not installed.")
            return False

        try:
            # Setup document
            doc = SimpleDocTemplate(
                output_pdf_path,
                pagesize=letter,
                rightMargin=36,
                leftMargin=36,
                topMargin=36,
                bottomMargin=36
            )
            
            styles = getSampleStyleSheet()
            
            # Custom Palette
            primary_color = colors.HexColor("#1A365D")  # Deep Navy Blue
            secondary_color = colors.HexColor("#2B6CB0")  # Lighter Blue
            accent_color = colors.HexColor("#C53030") if damage_status == "Damaged" else colors.HexColor("#2F855A") # Red or Green
            bg_light = colors.HexColor("#F7FAFC")
            border_color = colors.HexColor("#E2E8F0")
            text_color = colors.HexColor("#2D3748")
            
            # Custom Typography Styles
            title_style = ParagraphStyle(
                'ReportTitle',
                parent=styles['Heading1'],
                fontName='Helvetica-Bold',
                fontSize=24,
                textColor=colors.white,
                spaceAfter=6,
                alignment=0
            )
            
            subtitle_style = ParagraphStyle(
                'ReportSubtitle',
                parent=styles['Normal'],
                fontName='Helvetica',
                fontSize=10,
                textColor=colors.HexColor("#E2E8F0"),
                spaceAfter=12
            )
            
            h2_style = ParagraphStyle(
                'SectionHeader',
                parent=styles['Heading2'],
                fontName='Helvetica-Bold',
                fontSize=14,
                textColor=primary_color,
                spaceBefore=14,
                spaceAfter=6,
                borderColor=primary_color,
                borderWidth=0.5
            )
            
            body_style = ParagraphStyle(
                'ReportBody',
                parent=styles['Normal'],
                fontName='Helvetica',
                fontSize=10,
                textColor=text_color,
                leading=14
            )
            
            summary_style = ParagraphStyle(
                'ReportSummary',
                parent=styles['Normal'],
                fontName='Helvetica-Oblique',
                fontSize=10.5,
                textColor=colors.HexColor("#1A202C"),
                leading=15
            )
            
            cell_bold = ParagraphStyle(
                'CellBold',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=9,
                textColor=primary_color
            )
            
            cell_normal = ParagraphStyle(
                'CellNormal',
                parent=styles['Normal'],
                fontName='Helvetica',
                fontSize=9,
                textColor=text_color
            )

            story = []
            
            # 1. Header Banner Table
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            header_text = f"<b>VEHICLEVISION AI</b><br/>Smart Inspection & Diagnosis"
            header_right = f"<b>Report ID:</b> VV-{datetime.now().strftime('%Y%m%d%H%M')}<br/><b>Date:</b> {timestamp_str}"
            
            header_p_left = Paragraph(f"<font size=18 color=white>{header_text}</font>", title_style)
            header_p_right = Paragraph(f"<font size=9 color=white>{header_right}</font>", subtitle_style)
            
            header_table = Table([[header_p_left, header_p_right]], colWidths=[340, 200])
            header_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), primary_color),
                ('ALIGN', (0,0), (0,0), 'LEFT'),
                ('ALIGN', (1,0), (1,0), 'RIGHT'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING', (0,0), (-1,-1), 16),
                ('BOTTOMPADDING', (0,0), (-1,-1), 16),
                ('LEFTPADDING', (0,0), (-1,-1), 16),
                ('RIGHTPADDING', (0,0), (-1,-1), 16),
            ]))
            story.append(header_table)
            story.append(Spacer(1, 15))
            
            # 2. Images (Original vs Processed side by side)
            image_data = []
            img_width = 250
            img_height = 180
            
            orig_img = None
            proc_img = None
            
            if os.path.exists(original_img_path):
                try:
                    orig_img = Image(original_img_path, width=img_width, height=img_height)
                except Exception as e:
                    logger.error(f"Error loading original image for PDF: {e}")
                    orig_img = Paragraph("<b>Original Image Not Available</b>", body_style)
            else:
                orig_img = Paragraph("<b>Original Image Not Found</b>", body_style)
                
            if os.path.exists(processed_img_path):
                try:
                    proc_img = Image(processed_img_path, width=img_width, height=img_height)
                except Exception as e:
                    logger.error(f"Error loading processed image for PDF: {e}")
                    proc_img = Paragraph("<b>Processed Image Not Available</b>", body_style)
            else:
                proc_img = Paragraph("<b>Processed Image Not Found</b>", body_style)
                
            image_table = Table([[orig_img, proc_img]], colWidths=[270, 270])
            image_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 10),
            ]))
            
            story.append(Paragraph("Visual Evidence (Original vs. Processed with Bounding Boxes)", h2_style))
            story.append(image_table)
            story.append(Spacer(1, 10))
            
            # 3. Vehicle & Registration Information Tables (side by side)
            v_data = [
                [Paragraph("Attribute", cell_bold), Paragraph("Detected Value", cell_bold)],
                [Paragraph("Brand", cell_bold), Paragraph(vehicle_info.get("Brand", "Unknown"), cell_normal)],
                [Paragraph("Model", cell_bold), Paragraph(vehicle_info.get("Model", "Unknown"), cell_normal)],
                [Paragraph("Type", cell_bold), Paragraph(vehicle_info.get("Type", "Unknown"), cell_normal)],
                [Paragraph("Color", cell_bold), Paragraph(vehicle_info.get("Color", "Unknown"), cell_normal)],
                [Paragraph("Orientation", cell_bold), Paragraph(vehicle_info.get("Orientation", "Unknown"), cell_normal)]
            ]
            v_table = Table(v_data, colWidths=[100, 150])
            v_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (1,0), bg_light),
                ('GRID', (0,0), (-1,-1), 0.5, border_color),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, bg_light]),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ]))
            
            r_data = [
                [Paragraph("Field", cell_bold), Paragraph("Details", cell_bold)],
                [Paragraph("Registration No.", cell_bold), Paragraph(registration_info.get("Vehicle Number", "Not Visible"), cell_normal)],
                [Paragraph("Plate Type", cell_bold), Paragraph(registration_info.get("Plate Type", "Unknown"), cell_normal)],
                [Paragraph("State", cell_bold), Paragraph(registration_info.get("State", registration_info.get("State Name", "Not Available")), cell_normal)],
                [Paragraph("Country", cell_bold), Paragraph(registration_info.get("Country", "Not Available"), cell_normal)],
                [Paragraph("Status", cell_bold), Paragraph("Verified" if registration_info.get("Vehicle Number") not in [None, "Not Visible"] else "Unverified", cell_normal)]
            ]
            r_table = Table(r_data, colWidths=[100, 150])
            r_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (1,0), bg_light),
                ('GRID', (0,0), (-1,-1), 0.5, border_color),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, bg_light]),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ]))
            
            info_table = Table([[v_table, r_table]], colWidths=[270, 270])
            info_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ]))
            
            story.append(Table([[Paragraph("Vehicle Specifications", h2_style), Paragraph("Registration details", h2_style)]], colWidths=[270, 270], style=[('LEFTPADDING', (0,0), (-1,-1), 0)]))
            story.append(info_table)
            story.append(Spacer(1, 10))
            
            # 4. OCR Results & Damage Analysis
            ocr_bullets = []
            if ocr_lines and ocr_lines != ["No readable text detected."]:
                for line in ocr_lines:
                    ocr_bullets.append(Paragraph(f"• {line}", cell_normal))
            else:
                ocr_bullets.append(Paragraph("No general text extracted from the vehicle body.", cell_normal))
                
            ocr_box = Table([[ocr_bullets]], colWidths=[250])
            ocr_box.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), bg_light),
                ('BOX', (0,0), (-1,-1), 0.5, border_color),
                ('TOPPADDING', (0,0), (-1,-1), 10),
                ('BOTTOMPADDING', (0,0), (-1,-1), 10),
                ('LEFTPADDING', (0,0), (-1,-1), 10),
                ('RIGHTPADDING', (0,0), (-1,-1), 10),
            ]))
            
            # Damage details table
            d_rows = [[Paragraph("Type", cell_bold), Paragraph("Severity", cell_bold), Paragraph("Confidence", cell_bold)]]
            if damage_status == "Damaged" and damage_list:
                for d in damage_list:
                    # Color based on severity
                    sev = d.get("severity", "Medium")
                    if sev == "High":
                        color_tag = f"<font color={colors.HexColor('#C53030').hexval()}><b>High</b></font>"
                    elif sev == "Medium":
                        color_tag = f"<font color={colors.HexColor('#DD6B20').hexval()}><b>Medium</b></font>"
                    else:
                        color_tag = f"<font color={colors.HexColor('#3182CE').hexval()}><b>Low</b></font>"
                        
                    d_rows.append([
                        Paragraph(d.get("type", "Scratch"), cell_normal),
                        Paragraph(color_tag, cell_normal),
                        Paragraph(f"{d.get('confidence', 0)}%", cell_normal)
                    ])
            else:
                d_rows.append([Paragraph("No physical damages detected.", cell_normal), Paragraph("-", cell_normal), Paragraph("-", cell_normal)])
                
            d_table = Table(d_rows, colWidths=[90, 80, 80])
            d_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), bg_light),
                ('GRID', (0,0), (-1,-1), 0.5, border_color),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ]))
            
            diag_table = Table([[ocr_box, d_table]], colWidths=[270, 270])
            diag_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ]))
            
            story.append(Table([[Paragraph("OCR Extracted Texts", h2_style), Paragraph(f"Damage Analysis Status: <font color='{accent_color.hexval()}'>{damage_status}</font>", h2_style)]], colWidths=[270, 270], style=[('LEFTPADDING', (0,0), (-1,-1), 0)]))
            story.append(diag_table)
            story.append(Spacer(1, 10))
            
            # 4.5. Repair & Recommendations
            if repair_recommendation:
                rec_title = ParagraphStyle(
                    'RecTitle',
                    parent=styles['Normal'],
                    fontName='Helvetica-Bold',
                    fontSize=11,
                    textColor=primary_color,
                    spaceBefore=8,
                    spaceAfter=4
                )
                rec_text = ParagraphStyle(
                    'RecText',
                    parent=styles['Normal'],
                    fontName='Helvetica',
                    fontSize=9.5,
                    leading=13,
                    textColor=text_color
                )
                rec_highlight = ParagraphStyle(
                    'RecHighlight',
                    parent=styles['Normal'],
                    fontName='Helvetica-Bold',
                    fontSize=10.5,
                    textColor=colors.HexColor("#C53030") if repair_recommendation.get("severity") == "High" else (colors.HexColor("#DD6B20") if repair_recommendation.get("severity") == "Medium" else colors.HexColor("#2F855A"))
                )

                story.append(Paragraph("Repair & Recommendation Analysis", h2_style))
                
                # Build metadata table for recommendations
                rec_data = [
                    [Paragraph("Overall Severity", cell_bold), Paragraph(repair_recommendation.get("severity", "None"), cell_normal)],
                    [Paragraph("Recommendation", cell_bold), Paragraph(repair_recommendation.get("recommendation", "None"), rec_highlight)],
                    [Paragraph("Reason", cell_bold), Paragraph(repair_recommendation.get("reason", "None"), rec_text)]
                ]
                
                rec_table = Table(rec_data, colWidths=[120, 420])
                rec_table.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), bg_light),
                    ('GRID', (0,0), (-1,-1), 0.5, border_color),
                    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, bg_light]),
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('TOPPADDING', (0,0), (-1,-1), 5),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                ]))
                story.append(rec_table)
                story.append(Spacer(1, 8))
                
                # Next Steps / Estimated Actions
                severity = repair_recommendation.get("severity")
                if severity == "Low":
                    story.append(Paragraph("<b>Estimated Actions:</b>", rec_title))
                    for action in repair_recommendation.get("estimated_actions", []):
                        story.append(Paragraph(f"• {action}", rec_text))
                else:
                    story.append(Paragraph("<b>Next Steps:</b>", rec_title))
                    for step in repair_recommendation.get("next_steps", []):
                        story.append(Paragraph(f"• {step}", rec_text))
                
                story.append(Spacer(1, 8))
                
                # Resources (Marketplace & Repair Shops)
                story.append(Paragraph("<b>Resources:</b>", rec_title))
                
                # Repair shops (always show)
                local_shop = "Certified Body Shop"
                auth_center = "Authorized Service Center"
                insurance_assist = "Insurance Claim Assistance"
                if resource_config and "repair" in resource_config:
                    repair_cfg = resource_config["repair"]
                    local_shop = repair_cfg.get("Local Body Shops", local_shop)
                    auth_center = repair_cfg.get("Authorized Service Centers", auth_center)
                    insurance_assist = repair_cfg.get("Insurance Claim Assistance", insurance_assist)
                
                if severity == "High":
                    story.append(Paragraph("• Certified Body Shop", rec_text))
                    story.append(Paragraph("• Authorized Service Center", rec_text))
                else:
                    story.append(Paragraph(f"• {local_shop}", rec_text))
                    story.append(Paragraph(f"• {auth_center}", rec_text))
                    story.append(Paragraph(f"• {insurance_assist}", rec_text))
                
                # Marketplace (only if High severity)
                if severity == "High":
                    story.append(Spacer(1, 4))
                    story.append(Paragraph("<b>Suggested Vehicle Categories:</b>", rec_title))
                    from utils import get_suggested_vehicle_categories
                    sug_cats = get_suggested_vehicle_categories(vehicle_info.get("Type", ""))
                    story.append(Paragraph(f"• {', '.join(sug_cats)}", rec_text))
                    
                    story.append(Spacer(1, 4))
                    story.append(Paragraph("<b>Vehicle Marketplace Resources:</b>", rec_title))
                    
                    at_url = "https://www.autotrader.com"
                    cars_url = "https://www.cars.com"
                    carvana_url = "https://www.carvana.com"
                    cg_url = "https://www.cargurus.com"
                    if resource_config and "marketplace" in resource_config:
                        mkt_cfg = resource_config["marketplace"]
                        at_url = mkt_cfg.get("AutoTrader", at_url)
                        cars_url = mkt_cfg.get("Cars.com", cars_url)
                        carvana_url = mkt_cfg.get("Carvana", carvana_url)
                        cg_url = mkt_cfg.get("CarGurus", cg_url)
                        
                    story.append(Paragraph(f"• AutoTrader: <font color='#2563eb'>{at_url}</font>", rec_text))
                    story.append(Paragraph(f"• Cars.com: <font color='#2563eb'>{cars_url}</font>", rec_text))
                    story.append(Paragraph(f"• Carvana: <font color='#2563eb'>{carvana_url}</font>", rec_text))
                    story.append(Paragraph(f"• CarGurus: <font color='#2563eb'>{cg_url}</font>", rec_text))
                
                # Disclaimer notice
                state_name = registration_info.get("State", registration_info.get("State Name", "Not Available"))
                location_msg = "Consult a certified repair facility for a detailed inspection."
                if state_name and state_name not in ["Not Available", "Unknown", "Not Applicable"]:
                    location_msg = f"Consult a certified repair facility in {state_name} for a detailed inspection."
                
                story.append(Spacer(1, 6))
                story.append(Paragraph(f"<i>Notice: {location_msg} Do not claim any specific repair shop unless location information is available.</i>", rec_text))
                story.append(Spacer(1, 10))
            
            # 5. Summary Paragraph & Footer
            story.append(Paragraph("Inspection & Diagnostics Summary", h2_style))
            
            summary_box = Table([[Paragraph(summary_text, summary_style)]], colWidths=[540])
            summary_box.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), bg_light),
                ('BOX', (0,0), (-1,-1), 1.5, secondary_color),
                ('TOPPADDING', (0,0), (-1,-1), 12),
                ('BOTTOMPADDING', (0,0), (-1,-1), 12),
                ('LEFTPADDING', (0,0), (-1,-1), 12),
                ('RIGHTPADDING', (0,0), (-1,-1), 12),
            ]))
            story.append(summary_box)
            story.append(Spacer(1, 20))
            
            # Footer Disclaimer
            disclaimer = Paragraph(
                "<font size=8 color=gray><b>Disclaimer:</b> This report is generated automatically by VehicleVision AI using computer vision heuristics and OCR text detection. Results are diagnostic approximations and should be verified by a certified mechanic or vehicle inspector.</font>",
                body_style
            )
            story.append(disclaimer)

            # Build Document
            doc.build(story)
            logger.info("PDF generated successfully.")
            return True
            
        except Exception as e:
            logger.error(f"Error during PDF generation: {e}", exc_info=True)
            return False
            
    def generate_basic_text_report(self, 
                                   vehicle_info: dict, 
                                   registration_info: dict, 
                                   ocr_lines: list, 
                                   damage_status: str, 
                                   damage_list: list, 
                                   summary_text: str, 
                                   output_txt_path: str,
                                   repair_recommendation: dict = None,
                                   resource_config: dict = None):
        """
        Fallback simple text report if reportlab is not installed.
        """
        try:
            with open(output_txt_path, 'w') as f:
                f.write("="*60 + "\n")
                f.write("VEHICLEVISION AI - INSPECTION REPORT\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*60 + "\n\n")
                
                f.write("## VEHICLE INFORMATION\n")
                for k, v in vehicle_info.items():
                    f.write(f"{k}: {v}\n")
                f.write("\n")
                
                f.write("## REGISTRATION INFORMATION\n")
                for k, v in registration_info.items():
                    f.write(f"{k}: {v}\n")
                f.write("\n")
                
                f.write("## OCR TEXT EXTRACTED\n")
                for line in ocr_lines:
                    f.write(f"- {line}\n")
                f.write("\n")
                
                f.write("## DAMAGE DETECTION\n")
                f.write(f"Status: {damage_status}\n")
                for d in damage_list:
                    f.write(f"- Type: {d.get('type')}, Severity: {d.get('severity')}, Confidence: {d.get('confidence')}%\n")
                f.write("\n")

                if repair_recommendation:
                    f.write("## REPAIR & RECOMMENDATION DETAILS\n")
                    f.write(f"Damage Severity: {repair_recommendation.get('severity')}\n")
                    f.write(f"Recommendation: {repair_recommendation.get('recommendation')}\n")
                    f.write(f"Reason: {repair_recommendation.get('reason')}\n\n")
                    
                    severity = repair_recommendation.get("severity")
                    if severity == "Low":
                        f.write("Estimated Actions:\n")
                        for action in repair_recommendation.get("estimated_actions", []):
                            f.write(f"- {action}\n")
                    else:
                        f.write("Next Steps:\n")
                        for step in repair_recommendation.get("next_steps", []):
                            f.write(f"- {step}\n")
                    f.write("\n")
                    
                    f.write("Repair Resources:\n")
                    local_shop = "Certified Body Shop"
                    auth_center = "Authorized Service Center"
                    insurance_assist = "Insurance Claim Assistance"
                    if resource_config and "repair" in resource_config:
                        repair_cfg = resource_config["repair"]
                        local_shop = repair_cfg.get("Local Body Shops", local_shop)
                        auth_center = repair_cfg.get("Authorized Service Centers", auth_center)
                        insurance_assist = repair_cfg.get("Insurance Claim Assistance", insurance_assist)
                        
                    if severity == "High":
                        f.write("- Certified Body Shop\n")
                        f.write("- Authorized Service Center\n")
                    else:
                        f.write(f"- {local_shop}\n")
                        f.write(f"- {auth_center}\n")
                        f.write(f"- {insurance_assist}\n")
                    f.write("\n")
                    
                    if severity == "High":
                        f.write("Marketplace Resources:\n")
                        at_url = "https://www.autotrader.com"
                        cars_url = "https://www.cars.com"
                        carvana_url = "https://www.carvana.com"
                        cg_url = "https://www.cargurus.com"
                        if resource_config and "marketplace" in resource_config:
                            mkt_cfg = resource_config["marketplace"]
                            at_url = mkt_cfg.get("AutoTrader", at_url)
                            cars_url = mkt_cfg.get("Cars.com", cars_url)
                            carvana_url = mkt_cfg.get("Carvana", carvana_url)
                            cg_url = mkt_cfg.get("CarGurus", cg_url)
                            
                        f.write(f"- AutoTrader: {at_url}\n")
                        f.write(f"- Cars.com: {cars_url}\n")
                        f.write(f"- Carvana: {carvana_url}\n")
                        f.write(f"- CarGurus: {cg_url}\n\n")
                        
                        from utils import get_suggested_vehicle_categories
                        sug_cats = get_suggested_vehicle_categories(vehicle_info.get("Type", ""))
                        f.write(f"Suggested Vehicle Categories: {', '.join(sug_cats)}\n\n")
                        
                    state_name = registration_info.get("State", registration_info.get("State Name", "Not Available"))
                    location_msg = "Consult a certified repair facility for a detailed inspection."
                    if state_name and state_name not in ["Not Available", "Unknown", "Not Applicable"]:
                        location_msg = f"Consult a certified repair facility in {state_name} for a detailed inspection."
                    f.write(f"Notice: {location_msg}\n\n")
                
                f.write("## INSPECTION SUMMARY\n")
                f.write(summary_text + "\n\n")
                f.write("="*60 + "\n")
            return True
        except Exception as e:
            logger.error(f"Error generating basic text report: {e}")
            return False
