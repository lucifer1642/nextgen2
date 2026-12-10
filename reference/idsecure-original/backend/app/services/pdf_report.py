"""
IDSecure AI — Official PDF Verification Report Generator (ReportLab)
Produces a structured, downloadable PDF report containing Case ID, Document Category,
OCR fields, MRZ check-digit results, cross-field consistency, visual anomaly findings,
human review status, and mandatory academic/legal limitations.
"""

from pathlib import Path
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_verification_pdf(case_data: Dict[str, Any], output_path: str) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B2545")
    saffron = colors.HexColor("#FF9933")
    green = colors.HexColor("#138808")
    light_bg = colors.HexColor("#F1F5F9")

    title_style = ParagraphStyle("TitleNavy", parent=styles["Heading1"], textColor=navy, fontSize=16, spaceAfter=4)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9, spaceAfter=10)
    sec_style = ParagraphStyle("Sec", parent=styles["Heading2"], textColor=navy, fontSize=11, spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, leading=13)

    story = []

    # Tricolour header accent table
    tri = Table([["", "", ""]], colWidths=[59 * mm, 60 * mm, 59 * mm], rowHeights=[3 * mm])
    tri.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), saffron),
        ("BACKGROUND", (1, 0), (1, 0), colors.white),
        ("BACKGROUND", (2, 0), (2, 0), green),
    ]))
    story.append(tri)
    story.append(Spacer(1, 6))

    story.append(Paragraph("IDSECURE AI — DOCUMENT SCREENING & VERIFICATION REPORT", title_style))
    story.append(Paragraph("Academic Decision-Support Prototype | Not an Official Identity Authority", sub_style))

    # Case summary table
    summary_rows = [
        ["Case ID", case_data.get("case_code", ""), "Document Category", case_data.get("document_category", "")],
        ["Screening Outcome", case_data.get("verification_status", ""), "Human Review Status", case_data.get("review_status", "PENDING")],
        ["Overall Confidence", f"{float(case_data.get('overall_confidence', 0)):.2%}", "Processing Time", f"{case_data.get('processing_time_ms', 0)} ms"],
        ["Timestamp (UTC)", case_data.get("created_at", ""), "Original Filename", case_data.get("original_filename", "")],
    ]
    t_sum = Table(summary_rows, colWidths=[34 * mm, 55 * mm, 38 * mm, 51 * mm])
    t_sum.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), light_bg),
        ("BACKGROUND", (2, 0), (2, -1), light_bg),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_sum)

    # OCR Extracted Fields
    story.append(Paragraph("1. Extracted Information (OCR & Officer Corrections)", sec_style))
    fields = case_data.get("extracted_fields", [])
    field_rows = [["Field", "Extracted Value", "Officer Correction", "Confidence"]]
    for f in fields:
        field_rows.append([
            f.get("field_name", ""),
            f.get("original_value") or "null",
            f.get("corrected_value") or "-",
            f"{float(f.get('confidence', 0)):.2%}",
        ])
    if len(field_rows) == 1:
        field_rows.append(["No fields extracted", "-", "-", "-"])
    t_ocr = Table(field_rows, colWidths=[38 * mm, 58 * mm, 56 * mm, 26 * mm])
    t_ocr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_ocr)

    # Passport MRZ Section (if applicable)
    mrz = case_data.get("mrz") or {}
    story.append(Paragraph("2. Passport MRZ Validation (ICAO Doc 9303)", sec_style))
    if mrz.get("applicable"):
        cd = mrz.get("check_digits") or {}
        mrz_rows = [["Check Digit Field", "Expected", "Computed", "Valid"]]
        for k, v in cd.items():
            mrz_rows.append([k, str(v.get("expected", "")), str(v.get("computed", "")), "PASS" if v.get("valid") else "FAIL"])
        if len(mrz_rows) == 1:
            mrz_rows.append(["MRZ Not Detected", "-", "-", "-"])
        t_mrz = Table(mrz_rows, colWidths=[58 * mm, 40 * mm, 40 * mm, 40 * mm])
        t_mrz.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t_mrz)
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"Note: {mrz.get('note', '')}", body_style))
    else:
        story.append(Paragraph(mrz.get("note", "MRZ validation not applicable to this document category."), body_style))

    # Visual Anomaly / Tampering Forensics
    story.append(Paragraph("3. Visual Anomaly & Tampering Forensics", sec_style))
    anom = case_data.get("anomaly") or {}
    story.append(Paragraph(
        f"Anomaly Score: <b>{float(anom.get('anomaly_score', 0)):.2f}</b> | "
        f"Suspicious Regions Localized: <b>{len(anom.get('suspicious_regions', []))}</b> | "
        f"Model: {anom.get('model_version', 'N/A')}",
        body_style,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(anom.get("limitations", ""), body_style))

    # Evidence & Consistency Checks
    story.append(Paragraph("4. Explainable Verification Evidence", sec_style))
    ev_rows = [["Source", "Status", "Finding"]]
    for ev in case_data.get("evidence", []):
        ev_rows.append([ev.get("source", ""), ev.get("status", ""), Paragraph(ev.get("detail", ""), body_style)])
    t_ev = Table(ev_rows, colWidths=[38 * mm, 24 * mm, 116 * mm])
    t_ev.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_ev)

    # Mandatory Disclaimers
    story.append(Paragraph("5. Limitations & Legal Disclaimer", sec_style))
    story.append(Paragraph(case_data.get("limitations", ""), body_style))

    doc.build(story)
    return output_path
