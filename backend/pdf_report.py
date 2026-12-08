"""ReportLab PDF generator for TangiCare-IoT health assessment reports."""
from __future__ import annotations

import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


class DashboardButton(Flowable):
    """Clickable button inside the PDF that opens the TangiCare dashboard."""

    def __init__(self, url: str, label: str = "Open Patient Data in TangiCare Dashboard", width: float = 170 * mm, height: float = 13 * mm):
        super().__init__()
        self.url = url
        self.label = label
        self.width = width
        self.height = height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(colors.HexColor("#0f766e"))
        c.setStrokeColor(colors.HexColor("#0d9488"))
        c.roundRect(0, 0, self.width, self.height, 4 * mm, stroke=1, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(self.width / 2.0, 4.3 * mm, f"{self.label}  >>")
        c.linkURL(self.url, (0, 0, self.width, self.height), relative=0)
        c.restoreState()


LEVEL_COLORS = {
    "NORMAL": colors.HexColor("#15803d"),
    "CAUTION": colors.HexColor("#b45309"),
    "WARNING": colors.HexColor("#c2410c"),
    "CRITICAL": colors.HexColor("#b91c1c"),
    "POOR": colors.HexColor("#6b21a8"),
}


def build_report_pdf(report: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"TangiCare Report {report.get('report_uid', '')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TCTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=2
    )
    sub_style = ParagraphStyle(
        "TCSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    h2_style = ParagraphStyle(
        "TCH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0f766e"), spaceBefore=8, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "TCBody", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#1e293b")
    )
    small_style = ParagraphStyle(
        "TCSmall", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#64748b")
    )

    level = str(report.get("risk_level", "NORMAL")).upper()
    lv_color = LEVEL_COLORS.get(level, colors.HexColor("#334155"))

    elements = []
    elements.append(Paragraph("TangiCare-IoT Health Assessment Report", title_style))
    elements.append(
        Paragraph(
            f"Report ID: <b>{report.get('report_uid', '-')}</b> &nbsp;|&nbsp; "
            f"Recorded: <b>{report.get('created_at', '-')}</b> &nbsp;|&nbsp; "
            f"Status: <font color='{lv_color.hexval()}'><b>{level}</b></font>",
            sub_style,
        )
    )

    # 1. Patient & Contact Info
    elements.append(Paragraph("Patient & Emergency Contact", h2_style))
    patient_rows = [
        ["Patient Name", str(report.get("patient_name", "-")), "Patient Code", str(report.get("patient_code", "P1"))],
        ["Patient Phone Number", str(report.get("patient_phone") or "Not provided"), "Risk Level / Points", f"{level} ({report.get('risk_points', 0)} pts)"],
        ["Relative Name", str(report.get("relative_name") or "-"), "Relative Phone", str(report.get("relative_phone") or "-")],
    ]
    pt_table = Table(patient_rows, colWidths=[38 * mm, 52 * mm, 36 * mm, 48 * mm])
    pt_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(pt_table)

    # 2. Vitals & ML Analysis
    elements.append(Paragraph("Measured Vitals & Machine Learning ECG Analysis", h2_style))
    vitals_rows = [
        ["Metric", "Measured Value", "Reference / Interpretation"],
        ["Heart Rate (BPM)", f"{float(report.get('bpm', 72)):.0f} bpm", "Normal resting: 60 - 100 bpm"],
        ["Blood Oxygen (SpO2)", f"{float(report.get('spo2', 97)):.0f} %", "Normal: 95 - 100%"],
        ["Body Temperature", f"{float(report.get('body_temp', 36.7)):.1f} °C", "Normal: 36.1 - 37.5 °C"],
        ["Room Climate", f"{float(report.get('room_temp', 28.0)):.1f} °C / {float(report.get('humidity', 60)):.0f}% RH", "Ambient sensor (BME280)"],
        ["HRV (RMSSD)", f"{float(report.get('hrv_rmssd', 0)):.1f} ms", "Beat-to-beat variability"],
        [
            "ML ECG Classification",
            f"Class {report.get('ml_class', 'N')} ({float(report.get('ml_confidence', 0)):.1f}% conf.)",
            str(report.get("ml_class_name", "Normal Sinus Beat")),
        ],
    ]
    vt_table = Table(vitals_rows, colWidths=[44 * mm, 46 * mm, 84 * mm])
    vt_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(vt_table)

    # 3. AI Feedback
    elements.append(Paragraph("AI Assistant Feedback & Care Plan", h2_style))
    ai_text = str(report.get("ai_feedback") or "Readings recorded. Monitor regularly and stay hydrated.").replace("\n", "<br/>")
    elements.append(Paragraph(ai_text, body_style))

    # 4. Doctor & Nearest Hospital Recommendation
    doc_sum = str(report.get("doctor_summary") or "").strip()
    hosp_sum = str(report.get("hospital_summary") or "").strip()
    if doc_sum or hosp_sum:
        elements.append(Paragraph("Recommended On-Duty Doctor & Nearest Hospital", h2_style))
        if hosp_sum:
            elements.append(Paragraph(f"<b>Nearest Hospital:</b> {hosp_sum}", body_style))
        if doc_sum:
            elements.append(Paragraph(f"<b>On-Duty Doctor Now:</b> {doc_sum}", body_style))

    elements.append(Spacer(1, 10 * mm))

    # 5. Clickable Dashboard Button & Link
    dash_url = str(report.get("dashboard_url") or "http://localhost:8000/?view=dashboard")
    elements.append(DashboardButton(dash_url, label="Open Patient Live & Historical Data in Dashboard"))
    elements.append(Spacer(1, 3 * mm))
    elements.append(
        Paragraph(
            f"Dashboard Link: <link href='{dash_url}' color='#0f766e'><u>{dash_url}</u></link>",
            small_style,
        )
    )
    elements.append(Spacer(1, 6 * mm))
    elements.append(
        Paragraph(
            "Disclaimer: TangiCare-IoT is an educational HCI & ML prototype trained on the MIT-BIH Arrhythmia dataset (GitHub). "
            "It is NOT a certified medical device and does not replace professional medical diagnosis or emergency services.",
            small_style,
        )
    )

    doc.build(elements)
    return buf.getvalue()
