"""
Generate a one-page PDF session report for clinician review.

Deliberately minimalist:
  * header with the session label + dates
  * 4 summary stat tiles (dominant emotion, distress %, transitions, frame count)
  * average emotion table
  * notes (if any)
  * "experimental — not a diagnosis" footer

reportlab is the right tool: pure-Python, no system deps (no Cairo /
pango), small. Generates the PDF in memory and returns bytes.
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Mapping

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _fmt_duration(ms: int) -> str:
    total = max(0, int(ms / 1000))
    return f"{total // 60}m {total % 60}s"


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M") if dt else "—"


def render_session_pdf(session: Mapping) -> bytes:
    """Return PDF bytes for a session document."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=LETTER,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        title=f"AgileWorld session — {session.get('label', '')}",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0b1020"), spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#0b1020"), spaceBefore=12, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, textColor=colors.HexColor("#1f2748"))
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#5b6488"))

    story = []
    story.append(Paragraph("AgileWorld — session report", h1))
    story.append(Paragraph(session.get("label", "(no label)"), styles["Heading3"]))
    story.append(Paragraph(
        f"<b>Started:</b> {_fmt_dt(session.get('started_at'))} "
        f"&nbsp;&nbsp;<b>Ended:</b> {_fmt_dt(session.get('ended_at'))}",
        body,
    ))
    if session.get("client_id"):
        story.append(Paragraph(f"<b>Client ID:</b> {session['client_id']}", body))

    summary = session.get("summary") or {}
    # stat tiles in a 4-col table
    stat_data = [[
        Paragraph("<b>Dominant emotion</b><br/>" + str(summary.get("dominant_emotion") or "—"), body),
        Paragraph(f"<b>Distress fraction</b><br/>{int(round((summary.get('distress_pct') or 0) * 100))}%", body),
        Paragraph(f"<b>Emotion transitions</b><br/>{summary.get('emotion_transitions', 0)}", body),
        Paragraph(
            f"<b>Frames captured</b><br/>{summary.get('frame_count', 0)} "
            f"({int(round((summary.get('face_detected_pct') or 0) * 100))}% with face)",
            body,
        ),
    ]]
    tile_table = Table(stat_data, colWidths=[1.55 * inch] * 4)
    tile_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1f2748")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1f2748")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f5fb")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(Spacer(1, 8))
    story.append(tile_table)

    # average per emotion
    means = (summary.get("emotion_means") or {})
    if means:
        story.append(Paragraph("Average emotion across session", h2))
        rows = [["Emotion", "Average"]] + [
            [k, f"{int(round(v * 100))}%"]
            for k, v in sorted(means.items(), key=lambda kv: -kv[1])
        ]
        em_table = Table(rows, colWidths=[1.6 * inch, 1.2 * inch])
        em_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b1020")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#cdd3e6")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1f2748")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5fb")]),
        ]))
        story.append(em_table)

    if session.get("notes"):
        story.append(Paragraph("Notes", h2))
        story.append(Paragraph(session["notes"].replace("\n", "<br/>"), body))

    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "Experimental decision-support tool — facial-emotion observation only. "
        "Not a medical device. Not a diagnosis. Use alongside, never instead of, "
        "clinical judgement.",
        small,
    ))
    story.append(Paragraph(
        f"Generated by AgileWorld · {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        small,
    ))

    doc.build(story)
    return buf.getvalue()
