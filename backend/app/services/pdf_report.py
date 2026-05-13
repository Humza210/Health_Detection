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

    # Risk-language scan (C-SSRS aligned). Only included when the transcript
    # exists and the scanner found at least one hit — silent otherwise.
    transcript = session.get("transcript") or {}
    risk = transcript.get("risk") or {}
    risk_hits = risk.get("hits") or []
    if risk_hits:
        overall_label = (risk.get("overall_label") or "none").upper()
        story.append(Paragraph(f"Risk-language scan — {overall_label}", h2))
        story.append(Paragraph(
            "C-SSRS-aligned phrase scan over the session transcript. "
            "Decision-support only; clinician judgement remains the source "
            "of truth. Each row shows the matched phrase and surrounding "
            "context.",
            small,
        ))
        sev_label = {4: "IMMINENT", 3: "ACTIVE", 2: "PASSIVE", 1: "RISK"}
        sorted_hits = sorted(
            risk_hits, key=lambda h: (-int(h.get("severity", 0)), int(h.get("start", 0)))
        )
        rows = [["Severity", "Category", "Phrase", "Context"]]
        for h in sorted_hits[:25]:
            rows.append([
                sev_label.get(int(h.get("severity", 0)), str(h.get("severity", 0))),
                str(h.get("category", "")),
                f"“{h.get('phrase', '')}”",
                str(h.get("context", "")),
            ])
        risk_table = Table(rows, colWidths=[0.8 * inch, 1.1 * inch, 1.3 * inch, 3.0 * inch])
        risk_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b1020")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#cdd3e6")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1f2748")),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5fb")]),
        ]))
        story.append(risk_table)
        if len(sorted_hits) > 25:
            story.append(Paragraph(
                f"Truncated — {len(sorted_hits) - 25} additional hits not shown.",
                small,
            ))

    if session.get("notes"):
        story.append(Paragraph("Notes", h2))
        story.append(Paragraph(session["notes"].replace("\n", "<br/>"), body))

    # Clinical note (SOAP). Prefer the therapist-edited final; fall back to
    # the latest AI draft. Skip the section entirely if neither exists.
    note_text = (session.get("note_final") or session.get("note_draft") or "").strip()
    if note_text:
        is_final = bool(session.get("note_final"))
        heading = "Clinical note (SOAP)" if is_final else "Clinical note (SOAP) — AI draft, unsigned"
        story.append(Paragraph(heading, h2))
        for block in _render_soap(note_text, body):
            story.append(block)
        if not is_final:
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                "This note has not been reviewed or signed by the clinician.",
                small,
            ))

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


_SOAP_HEADINGS = {"subjective", "objective", "assessment", "plan"}


def _render_soap(text: str, body_style):
    """Yield reportlab Flowables for the SOAP note.

    Lines that exactly match one of the four section names are rendered as
    bold sub-headings; everything else flows as normal body paragraphs with
    blank lines preserved.
    """
    lines = text.splitlines()
    current_block: list[str] = []
    current_is_heading = False
    out = []

    def _flush():
        if not current_block:
            return
        chunk = "<br/>".join(current_block).strip()
        if not chunk:
            return
        if current_is_heading:
            out.append(Paragraph(f"<b>{chunk}</b>", body_style))
        else:
            out.append(Paragraph(chunk, body_style))
        out.append(Spacer(1, 2))

    for raw in lines:
        line = raw.strip()
        if line.lower() in _SOAP_HEADINGS:
            _flush()
            current_block = [line]
            current_is_heading = True
            _flush()
            current_block = []
            current_is_heading = False
            continue
        if current_block and not line:
            _flush()
            current_block = []
            continue
        current_block.append(line)
    _flush()
    return out
