""" PDF of the ranking sentences with the 6 systems: one page per sentence (the sentence then one row per system:
name on the left, pictogram strip on the right), sized so that the 6 systems always fit on one A4 page.

Usage (from src/panta_gen/evaluation/):
    python build_pdf_ranking_6_systems.py ../../../ranking_complet_6_systems.json --output_pdf ../../../ranking_6_systemes.pdf
    add --anonymous to show only "Système N" (no system name)
"""
import argparse
import json
import os
import tempfile

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from panta_gen.evaluation.build_pdf_final_ranking import EMBED_HEIGHT_PX, JPEG_QUALITY, make_image_keep_ratio
from panta_gen.processor.image_processor import save_concatenated_image

SYSTEM_NAMES = {1: "Humain", 2: "Propicto", 3: "RAPS", 4: "LLM cooling", 5: "LLM open", 6: "GRPO"}
LABEL_WIDTH = 3.2 * cm
STRIP_WIDTH = 14.8 * cm
STRIP_HEIGHT = 3.0 * cm  # 6 x (3.0 + paddings) + sentence < 26.7 cm of usable height


def strip_image(picto_ids, tmp_path_raw, tmp_path_jpg, path_to_picto):
    save_concatenated_image(path_list=[str(p) for p in picto_ids], path_to_save=tmp_path_raw, path_to_picto=path_to_picto)
    with PILImage.open(tmp_path_raw) as strip:
        if strip.height > EMBED_HEIGHT_PX:
            ratio = EMBED_HEIGHT_PX / strip.height
            strip = strip.resize((round(strip.width * ratio), EMBED_HEIGHT_PX), PILImage.LANCZOS)
        strip.convert("RGB").save(tmp_path_jpg, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return make_image_keep_ratio(tmp_path_jpg, max_width=STRIP_WIDTH, max_height=STRIP_HEIGHT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path")
    parser.add_argument("--output_pdf", default="ranking_6_systemes.pdf")
    parser.add_argument("--path_to_picto", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "arasaac.zip"))
    parser.add_argument("--anonymous", action="store_true")
    args = parser.parse_args()

    data = json.load(open(args.json_path, encoding="utf-8"))
    doc = SimpleDocTemplate(args.output_pdf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.2 * cm, bottomMargin=1.2 * cm)
    styles = getSampleStyleSheet()
    heading = ParagraphStyle("H", parent=styles["Heading3"], spaceBefore=0, spaceAfter=0.15 * cm)
    sentence_style = ParagraphStyle("Sentence", parent=styles["Normal"], fontSize=13, leading=16, spaceAfter=0.3 * cm)
    label_style = ParagraphStyle("Label", parent=styles["Normal"], fontSize=10, leading=12, textColor=colors.HexColor("#2c3e50"))

    elements = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, item in enumerate(data, start=1):
            elements.append(Paragraph(f"Exemple {idx}", heading))
            elements.append(Paragraph(item["sentence"], sentence_style))
            rows = []
            for t in sorted(item["translations"], key=lambda t: t["system_id"]):
                sid = t["system_id"]
                label = f"<b>Système {sid}</b>" + ("" if args.anonymous else f"<br/>{SYSTEM_NAMES[sid]}")
                if t["picto_translation"]:
                    cell = strip_image(t["picto_translation"], f"{tmpdir}/{idx}_{sid}.png", f"{tmpdir}/{idx}_{sid}.jpg", args.path_to_picto)
                else:
                    cell = Paragraph("(vide)", styles["Normal"])
                rows.append([Paragraph(label, label_style), cell])
            table = Table(rows, colWidths=[LABEL_WIDTH, STRIP_WIDTH])
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (1, -1), "LEFT"),
                ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#cccccc")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            elements.append(table)
            if idx < len(data):
                elements.append(PageBreak())
        doc.build(elements)
    print(f"PDF généré : {args.output_pdf}")


if __name__ == "__main__":
    main()
