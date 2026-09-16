"""Build a PDF report from final_ranking_extended.json.

For each entry, one page is generated keeping the systems in their original
order: the source sentence on top, then one line per system showing its
pictogram sequence as a strip of images.
"""

import json
import os
import tempfile

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

from panta_gen.processor.image_processor import save_concatenated_image

# Pictos are rendered on the page at a small height (see make_image_keep_ratio's
# max_height); downsampling the concatenated strip to this pixel height and
# re-encoding as JPEG before embedding keeps the PDF file size manageable —
# flat-color pictograms show no visible artifacts at this quality/size.
EMBED_HEIGHT_PX = 140
JPEG_QUALITY = 85


def make_image_keep_ratio(path, max_width=17 * cm, max_height=3 * cm):
    img = Image(path)
    ratio = img.imageWidth / img.imageHeight

    if img.imageWidth > max_width:
        img.drawWidth = max_width
        img.drawHeight = max_width / ratio

    if img.drawHeight > max_height:
        img.drawHeight = max_height
        img.drawWidth = max_height * ratio

    return img


def create_pdf_final_ranking(
    json_path: str,
    output_pdf: str = "final_ranking_extended.pdf",
    path_to_picto: str | None = None,
):
    """Generate one page per sentence, systems kept in their original order.

    Args:
        json_path (str): path to final_ranking_extended.json
        output_pdf (str): path of the PDF to write
        path_to_picto (str | None): folder or .zip containing the ARASAAC
            pictograms. Defaults to `arasaac.zip` at the repo root.
    """
    if path_to_picto is None:
        path_to_picto = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "arasaac.zip"
        )

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    heading = styles["Heading3"]
    sentence_style = ParagraphStyle(
        "Sentence",
        parent=styles["Normal"],
        fontSize=13,
        leading=17,
        spaceAfter=0.5 * cm,
    )
    label_style = ParagraphStyle(
        "SystemLabel",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#2c3e50"),
        spaceBefore=0.3 * cm,
        spaceAfter=0.1 * cm,
    )

    elements = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, item in enumerate(data, start=1):
            sentence = item.get("sentence", "")

            elements.append(Paragraph(f"Exemple {idx}", heading))
            elements.append(Paragraph(sentence, sentence_style))

            for translation in item.get("translations", []):
                system_id = translation.get("system_id")
                picto_ids = translation.get("picto_translation", [])

                elements.append(Paragraph(f"<b>Système {system_id} :</b>", label_style))

                if picto_ids:
                    raw_path = os.path.join(tmpdir, f"{idx}_system{system_id}_raw.png")
                    img_path = os.path.join(tmpdir, f"{idx}_system{system_id}.jpg")
                    try:
                        save_concatenated_image(
                            path_list=[str(pid) for pid in picto_ids],
                            path_to_save=raw_path,
                            path_to_picto=path_to_picto,
                        )
                        with PILImage.open(raw_path) as strip:
                            if strip.height > EMBED_HEIGHT_PX:
                                ratio = EMBED_HEIGHT_PX / strip.height
                                strip = strip.resize(
                                    (round(strip.width * ratio), EMBED_HEIGHT_PX),
                                    PILImage.LANCZOS,
                                )
                            strip.convert("RGB").save(
                                img_path, format="JPEG", quality=JPEG_QUALITY, optimize=True
                            )
                        elements.append(make_image_keep_ratio(img_path))
                    except Exception as e:
                        elements.append(Paragraph(f"[Image manquante : {e}]", styles["Normal"]))
                else:
                    elements.append(Paragraph("(vide)", styles["Normal"]))

            if idx < len(data):
                elements.append(PageBreak())

        doc.build(elements)

    print(f"PDF généré : {output_pdf}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", type=str, nargs="?", default="final_ranking_extended.json")
    parser.add_argument("--output_pdf", type=str, default="final_ranking_extended.pdf")
    parser.add_argument("--path_to_picto", type=str, default=None)
    args = parser.parse_args()

    create_pdf_final_ranking(
        json_path=args.json_path,
        output_pdf=args.output_pdf,
        path_to_picto=args.path_to_picto,
    )
