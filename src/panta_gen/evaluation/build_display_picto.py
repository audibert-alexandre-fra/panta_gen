""" Code build by claude to display the results of the evaluation """

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm


def make_image_keep_ratio(path, max_width=12*cm, max_height=8*cm):
    img = Image(path)
    ratio = img.imageWidth / img.imageHeight

    # Ajuster largeur max
    if img.imageWidth > max_width:
        img.drawWidth = max_width
        img.drawHeight = max_width / ratio

    # Ajuster hauteur max
    if img.drawHeight > max_height:
        img.drawHeight = max_height
        img.drawWidth = max_height * ratio

    return img


def create_pdf_vertical_images(data, output_pdf="rapport.pdf", examples_per_page=3):
    print(data, "===========")
    doc = SimpleDocTemplate(output_pdf)
    elements = []

    styles = getSampleStyleSheet()
    normal = styles["Normal"]
    heading = styles["Heading3"]

    for idx, item in enumerate(data, 1):
        text = item.get("text", "")
        pred_path = item.get("pred", "")
        gt_path = item.get("ground_true", "")
        metrics = item.get("score", {})

        # ----- Titre -----
        elements.append(Paragraph(f"Exemple {idx}", heading))
        elements.append(Spacer(1, 0.3 * cm))

        # ----- Texte -----
        elements.append(Paragraph(f"<b>Texte :</b> {text}", normal))
        elements.append(Spacer(1, 0.5 * cm))

        # ----- Image prédiction -----
        elements.append(Paragraph("<b>Prédiction :</b>", normal))
        elements.append(
            make_image_keep_ratio(pred_path) if pred_path else Paragraph("(aucune)", normal)
        )
        elements.append(Spacer(1, 0.3 * cm))

        # ----- Image ground truth -----
        elements.append(Paragraph("<b>Ground Truth :</b>", normal))
        elements.append(
            make_image_keep_ratio(gt_path) if gt_path else Paragraph("(aucune)", normal)
        )
        elements.append(Spacer(1, 0.5 * cm))

        # ----- Métriques -----
        if metrics:
            metrics_text = "<b>Métriques :</b> " + ", ".join(
                f"{k}: {v:.4f}" for k, v in metrics.items()
            )
            elements.append(Paragraph(metrics_text, normal))
            elements.append(Spacer(1, 1 * cm))

        # ----- Saut de page tous les N exemples -----
        if idx % examples_per_page == 0:
            elements.append(PageBreak())

    doc.build(elements)