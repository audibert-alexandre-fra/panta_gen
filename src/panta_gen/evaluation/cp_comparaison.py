""" Code build by claude to display the results of the evaluation """
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
    Table,
    TableStyle,
)
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib import colors


def make_image_keep_ratio(path, max_width=8 * cm, max_height=6 * cm):
    img = Image(path)
    ratio = img.imageWidth / img.imageHeight

    if img.imageWidth > max_width:
        img.drawWidth = max_width
        img.drawHeight = max_width / ratio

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
    small =  ParagraphStyle(
        "SmallCustom",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
    )

    for idx, item in enumerate(data, 1):
        text = item.get("text", "")

        # Supporte une liste de prédictions OU une seule chaîne (rétrocompatibilité)
        preds = item.get("preds", None)
        if preds is None:
            single_pred = item.get("pred", "")
            preds = [single_pred] if single_pred else []

        gt_path = item.get("ground_true", None)  # None si absente
        metrics = item.get("score", {})

        # ----- Titre -----
        elements.append(Paragraph(f"Exemple {idx}", heading))
        elements.append(Spacer(1, 0.3 * cm))

        # ----- Texte -----
        elements.append(Paragraph(f"<b>Texte :</b> {text}", normal))
        elements.append(Spacer(1, 0.5 * cm))

        # ----- Prédictions en grille -----
        elements.append(Paragraph("<b>Propositions :</b>", normal))
        elements.append(Spacer(1, 0.3 * cm))

        if preds:
            COLS = 3
            cell_width = 5 * cm
            cell_height = 5 * cm

            rows = []
            label_row = []
            image_row = []

            for i, pred_path in enumerate(preds):
                label_row.append(Paragraph(f"<b>Proposition {i + 1}</b>", small))
                try:
                    img = make_image_keep_ratio(pred_path, max_width=cell_width, max_height=cell_height)
                    image_row.append(img)
                except Exception:
                    image_row.append(Paragraph("[Image manquante]", small))

                if (i + 1) % COLS == 0:
                    rows.append(label_row)
                    rows.append(image_row)
                    label_row = []
                    image_row = []

            # Dernière ligne incomplète
            if label_row:
                while len(label_row) < COLS:
                    label_row.append("")
                    image_row.append("")
                rows.append(label_row)
                rows.append(image_row)

            table = Table(rows, colWidths=[cell_width + 0.5 * cm] * COLS)
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]))
            elements.append(table)
            elements.append(Spacer(1, 0.5 * cm))

        # ----- Ground Truth (optionnelle) -----
        if gt_path:
            elements.append(Paragraph("<b>Ground Truth :</b>", normal))
            try:
                img_gt = make_image_keep_ratio(gt_path)
                elements.append(img_gt)
            except Exception:
                elements.append(Paragraph("[Image manquante]", normal))
            elements.append(Spacer(1, 0.5 * cm))

        # ----- Métriques (optionnelles) -----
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