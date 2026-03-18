"""
Script généré pour afficher les résultats d'évaluation :
- Suite de pictogrammes (image)
- Texte prédit
- Ground truth
- Score(s)
"""

from pathlib import Path
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
    Table,
    TableStyle,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4


def make_image_keep_ratio(path, max_width=15 * cm, max_height=5 * cm):
    """Charge une image en respectant le ratio, dans les limites max_width / max_height."""
    img = Image(str(path))
    ratio = img.imageWidth / img.imageHeight

    if img.imageWidth > max_width:
        img.drawWidth = max_width
        img.drawHeight = max_width / ratio

    if img.drawHeight > max_height:
        img.drawHeight = max_height
        img.drawWidth = max_height * ratio

    return img


def format_score(score: dict) -> str:
    """Formate le dictionnaire de scores en une chaîne lisible."""
    if not score:
        return "N/A"
    parts = []
    for k, v in score.items():
        if isinstance(v, float):
            parts.append(f"{k}: {v:.4f}")
        else:
            parts.append(f"{k}: {v}")
    return "  |  ".join(parts)


def create_pdf_picto_text_results(
    data: list[dict],
    output_pdf: str = "resultats_picto.pdf",
    examples_per_page: int = 3,
):
    """
    Génère un PDF affichant pour chaque exemple :
      - L'image de la suite de pictogrammes
      - Le texte ground truth
      - Le texte prédit
      - Le(s) score(s)

    Paramètres
    ----------
    data : list[dict]
        Liste de dictionnaires avec les clés :
          - "picto_path"       : chemin vers l'image des pictogrammes (str ou Path)
          - "text_groud_true"  : texte ground truth (str)
          - "text_pred"        : texte prédit (str)
          - "score"            : dict de métriques, ex. {"BLEU": 0.72, "ROUGE": 0.85}
    output_pdf : str
        Chemin du fichier PDF à générer.
    examples_per_page : int
        Nombre d'exemples par page avant saut de page.
    """

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    heading = styles["Heading3"]
    normal = styles["Normal"]

    label_style = ParagraphStyle(
        "Label",
        parent=normal,
        textColor=colors.HexColor("#2c3e50"),
        spaceAfter=2,
        fontSize=10,
        leading=14,
    )

    score_style = ParagraphStyle(
        "Score",
        parent=normal,
        textColor=colors.HexColor("#1a5276"),
        fontSize=10,
        leading=14,
        backColor=colors.HexColor("#eaf4fb"),
        borderPadding=(4, 6, 4, 6),
    )

    pred_style = ParagraphStyle(
        "Pred",
        parent=normal,
        textColor=colors.HexColor("#1e8449"),
        fontSize=10,
        leading=14,
    )

    gt_style = ParagraphStyle(
        "GT",
        parent=normal,
        textColor=colors.HexColor("#922b21"),
        fontSize=10,
        leading=14,
    )

    elements = []

    # ── Titre du document ──────────────────────────────────────────────────────
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=16,
        spaceAfter=0.5 * cm,
        textColor=colors.HexColor("#1a252f"),
    )
    elements.append(Paragraph("Résultats — Prédiction texte depuis pictogrammes", title_style))
    elements.append(Spacer(1, 0.5 * cm))

    for idx, item in enumerate(data, start=1):
        picto_path      = item.get("picto_path", "")
        text_ground_true = item.get("text_groud_true", "")
        text_pred       = item.get("text_pred", "")
        score           = item.get("score", {})

        # ── Titre de l'exemple ─────────────────────────────────────────────────
        elements.append(Paragraph(f"Exemple {idx}", heading))
        elements.append(Spacer(1, 0.2 * cm))

        # ── Image des pictogrammes ─────────────────────────────────────────────
        elements.append(Paragraph("<b>Suite de pictogrammes :</b>", label_style))
        if picto_path and Path(str(picto_path)).exists():
            img = make_image_keep_ratio(picto_path, max_width=15 * cm, max_height=5 * cm)
            elements.append(img)
        else:
            elements.append(Paragraph(f"[Image introuvable : {picto_path}]", normal))
        elements.append(Spacer(1, 0.4 * cm))

        # ── Ground truth & Prédiction dans un tableau côte à côte ─────────────
        gt_cell   = [
            Paragraph("<b>Ground Truth</b>", label_style),
            Paragraph(text_ground_true or "—", gt_style),
        ]
        pred_cell = [
            Paragraph("<b>Texte prédit</b>", label_style),
            Paragraph(text_pred or "—", pred_style),
        ]

        text_table = Table(
            [[gt_cell, pred_cell]],
            colWidths=[8 * cm, 8 * cm],
        )
        text_table.setStyle(
            TableStyle([
                ("VALIGN",       (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING",  (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING",   (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
                ("BOX",          (0, 0), (0, 0), 0.5, colors.HexColor("#922b21")),
                ("BOX",          (1, 0), (1, 0), 0.5, colors.HexColor("#1e8449")),
                ("BACKGROUND",   (0, 0), (0, 0), colors.HexColor("#fdfefe")),
                ("BACKGROUND",   (1, 0), (1, 0), colors.HexColor("#f9fef9")),
            ])
        )
        elements.append(text_table)
        elements.append(Spacer(1, 0.4 * cm))

        # ── Score(s) ───────────────────────────────────────────────────────────
        score_text = format_score(score)
        elements.append(
            Paragraph(f"<b>Score :</b>  {score_text}", score_style)
        )
        elements.append(Spacer(1, 0.8 * cm))

        # ── Ligne séparatrice ──────────────────────────────────────────────────
        sep = Table([[""]], colWidths=[16 * cm])
        sep.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#aab7b8")),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        elements.append(sep)
        elements.append(Spacer(1, 0.5 * cm))

        # ── Saut de page ───────────────────────────────────────────────────────
        if idx % examples_per_page == 0 and idx < len(data):
            elements.append(PageBreak())

    doc.build(elements)
    print(f"✅ PDF généré : {output_pdf}")


