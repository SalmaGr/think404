"""Rapport ESG d'une page (PDF) à partir des résultats d'évaluation et de la simulation."""
from __future__ import annotations

from datetime import date

from fpdf import FPDF


def _t(s) -> str:  # police intégrée = latin-1
    return str(s).replace("₂", "2").replace("≈", "~").replace("–", "-").replace("’", "'") \
        .encode("latin-1", "replace").decode("latin-1")


def esg_pdf(org: str, period: str, kpis: dict, table: list[tuple], notes: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _t("Rapport d'empreinte IA - Think 404"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, _t(f"{org} - période : {period} - généré le {date.today():%d/%m/%Y}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _t("Indicateurs clés"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for k, v in kpis.items():
        pdf.cell(0, 7, _t(f"- {k} : {v}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _t("Comparaison des stratégies"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 10)
    widths = [62, 32, 32, 32, 30]
    for w, h in zip(widths, table[0]):
        pdf.cell(w, 7, _t(h), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    for row in table[1:]:
        for w, v in zip(widths, row):
            pdf.cell(w, 7, _t(v), border=1)
        pdf.ln()
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _t("Méthode et limites"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for n in notes:
        pdf.multi_cell(0, 5, _t(f"- {n}"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
