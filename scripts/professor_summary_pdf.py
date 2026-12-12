"""PROFESSOR_SUMMARY.md as a one-page, printable PDF (letter).

The text mirrors PROFESSOR_SUMMARY.md; edit both together. Needs reportlab,
which is not a project dependency: run it from a separate environment, e.g.

    python3 -m venv /tmp/pdfenv && /tmp/pdfenv/bin/pip install reportlab
    /tmp/pdfenv/bin/python scripts/professor_summary_pdf.py --size 8.8

(``--fonts``: a directory with the DejaVu Sans fonts, by default matplotlib's
in the project environment; ``--size``: the body type size, the largest that
keeps one page).
"""

import argparse
from pathlib import Path

FONTS = Path(".venv/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")


def build(fonts, out, size) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        ListFlowable,
        ListItem,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    FONTS, OUT, SIZE = Path(fonts), str(out), float(size)
    for name, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                    ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

    INK, ACCENT, RULE, FILL = (colors.HexColor(c) for c in ("#1a1a1a", "#1f3a5f", "#c9d3df",
                                                            "#eef2f7"))
    body = ParagraphStyle("body", fontName="DV", fontSize=SIZE, leading=SIZE * 1.3, textColor=INK,
                          alignment=TA_LEFT, spaceAfter=3)
    title = ParagraphStyle("title", parent=body, fontName="DV-B", fontSize=14.5, leading=18,
                           textColor=ACCENT, spaceAfter=1)
    sub = ParagraphStyle("sub", parent=body, fontSize=9, textColor=colors.HexColor("#555555"),
                         spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=SIZE + 1.3,
                        leading=(SIZE + 1.3) * 1.25, textColor=ACCENT, spaceBefore=5, spaceAfter=3)
    cell = ParagraphStyle("cell", parent=body, fontSize=SIZE - 0.3, leading=(SIZE - 0.3) * 1.22,
                          spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")


    def bullets(items):
        return ListFlowable([ListItem(Paragraph(t, body), leftIndent=12, value="•")
                             for t in items], bulletType="bullet", start="•", leftIndent=12,
                            bulletFontName="DV", bulletFontSize=8, spaceAfter=2)


    def table(rows, widths, bold_rows=()):
        data = [[Paragraph(c, cellb if r == 0 or r in bold_rows else cell) for c in row]
                for r, row in enumerate(rows)]
        t = Table(data, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), FILL),
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, ACCENT),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACCENT),
            ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ] + [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f7f9fc")) for r in bold_rows]))
        return t


    W = letter[0] - 1.5 * inch
    story = [
        Paragraph("Household-level time preferences from PSID", title),
        Paragraph("Summary, December 2026", sub),
        Paragraph("<b>Method.</b> I rebuilt Laibson, Lee, Maxted, Repetto &amp; Tobacman's "
                  "two-asset "
                  "lifecycle model in Python, audited it against their code, and trained five "
                  "neural "
                  "posterior estimators on simulated households. Each household gets its own "
                  "posterior for β (present bias), δ (discount factor) and ρ (risk aversion). The "
                  "method is calibrated: held-out 90% intervals contain the truth 89.8–90.5% of "
                  "the "
                  "time.", body),
        Paragraph("<b>Data.</b> 409 PSID couples, 7 biennial waves, 2011–2023. That is PSID's "
                  "limit, "
                  "since card debt is recorded separately only from 2011.", body),
        Paragraph("1. Population: more precise than the benchmark, from 14× fewer households", h2),
        table([["", "β", "δ", "ρ"],
               ["Ours: 409 PSID couples", "0.428 (0.035)", "0.9926 (0.0012)", "1.75 (0.144)"],
               ["Laibson et al.: 5,710 SCF households", "0.531 (0.054)", "0.9891 (0.0022)",
                "1.94 (0.219)"],
               ["Their se ÷ ours", "1.55", "1.81", "1.52"],
               ["Gap, ours − theirs, in combined se", "−1.6", "+1.4", "−0.7"]],
              [W * 0.43, W * 0.19, W * 0.19, W * 0.19], bold_rows=(3,)),
        Spacer(1, 4),
        bullets([
            "<b>What the standard errors count.</b> Both sides count sampling and simulation "
            "error, "
            "and ours also counts the spread between training runs. Neither counts the first stage "
            "(income process, demographics, credit limits).",
            "<b>Against their reported se</b> (0.114 / 0.0051 / 0.435), which adds the first "
            "stage, "
            "our estimate is within their error (|z| ≤ 0.87).",
            "<b>Without our training spread,</b> which their method does not have, ours are "
            "2.0–2.4× smaller. Three training runs give β 0.403–0.446."]),
        Paragraph("2. Individual households: informative, but not decisive at 7 waves", h2),
        Paragraph("One couple's 90% interval for β is about as wide as the spread across couples "
                  "(0.97×), so only 23% of couple pairs can be ordered on β. Yet couples do "
                  "differ: "
                  "their estimates spread 1.4–2.0× more than those of simulated households that "
                  "share one θ.", body),
        Paragraph("3. Longer panels would sharpen estimates (simulated households)", h2),
        table([["", "7 biennial waves (PSID)", "20 biennial waves"],
               ["Information per household", "1×", "2.2–2.4×"],
               ["β: share of prior variance removed", "0.53", "0.73"],
               ["Household pairs ordered on β", "29%", "47%"]],
              [W * 0.43, W * 0.285, W * 0.285]),
        Spacer(1, 4),
        Paragraph("Over the same span of years, annual waves carry about twice the information on "
                  "β "
                  "(an upper bound).", body),
        Paragraph("4. A limit: the parameters trade off", h2),
        Paragraph("Different combinations of β, δ and ρ produce almost the same saving and "
                  "borrowing, so the data pin down a combination of the three better than each "
                  "one. Across 300 simulated households:", body),
        bullets([
            "<b>Holding the third fixed, every pair trades off</b> (median partial correlations "
            "at 20 annual waves: β–ρ −0.95, β–δ −0.86, δ–ρ −0.83). β and δ both discount the "
            "future; β and ρ push card borrowing in opposite directions (present bias up, the "
            "precautionary motive down).",
            "<b>More data narrow mostly across the trade-off:</b> from 7 biennial to 20 annual "
            "waves, 61% in the best-identified direction against 17% along the trade-off.",
            "<b>Laibson et al. call β and δ \u201cpartial substitutes\u201d</b> (their §6.1), and "
            "their Table E1 shows β falling from 0.75 to 0.32 as ρ is fixed from 0.5 to 3. New "
            "here: the trade-offs measured household by household, β–ρ as the strongest (−0.95, "
            "against −0.21 in their estimate), and how little longer panels narrow them."]),
        Paragraph("5. Main caveat", h2),
        bullets([
            "<b>The measurement-error model decides where population β lies:</b> 0.43 under ours, "
            "against 0.13–0.19 under PSID-level or literature-based noise, a shift of 7–9 standard "
            "errors.",
            "Both estimates assume one θ for everyone, although couples differ. Laibson et al.'s "
            "model fails its overidentification test (p = 7×10<super>−15</super>)."]),
        Spacer(1, 3),
        Paragraph("<b>Bottom line.</b> The method is calibrated, and from 409 couples its "
                  "population "
                  "standard errors are 1.5–1.8× smaller than the benchmark's. Its household-level "
                  "precision keeps growing with panel length, within the limit set by the "
                  "parameter "
                  "trade-offs. The main open question is PSID's measurement error.", body),
    ]

    doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.55 * inch, bottomMargin=0.55 * inch,
                            title="Household-level time preferences from PSID: summary",
                            author="", subject="Summary, December 2026")
    doc.build(story)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fonts", type=Path, default=FONTS)
    ap.add_argument("--out", type=Path, default=Path("PROFESSOR_SUMMARY.pdf"))
    ap.add_argument("--size", type=float, default=8.8)
    args = ap.parse_args(argv)
    build(args.fonts, args.out, args.size)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
