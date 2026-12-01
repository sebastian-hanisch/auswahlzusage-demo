"""PDF der Primäransicht (ein Lauf von Rinott), mit fpdf2 und den Kernschriften. Zeichen außerhalb von Latin-1 werden ersetzt."""

from fpdf import FPDF

from asz_format import ganz, kurz, zahl

ERSATZ = {"δ": "delta", "σ": "sigma", "α": "alpha", "–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'",
          "€": "EUR", "≤": "<=", "≥": ">=", "→": "->", "…": "...", "⌈": "ceil(", "⌉": ")", "·": "*", "−": "-", "χ": "chi"}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def erstelle_pdf(titel: str, einstellungen: list[tuple[str, str]], lauf, zusatz: list[str]) -> bytes:
    """lauf: asz_evaluation.Lauf; zusatz: weitere Sätze (zum Beispiel die exakte Zusage)."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for name, wert in einstellungen:
        pdf.cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    e = lauf.ergebnis
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, latin1(f"Ein Lauf: gewählt {lauf.namen[lauf.wahl]}, {ganz(e.laeufe[0])} Läufe, Rinotts h = {zahl(e.h, 4)}"),
             new_x="LMARGIN", new_y="NEXT")
    breiten = (30, 28, 30, 26, 26, 32)
    kopf = ("Variante", "Kosten wahr" if lauf.lkw else "Wert wahr", "Mittel Stufe 1", "S^2", "N", "Gesamtmittel")
    pdf.set_font("Helvetica", "B", 9)
    for b, t in zip(breiten, kopf):
        pdf.cell(b, 6, latin1(t), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    wahr, m1, gm = lauf.anzeige(lauf.wahr), lauf.anzeige(e.mittel1[0]), lauf.anzeige(e.mittel[0])
    for i, name in enumerate(lauf.namen):
        marke = " (gewählt)" if i == lauf.wahl else ""
        werte = (name + marke, zahl(wahr[i]), zahl(m1[i]), zahl(e.s2[0, i]), ganz(e.N[0, i]), zahl(gm[i]))
        for b, t in zip(breiten, werte):
            pdf.cell(b, 5.5, latin1(t), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, latin1(f"Zugesagt wird (für je Variante unabhängige, normale Läufe) bei delta = {kurz(lauf.delta)}: die PCS, wenn die beste "
                                  "mindestens delta vorn liegt, und die PGS in jeder Lage; beide mindestens 95 %. Ein einzelner Lauf belegt nichts davon."))
    for satz in zusatz:
        pdf.ln(1)
        pdf.multi_cell(0, 5.5, latin1(satz), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
