"""Verdikte der App als reine Funktionen aus gerechneten Werten: Rückgabe (Art, Text); die App ruft st.<Art>(Text).

Jeder erreichbare Ausgang hat einen eigenen Zweig (auch „kein Unterschied“, „nicht zugesagt“, „bis zur Grenze nicht erreicht“)."""

import math

from asz_constants import ZIEL
from asz_format import anteil, faktor, ganz, kurz, zahl

TOL_PGS = 5e-4          # Quadraturfehler und Anzeige
SCHWELLE_GLEICH = 1.1   # Faktoren bis hier gelten als „etwa gleich“
SCHWELLE_UNTEN = 0.9


def untere_marke(M: int, ziel: float = ZIEL) -> float:
    """95-%-Marke minus drei Standardfehler eines Anteils aus M Wiederholungen."""
    return ziel - 3.0 * math.sqrt(ziel * (1.0 - ziel) / M)


# --- Primäransicht --------------------------------------------------------------------------------------------------------------------------
def verdict_lauf(wahl_name: str, ist_beste: bool, ist_gut: bool, abstand_text: str, delta_text: str, erste_name: str) -> tuple[str, str]:
    """Ein einzelner Lauf: was gewählt wurde. Sagt ausdrücklich nichts über die 95 %."""
    wechsel = "" if erste_name == wahl_name else f" Nach der ersten Stufe lag {erste_name} vorn."
    schluss = " Ein einzelner Lauf sagt nichts über die 95 %: Die gelten für die Wahrscheinlichkeit über viele Wiederholungen."
    if ist_beste:
        return "success", f"In diesem Lauf wurde **{wahl_name}** gewählt, die beste.{wechsel}{schluss}"
    if ist_gut:
        return "info", (f"In diesem Lauf wurde **{wahl_name}** gewählt. Sie ist nicht die beste, liegt aber {abstand_text} zurück, "
                        f"also weniger als δ = {delta_text}: eine gute, nicht die richtige Wahl.{wechsel}{schluss}")
    return "warning", (f"In diesem Lauf wurde **{wahl_name}** gewählt, {abstand_text} hinter der besten, also δ = {delta_text} oder mehr: "
                       f"keine gute Wahl.{wechsel}{schluss}")


# --- Experiment 2: was die 95 % zusagen ----------------------------------------------------------------------------------------------------
def verdict_zusage(zugesagt: bool, pcs: float, pgs: float, innerhalb: int) -> tuple[str, str]:
    """Eine feste Mittelwertlage (exakt gerechnet). `innerhalb`: Zahl der übrigen Varianten weniger als δ hinter der besten."""
    if pgs < ZIEL - TOL_PGS:
        return "error", (f"Die Rechnung ergibt eine PGS von {anteil(pgs)}, unter 95 %. Das widerspricht Rinotts Zusage; "
                         "ein Fehler in der Rechnung ist nicht auszuschließen.")
    if zugesagt:
        return "success", (f"Die beste liegt mindestens δ vorn: Die **PCS ist zugesagt**, hier {anteil(pcs)}. "
                           "Niemand sonst liegt weniger als δ dahinter: PCS und PGS zählen hier dasselbe.")
    wer = "Eine weitere Variante liegt" if innerhalb == 1 else f"{innerhalb} weitere Varianten liegen"
    if pcs < ZIEL:
        return "warning", (f"{wer} weniger als δ hinter der besten: Die **PCS ist nicht zugesagt** und liegt bei {anteil(pcs)}. "
                           f"Zugesagt ist die PGS, hier {anteil(pgs)}.")
    return "info", (f"PCS {anteil(pcs)}, über 95 %, aber **nicht zugesagt**: {wer} weniger als δ hinter der besten. "
                    f"Zugesagt ist die PGS, hier {anteil(pgs)}.")


def verdict_zufall(pcs: float, se: float, pgs: float, anteil_zugesagt: float, lagen: int) -> tuple[str, str]:
    """Mittel über zufällig gezogene Mittelwertlagen (je Lage exakt gerechnet)."""
    if pgs < ZIEL - TOL_PGS:
        return "error", (f"Die Rechnung ergibt eine mittlere PGS von {anteil(pgs)}, unter 95 %. Das widerspricht Rinotts Zusage; "
                         "ein Fehler in der Rechnung ist nicht auszuschließen.")
    zugesagt_text = (f"Nur in den Lagen, in denen die beste mindestens δ vorn liegt (hier {anteil(anteil_zugesagt, 0)} der {lagen} Lagen), "
                     "ist die PCS zugesagt; über alle Lagen gemittelt ist sie es nicht.")
    unsicher = f"±{zahl(100 * se, 1)} Prozentpunkte Standardfehler"
    if pcs + 2 * se < ZIEL:
        return "warning", (f"Über {lagen} gezogene Lagen liegt die PCS im Mittel bei {anteil(pcs)} ({unsicher}), unter 95 %. {zugesagt_text} "
                           f"Zugesagt ist die PGS in jeder Lage; im Mittel liegt sie bei {anteil(pgs)}.")
    if pcs - 2 * se > ZIEL:
        return "info", (f"Über {lagen} gezogene Lagen liegt die PCS im Mittel bei {anteil(pcs)} ({unsicher}), über 95 %, aber nicht zugesagt. "
                        f"{zugesagt_text} Die PGS liegt im Mittel bei {anteil(pgs)}.")
    return "info", (f"Über {lagen} gezogene Lagen liegt die PCS im Mittel bei {anteil(pcs)} ({unsicher}), an der 95-%-Marke. {zugesagt_text} "
                    f"Die PGS liegt im Mittel bei {anteil(pgs)}.")


# --- Experiment 1: Ordnen und Messen ------------------------------------------------------------------------------------------------------
def _verhaeltnis(a, b, grenze):
    """(a/b, nur Untergrenze) oder None. a = None bedeutet „mehr als grenze“; b = None macht das Verhältnis unbestimmt."""
    if b is None:
        return None
    if a is None:
        return grenze / b, True
    return a / b, False


def _fach(v, nur_unten):
    return ("mindestens " if nur_unten else "") + f"{faktor(v)}-fach"


def verdict_ordnen(wahl, gut, wert, grenze=None) -> tuple[str, str]:
    """Nötige Läufe je Variante für richtige Wahl, gute Wahl und Wert der gewählten (None = mehr als `grenze`)."""
    if gut is None and wert is None:
        return "warning", (f"Bis {ganz(grenze)} Läufe je Variante erreicht weder die gute Wahl noch der Wert der gewählten 95 %: "
                           "Hier lässt sich nichts vergleichen.")
    if gut == 1:
        return "info", "Schon mit einem Lauf je Variante ist die gute Wahl bei 95 %; das sagt nichts über das Ordnen."
    v_wert_wahl = _verhaeltnis(wert, wahl, grenze)
    if v_wert_wahl and v_wert_wahl[0] > SCHWELLE_GLEICH:
        v, u = v_wert_wahl
        return "success", f"Auch die beste zu wählen braucht hier weniger Läufe als der genaue Wert ({_fach(v, u)})."
    v_wahl_wert = _verhaeltnis(wahl, wert, grenze)
    zusatz = ""
    if v_wahl_wert and v_wahl_wert[0] > SCHWELLE_GLEICH:
        v, u = v_wahl_wert
        zusatz = (f" Die richtige Wahl braucht {'mindestens ' if u else ''}das {faktor(v)}-Fache der Läufe, "
                  "die den Wert der gewählten auf ±δ genau machen.")
    v_wert_gut = _verhaeltnis(wert, gut, grenze)
    if v_wert_gut and v_wert_gut[0] > SCHWELLE_GLEICH:
        v, u = v_wert_gut
        if wert is not None:
            rest = " für die beste gilt das hier nicht."
        else:
            rest = f" ob auch die beste billiger ist, bleibt bis {ganz(grenze)} Läufe je Variante offen."
        return "info", (f"Eine **gute** Wahl ist {'mindestens ' if u else ''}{faktor(v)}-mal billiger als der genaue Wert;{rest}{zusatz}")
    if zusatz:
        return "info", zusatz.strip()
    if wahl is None or wert is None:
        return "warning", (f"Bis {ganz(grenze)} Läufe je Variante lässt sich nicht entscheiden, ob das Wählen oder das Messen mehr kostet.")
    return "info", "Die beste zu wählen und ihren Wert zu messen kostet hier etwa gleich viel."


# --- Experiment 3: Lkw-Abfertigung -------------------------------------------------------------------------------------------------------
def verdict_vehikel(zeilen: list[dict], abstand: float, delta: float, beste: str) -> tuple[str, str]:
    """zeilen: je Einstellung {'label', 'x' (beste gewählt), 'y' (gute Wahl), 'M'}."""
    if abstand < delta / 5:
        kopf = f"Die zwei besten Verteilungen liegen {zahl(abstand, 2)} auseinander, weit innerhalb δ = {kurz(delta)}:"
    elif abstand < delta:
        kopf = f"Die zwei besten Verteilungen liegen {zahl(abstand, 2)} auseinander, innerhalb δ = {kurz(delta)}:"
    else:
        kopf = (f"Die zwei besten Verteilungen liegen {zahl(abstand, 2)} auseinander, mindestens δ = {kurz(delta)}: "
                "Rinotts PCS-Zusage greift für normale Läufe.")
    teile_x = " und ".join(f"mit {z['label']} in **{ganz(z['x'])} von {ganz(z['M'])}** Fällen" for z in zeilen)
    teile_y = " und ".join(f"**{ganz(z['y'])} von {ganz(z['M'])}** ({z['label']})" for z in zeilen)
    text = (f"{kopf} Gewählt wurde {beste} {teile_x}; weniger als δ hinter der besten lag die Wahl in {teile_y}. "
            "Die Kosten sind schief: Beides ist hier gemessen, nicht zugesagt.")
    knapp = [z["label"] for z in zeilen if z["y"] / z["M"] < untere_marke(z["M"])]
    if knapp:
        return "warning", text + f" Mit {' und '.join(knapp)} liegt die gute Wahl in dieser Stichprobe unter der 95-%-Marke; ein Satz sagt hier nichts zu."
    return "info", text


# --- Experiment 4: Bechhofer gegen Rinott --------------------------------------------------------------------------------------------------
def verdict_herkunft(sigma_beste: float, bech_pcs: float, rinott_pcs: float, verhaeltnis: float) -> tuple[str, str]:
    """verhaeltnis: erwartete Rinott-Läufe / Bechhofer-Läufe."""
    if sigma_beste == 1:
        if min(bech_pcs, rinott_pcs) < ZIEL - TOL_PGS:
            return "error", (f"Die Annahmen gelten, trotzdem liegt eine PCS unter 95 % (Bechhofer {anteil(bech_pcs)}, Rinott {anteil(rinott_pcs)}). "
                             "Ein Fehler in der Rechnung ist nicht auszuschließen.")
        if verhaeltnis <= SCHWELLE_GLEICH:
            return "success", f"Die unbekannte Streuung kostet hier fast nichts: Rinott braucht das {zahl(verhaeltnis, 2)}-Fache der Läufe."
        return "success", f"Beide halten; ohne Kenntnis der Streuung braucht Rinott das **{zahl(verhaeltnis, 2)}-Fache**."
    if rinott_pcs < ZIEL - TOL_PGS:
        return "error", (f"Rinotts Voraussetzungen gelten noch, trotzdem liegt seine PCS bei {anteil(rinott_pcs)}. "
                         "Ein Fehler in der Rechnung ist nicht auszuschließen.")
    if bech_pcs < ZIEL:
        return "warning", (f"**Bechhofer fällt auf PCS {anteil(bech_pcs)}**, Rinott liegt bei {anteil(rinott_pcs)}. "
                           "Rinotts Voraussetzung gilt noch, Bechhofers nicht.")
    return "info", (f"Bechhofers Annahme ist verletzt; es erreicht hier trotzdem PCS {anteil(bech_pcs)}, zugesagt ist das nicht. "
                    f"Rinott liegt bei {anteil(rinott_pcs)}.")


# --- Experiment 5: ohne Indifferenzzone -----------------------------------------------------------------------------------------------------
def _gegen_passendes_kn(abstand: float, ohne: dict, passend: list[dict]) -> tuple[str, bool]:
    """Satz zum Vergleich mit einem auf δ = wahrer Abstand eingestellten KN; True: der Verzicht kostet gegen jede dieser Einstellungen merklich."""
    laeufe = " bzw. ".join(f"{ganz(z['laeufe'])} (n0 = {z['n0']})" for z in passend)
    faktoren = [ohne["laeufe"] / z["laeufe"] for z in passend]
    lo, hi = min(faktoren), max(faktoren)
    vor = "mindestens " if ohne["abbruch"] > 0 else ""
    spanne = f"{vor}{zahl(lo, 1)}" + ("" if zahl(lo, 1) == zahl(hi, 1) else f"- bis {zahl(hi, 1)}")
    kopf = f" Wer δ = {kurz(abstand, 4)} angegeben hätte, käme mit KN auf {laeufe} Läufe; "
    if lo > SCHWELLE_GLEICH:
        return kopf + f"dagegen kostet der Verzicht auf δ das {spanne}-Fache.", True
    if vor:
        return kopf + f"dagegen ist der Faktor wegen der Abbrüche nur eine Untergrenze ({spanne}-fach).", False
    if hi < SCHWELLE_UNTEN:
        return kopf + f"auch dagegen kam das Verfahren ohne δ mit weniger Läufen aus ({spanne}-fach).", False
    if lo >= SCHWELLE_UNTEN and hi <= SCHWELLE_GLEICH:
        return kopf + f"auch dagegen kostet der Verzicht fast nichts ({spanne}-fach).", False
    return kopf + f"dagegen liegt der Faktor je nach n0 zwischen {zahl(lo, 1)} und {zahl(hi, 1)}.", False


def verdict_ohne_delta(abstand: float, delta: float, kn: dict, ohne: dict, passend: list[dict] | None = None) -> tuple[str, str]:
    """kn, ohne: {'pcs', 'laeufe' (Mittel), 'abbruch' (Anteil)}; kn ist auf `delta` eingestellt. Liegt der wahre Abstand darüber, ist dieses KN
    vorsichtiger als nötig: Das Verdikt nennt dann die Basis und, wenn gerechnet, den Vergleich mit KN für δ = Abstand (`passend`: je {'n0', 'laeufe'}).
    Bei Abbrüchen ist der Faktor nur eine Untergrenze."""
    x = ohne["laeufe"] / kn["laeufe"]
    unten = ohne["abbruch"] > 0
    fak = ("mindestens " if unten else "") + zahl(x, 1)
    abbruch_text = (f"{anteil(ohne['abbruch'], 1)} der Wiederholungen brachen an der Grenze ab" if unten else "keine Wiederholung brach ab")
    if abstand >= delta - 1e-9:
        groesser = abstand > delta + 1e-9
        kn_name = f"das auf δ = {kurz(delta, 4)} eingestellte KN" if groesser else "KN"
        kopf = f"Beim Abstand {kurz(abstand, 4)} sagt auch {kn_name} die PCS zu"
        gegen = " gegen dieses KN" if groesser else ""
        if x > SCHWELLE_GLEICH:
            satz = (f"{kopf}; gegen dieses KN kostet der Verzicht auf δ das **{fak}-Fache** (Mittel; {abbruch_text})." if groesser else
                    f"{kopf}; ohne δ kostet das **{fak}-Fache** (Mittel; {abbruch_text}).")
            kind = "info"
        elif unten:
            satz = (f"{kopf}. Der Faktor{gegen} ist wegen der Abbrüche nur eine Untergrenze ({fak}); ob der Verzicht auf δ hier wenig kostet, "
                    "bleibt offen.")
            kind = "warning"
        elif x >= SCHWELLE_UNTEN:
            satz = f"{kopf}; der Verzicht auf δ kostet{gegen} fast nichts ({fak}-Fache der Läufe)."
            kind = "success"
        else:
            satz = f"{kopf}; das Verfahren ohne δ kam{gegen} mit weniger Läufen aus ({fak}-fach)."
            kind = "success"
        if groesser:
            satz += f" Für den Abstand {kurz(abstand, 4)} ist dieses KN vorsichtiger eingestellt als nötig."
            if passend:
                zusatz, teurer = _gegen_passendes_kn(abstand, ohne, passend)
                satz += zusatz
                if teurer and kind == "success":
                    kind = "info"
            else:
                satz += f" Ein auf δ = {kurz(abstand, 4)} eingestelltes KN ist hier nicht gerechnet."
        return kind, satz
    return "warning", (f"Beim Abstand {kurz(abstand, 4)} < δ = {kurz(delta, 4)} sagt das auf δ = {kurz(delta, 4)} eingestellte KN keine PCS zu "
                       f"(gemessen {anteil(kn['pcs'])}). Ohne δ: {anteil(ohne['pcs'])}, mit {fak}-fachen Läufen. Bewiesen ist das nur asymptotisch; "
                       f"{abbruch_text}.")
