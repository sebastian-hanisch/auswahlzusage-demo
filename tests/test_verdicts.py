"""Verdikte als reine Funktionen: jeder Zweig, an den Schwellen und mit jeder Zahl im Text."""

import pytest

import asz_evaluation as ev
import asz_verdikte as VD
from asz_format import anteil, faktor, ganz, kurz, zahl


# --- Formatierung ---------------------------------------------------------------------------------------------------------------------
def test_zahlen_mit_komma_und_ohne_falsche_gewissheit():
    assert zahl(0.964, 2) == "0,96" and kurz(0.5) == "0,5" and kurz(5.0) == "5" and ganz(19235) == "19 235"
    assert anteil(0.9642) == "96,4 %" and anteil(0.99999) == "über 99,9 %" and anteil(1.0) == "über 99,9 %"
    assert anteil(0.00001) == "unter 0,1 %" and anteil(0.0) == "0,0 %"
    assert faktor(1.5) == "1,5" and faktor(24.7) == "25" and faktor(9.99) == "10"


# --- ein Lauf ------------------------------------------------------------------------------------------------------------------------------
def test_verdikt_lauf_drei_ausgaenge():
    kind, text = ev.verdict_lauf("V1", True, True, "0,00", "0,5", "V1")
    assert kind == "success" and "die beste" in text and "Nach der ersten Stufe" not in text and "sagt nichts über die 95 %" in text
    kind, text = ev.verdict_lauf("V2", False, True, "0,10", "0,5", "V1")
    assert kind == "info" and "gute, nicht die richtige Wahl" in text and "lag V1 vorn" in text
    kind, text = ev.verdict_lauf("V3", False, False, "0,50", "0,5", "V3")
    assert kind == "warning" and "keine gute Wahl" in text and "0,50" in text


# --- die Zusage --------------------------------------------------------------------------------------------------------------------------------
def test_zusage_gilt():
    kind, text = ev.verdict_zusage(True, 0.964, 0.964, 0)
    assert kind == "success" and "PCS ist zugesagt" in text and "96,4 %" in text and "zählen hier dasselbe" in text


def test_zusage_gilt_nicht_und_pcs_unter_95():
    kind, text = ev.verdict_zusage(False, 0.631, 0.999, 4)
    assert kind == "warning" and "4 weitere Varianten liegen" in text and "63,1 %" in text and "99,9 %" in text and "nicht zugesagt" in text
    assert "Eine weitere Variante liegt" in ev.verdict_zusage(False, 0.7, 0.99, 1)[1]


def test_nicht_zugesagt_aber_ueber_95():
    kind, text = ev.verdict_zusage(False, 0.97, 0.998, 2)
    assert kind == "info" and "über 95 %" in text and "nicht zugesagt" in text and "97,0 %" in text
    # genau an der Marke zählt als „über“
    assert ev.verdict_zusage(False, 0.95, 0.999, 1)[0] == "info"
    assert ev.verdict_zusage(False, 0.9499999, 0.999, 1)[0] == "warning"


def test_pgs_unter_95_wird_als_fehler_gemeldet():
    assert ev.verdict_zusage(True, 0.90, 0.90, 0)[0] == "error"
    # innerhalb der Quadraturtoleranz kein Fehler
    assert ev.verdict_zusage(True, 0.9499, 0.9496, 0)[0] == "success"


@pytest.mark.parametrize("pcs,se,art,wort", [(0.88, 0.004, "warning", "unter 95 %"), (0.975, 0.004, "info", "über 95 %, aber nicht zugesagt"),
                                              (0.952, 0.004, "info", "an der 95-%-Marke")])
def test_zufaellige_lagen(pcs, se, art, wort):
    kind, text = ev.verdict_zufall(pcs, se, 0.999, 0.3, 200)
    assert kind == art and wort in text and "30 % der 200 Lagen" in text


def test_zufaellige_lagen_pgs_fehler():
    assert ev.verdict_zufall(0.9, 0.01, 0.90, 0.3, 200)[0] == "error"


# --- Ordnen und Messen -----------------------------------------------------------------------------------------------------------------
def test_ordnen_ein_lauf_genuegt():
    assert ev.verdict_ordnen(100, 1, 50)[1].startswith("Schon mit einem Lauf")


def test_ordnen_beste_billiger_als_wert():
    kind, text = ev.verdict_ordnen(47, 47, 64)
    assert kind == "success" and "1,4-fach" in text and "genaue Wert" in text
    # Schwelle 1,1: 52/47 = 1,106 > 1,1 und 51/47 = 1,085 nicht
    assert ev.verdict_ordnen(47, 47, 52)[0] == "success"
    assert ev.verdict_ordnen(47, 47, 51)[0] != "success"


def test_ordnen_gute_wahl_billiger_beste_nicht():
    kind, text = ev.verdict_ordnen(None, 5, 100, 1300)
    assert kind == "info" and "Eine **gute** Wahl ist 20-mal billiger" in text and "für die beste gilt das hier nicht" in text
    assert "mindestens das 13-Fache" in text
    kind, text = ev.verdict_ordnen(187, 20, 94)
    assert "4,7-mal billiger" in text and "das 2,0-Fache" in text


def test_ordnen_richtige_wahl_teurer():
    kind, text = ev.verdict_ordnen(187, 187, 94)
    assert kind == "info" and text.startswith("Die richtige Wahl braucht das 2,0-Fache") and "billiger" not in text


def test_ordnen_etwa_gleich():
    kind, text = ev.verdict_ordnen(100, 100, 100)
    assert kind == "info" and "etwa gleich viel" in text
    assert "etwa gleich" in ev.verdict_ordnen(105, 105, 100)[1]


def test_ordnen_mit_nicht_erreichten_groessen():
    # Wert nicht erreicht, richtige Wahl erreicht: Verhältnis nur als Untergrenze
    kind, text = ev.verdict_ordnen(100, 100, None, 1300)
    assert kind == "success" and "mindestens 13-fach" in text
    # Wert und richtige Wahl nicht erreicht, gute Wahl schon: keine Aussage zur besten
    kind, text = ev.verdict_ordnen(None, 150, None, 1300)
    assert kind == "info" and "mindestens 8,7-mal billiger" in text and "offen" in text
    kind, text = ev.verdict_ordnen(None, 1200, None, 1300)
    assert kind == "warning" and "nicht entscheiden" in text
    kind, text = ev.verdict_ordnen(None, None, None, 1300)
    assert kind == "warning" and "weder die gute Wahl noch" in text and "1 300" in text


# --- Lkw ---------------------------------------------------------------------------------------------------------------------------------
def _zeile(label, x, y, M=200):
    return {"label": label, "x": x, "y": y, "M": M}


def test_vehikel_ohne_unterschreitung():
    kind, text = ev.verdict_vehikel([_zeile("n0 = 20", 101, 200), _zeile("n0 = 320", 104, 200)], 0.111, 5.0, "(3,3,4)")
    assert kind == "info" and "weit innerhalb δ = 5" in text and "0,11" in text and "gemessen, nicht zugesagt" in text
    assert "101 von 200" in text and "104 von 200" in text and "unter der 95-%-Marke" not in text


def test_vehikel_unter_der_marke():
    # Marke bei M = 200: 0,95 − 3·sqrt(0,95·0,05/200) = 0,9038, also 180 von 200 darunter, 181 darüber
    assert VD.untere_marke(200) == pytest.approx(0.9038, abs=1e-4)
    kind, text = ev.verdict_vehikel([_zeile("n0 = 20", 90, 180)], 0.111, 5.0, "(3,3,4)")
    assert kind == "warning" and "unter der 95-%-Marke" in text
    assert ev.verdict_vehikel([_zeile("n0 = 20", 90, 181)], 0.111, 5.0, "(3,3,4)")[0] == "info"


def test_vehikel_abstand_nicht_weit_oder_groesser():
    assert "weit innerhalb" not in ev.verdict_vehikel([_zeile("a", 1, 200)], 0.4, 1.0, "(3,3,4)")[1]
    assert "PCS-Zusage greift" in ev.verdict_vehikel([_zeile("a", 1, 200)], 1.5, 1.0, "(3,3,4)")[1]


# --- Bechhofer gegen Rinott --------------------------------------------------------------------------------------------------------------
def test_herkunft_beide_halten():
    kind, text = ev.verdict_herkunft(1, 0.951, 0.964, 1.30)
    assert kind == "success" and "Beide halten" in text and "1,30-Fache" in text


def test_herkunft_unbekannte_streuung_kostet_fast_nichts():
    assert "fast nichts" in ev.verdict_herkunft(1, 0.951, 0.964, 1.10)[1]
    assert "fast nichts" not in ev.verdict_herkunft(1, 0.951, 0.964, 1.101)[1]


def test_herkunft_verletzt():
    kind, text = ev.verdict_herkunft(2, 0.824, 0.964, 1.3)
    assert kind == "warning" and "Bechhofer fällt auf PCS 82,4 %" in text and "96,4 %" in text and "Bechhofers nicht" in text
    kind, text = ev.verdict_herkunft(2, 0.96, 0.97, 1.3)
    assert kind == "info" and "zugesagt ist das nicht" in text


@pytest.mark.parametrize("sigma,bech,rin", [(1, 0.90, 0.96), (1, 0.96, 0.90), (2, 0.82, 0.90)])
def test_herkunft_widerspruch_zur_zusage(sigma, bech, rin):
    assert ev.verdict_herkunft(sigma, bech, rin, 1.3)[0] == "error"


# --- ohne δ ------------------------------------------------------------------------------------------------------------------------------
def _z(pcs, laeufe, abbruch=0.0):
    return {"pcs": pcs, "laeufe": laeufe, "abbruch": abbruch}


def test_ohne_delta_abstand_mindestens_delta():
    kind, text = ev.verdict_ohne_delta(0.5, 0.5, _z(0.97, 326), _z(1.0, 1073))
    assert kind == "info" and "3,3-Fache" in text and "keine Wiederholung brach ab" in text and "sagt auch KN die PCS zu" in text
    assert "auf δ = 0,5 eingestellte KN" not in text and "vorsichtiger" not in text       # Abstand = δ: dieses KN ist das passende
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 233), _z(1.0, 240))
    assert kind == "success" and "fast nichts" in text and "gegen dieses KN" in text
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 300), _z(1.0, 240))
    assert kind == "success" and "weniger Läufen aus" in text and "0,8-fach" in text and "gegen dieses KN" in text
    # Schwellen 0,9 und 1,1
    assert "fast nichts" in ev.verdict_ohne_delta(1.0, 0.5, _z(1, 100), _z(1, 90))[1]
    assert "weniger Läufen" in ev.verdict_ohne_delta(1.0, 0.5, _z(1, 100), _z(1, 89.9))[1]
    assert "fast nichts" in ev.verdict_ohne_delta(1.0, 0.5, _z(1, 100), _z(1, 110))[1]
    assert "Fache**" in ev.verdict_ohne_delta(1.0, 0.5, _z(1, 100), _z(1, 110.1))[1]


def test_ohne_delta_mit_abbruechen_nur_untergrenze():
    kind, text = ev.verdict_ohne_delta(0.5, 0.5, _z(0.97, 100), _z(1.0, 400, 0.002))
    assert "mindestens 4,0" in text and "0,2 % der Wiederholungen brachen" in text
    kind, text = ev.verdict_ohne_delta(0.5, 0.5, _z(0.97, 100), _z(1.0, 100, 0.01))
    assert kind == "warning" and "bleibt offen" in text and "fast nichts" not in text


def _p(*laeufe):
    return [{"n0": n0, "laeufe": w} for n0, w in zip((10, 20), laeufe)]


def test_ohne_delta_ueber_delta_nennt_die_basis():
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 233), _z(1.0, 300), _p(126, 200))
    assert kind == "info" and "gegen dieses KN kostet der Verzicht auf δ das **1,3-Fache**" in text
    assert "das auf δ = 0,5 eingestellte KN" in text and "vorsichtiger eingestellt als nötig" in text
    assert "käme mit KN auf 126 (n0 = 10) bzw. 200 (n0 = 20) Läufe" in text and "das 1,5- bis 2,4-Fache" in text
    # ohne gerechnetes passendes KN sagt das Verdikt das
    assert "ist hier nicht gerechnet" in ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 233), _z(1.0, 300))[1]


@pytest.mark.parametrize("ohne,basis,passend,art,teil", [
    (240, 233, (126, 200), "info", "das 1,2- bis 1,9-Fache"),          # gegen δ = 0,5 fast nichts, gegen das passende KN teurer: kein „success“
    (100, 100, (100, 100), "success", "auch dagegen kostet der Verzicht fast nichts (1,0-fach)"),
    (100, 150, (130, 140), "success", "auch dagegen kam das Verfahren ohne δ mit weniger Läufen aus (0,7- bis 0,8-fach)"),
    (100, 150, (80, 120), "success", "liegt der Faktor je nach n0 zwischen 0,8 und 1,2"),
])
def test_ohne_delta_zweige_gegen_passendes_kn(ohne, basis, passend, art, teil):
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, basis), _z(1.0, ohne), _p(*passend))
    assert kind == art and teil in text, text


def test_ohne_delta_ueber_delta_mit_abbruechen():
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 233), _z(1.0, 400, 0.002), _p(126, 200))
    assert "mindestens 2,0- bis 3,2-Fache" in text
    kind, text = ev.verdict_ohne_delta(1.0, 0.5, _z(1.0, 100), _z(1.0, 100, 0.002), _p(100, 100))
    assert kind == "warning" and "bleibt offen" in text and "Der Faktor gegen dieses KN" in text and "nur eine Untergrenze (mindestens 1,0-fach)" in text


def test_ohne_delta_unter_delta():
    kind, text = ev.verdict_ohne_delta(0.125, 0.5, _z(0.355, 442), _z(0.976, 23020, 0.025))
    assert kind == "warning" and "sagt das auf δ = 0,5 eingestellte KN keine PCS zu (gemessen 35,5 %)" in text and "97,6 %" in text
    assert "mindestens 52,1-fachen" in text
    assert "nur asymptotisch" in text and "2,5 % der Wiederholungen brachen" in text
    assert "keine Wiederholung brach ab" in ev.verdict_ohne_delta(0.25, 0.5, _z(0.7, 400), _z(0.99, 5000))[1]
