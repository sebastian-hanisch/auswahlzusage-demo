"""Jede Zahl der README (und der festen App-Texte) wird nachgerechnet. Exakte Werte werden neu gerechnet; gemessene Werte werden mit der
eingefrorenen Tabelle verglichen, deren Prüflauf eine Teilmenge neu rechnet (tests/test_daten.py). Zufallsabhängige Live-Werte stehen als Band."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import asz_bechhofer as B
import asz_evaluation as ev
import asz_exakt as E
import asz_konstanten as K
import asz_ordnen as O
import asz_scenario as S
import asz_vehikel as V
from asz_format import anteil, ganz, zahl

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TAB = ev.tabellen()


def steht(*teile, text=README):
    for t in teile:
        assert t in text, t


def p(x, stellen=1):
    return anteil(x, stellen)


# --- exakte Zahlen -------------------------------------------------------------------------------------------------------------------------
def test_ordnen_und_messen():
    werte = []
    for k in (2, 10, 50):
        r = ev.ordnen_synthetisch("lfc", k, 0.25)
        werte.append(r["wahl"] / r["wert"])
        steht(f"k = {k}: {r['wahl']} / {r['wert']} / {r['alle']}")
    assert zahl(min(werte), 1) == "1,4" and zahl(max(werte), 1) == "2,0"
    steht("das 1,4- bis 2-Fache")


def test_ordnen_gegenlage():
    a = ev.ordnen_synthetisch("zweidelta", 10, 0.25)
    steht(f"richtige Wahl {a['wahl']}, Wert {a['wert']}")
    b = ev.ordnen_synthetisch("treppe2", 10, 0.1)
    steht(f"{b['wahl']} gegen {b['wert']}")


def test_gewinnerfluch_zwei():
    z = np.linspace(-9, 9, 3601)
    emax = np.trapezoid(z * 2 * K.phi(z) * K.Phi(z), z)
    steht(f"{zahl(emax, 3)} Standardfehler zu gut")
    steht(r"$1/\sqrt{\pi} \approx 0{,}564$", text=APP)
    assert zahl(1 / math.sqrt(math.pi), 3) == "0,564"


def test_beispiel_der_app():
    a = ev.zusage_lage("lfc", 10, 0.5, 20, False)
    b = ev.zusage_lage("lfc", 10, 0.5, 40, False)
    assert a["pcs"] == pytest.approx(a["pgs"], abs=1e-12)
    steht(f"PCS = PGS = {p(a['pcs'])}, {zahl(a['laeufe'], 1)} erwartete Läufe; mit n0 = 40: {p(b['pcs'])} und {zahl(b['laeufe'], 1)}")


def test_kernaussage_viele_knapp_dahinter():
    z = ev.zusage_lage("knapp", 10, 0.5, 20, False)
    assert z["innerhalb"] == 4
    steht(f"PCS {p(z['pcs'])} bei PGS {p(z['pgs'])}")
    assert p(z["pcs"]) == "63,1 %" and p(z["pgs"]) == "99,9 %"
    steht("Treppe mit Stufe 0,1 bei δ = 0,5", text=(ROOT / "asz_constants.py").read_text(encoding="utf-8"))


def test_gegenlage_treppe_und_weit_vorn():
    treppe = [z["pcs"] for z in TAB["synthetisch"]["je_lage"] if z["lage"] == "treppe"]
    weit = [z["pcs"] for z in TAB["synthetisch"]["je_lage"] if z["lage"] == "weit"]
    assert len(treppe) == 15
    steht(f"Treppe mit Stufe δ (Zusage gilt) {zahl(100 * min(treppe), 1)} bis {zahl(100 * max(treppe), 1)} %")
    assert min(weit) > 0.9999
    steht("beste 3δ vorn über 99,99 %")
    # Stichprobe neu gerechnet
    assert ev.zusage_lage("treppe", 2, 0.25, 20, False)["pcs"] == pytest.approx(min(treppe), abs=2e-3)
    assert ev.zusage_lage("weit", 25, 1.0, 20, False)["pcs"] > 0.9999


def test_zusage_ueber_viele_lagen():
    s = TAB["synthetisch"]
    assert s["unter_marke"] == 0 and s["min_pgs"] >= 0.95 and s["min_pcs_zugesagt"] >= 0.95
    steht(f"In {ganz(s['lagen'])} exakt gerechneten Lagen", f"kleinste {zahl(100 * s['min_pgs'], 2)} %", f"in den {ganz(s['zugesagt'])} Lagen")


def test_zufaellige_mittel():
    z = TAB["synthetisch"]["zufall_mittel"]
    assert len(z) == 15
    unter = sum(v["pcs"] < 0.95 for v in z)
    klar = sum(v["pcs"] + 2 * v["se_pcs"] < 0.95 for v in z)
    steht(f"PCS {zahl(100 * min(v['pcs'] for v in z), 1)} bis {zahl(100 * max(v['pcs'] for v in z), 1)} %",
          f"in {unter} der 15 Paare unter 95 % ({klar} davon mehr als zwei Standardfehler)",
          f"mittlere PGS mindestens {zahl(100 * min(v['pgs'] for v in z), 1)} %")
    neu = ev.zusage_zufall(5, 1.0, 20, False, 4004)
    alt = next(v for v in z if v["k"] == 5 and v["delta"] == 1.0)
    assert neu["pcs"] == pytest.approx(alt["pcs"], abs=1e-6)


def test_preis_der_streuung():
    zeilen = ev.preis_tabelle()
    steht(" / ".join(zahl(z["n0_5"], 2) for z in zeilen))
    steht(" / ".join(f"{zahl(z['best'], 2)} ({z['best_n0']})" for z in zeilen))
    assert [z["k"] for z in zeilen] == [5, 10, 25, 100]


def test_verletzte_annahme():
    h = ev.herkunft(10, 20, 2)
    steht(f"Bechhofer PCS {p(h['bech_pcs'])}, Rinott (n0 = 20) {p(h['rinott_pcs'])}")


def test_rinott_ist_nicht_dudewicz_dalal_zahlen():
    scipy = pytest.importorskip("scipy")
    from scipy import integrate, optimize, stats
    del scipy

    def dd(h):
        return integrate.quad(lambda t: stats.t.cdf(t + h, 9) ** 9 * stats.t.pdf(t, 9), -np.inf, np.inf)[0] - 0.95

    steht(f"h = {zahl(K.rinott_h(10, 10), 4)} gegen {zahl(optimize.brentq(dd, 1, 10), 4)}")


# --- Vehikel und Vorrat -------------------------------------------------------------------------------------------------------------------------
def test_wahrheit_der_anlage():
    w = {s: V.wahrheit(s) for s in [(3, 3, 4), (2, 4, 4), (2, 3, 5), (3, 4, 3)]}
    b = w[(3, 3, 4)]
    steht(f"(3,3,4) mit {zahl(b, 3)}", f"(2,4,4) mit +{zahl(w[(2, 4, 4)] - b, 3)}", f"(2,3,5) mit +{zahl(w[(2, 3, 5)] - b, 3)}",
          f"(3,4,3) mit +{zahl(w[(3, 4, 3)] - b, 3)}")


def test_vorrat_kennzahlen():
    v = ev.vorrat()
    sp = v.spalten(15)
    sh = np.abs(v.verschiebung[sp])
    steht(f"größte Verschiebung {zahl(sh.max(), 2)} bei {V.name(v.verteilungen[sp[sh.argmax()]])}")
    std = v.kosten[:, sp].std(axis=0)
    steht(f"{zahl(std.min(), 1)} bis {zahl(std.max(), 1)}")
    x = v.kosten[:, v.verteilungen.index((3, 3, 4))]
    schiefe = ((x - x.mean()) ** 3).mean() / x.std() ** 3
    steht(f"+{zahl(schiefe, 1)})")
    assert np.abs(v.verschiebung).max() == pytest.approx(sh.max())          # auch bei 36 dieselbe


def test_lkw_ordnen():
    o = TAB["ordnen_vehikel"]
    n = o["noetig"]
    # `innerhalb` zählt die beste mit; README und App nennen die weiteren
    assert o["innerhalb"]["5"] == int(E.gute_menge(ev.vorrat().wahrheit_ertrag(15), 5.0).sum())
    steht(f"gute Wahl {n['5']['gut']}, Wert der gewählten {n['5']['wert']} (neben der besten liegen {o['innerhalb']['5'] - 1} weitere der 15",
          f"δ = 2: {n['2']['gut']} gegen {n['2']['wert']} (neben der besten {o['innerhalb']['2'] - 1} weitere)", f"δ = 1: gute Wahl {n['1']['gut']}")
    assert n["1"]["wert"] is None and o["wahl"] is None
    steht(f"erst {p(o['pcs_ende'])}", f"im Mittel {zahl(o['gewinnerfluch_n10']['mittel'], 1)} zu niedrig (Bestwert {zahl(o['kosten_beste'], 1)})")
    assert o["M"] == 20000 and o["grenze"] == 1300


def _quote(key, n0, feld):
    z = TAB["vehikel_rinott"][key][str(n0)]
    return z[feld] / z["M"]


def test_lkw_rinott():
    keys = list(TAB["vehikel_rinott"])
    assert len(keys) == 9
    alle = [(k, n0) for k in keys for n0 in {20, TAB["abstimmung_vehikel"][k]["n0"]}]
    assert len(alle) == 18
    pcs = [_quote(k, n0, "x") for k, n0 in alle]
    abg = [_quote(k, TAB["abstimmung_vehikel"][k]["n0"], "x") for k in keys]
    steht(f"PCS {zahl(100 * min(pcs), 1)} bis {zahl(100 * max(pcs), 1)} % (abgestimmt {zahl(100 * min(abg), 1)} bis {zahl(100 * max(abg), 1)} %)")
    gut = sum(TAB["vehikel_rinott"][k][str(n0)]["y"] for k, n0 in alle)
    M = sum(TAB["vehikel_rinott"][k][str(n0)]["M"] for k, n0 in alle)
    steht(f"gute Wahl in {ganz(gut)} von {ganz(M)} Auswahlen")
    assert M - gut == 1 and min(_quote(k, n0, "y") for k, n0 in alle) >= 0.999
    steht("keiner der\n  18 gemessenen Einstellungen unter 99,9 %", "(eine einzige schlechte Wahl in 64 000 Auswahlen")
    steht(" / ".join(ganz(TAB["vehikel_rinott"][f"15|{d}"][str(TAB["abstimmung_vehikel"][f"15|{d}"]["n0"])]["laeufe"]) for d in (20, 10, 5, 2, 1)))
    steht(" / ".join(ganz(TAB["vehikel_rinott"][f"15|{d}"]["20"]["laeufe"]) for d in (20, 10, 5, 2, 1)))
    neg = TAB["vehikel_rinott"]["15|1"]["640"]
    steht(f"Auch {ganz(neg['laeufe'])} Schichten je Auswahl", f"bringen nur PCS {p(neg['x'] / neg['M'])}")
    assert neg["M"] == 2000
    assert [TAB["abstimmung_vehikel"][f"15|{d}"]["n0"] for d in (20, 10, 5, 2, 1)] == [40, 80, 320, 640, 640]
    assert [TAB["abstimmung_vehikel"][f"36|{d}"]["n0"] for d in (20, 10, 5, 2)] == [80, 160, 320, 640]
    assert TAB["abstimmung_vehikel"]["15|1"]["am_rand"] and TAB["abstimmung_vehikel"]["15|2"]["am_rand"]
    # die PCS-Zusage greift in keiner Zelle: der Abstand der zwei besten ist kleiner als jedes gemessene δ
    v = ev.vorrat()
    for k, d in (key.split("|") for key in keys):
        w = np.sort(v.wahrheit[v.spalten(int(k))])
        assert w[1] - w[0] < float(d)
    steht("ihre Zusage greift in keiner dieser Einstellungen")
    steht("40, 80, 320, 640, 640 bei k = 15", "80, 160, 320, 640 bei k = 36")


def test_frische_gegenprobe():
    f5, f2 = TAB["frisch"]["15|5|320"], TAB["frisch"]["15|2|640"]
    v5, v2 = TAB["vehikel_rinott"]["15|5"]["320"], TAB["vehikel_rinott"]["15|2"]["640"]
    steht(f"PCS {f5['x']} von {f5['M']} ({p(f5['x'] / f5['M'])}; Vorrat {p(v5['x'] / v5['M'])}), {ganz(f5['laeufe'])} Schichten (Vorrat {ganz(v5['laeufe'])})",
          f"{f2['x']} von {f2['M']} ({p(f2['x'] / f2['M'])}; Vorrat {p(v2['x'] / v2['M'])}), {ganz(f2['laeufe'])} Schichten (Vorrat {ganz(v2['laeufe'])})")
    assert f5["y"] == f5["M"] and f2["y"] == f2["M"]
    steht(f"in allen {f5['M'] + f2['M']} frischen Auswahlen", "mit 600 und 150 Wiederholungen")
    se2 = ev.standardfehler_punkte(f2["x"], f2["M"])
    assert se2 == 4
    steht(f"Bei δ = 2 liegt der Standardfehler der frischen PCS ({f2['M']} Wiederholungen) bei rund {se2} Prozentpunkten: "
          f"{zahl(100 * f2['x'] / f2['M'], 1)} gegen {p(v2['x'] / v2['M'])} ist nur ein grober Vergleich")
    steht("Mit frisch simulierten, unverschobenen Schichten gegengeprüft ist Rinott nur für k = 15 mit δ = 5 und 2.")
    assert sorted(v["delta"] for v in TAB["frisch"].values()) == [2, 5]
    # Vorrat und frische Schichten passen zusammen: PCS innerhalb von vier Standardfehlern der kleineren Stichprobe
    for f, v in ((f5, v5), (f2, v2)):
        p0 = v["x"] / v["M"]
        assert abs(f["x"] / f["M"] - p0) < 4 * math.sqrt(p0 * (1 - p0) * (1 / f["M"] + 1 / v["M"]))


def test_andere_kennzahl():
    a = TAB["andere_kennzahl"]
    n10, n20 = a["n0"]["10"], a["n0"]["20"]
    steht(f"δ = {zahl(a['delta'], 3)} (= Abstand zur Zweitbesten): n0 = 10: PCS {ganz(n10['x'])} von {ganz(n10['M'])} ({p(n10['x'] / n10['M'])}; „höchstens δ“ gezählt {p(n10['hoechstens'] / n10['M'])})",
          f"n0 = 20: {p(n20['x'] / n20['M'])}", f"In {p(a['anteil_null_beste'], 0)} der Schichten der besten",
          f"bei {p(n10['x'] / n10['M'])} (PCS, zugleich PGS), mit n0 = 20 bei {p(n20['x'] / n20['M'])}")
    assert n10["x"] == n10["y"] and n20["x"] == n20["y"]            # Zweitbeste genau δ zurück: gute = richtige Wahl
    assert a["delta"] == pytest.approx(V.wahrheit((2, 4, 4), "abgewiesen") - V.wahrheit((3, 3, 4), "abgewiesen"), abs=1e-9)
    assert a["zeilen"] == 100_000


def test_konstruierte_lage():
    k = TAB["konstruiert"]
    a, b = k["n0"]["10"], k["n0"]["20"]
    steht(f"Laderampen-Rate {zahl(k['rate_laderampe'], 3)} statt 6 (Kosten 20 % = {zahl(k['delta'])} höher): n0 = 10: PCS = PGS {p(a['x'] / a['M'])} ({ganz(a['x'])} von {ganz(a['M'])}), n0 = 20: {p(b['x'] / b['M'])}",
          f"mit n0 = 10 bei {p(a['x'] / a['M'])} und mit n0 = 20 bei {p(b['x'] / b['M'])}")
    assert a["x"] == a["y"] and b["x"] == b["y"]
    assert V.wahrheit((3, 3, 4), raten=(12.0, 8.0, k["rate_laderampe"])) == pytest.approx(1.2 * V.wahrheit((3, 3, 4)), abs=1e-6)


def test_ohne_delta():
    od = TAB["ohne_delta"]
    assert od["n0_kn"] == 20 and od["n0_ohne"] == 20
    z = od["zellen"]
    h, g = z["0.5"], z["1.0"]
    x20 = h["ohne_20"]["laeufe"] / h["kn_20"]["laeufe"]
    steht(f"das {zahl(x20, 1)}-Fache von KN (n0 = 20): {ganz(h['ohne_20']['laeufe'])} gegen {ganz(h['kn_20']['laeufe'])} Läufe",
          f"PCS {ganz(h['ohne_20']['pcs'] * h['ohne_20']['M'])} von {ganz(h['ohne_20']['M'])} gegen {p(h['kn_20']['pcs'])}",
          f"Gegen dasselbe, auf δ = 0,5 eingestellte KN ({ganz(g['kn_20']['laeufe'])} Läufe) kostet der Verzicht das "
          f"{zahl(g['ohne_20']['laeufe'] / g['kn_20']['laeufe'], 1)}-Fache (ohne δ mit n0 = 20) bzw. das "
          f"{zahl(g['ohne_10']['laeufe'] / g['kn_20']['laeufe'], 1)}-Fache (mit n0 = 10)")
    unten = [z[g_] for g_ in ("0.25", "0.125", "0.0625")]
    steht(f"gemessen {' / '.join(zahl(100 * u['kn_20']['pcs'], 1) for u in unten)} %",
          f"Ohne δ (n0 = 20): {' / '.join(zahl(100 * u['ohne_20']['pcs'], 1) for u in unten)} % mit {ganz(unten[0]['ohne_20']['laeufe'])} / {ganz(unten[1]['ohne_20']['laeufe'])} / mindestens {ganz(unten[2]['ohne_20']['laeufe'])} Läufen",
          f"abgebrochen {' / '.join(zahl(100 * u['ohne_20']['abbruch'], 1) for u in unten)} %")
    kn_laeufe = [u["kn_20"]["laeufe"] for u in unten]
    assert 405 < min(kn_laeufe) and max(kn_laeufe) < 455
    assert unten[2]["ohne_20"]["abbruch"] > 0.05 and unten[0]["ohne_20"]["abbruch"] < 0.01
    assert z["0.0625"]["ohne_20"]["M"] == 1000 and h["ohne_20"]["M"] == 2000
    abst = od["abstimmung"]
    assert min(abst["kn"], key=lambda n: abst["kn"][n]["laeufe"]) == "20" == min(abst["ohne"], key=lambda n: abst["ohne"][n]["laeufe"])


def test_ohne_delta_mehrere_seeds():
    """Mit n0 = 10 hängt das Mittel des Verfahrens ohne δ am Zufalls-Seed; der Median nicht."""
    h = TAB["ohne_delta"]["zellen"]["0.5"]
    weitere = TAB["ohne_delta_zusatz"]["seeds"]
    reihe = [(h["ohne_10"], h["kn_20"]), (weitere["777"]["ohne_10"], weitere["777"]["kn_20"]),
             (weitere["12345"]["ohne_10"], weitere["12345"]["kn_20"])]
    a, b, c = (o for o, _ in reihe)
    steht(f"{ganz(a['laeufe'])} (± {ganz(a['se_laeufe'])}), {ganz(b['laeufe'])} (± {ganz(b['se_laeufe'])}) und {ganz(c['laeufe'])} "
          f"(± {ganz(c['se_laeufe'])}) Läufe mit den Seeds 2002, 777 und 12345")
    f = [zahl(o["laeufe"] / k["laeufe"], 1) for o, k in reihe]
    steht(f"das {f[0]}-, {f[1]}- und {f[2]}-Fache von KN mit demselben Seed",
          f"Der Median liegt mit {ganz(a['median'])}, {ganz(b['median'])} und {ganz(c['median'])} Läufen jeweils bei rund dem 3-Fachen des KN-Mittels")
    assert all(2.9 < o["median"] / k["laeufe"] < 3.2 for o, k in reihe)
    assert all(o["M"] == 2000 == k["M"] for o, k in reihe)
    mittel = [o["laeufe"] for o, _ in reihe]
    steht(f"Seine Mittel liegen bei drei Zufalls-Seeds weiter auseinander ({ganz(min(mittel))} bis {ganz(max(mittel))} Läufe), als der Standardfehler des "
          f"ersten Seeds allein vermuten lässt (± {ganz(a['se_laeufe'])})")
    assert max(mittel) - min(mittel) > 4 * a["se_laeufe"]


def test_ohne_delta_gegen_passendes_kn():
    """Beim Abstand 1 ist das auf δ = 0,5 eingestellte KN vorsichtiger als nötig; die Vergleichsbasis mit δ = 1 gehört daneben."""
    z = TAB["ohne_delta_zusatz"]
    abst = z["abstimmung_kn_delta1"]
    assert z["n0_kn_delta1"] == 10 == int(min(abst, key=lambda n: abst[n]["laeufe"]))
    passend = z["kn_delta1"]["1.0"]
    ohne = TAB["ohne_delta"]["zellen"]["1.0"]
    k10, k20 = passend["10"], passend["20"]
    steht(f"käme mit KN auf {ganz(k10['laeufe'])} (n0 = 10, abgestimmt; PCS {p(k10['pcs'])}) bzw. {ganz(k20['laeufe'])} Läufe (n0 = 20; PCS {p(k20['pcs'])})")
    paare = {(a, b): ohne[f"ohne_{a}"]["laeufe"] / passend[str(b)]["laeufe"] for a in (10, 20) for b in (10, 20)}
    steht(f"das {zahl(paare[(10, 10)], 1)}-Fache (beide n0 = 10) bzw. das {zahl(paare[(20, 20)], 1)}-Fache (beide n0 = 20), über alle vier Paarungen das "
          f"{zahl(min(paare.values()), 1)}- bis {zahl(max(paare.values()), 1)}-Fache")
    unter = z["kn_delta1"]["0.5"]
    steht(f"nur in {p(unter['10']['pcs'])} (n0 = 10) bzw. {p(unter['20']['pcs'])} (n0 = 20) der Wiederholungen")
    assert all(v["M"] == 2000 for gruppe in z["kn_delta1"].values() for v in gruppe.values())


def test_ohne_delta_live_liegt_im_band():
    # kleiner Live-Lauf (200 Wiederholungen wie in der App): Faktor beim Abstand δ als weites Band
    zeilen, kn, od, live = ev.ohne_delta_zeilen(0.5, 4711)
    assert live and 2.8 < od["laeufe"] / kn["laeufe"] < 3.9 and kn["pcs"] > 0.9


def test_vehikel_live_liegt_im_band():
    zeilen, live = ev.vehikel_zeilen(15, 5, 4711)
    assert live and [z["n0"] for z in zeilen] == [20, 320]
    for z in zeilen:
        assert 0.35 < z["x"] / z["M"] < 0.70 and z["y"] / z["M"] > 0.97
        assert 18_000 < z["laeufe"] < 24_000


# --- feste Aussagen der App -----------------------------------------------------------------------------------------------------------------------
def test_app_texte_zum_vehikel():
    steht("Plätzen 12, 8 und 8", "18 Lkw je Stunde, je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde", "10 Arbeitskräfte", "plus 3 je an der vollen Einfahrt",
          text=APP)
    assert (V.C1, V.C2, V.C3, V.LAMBDA, V.RATEN, V.KRAEFTE, V.ABWEISUNG) == (12, 8, 8, 18.0, (12.0, 8.0, 6.0), 10, 3.0)
    steht("20 000 unabhängig simulierte Schichten", text=APP)
    steht("bei δ = 1 und bei k = 36 mit δ = 2 je 2 000", text=APP)
    assert TAB["vehikel_rinott"]["15|1"]["20"]["M"] == 2000 == TAB["vehikel_rinott"]["36|2"]["20"]["M"]
    assert TAB["vehikel_rinott"]["15|20"]["20"]["M"] == 4000


def test_preset_hilfen_stimmen_mit_der_rechnung():
    import asz_constants as C
    steht("Treppe mit Stufe 0,1 bei δ = 0,5: vier Varianten", text=C.PRESET_HELP["Viele knapp dahinter"])
    steht("1,5 vorn (δ = 0,5)", text=C.PRESET_HELP["Eine weit vorn"])
    assert ev.zusage_lage("knapp", 10, 0.5, 20, False)["innerhalb"] == 4
    assert ev.zusage_lage("weit", 10, 0.5, 20, False)["pcs"] > 0.999
    assert ev.zusage_lage("lfc", 10, 0.5, 20, False)["pcs"] > 0.95
    v = ev.vorrat()
    w = np.sort(v.wahrheit[v.spalten(15)])
    assert zahl(w[1] - w[0]) == "0,11"


def test_bechhofer_rinott_ablesen_aus_der_app():
    assert ev.herkunft(10, 20, 1)["verhaeltnis"] == pytest.approx(1.29, abs=0.005)
    assert B.umfang(10, 0.5) * 10 == 470


def test_testzahl_der_readme():
    m = re.search(r"Die Suite hat (\d+) Tests", README)
    assert m, "Testzahl fehlt in der README"


def test_wahrheit_und_grundzahlen_des_modells_in_der_readme():
    steht("36 Verteilungen, 15 mit mindestens zwei je Stufe", "20 000 unabhängig simulierte Schichten", "2,5 MB")
    assert 2.3e6 < (ROOT / "data" / "asz_vorrat.npz").stat().st_size < 2.7e6
    assert O.ZIEL == 0.95 and S.namen(3) == ["V1", "V2", "V3"] and E.TOL_GLEICH == 1e-9
