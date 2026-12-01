"""Konstanten: Reglerwerte, feste Annahmen, Zufalls-Seeds, Farben und Presets."""

SEED_MAX, DEFAULT_SEED = 999999, 4711
ALPHA = 0.05
ZIEL = 0.95

# Lagen der synthetischen Beispiele (Mittelwerte, größer ist besser; Streuung 1)
LAGEN = ("lfc", "knapp", "weit", "treppe", "zufall", "lkw")
LAGE_NAMEN = {
    "lfc": "Ungünstigste Lage",
    "knapp": "Viele knapp dahinter",
    "weit": "Eine weit vorn",
    "treppe": "Treppe (Stufe δ)",
    "zufall": "Zufällige Mittel",
    "lkw": "Lkw-Abfertigung",
}
LAGE_KURZ = {
    "lfc": "alle anderen genau δ hinter der besten (least favorable configuration)",
    "knapp": "Treppe mit Stufe δ/5: mehrere Varianten liegen weniger als δ hinter der besten",
    "weit": "die beste liegt 3δ vor allen anderen",
    "treppe": "Mittel 0, −δ, −2δ, …: die beste liegt genau δ vorn",
    "zufall": "Mittel zufällig gezogen aus N(0, 1)",
    "lkw": "Lkw-Abfertigung aus dem Vorrat: Verteilungen von 10 Arbeitskräften, Kosten je Schicht",
}

# Seitenleiste (Primäransicht und Experiment 2)
K_WERTE = (2, 3, 5, 10, 25)                 # Komplexität: exakte Rechnung O(k²·Gitter) je Lage; zufällige Lagen 200-mal
DELTA_WERTE = (0.25, 0.5, 1.0)              # Vielfache der Streuung; kleineres δ bei n0 = 5 vervielfacht die Zahl der N-Werte
N0_WERTE = (5, 10, 20, 40, 80, 160, 320, 640)
K_LKW_WERTE = (15, 36)
DELTA_LKW_WERTE = (1, 2, 5, 10, 20)         # in Kosten (Lkw-Stunden)
DEFAULT_LAGE, DEFAULT_K, DEFAULT_DELTA, DEFAULT_N0 = "lfc", 10, 0.5, 20
DEFAULT_K_LKW, DEFAULT_DELTA_LKW = 15, 5

ZUFALL_LAGEN = 200                          # gezogene Lagen für Mittelwerte bei zufälligen Mitteln
N0_KURVE = (5, 10, 20, 40, 80, 160)

# Experiment 1 (Ordnen und Messen)
E1_LAGEN = ("lfc", "zweidelta", "treppe2")
E1_LAGE_NAMEN = {"lfc": "Ungünstigste Lage (Abstand δ)", "zweidelta": "Die beste liegt 2δ vorn", "treppe2": "Treppe (Stufe 2δ)"}
E1_K_MIN, E1_K_MAX = 2, 50                  # Komplexität: je Auswertung O(Gruppen² · 240 Knoten), bis zur Suche einige Dutzend Auswertungen
E1_DELTA_WERTE = (0.1, 0.25, 0.5, 1.0)
E1_DEFAULT_LAGE, E1_DEFAULT_K, E1_DEFAULT_DELTA = "lfc", 10, 0.25
E1_DEFAULT_DELTA_LKW = 5
ORDNEN_MAX_LKW = 1300                       # Schichten je Verteilung, bis zu denen die Tabelle an der Lkw-Abfertigung gerechnet ist

# Experiment 3 (Lkw-Abfertigung)
E3_M_LIVE = 200
E3_DELTA_LIVE = (5, 10, 20)                 # δ = 1 und 2 sowie k = 36 sind vorgerechnet
E3_DEFAULT_K, E3_DEFAULT_DELTA = 15, 5
E3_N0_STANDARD = 20

# Experiment 4 (Bechhofer)
E4_K_WERTE = (2, 5, 10, 25, 100)
E4_N0_WERTE = (5, 10, 20, 40, 80)
E4_SIGMA_WERTE = (1, 2)
E4_DELTA = 0.5
E4_DEFAULT_K, E4_DEFAULT_N0, E4_DEFAULT_SIGMA = 10, 20, 1

# Experiment 5 (ohne Indifferenzzone): k = 10, ungünstigste Lage mit wahrem Abstand = gap, KN gebaut für δ = 0,5
E5_K = 10
E5_DELTA = 0.5
E5_GAPS = (1.0, 0.5, 0.25, 0.125, 0.0625)
E5_GAPS_LIVE = (1.0, 0.5, 0.25)
E5_M_LIVE = 200
E5_N0_OHNE_LIVE = 20
E5_N0_PASSEND = (10, 20)                    # KN, auf den wahren Abstand eingestellt (nur für Abstände über E5_DELTA)
E5_DEFAULT_GAP = 1.0

# Zufalls-Seeds der vorgerechneten Messungen: Abstimmen, Messen und frische Schichten sind getrennt
ABSTIMM_SEED = 1001
MESS_SEED = 2002
FRISCH_SEED = 3003
LAGEN_SEED = 4004

COLOR_BEST = "#2F6B65"
COLOR_CHOSEN = "#e45756"
COLOR_OTHER = "rgba(130,130,130,0.75)"
COLOR_BAND = "rgba(47,107,101,0.14)"
COLOR_PCS = "#4c78a8"
COLOR_PGS = "#2F6B65"
COLOR_RINOTT = "#4c78a8"
COLOR_BECHHOFER = "#f58518"


def _preset(**kw):
    basis = {"lage": DEFAULT_LAGE, "k": DEFAULT_K, "delta": DEFAULT_DELTA, "n0": DEFAULT_N0, "laut": False,
             "k_lkw": DEFAULT_K_LKW, "delta_lkw": DEFAULT_DELTA_LKW, "seed": DEFAULT_SEED,
             "e1_lage": E1_DEFAULT_LAGE, "e1_k": E1_DEFAULT_K, "e1_delta": E1_DEFAULT_DELTA, "e1_delta_lkw": E1_DEFAULT_DELTA_LKW,
             "e3_k": E3_DEFAULT_K, "e3_delta": E3_DEFAULT_DELTA,
             "e4_k": E4_DEFAULT_K, "e4_n0": E4_DEFAULT_N0, "e4_sigma": E4_DEFAULT_SIGMA,
             "e5_gap": E5_DEFAULT_GAP}
    basis.update(kw)
    return basis


PRESETS = {
    "Ungünstigste Lage": _preset(),
    "Viele knapp dahinter": _preset(lage="knapp"),
    "Eine weit vorn": _preset(lage="weit"),
    "Lkw-Abfertigung, δ = 5": _preset(lage="lkw"),
    "Beste streut doppelt": _preset(laut=True, e4_sigma=2),
    "Ohne δ, Abstand δ": _preset(e5_gap=0.5),
}
PRESET_HELP = {
    "Ungünstigste Lage": "10 Varianten, alle anderen genau δ = 0,5 hinter der besten. Hier ist die PCS mit mindestens 95 % zugesagt und liegt knapp darüber.",
    "Viele knapp dahinter": "Treppe mit Stufe 0,1 bei δ = 0,5: vier Varianten liegen weniger als δ hinter der besten. Die PCS ist nicht zugesagt.",
    "Eine weit vorn": "Die beste liegt 1,5 vorn (δ = 0,5): Die PCS ist zugesagt und liegt weit über 95 %.",
    "Lkw-Abfertigung, δ = 5": "15 Verteilungen von 10 Arbeitskräften, δ = 5 Kosteneinheiten. Die zwei besten liegen nur 0,11 auseinander.",
    "Beste streut doppelt": "Ungünstigste Lage, aber die beste Variante streut doppelt so stark. Setzt auch Experiment 4 auf diese Streuung.",
    "Ohne δ, Abstand δ": "Setzt Experiment 5 auf den wahren Abstand 0,5: Dort sagt auch KN die PCS zu, das Verfahren ohne δ braucht mehr Läufe.",
}
