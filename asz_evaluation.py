"""Rechnungen der App (alles außer Verdikten und Diagrammen): live gerechnete Experimente und die eingefrorenen Tabellen.

Die eingefrorenen Zahlen stehen in `data/asz_tabellen.json` (Erzeuger tools/asz_make_tables.py, mit `--check`)."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import asz_bechhofer as B
import asz_constants as C
import asz_exakt as E
import asz_kn as KN
import asz_konstanten as K
import asz_ohne_delta as OD
import asz_ordnen as O
import asz_quellen as Q
import asz_rinott as RI
import asz_scenario as S
import asz_vehikel as V
import asz_vorrat as W
from asz_format import kurz
from asz_verdikte import (  # noqa: F401  (die App ruft die Verdikte als asz_evaluation.verdict_*)
    verdict_herkunft, verdict_lauf, verdict_ohne_delta, verdict_ordnen, verdict_vehikel, verdict_zufall, verdict_zusage)

TABELLEN = Path(__file__).resolve().parent / "data" / "asz_tabellen.json"


@dataclass(frozen=True)
class Settings:
    lage: str = C.DEFAULT_LAGE
    k: int = C.DEFAULT_K
    delta: float = C.DEFAULT_DELTA
    n0: int = C.DEFAULT_N0
    laut: bool = False
    k_lkw: int = C.DEFAULT_K_LKW
    delta_lkw: int = C.DEFAULT_DELTA_LKW
    seed: int = C.DEFAULT_SEED


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def vorrat() -> W.Vorrat:
    return W.lade()


# --- Primäransicht: ein Lauf ------------------------------------------------------------------------------------------------------------
def aufgabe(s: Settings):
    """(Namen, wahre Erträge, Streuung oder None, Delta, Quelle) zur aktuellen Einstellung."""
    if s.lage == "lkw":
        v = vorrat()
        namen = [V.name(x) for x in V.verteilungen(s.k_lkw)]
        return namen, v.wahrheit_ertrag(s.k_lkw), None, float(s.delta_lkw), v.quelle(s.k_lkw, s.seed)
    mu = S.mittel_lage(s.lage, s.k, s.delta, s.seed)
    sigma = S.streuung(mu, s.laut)
    return S.namen(s.k), mu, sigma, float(s.delta), Q.NormalQuelle(mu, sigma, s.seed)


@dataclass
class Lauf:
    namen: list
    wahr: np.ndarray            # Erträge
    delta: float
    ergebnis: RI.RinottErgebnis
    lkw: bool

    @property
    def wahl(self) -> int:
        return int(self.ergebnis.wahl[0])

    @property
    def beste(self) -> int:
        return int(np.argmax(self.wahr))

    @property
    def ist_beste(self) -> bool:
        return bool(self.wahr[self.wahl] >= self.wahr.max() - E.TOL_GLEICH)

    @property
    def ist_gut(self) -> bool:
        return bool(E.gute_menge(self.wahr, self.delta)[self.wahl])

    @property
    def abstand(self) -> float:
        return float(self.wahr.max() - self.wahr[self.wahl])

    @property
    def erste(self) -> int:
        return int(np.argmax(self.ergebnis.mittel1[0]))

    def anzeige(self, x):
        """Erträge in die Anzeigegröße: bei der Lkw-Abfertigung Kosten (positiv)."""
        return -np.asarray(x) if self.lkw else np.asarray(x)


def ein_lauf(s: Settings) -> Lauf:
    namen, wahr, _, delta, quelle = aufgabe(s)
    e = RI.rinott(quelle, 1, len(namen), delta, s.n0, tie_seed=s.seed)
    return Lauf(namen, np.asarray(wahr, dtype=float), delta, e, s.lage == "lkw")


# --- Experiment 2: exakte Zusage ----------------------------------------------------------------------------------------------------------
def zusage_lage(lage: str, k: int, delta: float, n0: int, laut: bool, seed: int = 0) -> dict:
    """Exakt für eine feste Lage (lfc, knapp, weit, treppe)."""
    mu = S.mittel_lage(lage, k, delta, seed)
    r = E.RinottExakt(k, n0, delta, sigma=S.streuung(mu, laut))
    pcs, pgs = r.pcs_pgs(mu)
    return {"pcs": pcs, "pgs": pgs, "laeufe": r.erwartete_laeufe, "h": r.h, "zugesagt": E.ist_zugesagt(mu, delta),
            "innerhalb": int(E.gute_menge(mu, delta).sum()) - int(np.sum(mu >= mu.max() - E.TOL_GLEICH)), "mu": mu}


def zusage_zufall(k: int, delta: float, n0: int, laut: bool, seed: int, lagen: int = C.ZUFALL_LAGEN, aussen_schritt: int = 16) -> dict:
    """Zufällige Mittel N(0,1): `lagen` gezogene Lagen, jede exakt gerechnet, dann gemittelt (Standardfehler über die Lagen)."""
    h = K.rinott_h(k, n0)
    werte = np.empty((lagen, 3))
    zugesagt = np.zeros(lagen, dtype=bool)
    r_gleich = None if laut else E.RinottExakt(k, n0, delta, h=h)
    for i in range(lagen):
        mu = S.mittel_lage("zufall", k, delta, seed, i)
        r = E.RinottExakt(k, n0, delta, sigma=S.streuung(mu, True), h=h) if laut else r_gleich
        P = E.wahl_wahrscheinlichkeiten(mu, r.verteilungen, aussen_schritt=aussen_schritt)
        pcs, pgs = E.pcs_pgs(P, mu, delta)
        werte[i] = pcs, pgs, r.erwartete_laeufe
        zugesagt[i] = E.ist_zugesagt(mu, delta)
    return {"pcs": float(werte[:, 0].mean()), "pgs": float(werte[:, 1].mean()), "laeufe": float(werte[:, 2].mean()), "h": h,
            "se_pcs": float(werte[:, 0].std(ddof=1) / np.sqrt(lagen)), "pgs_min": float(werte[:, 1].min()),
            "pcs_min": float(werte[:, 0].min()), "anteil_zugesagt": float(zugesagt.mean()), "lagen": lagen}


def kurve_n0(lage: str, k: int, delta: float, laut: bool, seed: int = 0, n0_werte=C.N0_KURVE) -> list[dict]:
    """PCS, PGS und erwartete Läufe über n0 für eine feste Lage (exakt)."""
    aus = []
    for n0 in n0_werte:
        z = zusage_lage(lage, k, delta, n0, laut, seed)
        aus.append({"n0": n0, "pcs": z["pcs"], "pgs": z["pgs"], "laeufe": z["laeufe"]})
    return aus


def kurve_zufall_eingefroren(k: int, delta: float) -> list[dict]:
    """Eingefrorene Kurve über n0 für zufällige Mittel (nur gleiche Streuungen)."""
    return tabellen()["zufall_kurven"][f"{k}|{delta}"]


# --- Experiment 1: Ordnen und Messen ------------------------------------------------------------------------------------------------------
def ordnen_synthetisch(lage: str, k: int, delta: float) -> dict:
    mu = S.mittel_lage(lage, k, delta)
    r = O.noetige_laeufe(mu, delta)
    r["grenze"] = None
    return r


def ordnen_lkw(delta: int) -> dict:
    """Eingefroren: nötige Schichten je Verteilung (k = 15), None = mehr als die Grenze."""
    t = tabellen()["ordnen_vehikel"]
    z = t["noetig"][str(delta)]
    return {"wahl": t["wahl"], "gut": z["gut"], "wert": z["wert"], "alle": z["alle"], "grenze": t["grenze"]}


# --- Experiment 3: Lkw-Abfertigung -----------------------------------------------------------------------------------------------------------
def standardfehler_punkte(x: int, M: int) -> int:
    """Standardfehler eines gemessenen Anteils x/M in ganzen Prozentpunkten."""
    return round(100 * (x / M * (1 - x / M) / M) ** 0.5)


def abgestimmtes_n0(k: int, delta: int) -> int:
    return tabellen()["abstimmung_vehikel"][f"{k}|{delta}"]["n0"]


def vehikel_quoten(k: int, delta: float, n0: int, M: int, seed: int, wdh0: int = 0) -> dict:
    """Rinott M-mal aus dem Vorrat: Zahl der richtigen und guten Wahlen, mittlere Läufe."""
    v = vorrat()
    wahr = v.wahrheit_ertrag(k)
    e = RI.rinott(v.quelle(k, seed), M, k, float(delta), n0, tie_seed=seed, wdh0=wdh0)
    gut = E.gute_menge(wahr, float(delta))
    laeufe = e.laeufe
    return {"n0": n0, "M": M, "x": int(np.sum(e.wahl == int(np.argmax(wahr)))), "y": int(np.sum(gut[e.wahl])),
            "laeufe": float(laeufe.mean()), "se_laeufe": float(laeufe.std(ddof=1) / np.sqrt(M)) if M > 1 else 0.0}


def vehikel_live_moeglich(k: int, delta: int) -> bool:
    return k == 15 and delta in C.E3_DELTA_LIVE


def vehikel_gemessen(k: int, delta: int) -> bool:
    """Für diese Kombination gibt es vorgerechnete oder live rechenbare Quoten (k = 36 mit δ = 1 ist nicht gemessen)."""
    return f"{k}|{delta}" in tabellen()["vehikel_rinott"]


def vehikel_zeilen(k: int, delta: int, seed: int) -> tuple[list[dict], bool]:
    """Zeilen (Standard n0 = 20 und abgestimmt) für Experiment 3; True: live gerechnet, False: vorgerechnet. Leere Liste: nicht gemessen."""
    if not vehikel_gemessen(k, delta):
        return [], False
    n_abg = abgestimmtes_n0(k, delta)
    paare = [(C.E3_N0_STANDARD, "n0 = 20 (Standard)"), (n_abg, f"n0 = {n_abg} (abgestimmt)")]
    if n_abg == C.E3_N0_STANDARD:
        paare = paare[:1]
    if vehikel_live_moeglich(k, delta):
        zeilen = [dict(vehikel_quoten(k, delta, n0, C.E3_M_LIVE, seed), label=label) for n0, label in paare]
        return zeilen, True
    frozen = tabellen()["vehikel_rinott"][f"{k}|{delta}"]
    zeilen = [dict(frozen[str(n0)], label=label) for n0, label in paare]
    return zeilen, False


# --- Experiment 4: Bechhofer gegen Rinott -------------------------------------------------------------------------------------------------
def herkunft(k: int, n0: int, sigma_beste: float, delta: float = C.E4_DELTA) -> dict:
    mu = S.mittel_lage("lfc", k, delta)
    sigma = np.ones(k)
    sigma[0] = sigma_beste
    bpcs, bpgs, n = B.pcs_pgs(mu, delta, sigma, 1.0)
    r = E.RinottExakt(k, n0, delta, sigma=sigma)
    rpcs, rpgs = r.pcs_pgs(mu)
    r1 = E.RinottExakt(k, n0, delta)
    return {"bech_n": n, "bech_laeufe": n * k, "bech_pcs": bpcs, "bech_pgs": bpgs, "rinott_pcs": rpcs, "rinott_pgs": rpgs,
            "rinott_laeufe": r.erwartete_laeufe, "rinott_laeufe_gleich": r1.erwartete_laeufe,
            "verhaeltnis": r1.erwartete_laeufe / (n * k)}


def preis_tabelle(ks=(5, 10, 25, 100), n0_werte=(5, 10, 20, 40, 80, 160), delta: float = C.E4_DELTA) -> list[dict]:
    """Rinott/Bechhofer-Läufe in der ungünstigsten Lage bei σ = 1: bei n0 = 5 und beim besten n0 aus der Liste."""
    aus = []
    for k in ks:
        bech = B.umfang(k, delta) * k
        verh = {n0: E.RinottExakt(k, n0, delta).erwartete_laeufe / bech for n0 in n0_werte}
        best = min(verh, key=verh.get)
        aus.append({"k": k, "bech": bech, "n0_5": verh[5], "best_n0": best, "best": verh[best]})
    return aus


# --- Experiment 5: ohne Indifferenzzone ----------------------------------------------------------------------------------------------------
def _statistik(wahl, laeufe, abbruch, mu, delta) -> dict:
    M = wahl.size
    pcs = float(np.mean(wahl == int(np.argmax(mu))))
    return {"M": int(M), "pcs": pcs, "laeufe": float(laeufe.mean()), "se_laeufe": float(laeufe.std(ddof=1) / np.sqrt(M)),
            "median": float(np.median(laeufe)), "abbruch": float(np.mean(abbruch))}


def lauf_kn(gap: float, n0: int, M: int, seed: int, delta: float = C.E5_DELTA) -> dict:
    """KN, eingestellt auf `delta`, in der ungünstigsten Lage mit wahrem Abstand `gap`."""
    mu = S.mittel_lage("lfc", C.E5_K, gap)
    e = KN.kn(Q.NormalQuelle(mu, 1.0, seed), M, C.E5_K, delta, n0, tie_seed=seed)
    return dict(_statistik(e.wahl, e.laeufe, e.abgeschnitten, mu, delta), n0=n0)


def lauf_ohne(gap: float, n0: int, M: int, seed: int) -> dict:
    mu = S.mittel_lage("lfc", C.E5_K, gap)
    e = OD.ohne_delta(Q.NormalQuelle(mu, 1.0, seed), M, C.E5_K, n0, tie_seed=seed)
    return dict(_statistik(e.wahl, e.laeufe, e.abgebrochen, mu, C.E5_DELTA), n0=n0)


def ohne_delta_zeilen(gap: float, seed: int) -> tuple[list[dict], dict, dict, bool]:
    """(Zeilen für die Tabelle, KN-Zeile und Zeile ohne δ für das Verdikt, live?)."""
    t = tabellen()["ohne_delta"]
    n_kn = t["n0_kn"]
    live = gap in C.E5_GAPS_LIVE
    frozen = t["zellen"][str(gap)]
    zeilen = []
    kn_name = f"KN für δ = {kurz(C.E5_DELTA)}, n0 = {n_kn}"
    if live:
        kn = lauf_kn(gap, n_kn, C.E5_M_LIVE, seed)
        ohne = lauf_ohne(gap, C.E5_N0_OHNE_LIVE, C.E5_M_LIVE, seed)
        zeilen.append(dict(kn, label=kn_name, quelle="live"))
        zeilen.append(dict(ohne, label=f"ohne δ, n0 = {C.E5_N0_OHNE_LIVE}", quelle="live"))
    else:
        kn = frozen[f"kn_{n_kn}"]
        ohne = frozen[f"ohne_{C.E5_N0_OHNE_LIVE}"]
        zeilen.append(dict(kn, label=kn_name, quelle="vorgerechnet"))
        zeilen.append(dict(ohne, label=f"ohne δ, n0 = {C.E5_N0_OHNE_LIVE}", quelle="vorgerechnet"))
    zeilen.append(dict(frozen["ohne_10"], label="ohne δ, n0 = 10", quelle="vorgerechnet"))
    return zeilen, kn, ohne, live


def kn_passend(gap: float, seed: int) -> list[dict]:
    """KN, auf δ = wahrer Abstand eingestellt (n0 = 10 und 20), für Abstände über dem δ des anderen KN; sonst leer.
    Ohne diesen Vergleich hieße die Basis beim größeren Abstand: ein KN, das vorsichtiger eingestellt ist als nötig."""
    if gap <= C.E5_DELTA + 1e-9 or gap not in C.E5_GAPS_LIVE:
        return []
    return [dict(lauf_kn(gap, n0, C.E5_M_LIVE, seed, delta=gap), label=f"KN für δ = {kurz(gap)}, n0 = {n0}", quelle="live")
            for n0 in C.E5_N0_PASSEND]
