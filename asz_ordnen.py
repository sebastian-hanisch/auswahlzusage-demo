"""Ordnen und Messen bei gleich verteiltem Budget: wie viele Läufe je Variante braucht welches Ziel?

Alle Läufe normal mit Streuung 1, jede Variante bekommt n Läufe, gewählt wird das größte Mittel. Exakt per Quadratur (kein Zufall):

* richtige Wahl (PCS):   P(die beste hat das größte Mittel),
* gute Wahl (PGS):       P(die gewählte liegt weniger als δ hinter der besten),
* Wert der gewählten:    P(das gemeldete Mittel der gewählten liegt höchstens δ neben ihrem wahren Wert),
* alle Werte:            P(jedes gemeldete Mittel liegt höchstens δ neben seinem wahren Wert) = (2Φ(δ√n) − 1)^k.

Gesucht ist jeweils das kleinste n, bei dem die Wahrscheinlichkeit 95 % erreicht."""

import math
from functools import lru_cache

import numpy as np

import asz_exakt as E
import asz_konstanten as K

ZIEL = 0.95
Z_MAX = 9.0


@lru_cache(maxsize=8)
def _leg(n):
    return np.polynomial.legendre.leggauss(n)


def _gruppen(mu):
    werte, anzahl = np.unique(np.round(np.asarray(mu, dtype=np.float64), 12), return_counts=True)
    return werte, anzahl


def _integral(mu_i: float, werte, anzahl, wn: float, lo: float, hi: float, knoten: int = 240):
    """∫_lo^hi φ(z) Π_j Φ(z + (mu_i − mu_j)·√n) dz über die Gegner (alle anderen Varianten)."""
    if hi <= lo:
        return 0.0
    x, w = _leg(knoten)
    z = (lo + hi) / 2.0 + (hi - lo) / 2.0 * x
    produkt = K.phi(z)
    zaehl = anzahl.copy()
    zaehl[np.nonzero(np.isclose(werte, mu_i, rtol=0, atol=1e-11))[0][0]] -= 1      # die Variante selbst
    gegner = zaehl > 0
    d = (mu_i - werte[gegner]) * wn
    # bei weit zurückliegenden Gegnern ist der Faktor 1
    nah = d < Z_MAX - lo + 1.0
    if nah.any():
        werte_phi = K.Phi(z[None, :] + d[nah][:, None])
        c = zaehl[gegner][nah][:, None]
        produkt = produkt * np.prod(werte_phi ** c, axis=0)
    return float(((hi - lo) / 2.0 * w) @ produkt)


def p_wahl_je(mu, n: int):
    """P(Variante gewählt) je Gruppe gleicher Mittel: (Mittel, Anzahl, P je Einzelvariante)."""
    werte, anzahl = _gruppen(mu)
    wn = math.sqrt(n)
    P = np.array([_integral(m, werte, anzahl, wn, -Z_MAX, Z_MAX) for m in werte])
    return werte, anzahl, P


def p_richtig(mu, n: int) -> float:
    werte, anzahl, P = p_wahl_je(mu, n)
    return float(P[-1] * anzahl[-1])                        # np.unique sortiert aufsteigend: die beste Gruppe steht hinten


def p_gut(mu, n: int, delta: float) -> float:
    werte, anzahl, P = p_wahl_je(mu, n)
    gut = E.gute_menge(werte, delta)
    return float((P * anzahl)[gut].sum())


def p_wert(mu, n: int, delta: float) -> float:
    """P(|gemeldetes Mittel der gewählten − ihr wahrer Wert| <= δ): je Variante das Integral nur über |z| <= δ·√n."""
    werte, anzahl = _gruppen(mu)
    wn = math.sqrt(n)
    c = delta * wn
    summe = 0.0
    for m, anz in zip(werte, anzahl):
        summe += anz * _integral(m, werte, anzahl, wn, -min(c, Z_MAX), min(c, Z_MAX))
    return float(summe)


def p_alle(mu, n: int, delta: float) -> float:
    k = len(np.asarray(mu))
    return float((2.0 * K.Phi(delta * math.sqrt(n)) - 1.0) ** k)


def kleinstes_n(f, ziel: float = ZIEL, grenze: int = 10_000_000):
    """Kleinstes ganzzahliges n >= 1 mit f(n) >= ziel (Verdoppeln, dann halbieren). f muss mit n steigen; None, wenn über `grenze`."""
    if f(1) >= ziel:
        return 1
    lo, hi = 1, 2
    while f(hi) < ziel:
        lo, hi = hi, 2 * hi
        if hi > grenze:
            return None
    while hi - lo > 1:
        m = (lo + hi) // 2
        if f(m) >= ziel:
            hi = m
        else:
            lo = m
    return hi


def noetige_laeufe(mu, delta: float, ziel: float = ZIEL) -> dict:
    """Die vier nötigen Läufe je Variante für eine Mittelwertlage (σ = 1)."""
    return {
        "wahl": kleinstes_n(lambda n: p_richtig(mu, n), ziel),
        "gut": kleinstes_n(lambda n: p_gut(mu, n, delta), ziel),
        "wert": kleinstes_n(lambda n: p_wert(mu, n, delta), ziel),
        "alle": kleinstes_n(lambda n: p_alle(mu, n, delta), ziel),
    }
