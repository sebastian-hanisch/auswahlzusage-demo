"""Bechhofers einstufiges Verfahren (gemeinsame, **bekannte** Varianz σ²): jede Variante bekommt n = ⌈2·h_B²·σ²/δ²⌉ Läufe.

Gewählt wird das größte Mittel. Die Zusage gilt, wenn die Läufe unabhängig und normal sind und alle Varianten die angenommene Streuung haben.
`pcs_pgs` rechnet auch die Fälle, in denen eine Variante eine andere Streuung hat als angenommen (dann ohne Zusage), exakt per Quadratur."""

import math

import numpy as np

import asz_exakt as E
import asz_konstanten as K


def umfang(k: int, delta: float, sigma: float = 1.0, alpha: float = 0.05) -> int:
    """Läufe je Variante nach Bechhofers Formel."""
    h = K.bechhofer_h(k, 1.0 - alpha)
    return max(1, math.ceil(2.0 * h * h * sigma * sigma / (delta * delta) * (1 - 1e-12)))


def pcs_pgs(mu, delta: float, sigma_wahr, sigma_angenommen: float = 1.0, alpha: float = 0.05):
    """(PCS, PGS, Läufe je Variante) exakt, wenn Bechhofer mit sigma_angenommen plant und die wahren Streuungen sigma_wahr sind."""
    mu = np.asarray(mu, dtype=np.float64)
    n = umfang(mu.size, delta, sigma_angenommen, alpha)
    sw = np.broadcast_to(np.asarray(sigma_wahr, dtype=np.float64), (mu.size,))
    vert = [E.normal_verteilung(float(n), float(s)) for s in sw]
    P = E.wahl_wahrscheinlichkeiten(mu, vert)
    pcs, pgs = E.pcs_pgs(P, mu, delta)
    return pcs, pgs, n
