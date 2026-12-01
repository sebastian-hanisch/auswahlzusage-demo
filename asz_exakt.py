"""Rinotts Verfahren für unabhängige, normale Läufe ohne Simulation gerechnet (Quadratur).

Die Idee ist eine Standardumformung: N_i hängt nur an S_i², und S_i² ist unabhängig vom Mittel der ersten Stufe. Bei gegebenem N_i ist das
Gesamtmittel deshalb normal mit Mittel mu_i und Varianz sigma_i²/N_i. N_i = max(n0, ⌈h²·S_i²/δ²⌉) mit (n0−1)·S_i²/sigma_i² ~ χ²(n0−1), also ist
die Verteilung von N_i exakt bekannt. Für jede Mittelwertlage folgen daraus die Wahrscheinlichkeit, dass Variante i gewählt wird,
P_i = ∫ f_i(x) Π_{j≠i} F_j(x) dx, und die erwarteten Läufe.

Numerik: N-Werte oberhalb 400 werden in Gruppen von höchstens 0,2 % relativer Breite zusammengefasst (der Mittelwert wird mit dem mittleren N der
Gruppe gerechnet); Dichte und Verteilungsfunktion liegen auf einem Gitter, das in der Mitte fein ist (sinh-Abbildung); dazwischen kubisch
interpoliert; Integration per Trapezregel in der Gitterkoordinate. Die Tests prüfen die Genauigkeit gegen ein viermal feineres Gitter
und gegen ein Nachspielen mit Einzelbeobachtungen."""

import math
from functools import lru_cache

import numpy as np

import asz_konstanten as K

TOL_GLEICH = 1e-9           # Gleichheit von Mittelwerten (Gleitkomma)
BIN_AB = 400                # darüber werden N-Werte zusammengefasst
BIN_REL = 0.002             # höchste relative Breite einer Gruppe
GITTER = 1601               # Stützstellen für Dichte und Verteilungsfunktion
STRECKUNG = 4.0             # sinh-Streckung des Gitters
WEITE = 7.0                 # Gitterweite in Standardabweichungen des breitesten Mittels


def gute_menge(mu, delta: float):
    """Varianten, die weniger als δ hinter der besten liegen (die beste gehört dazu). Genau δ dahinter zählt nicht."""
    mu = np.asarray(mu, dtype=np.float64)
    beste = mu.max()
    return (mu > beste - delta + TOL_GLEICH) | (mu >= beste - TOL_GLEICH)


def ist_zugesagt(mu, delta: float) -> bool:
    """Gilt Rinotts PCS-Zusage? Nur wenn die beste mindestens δ vor der zweitbesten liegt (dann ist die gute Menge genau die beste)."""
    return int(gute_menge(mu, delta).sum()) == 1


def n_verteilung(n0: int, delta: float, h: float, sigma: float, bin_ab: int = BIN_AB, rel: float = BIN_REL):
    """Verteilung von N = max(n0, ⌈h²·S²/δ²⌉): (n, p, erwartetes N). Die erwarteten Läufe kommen aus der ungruppierten Verteilung."""
    nu = n0 - 1
    c = nu * delta * delta / (h * h * sigma * sigma)        # P(N <= n) = P(chi² <= c·n) für n >= n0
    nmax = max(n0, 1)
    while 1.0 - float(K.chi2_cdf(c * nmax, nu)) > 1e-12:
        nmax = int(nmax * 1.2) + 2
    ns = np.arange(n0, nmax + 1, dtype=np.int64)
    F = K.chi2_cdf(c * ns, nu)
    p = np.diff(np.concatenate([[0.0], F]))
    p = np.maximum(p, 0.0)
    p /= p.sum()
    erwartet = float(ns @ p)
    if nmax <= bin_ab:
        return ns.astype(np.float64), p, erwartet
    grenzen = [n0]
    n = n0
    while n <= nmax:
        n += 1 if n < bin_ab else max(1, int(n * rel))
        grenzen.append(n)
    idx = np.searchsorted(np.array(grenzen), ns, side="right") - 1
    pg = np.bincount(idx, weights=p)
    ng = np.bincount(idx, weights=p * ns)
    gueltig = pg > 0
    return ng[gueltig] / pg[gueltig], pg[gueltig], erwartet


class Verteilung:
    """Verteilung von (Gesamtmittel − mu) als Mischung von Normalverteilungen: Dichte f und Verteilungsfunktion F auf einem sinh-Gitter."""

    def __init__(self, n, p, sigma: float, n_min: float | None = None, gitter: int = GITTER):
        n = np.asarray(n, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64)
        n_min = float(n.min()) if n_min is None else float(n_min)
        self.W = WEITE * sigma / math.sqrt(n_min)
        self.c = STRECKUNG
        self.t = np.linspace(-1.0, 1.0, gitter)
        self.u = self.W * np.sinh(self.c * self.t) / math.sinh(self.c)
        self.du = self.W * self.c * np.cosh(self.c * self.t) / math.sinh(self.c)     # du/dt
        r = np.sqrt(n) / sigma
        f = np.zeros(gitter)
        F = np.zeros(gitter)
        for a in range(0, n.size, 256):
            z = self.u[:, None] * r[None, a:a + 256]
            F += K.Phi(z) @ p[a:a + 256]
            f += K.phi(z) @ (p[a:a + 256] * r[a:a + 256])
        self.f, self.F = f, F

    def cdf(self, x):
        """F an beliebigen Stellen (kubische Hermite-Interpolation mit der bekannten Dichte; außerhalb des Gitters 0 bzw. 1)."""
        x = np.asarray(x, dtype=np.float64)
        s = np.arcsinh(x * math.sinh(self.c) / self.W) / self.c
        n = self.t.size
        pos = (s + 1.0) / 2.0 * (n - 1)
        i = np.clip(pos.astype(np.int64), 0, n - 2)
        x0, x1 = self.u[i], self.u[i + 1]
        h = x1 - x0
        tt = np.clip((x - x0) / h, 0.0, 1.0)
        f0, f1 = self.F[i], self.F[i + 1]
        d0, d1 = self.f[i] * h, self.f[i + 1] * h
        c2 = 3.0 * (f1 - f0) - 2.0 * d0 - d1
        c3 = 2.0 * (f0 - f1) + d0 + d1
        wert = f0 + tt * (d0 + tt * (c2 + tt * c3))
        wert = np.where(x <= self.u[0], 0.0, wert)
        return np.where(x >= self.u[-1], 1.0, np.clip(wert, 0.0, 1.0))


@lru_cache(maxsize=256)
def rinott_verteilung(n0: int, delta: float, h: float, sigma: float):
    """(Verteilung des Gesamtmittels, erwartete Läufe je Variante) für eine Variante mit Streuung sigma."""
    n, p, erwartet = n_verteilung(n0, delta, h, sigma)
    return Verteilung(n, p, sigma, n_min=n0), erwartet


@lru_cache(maxsize=256)
def normal_verteilung(n: float, sigma: float):
    """Verteilung des Mittels aus genau n Läufen (Bechhofer: n ist fest)."""
    return Verteilung(np.array([n]), np.array([1.0]), sigma)


def wahl_wahrscheinlichkeiten(mu, verteilungen, aussen_schritt: int = 4):
    """P(Variante i hat das größte Mittel) = ∫ f_i(u) Π_{j≠i} F_j(u + mu_i − mu_j) du.

    mu: (k,), verteilungen: Liste mit einer `Verteilung` je Variante (gleiche Objekte werden zusammengefasst). Varianten mit gleichem Mittel und
    gleicher Verteilung bilden eine Gruppe und werden nur einmal gerechnet."""
    mu = np.round(np.asarray(mu, dtype=np.float64), 12)
    k = mu.size
    if len(verteilungen) != k:
        raise ValueError("eine Verteilung je Variante")
    gruppen: dict = {}
    for i in range(k):
        gruppen.setdefault((float(mu[i]), id(verteilungen[i])), []).append(i)
    liste = [(m, verteilungen[idx[0]], idx) for (m, _), idx in gruppen.items()]
    verteilungs_objekte: dict = {}
    for _, v, _idx in liste:
        verteilungs_objekte[id(v)] = v
    P = np.empty(k)
    for g, (mg, vg, idx_g) in enumerate(liste):
        u = vg.u[::aussen_schritt]
        gewicht = (vg.du * (vg.t[1] - vg.t[0]))[::aussen_schritt] * aussen_schritt
        gewicht[0] /= 2.0
        gewicht[-1] /= 2.0
        integrand = vg.f[::aussen_schritt].copy()
        if len(idx_g) > 1:
            integrand *= vg.cdf(u) ** (len(idx_g) - 1)
        # alle Gegnergruppen mit derselben Verteilung auf einmal auswerten
        unmoeglich = False
        for vid, v in verteilungs_objekte.items():
            andere = [(mg - mh, len(idx_h)) for h, (mh, vh, idx_h) in enumerate(liste) if h != g and id(vh) == vid]
            if not andere:
                continue
            verschiebung = np.array([d for d, _ in andere])
            anzahl = np.array([c for _, c in andere], dtype=np.float64)
            # Gegner, deren Verteilungsfunktion über das ganze Integrationsintervall 0 bzw. 1 ist, brauchen keine Rechnung
            if np.any(verschiebung <= -(vg.W + v.W)):
                unmoeglich = True
                break
            rechnen = verschiebung < vg.W + v.W
            if not rechnen.any():
                continue
            verschiebung, anzahl = verschiebung[rechnen], anzahl[rechnen]
            werte = v.cdf(u[None, :] + verschiebung[:, None])
            integrand *= np.prod(np.where(anzahl[:, None] == 1.0, werte, werte ** anzahl[:, None]), axis=0)
        P[idx_g] = 0.0 if unmoeglich else float(integrand @ gewicht)
    return P


def pcs_pgs(P, mu, delta: float):
    """(PCS, PGS) aus den Wahlwahrscheinlichkeiten: PCS = beste (bei Gleichstand an der Spitze zählen alle besten), PGS = gute Menge."""
    mu = np.asarray(mu, dtype=np.float64)
    beste = mu >= mu.max() - TOL_GLEICH
    return float(P[beste].sum()), float(P[gute_menge(mu, delta)].sum())


class RinottExakt:
    """Rinott für eine Aufgabe: sigma je Variante (Zahl oder Feld), dann beliebige Mittelwertlagen."""

    def __init__(self, k: int, n0: int, delta: float, sigma=1.0, alpha: float = 0.05, h: float | None = None):
        self.k, self.n0, self.delta = k, n0, float(delta)
        self.h = K.rinott_h(k, n0, 1.0 - alpha) if h is None else float(h)
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (k,)).copy()
        paare = [rinott_verteilung(n0, self.delta, self.h, float(s)) for s in self.sigma]
        self.verteilungen = [v for v, _ in paare]
        self.laeufe_je = np.array([e for _, e in paare])

    @property
    def erwartete_laeufe(self) -> float:
        """Erwartete Läufe über alle Varianten, erste Stufe mitgezählt."""
        return float(self.laeufe_je.sum())

    def wahrscheinlichkeiten(self, mu, aussen_schritt: int = 4):
        return wahl_wahrscheinlichkeiten(mu, self.verteilungen, aussen_schritt)

    def pcs_pgs(self, mu):
        return pcs_pgs(self.wahrscheinlichkeiten(mu), mu, self.delta)
