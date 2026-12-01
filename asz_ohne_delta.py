"""Auswahl ohne Indifferenzzone: Procedure 2 von Fan und Hong (WSC 2014), größerer Ertrag ist besser.

Mit a = −2·ln(2α/(k−1)) scheidet i bei n Läufen je Variante aus, wenn für ein anderes aktives j gilt
    Z_ij(n) < −g_ij(n),   Z_ij(n) = Σ_{r<=n} (X_ir − X_jr),   g_ij(n) = √( S²_ij(n) · [a + ln(n+1)] · (n+1) ),
wobei S²_ij(n) die Stichprobenvarianz der Differenzen aus allen n Läufen ist (laufend neu geschätzt, Teiler n−1). Gestartet wird mit n0 Läufen.

Die Zusage (PCS >= 1−α ohne Abstandsangabe) ist laut dem Papier **nur asymptotisch** (α → 0) bewiesen; dort für unabhängige Beobachtungen mit
endlicher Varianz und einer eindeutig besten Variante. Weil das Verfahren bei kleinem Abstand sehr lange laufen kann, gibt es hier eine Grenze
(`max_n` Läufe je Variante); dann wird das größte Mittel unter den noch aktiven gewählt und die Wiederholung als abgebrochen gezählt."""

import math
from dataclasses import dataclass

import numpy as np

import asz_quellen as Q
import asz_rinott as RI

MAX_N = 20_000
PUFFER = 64


@dataclass
class OhneDeltaErgebnis:
    wahl: np.ndarray            # (M,)
    N: np.ndarray               # (M, k)
    abgebrochen: np.ndarray     # (M,)

    @property
    def laeufe(self) -> np.ndarray:
        return self.N.sum(axis=1)


def konstante_a(k: int, alpha: float = 0.05) -> float:
    return -2.0 * math.log(2.0 * alpha / (k - 1))


def grenze(s2, n: int, a: float):
    """g(n) = √( S² · [a + ln(n+1)] · (n+1) )."""
    return np.sqrt(np.maximum(s2, 0.0) * (a + math.log(n + 1.0)) * (n + 1.0))


def schritt(summen, aktiv, g):
    """i scheidet aus, wenn für ein aktives j: Summe_j − Summe_i > g_ij. summen, aktiv: (m, c); g: (m, c, c)."""
    schlaegt = (summen[:, None, :] - g) > summen[:, :, None]
    raus = (schlaegt & aktiv[:, None, :]).any(axis=2) & aktiv
    return aktiv & ~raus


def paar_varianzen(Q2, s, n: int):
    """S²_ij(n) aus den Kreuzproduktsummen Q2 (m, c, c) und Summen s (m, c) zentrierter Beobachtungen."""
    d = np.einsum("mii->mi", Q2)
    quad = d[:, :, None] + d[:, None, :] - 2.0 * Q2
    diff = s[:, :, None] - s[:, None, :]
    return np.maximum(quad - diff * diff / n, 0.0) / (n - 1)


def ohne_delta(quelle, M: int, k: int, n0: int = 20, alpha: float = 0.05, max_n: int = MAX_N, wdh0: int = 0, tie_seed: int = 0) -> OhneDeltaErgebnis:
    """M Wiederholungen; Wiederholung m benutzt den Schlüssel wdh0 + m."""
    if n0 < 2:
        raise ValueError("n0 muss mindestens 2 sein")
    a = konstante_a(k, alpha)
    wahl = np.full(M, -1, dtype=np.int64)
    N = np.zeros((M, k), dtype=np.int64)
    abg = np.zeros(M, dtype=bool)
    gruppe = max(1, min(M, 1_000_000 // (k * n0), 400_000 // (k * k)))
    for g0 in range(0, M, gruppe):
        ids = np.arange(g0, min(g0 + gruppe, M))
        _gruppe(quelle, ids, wdh0 + ids, k, n0, a, max_n, tie_seed, wahl, N, abg)
    return OhneDeltaErgebnis(wahl, N, abg)


def _gruppe(quelle, ids, wdh, k, n0, a, max_n, tie_seed, wahl, N, abg):
    x = Q.block(quelle, wdh, k, 0, n0)
    m = ids.size
    mitte = x.mean(axis=2)                      # Verschiebung je Variante ändert S² nicht, verbessert aber die Rechengenauigkeit
    z = x - mitte[:, :, None]
    Q2 = np.einsum("mir,mjr->mij", z, z)
    zsum = z.sum(axis=2)
    summe = x.sum(axis=2)
    mu = mitte
    spalten = np.tile(np.arange(k), (m, 1))
    aktiv = np.ones((m, k), dtype=bool)
    u = RI.gleichstand_zahlen(tie_seed, wdh, k)
    n = n0
    lebt = np.ones(m, dtype=bool)

    def pruefe():
        nonlocal aktiv
        s2 = paar_varianzen(Q2, zsum, n)
        neu = schritt(summe, aktiv, grenze(s2, n, a))
        raus = aktiv & ~neu & lebt[:, None]
        if raus.any():
            mi, ci = np.nonzero(raus)
            N[ids[mi], spalten[mi, ci]] = n
        aktiv = neu

    def schliesse(fertig, abbruch):
        zi = np.nonzero(fertig)[0]
        if zi.size == 0:
            return
        werte = np.where(aktiv[zi], summe[zi] / n, -np.inf)
        col = RI.waehle(werte, u[zi[:, None], spalten[zi]], gueltig=aktiv[zi])
        wahl[ids[zi]] = spalten[zi, col]
        zeile, sp = np.nonzero(aktiv[zi])
        N[ids[zi][zeile], spalten[zi][zeile, sp]] = n
        if abbruch:
            abg[ids[zi]] = True

    pruefe()
    puffer, pstart = None, 0
    while True:
        fertig = lebt & (aktiv.sum(axis=1) <= 1)
        if fertig.any():
            schliesse(fertig, False)
            lebt &= ~fertig
        if not lebt.any():
            return
        if n >= max_n:
            schliesse(lebt, True)
            return
        if lebt.sum() <= 0.8 * lebt.size:
            k_ = np.nonzero(lebt)[0]
            ids, wdh, summe, aktiv, spalten, u, Q2, zsum, mu = (v[k_] for v in (ids, wdh, summe, aktiv, spalten, u, Q2, zsum, mu))
            lebt = lebt[k_]
            if puffer is not None:
                puffer = puffer[k_]
        amax = int(aktiv[lebt].sum(axis=1).max())
        cols = aktiv.shape[1]
        if cols > 3 and amax <= 0.7 * cols:
            ordnung = np.argsort(~aktiv, axis=1, kind="stable")[:, :amax]
            zeilen = np.arange(ids.size)[:, None]
            summe, aktiv, spalten, zsum, mu = (v[zeilen, ordnung] for v in (summe, aktiv, spalten, zsum, mu))
            Q2 = Q2[zeilen[:, :, None], ordnung[:, :, None], ordnung[:, None, :]]
            if puffer is not None:
                puffer = puffer[zeilen[:, :, None], ordnung[:, :, None], np.arange(puffer.shape[2])[None, None, :]]
        if puffer is None or n - pstart >= puffer.shape[2]:
            pstart = n
            J = (pstart + np.arange(min(PUFFER, max_n - n), dtype=np.int64))[None, None, :]
            starts = np.broadcast_to(quelle.starts(wdh[:, None], spalten), spalten.shape)[:, :, None]
            puffer = quelle.aus_start(starts, spalten[:, :, None], J, wdh[:, None, None])
        y = np.where(aktiv, puffer[:, :, n - pstart], 0.0)
        summe = summe + y
        zy = np.where(aktiv, puffer[:, :, n - pstart] - mu, 0.0)
        zsum = zsum + zy
        Q2 = Q2 + zy[:, :, None] * zy[:, None, :]
        n += 1
        pruefe()
