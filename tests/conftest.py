"""Gemeinsame Fixtures: die Mini-Instanz (Rinott von Hand, k = 3, n0 = 5, δ = 1) und eine Quelle mit festen Beobachtungen."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FesteQuelle:
    """Beobachtung j der Variante i ist daten[i][j] (gleich in jeder Wiederholung); zum Nachrechnen von Hand."""

    def __init__(self, daten):
        laenge = max(len(z) for z in daten)
        self.daten = np.array([list(z) + [np.nan] * (laenge - len(z)) for z in daten], dtype=float)

    def starts(self, wdh, var):
        wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
        return np.zeros(wdh.shape, dtype=np.uint64)

    def aus_start(self, start, var, j, wdh=None):
        x = self.daten[np.asarray(var), np.asarray(j)]
        assert not np.any(np.isnan(x)), "Quelle über ihr Ende hinaus gelesen"
        return np.broadcast_to(x, np.broadcast_shapes(np.shape(start), x.shape))      # wie die echten Quellen: Form aus allen Eingaben


ERSTE_STUFE = {"A": [10, 12, 14, 12, 12], "B": [9, 13, 11, 8, 14], "C": [10, 10, 11, 9, 10]}
UMFANG_HAND = {"A": 31, "B": 100, "C": 8}
ZWEITE_SUMMEN = {"A": 306.0, "B": 1180.0, "C": 31.0}


@pytest.fixture
def handinstanz():
    """Die drei Varianten der Handrechnung; die zweite Stufe liefert konstante Werte mit den Summen 306, 1180 und 31."""
    daten = []
    for name, erste in ERSTE_STUFE.items():
        rest = UMFANG_HAND[name] - 5
        daten.append(erste + [ZWEITE_SUMMEN[name] / rest] * rest)
    return FesteQuelle(daten)
