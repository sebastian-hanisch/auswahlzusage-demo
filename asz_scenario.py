"""Synthetische Beispiele: Mittelwertlagen und Streuungen (größer ist besser, Streuung 1, die Beste steht in Variante 1 außer bei zufälligen Mitteln)."""

import numpy as np

import asz_constants as C
import asz_rng as R

ZWECK_LAGE = 21


def mittel_lage(lage: str, k: int, delta: float, seed: int = 0, ziehung: int = 0) -> np.ndarray:
    """Wahre Mittel der Lage. 'zufall' zieht k Werte aus N(0, 1) aus dem Strom (seed, Lage, ziehung)."""
    i = np.arange(k, dtype=np.float64)
    if lage == "lfc":
        return np.where(i == 0, 0.0, -delta)
    if lage == "knapp":
        return -i * delta / 5.0
    if lage == "weit":
        return np.where(i == 0, 0.0, -3.0 * delta)
    if lage == "treppe":
        return -i * delta
    if lage == "zweidelta":
        return np.where(i == 0, 0.0, -2.0 * delta)
    if lage == "treppe2":
        return -i * 2.0 * delta
    if lage == "zufall":
        return R.normal_bei(R.strom_start(seed, ZWECK_LAGE, ziehung), np.arange(k))
    raise ValueError(f"unbekannte Lage: {lage}")


def streuung(mu, laut: bool) -> np.ndarray:
    """Streuung 1 je Variante; mit `laut` streut die beste doppelt so stark."""
    s = np.ones(len(mu))
    if laut:
        s[int(np.argmax(mu))] = 2.0
    return s


def namen(k: int) -> list[str]:
    return [f"V{i + 1}" for i in range(k)]
