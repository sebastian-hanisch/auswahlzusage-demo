"""Vorrat an simulierten Schichten für die Lkw-Abfertigung.

Der eingefrorene Vorrat (`data/asz_vorrat.npz`) enthält 36 Spalten (alle Verteilungen) mit je 20 000 unabhängig simulierten Schichten (Kosten,
float32). Er wird von `tools/asz_make_pool.py` erzeugt. Beim Laden wird **jede Spalte auf die exakte Wahrheit verschoben**: Form, Streuung und
Schiefe bleiben, der Spaltenmittelwert wird exakt. Die Verfahren ziehen daraus mit Zurücklegen. Wer die Verschiebung nicht will, lädt `roh=True`.

Jeder Block von 2 000 Schichten hat einen eigenen Zufallsstrom (Zufalls-Seed, Verteilung, Blocknummer); einzelne Blöcke lassen sich also ohne den Rest
nachrechnen (`--check`)."""

import hashlib
from pathlib import Path

import numpy as np

import asz_quellen as Q
import asz_vehikel as V

DATEI = Path(__file__).resolve().parent / "data" / "asz_vorrat.npz"
ZEILEN = 20_000
BLOCK = 2_000
VORRAT_SEED = 20261130


def erzeuge_spalte_block(s, block_nr: int, seed: int = VORRAT_SEED, groesse: int = BLOCK):
    """Ein Block unabhängiger Schichten einer Verteilung: (kosten, abgewiesen)."""
    return V.simuliere_schichten(s, groesse, seed, block_nr)


def erzeuge_spalte(s, zeilen: int = ZEILEN, seed: int = VORRAT_SEED):
    """`zeilen` Schichten (Vielfaches der Blockgröße) einer Verteilung: (kosten, abgewiesen)."""
    if zeilen % BLOCK:
        raise ValueError(f"zeilen muss ein Vielfaches von {BLOCK} sein")
    teile = [erzeuge_spalte_block(s, b, seed) for b in range(zeilen // BLOCK)]
    return np.concatenate([t[0] for t in teile]), np.concatenate([t[1] for t in teile])


def verschiebe_auf_wahrheit(kosten, wahrheit):
    """Spalten so verschieben, dass ihr Mittelwert der exakten Wahrheit entspricht. Gibt (verschobene Werte, Verschiebung je Spalte) zurück."""
    kosten = np.asarray(kosten, dtype=np.float64)
    verschiebung = np.asarray(wahrheit, dtype=np.float64) - kosten.mean(axis=0)
    return kosten + verschiebung, verschiebung


def pruefsumme(roh) -> str:
    return hashlib.sha256(np.ascontiguousarray(roh, dtype=np.float32).tobytes()).hexdigest()


class Vorrat:
    """Geladener Vorrat. `kosten` hat die Form (Zeilen, 36), Spalten in der Reihenfolge von `asz_vehikel.alle_verteilungen()`."""

    def __init__(self, roh, wahrheit, verschieben: bool = True):
        self.verteilungen = V.alle_verteilungen()
        self.wahrheit = np.asarray(wahrheit, dtype=np.float64)
        if verschieben:
            self.kosten, self.verschiebung = verschiebe_auf_wahrheit(roh, self.wahrheit)
        else:
            self.kosten = np.asarray(roh, dtype=np.float64)
            self.verschiebung = np.zeros(self.wahrheit.size)

    def spalten(self, k: int):
        """Spaltenindizes zur Variantenzahl 15 oder 36."""
        return np.array([self.verteilungen.index(s) for s in V.verteilungen(k)])

    def ertrag(self, k: int):
        """Erträge (Zeilen, k) für die Verteilungen zu k, größer ist besser."""
        return V.ertrag(self.kosten[:, self.spalten(k)])

    def wahrheit_ertrag(self, k: int):
        return V.ertrag(self.wahrheit[self.spalten(k)])

    def quelle(self, k: int, seed: int):
        """Beobachtungsquelle (unabhängiges Ziehen mit Zurücklegen)."""
        return Q.VorratQuelle(self.ertrag(k), seed)


def lade(pfad=DATEI, roh: bool = False) -> Vorrat:
    with np.load(pfad) as d:
        return Vorrat(d["kosten"], d["wahrheit"], verschieben=not roh)
