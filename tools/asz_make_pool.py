"""Erzeugt den eingefrorenen Vorrat `data/asz_vorrat.npz` (36 Verteilungen × 20 000 unabhängige Schichten, Kosten als float32) und die exakte Wahrheit.

    python tools/asz_make_pool.py            # neu erzeugen (rund eine bis zwei Minuten)
    python tools/asz_make_pool.py --check    # Form, Prüfsumme, Wahrheit und eine neu gerechnete Teilmenge (3 Verteilungen, je ein Block)"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asz_vehikel as V  # noqa: E402
import asz_vorrat as W  # noqa: E402

CHECK_SPALTEN = ((3, 3, 4), (8, 1, 1), (2, 5, 3))
CHECK_BLOECKE = (0, 7, 3)


def erzeuge():
    vert = V.alle_verteilungen()
    t0 = time.time()
    wahrheit = V.wahrheit_alle(vert)
    roh = np.empty((W.ZEILEN, len(vert)), dtype=np.float32)
    for i, s in enumerate(vert):
        kosten, _ = W.erzeuge_spalte(s)
        roh[:, i] = kosten
        print(f"{V.name(s)}  Mittel {kosten.mean():9.3f}  exakt {wahrheit[i]:9.3f}  ({time.time() - t0:.0f} s)", flush=True)
    W.DATEI.parent.mkdir(exist_ok=True)
    np.savez_compressed(W.DATEI, kosten=roh, wahrheit=wahrheit, pruefsumme=np.array(W.pruefsumme(roh)), seed=np.array(W.VORRAT_SEED))
    bericht(roh, wahrheit)
    print(f"geschrieben: {W.DATEI} ({W.DATEI.stat().st_size / 1e6:.2f} MB)")


def bericht(roh, wahrheit):
    mittel = roh.astype(np.float64).mean(axis=0)
    se = roh.astype(np.float64).std(axis=0, ddof=1) / np.sqrt(roh.shape[0])
    z = (mittel - wahrheit) / se
    vv = np.abs(mittel - wahrheit)
    print(f"größte Verschiebung auf die Wahrheit: {vv.max():.4f} (Verteilung {V.name(V.alle_verteilungen()[int(vv.argmax())])}); "
          f"größtes |z| {np.abs(z).max():.2f}, RMS z {np.sqrt(np.mean(z ** 2)):.2f}")


def pruefe() -> int:
    fehler = []
    with np.load(W.DATEI) as d:
        roh, wahrheit, summe, seed = d["kosten"], d["wahrheit"], str(d["pruefsumme"]), int(d["seed"])
    vert = V.alle_verteilungen()
    if roh.shape != (W.ZEILEN, len(vert)) or roh.dtype != np.float32:
        fehler.append(f"Datenform {roh.shape} {roh.dtype}")
    if W.pruefsumme(roh) != summe:
        fehler.append("Prüfsumme stimmt nicht")
    if seed != W.VORRAT_SEED:
        fehler.append("anderer Zufalls-Seed")
    soll = V.wahrheit_alle(vert)
    if not np.allclose(soll, wahrheit, rtol=0, atol=1e-8):
        fehler.append("gespeicherte Wahrheit weicht ab")
    for s, b in zip(CHECK_SPALTEN, CHECK_BLOECKE):
        neu, _ = W.erzeuge_spalte_block(s, b)
        alt = roh[b * W.BLOCK:(b + 1) * W.BLOCK, vert.index(s)]
        # numpy-Logarithmus kann in der letzten Binärstelle abweichen: einzelne Schichten dürfen sich unterscheiden
        abweich = np.mean(np.abs(neu.astype(np.float32) - alt) > 1e-3)
        print(f"{V.name(s)} Block {b}: Anteil abweichender Schichten {abweich:.4f}, Mittel {neu.mean():.3f} gegen {alt.mean():.3f}")
        if abweich > 0.01:
            fehler.append(f"Block {b} von {V.name(s)} weicht ab")
    bericht(roh, wahrheit)
    print("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(pruefe())
    erzeuge()
