"""Kopierte Dateien stimmen mit ihrer Quelle überein, wenn die Quelle neben dem Repo liegt (sonst übersprungen).

* asz_rng.py: der obere Teil ist die wörtliche SplitMix64-Vorlage des Website-Repos (nur der Modul-Docstring und die zusätzlichen Importe unterscheiden sich).
* modul_frisch.py und seine Tests: wörtliche Kopie aus taktik-muster-demo."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
TAKTIK = ROOT.parent / "taktik-muster-demo"


def _ab(text: str, marke: str) -> str:
    return text[text.index(marke):]


@pytest.mark.skipif(not VORLAGE.is_file(), reason="Vorlage liegt nicht neben dem Repo")
def test_splitmix64_teil_ist_woertlich_die_vorlage():
    marke = "MASK = (1 << 64) - 1"
    vorlage = _ab(VORLAGE.read_text(encoding="utf-8"), marke).strip()
    kopie = _ab((ROOT / "asz_rng.py").read_text(encoding="utf-8"), marke)
    kopie = kopie[: kopie.index("# --- vektorisierte Fassung")].strip()
    assert kopie == vorlage


@pytest.mark.skipif(not (TAKTIK / "modul_frisch.py").is_file(), reason="taktik-muster-demo liegt nicht neben dem Repo")
def test_modul_frisch_ist_eine_kopie():
    assert (ROOT / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n") == (TAKTIK / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n")
    quelle = (TAKTIK / "tests" / "test_modul_frisch.py").read_text(encoding="utf-8").strip()
    kopie = (ROOT / "tests" / "test_modul_frisch.py").read_text(encoding="utf-8")
    assert kopie.startswith(quelle)          # dahinter steht nur der zusätzliche Aufbau-Test für app.py
