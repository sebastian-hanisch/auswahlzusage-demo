"""Eingefrorene Daten: Die Prüfläufe der Erzeugerskripte (Form, Prüfsumme, eine kleine neu gerechnete Teilmenge) müssen bestehen."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import asz_make_pool  # noqa: E402
import asz_make_tables  # noqa: E402

import asz_evaluation as ev  # noqa: E402
import asz_vorrat as W  # noqa: E402


def test_vorrat_pruefung():
    assert asz_make_pool.pruefe() == 0


def test_tabellen_pruefung():
    assert asz_make_tables.pruefe() == 0


def test_tabellen_pruefsumme_erkennt_aenderungen():
    d = json.loads(ev.TABELLEN.read_text(encoding="utf-8"))
    assert asz_make_tables.pruefsumme(d) == d["pruefsumme"]
    d["vehikel_rinott"]["15|5"]["20"]["x"] += 1
    assert asz_make_tables.pruefsumme(d) != d["pruefsumme"]


@pytest.mark.parametrize("werkzeug", ["asz_make_tables.py", "asz_make_pool.py"])
def test_pruefaufruf_mit_umgeleiteter_cp1252_ausgabe(werkzeug):
    """Windows ohne UTF-8-Modus schreibt eine umgeleitete Ausgabe in cp1252; die Erzeuger geben Zeichen wie δ aus und dürfen daran nicht abbrechen."""
    umgebung = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    lauf = subprocess.run([sys.executable, str(ROOT / "tools" / werkzeug), "--check"], capture_output=True, env=umgebung, stdin=subprocess.DEVNULL,
                          timeout=600)
    assert lauf.returncode == 0, lauf.stderr.decode("utf-8", "replace")[-2000:]


def test_datendateien_sind_klein():
    assert W.DATEI.stat().st_size < 5_000_000 and ev.TABELLEN.stat().st_size < 500_000
