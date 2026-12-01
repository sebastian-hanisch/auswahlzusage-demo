"""AppTest über alle Presets und die Ränder der Regler: keine Fehler, und die Verdikt-Zeilen passen zu den Zahlen daneben."""

import itertools
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import asz_constants as C
import asz_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
ARTEN = ("success", "info", "warning", "error")


def _app():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def meldungen(at):
    return [(art, m.value) for art in ARTEN for m in getattr(at, art)]


def finde(at, teil):
    treffer = [(a, t) for a, t in meldungen(at) if teil in t]
    assert treffer, (teil, meldungen(at))
    return treffer


ERWARTET = {
    "Ungünstigste Lage": [("success", "Die **PCS ist zugesagt**"), ("success", "Beide halten"),
                          ("info", "gegen dieses KN kostet der Verzicht auf δ das"), ("info", "Wer δ = 1 angegeben hätte, käme mit KN auf")],
    "Viele knapp dahinter": [("warning", "4 weitere Varianten liegen weniger als δ hinter der besten: Die **PCS ist nicht zugesagt** und liegt bei 63,1 %")],
    "Eine weit vorn": [("success", "hier über 99,9 %")],
    "Beste streut doppelt": [("warning", "**Bechhofer fällt auf PCS 82,4 %**, Rinott liegt bei 96,4 %")],
    "Ohne δ, Abstand δ": [("info", "sagt auch KN die PCS zu; ohne δ kostet das")],
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwarteten_verdikte(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    for art, teil in ERWARTET.get(name, []):
        assert any(a == art for a, _ in finde(at, teil)), (name, teil)


def test_lkw_preset_zeigt_die_lkw_lage():
    at = _app()
    at.sidebar.button(key="preset_Lkw-Abfertigung, δ = 5").click().run()
    assert not at.exception and not at.error
    finde(at, "Die Kosten sind schief: Beides ist hier gemessen, nicht zugesagt")
    finde(at, "weit innerhalb δ = 5")
    assert any("Dieses Experiment rechnet nur synthetische Lagen" in i.value for i in at.info)
    assert any("verschoben" in c.value for c in at.caption)


def test_experiment_1_verdikt_an_der_voreinstellung():
    at = _app()
    treffer = finde(at, "Die richtige Wahl braucht das 2,0-Fache")
    assert any(a == "info" for a, _ in treffer)


def test_experiment_1_beste_2delta_vorn():
    at = _app()
    at.selectbox(key="e1_lage").set_value("zweidelta").run()
    assert not at.exception
    assert any(a == "success" for a, _ in finde(at, "Auch die beste zu wählen braucht hier weniger Läufe als der genaue Wert (1,4-fach)"))


@pytest.mark.parametrize("lage", C.LAGEN)
def test_jede_lage_laeuft(lage):
    at = _app()
    at.sidebar.selectbox(key="lage_wahl").set_value(lage).run()
    assert not at.exception and not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("k,delta,n0", list(itertools.product((2, 25), (0.25, 1.0), (5, 640))))
def test_ecken_der_seitenleiste(k, delta, n0):
    at = _app()
    at.sidebar.select_slider(key="k_synth").set_value(k)
    at.sidebar.select_slider(key="delta_synth").set_value(delta)
    at.sidebar.select_slider(key="n0_wahl").set_value(n0)
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("k,dl,n0", [(15, 1, 5), (15, 20, 640), (36, 1, 640), (36, 20, 5)])
def test_ecken_der_lkw_seitenleiste(k, dl, n0):
    at = _app()
    at.sidebar.selectbox(key="lage_wahl").set_value("lkw").run()
    at.sidebar.radio(key="k_lkw").set_value(k)
    at.sidebar.select_slider(key="delta_lkw").set_value(dl)
    at.sidebar.select_slider(key="n0_wahl").set_value(n0)
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("k,dl", list(itertools.product(C.K_LKW_WERTE, C.DELTA_LKW_WERTE)))
def test_experiment_3_jede_zelle(k, dl):
    at = _app()
    at.radio(key="e3_k").set_value(k)
    at.select_slider(key="e3_delta").set_value(dl)
    at.run()
    assert not at.exception and not at.error
    if (k, dl) == (36, 1):
        assert any("nicht gemessen" in i.value for i in at.info)
    else:
        finde(at, "Gewählt wurde (3,3,4)")


@pytest.mark.parametrize("dl", C.DELTA_LKW_WERTE)
def test_experiment_1_lkw_jedes_delta(dl):
    at = _app()
    at.select_slider(key="e1_delta_lkw").set_value(dl).run()
    assert not at.exception and not at.error


@pytest.mark.parametrize("lage,k,d", list(itertools.product(C.E1_LAGEN, (2, 50), (0.1, 1.0))))
def test_experiment_1_ecken(lage, k, d):
    at = _app()
    at.selectbox(key="e1_lage").set_value(lage)
    at.slider(key="e1_k").set_value(k)
    at.select_slider(key="e1_delta").set_value(d)
    at.run()
    assert not at.exception and not at.error


@pytest.mark.parametrize("k,n0,sigma", list(itertools.product((2, 100), (5, 80), (1, 2))))
def test_experiment_4_ecken(k, n0, sigma):
    at = _app()
    at.select_slider(key="e4_k").set_value(k)
    at.select_slider(key="e4_n0").set_value(n0)
    at.radio(key="e4_sigma").set_value(sigma)
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("gap", C.E5_GAPS)
def test_experiment_5_jeder_abstand(gap):
    at = _app()
    at.select_slider(key="e5_gap").set_value(gap).run()
    assert not at.exception and not at.error
    if gap < C.E5_DELTA:
        finde(at, "eingestellte KN keine PCS zu")
    verfahren = next(list(d.value["Verfahren"]) for d in at.dataframe if "Herkunft" in d.value.columns)
    assert ("KN für δ = 1, n0 = 10" in verfahren) == (gap > C.E5_DELTA) == ("KN für δ = 1, n0 = 20" in verfahren)
    assert verfahren[0] == "KN für δ = 0,5, n0 = 20"


def test_zufaellige_mittel_mit_lauter_bester():
    at = _app()
    at.sidebar.selectbox(key="lage_wahl").set_value("zufall").run()
    at.sidebar.checkbox(key="laut").set_value(True).run()
    assert not at.exception and not at.error
    finde(at, "gezogene Lagen")


def test_zufalls_seed_aendert_den_lauf():
    at = _app()
    vorher = at.dataframe[1].value.to_dict()
    at.sidebar.number_input(key="seed_input").set_value(12345).run()
    assert not at.exception
    assert at.dataframe[1].value.to_dict() != vorher


def test_pdf_entsteht_auf_klick():
    at = _app()
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    daten = at.session_state["pdf"][1]
    assert daten[:4] == b"%PDF" and len(daten) > 1000


def test_permalink_laedt_die_einstellungen():
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["lage"] = "knapp"
    at.query_params["k"] = "5"
    at.query_params["a_gap"] = "0.25"
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="lage_wahl").value == "knapp"
    assert at.sidebar.select_slider(key="k_synth").value == 5
    assert at.select_slider(key="e5_gap").value == 0.25


def test_jedes_benannte_verfahren_steht_in_der_erklaertabelle():
    at = _app()
    tabelle = at.dataframe[0].value
    assert list(tabelle["Verfahren"]) == ["Rinott", "Bechhofer", "KN (Kim und Nelson)", "ohne δ (Fan und Hong)"]
    assert P.SETTING_SPECS                                             # Regler vorhanden
