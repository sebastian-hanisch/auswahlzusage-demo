"""Presets: Vollständigkeit, gültige Werte, Voreinstellung = Standard, verschiedene Einstellungen je Preset; Permalink."""

import pytest

import asz_constants as C
import asz_evaluation as ev
import asz_presets as P


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_gueltige_optionen():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options:
                assert preset[key] in spec.options, (name, key)
            elif spec.lo is not None:
                assert spec.lo <= preset[key] <= spec.hi


def test_alle_presets_unterscheiden_sich():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_erstes_preset_ist_die_voreinstellung():
    erstes = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert erstes[key] == P.SETTING_SPECS[state_key].default, key


def test_settings_standard_entspricht_dem_ersten_preset():
    s = ev.Settings()
    erstes = next(iter(C.PRESETS.values()))
    for name in ("lage", "k", "delta", "n0", "laut", "k_lkw", "delta_lkw", "seed"):
        assert getattr(s, name) == erstes[name], name


def test_jeder_regler_hat_einen_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_url_namen_sind_eindeutig():
    namen = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(namen)) == len(namen)


@pytest.mark.parametrize("state_key,roh,soll", [
    ("k_synth", "7", 5), ("k_synth", "999", 25), ("delta_synth", "0.3", 0.25), ("n0_wahl", "1", 5), ("lage_wahl", "lkw", "lkw"),
    ("lage_wahl", "quatsch", None), ("seed_input", "-5", 0), ("seed_input", "99999999", C.SEED_MAX), ("seed_input", "abc", None),
    ("delta_synth", "nan", None), ("laut", "1", True), ("laut", "nein", False), ("e5_gap", "0.06", 0.0625)])
def test_permalink_rastet_ein(state_key, roh, soll):
    assert P.einrasten(P.SETTING_SPECS[state_key], roh) == soll
