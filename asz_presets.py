"""Permalink (Begrenzen und Einrasten), Presets (Schnellstart in der Seitenleiste) und Zufalls-Seed-Button.

Regler, die je nach Beispiel ausgeblendet sind (KEPT), behalten ihren Wert in einem eigenen Schlüssel: Permalink und Preset legen ihn nur dort ab,
und `seed_widget` holt ihn unmittelbar vor dem Zeichnen zurück."""

import random
from dataclasses import dataclass

import streamlit as st

import asz_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple = ()


def _wahl(url, caster, default, options):
    return SettingSpec(url, caster, default, options=tuple(options))


def _bool(text):
    return str(text).lower() in ("1", "true", "wahr", "ja")


SETTING_SPECS = {
    "lage_wahl": _wahl("lage", str, C.DEFAULT_LAGE, C.LAGEN),
    "k_synth": _wahl("k", int, C.DEFAULT_K, C.K_WERTE),
    "delta_synth": _wahl("delta", float, C.DEFAULT_DELTA, C.DELTA_WERTE),
    "n0_wahl": _wahl("n0", int, C.DEFAULT_N0, C.N0_WERTE),
    "laut": SettingSpec("laut", _bool, False),
    "k_lkw": _wahl("kl", int, C.DEFAULT_K_LKW, C.K_LKW_WERTE),
    "delta_lkw": _wahl("dl", int, C.DEFAULT_DELTA_LKW, C.DELTA_LKW_WERTE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "e1_lage": _wahl("o_lage", str, C.E1_DEFAULT_LAGE, C.E1_LAGEN),
    "e1_k": SettingSpec("o_k", int, C.E1_DEFAULT_K, C.E1_K_MIN, C.E1_K_MAX),
    "e1_delta": _wahl("o_delta", float, C.E1_DEFAULT_DELTA, C.E1_DELTA_WERTE),
    "e1_delta_lkw": _wahl("o_dl", int, C.E1_DEFAULT_DELTA_LKW, C.DELTA_LKW_WERTE),
    "e3_k": _wahl("v_k", int, C.E3_DEFAULT_K, C.K_LKW_WERTE),
    "e3_delta": _wahl("v_delta", int, C.E3_DEFAULT_DELTA, C.DELTA_LKW_WERTE),
    "e4_k": _wahl("b_k", int, C.E4_DEFAULT_K, C.E4_K_WERTE),
    "e4_n0": _wahl("b_n0", int, C.E4_DEFAULT_N0, C.E4_N0_WERTE),
    "e4_sigma": _wahl("b_sigma", int, C.E4_DEFAULT_SIGMA, C.E4_SIGMA_WERTE),
    "e5_gap": _wahl("a_gap", float, C.E5_DEFAULT_GAP, C.E5_GAPS),
}
PRESET_KEYS = {
    "lage": "lage_wahl", "k": "k_synth", "delta": "delta_synth", "n0": "n0_wahl", "laut": "laut", "k_lkw": "k_lkw", "delta_lkw": "delta_lkw",
    "seed": "seed_input", "e1_lage": "e1_lage", "e1_k": "e1_k", "e1_delta": "e1_delta", "e1_delta_lkw": "e1_delta_lkw",
    "e3_k": "e3_k", "e3_delta": "e3_delta", "e4_k": "e4_k", "e4_n0": "e4_n0", "e4_sigma": "e4_sigma", "e5_gap": "e5_gap",
}
KEPT = {key: f"_kept_{key}" for key in ("k_synth", "delta_synth", "laut", "k_lkw", "delta_lkw")}


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Unmittelbar vor einem ausblendbaren Regler: fehlt sein Zustand, kommt der gemerkte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, roh):
    """Rohwert (aus der Adresszeile) umwandeln und auf Grenzen bzw. die nächste Option bringen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if isinstance(value, float) and value != value:
        return None
    if spec.options:
        if isinstance(spec.options[0], str):
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: abs(float(o) - float(value)))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf Grenzen und Optionen gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = einrasten(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, spec in SETTING_SPECS.items():
            v = wert(state_key)
            st.query_params[spec.url_param] = ("1" if v else "0") if isinstance(v, bool) else str(v)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)          # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(wert(state_key) == preset.get(preset_key_of.get(state_key), spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
