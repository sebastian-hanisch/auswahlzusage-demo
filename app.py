# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Was wird eigentlich zugesagt? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Rinotts zweistufiges Verfahren wählt unter k Varianten mit verrauschten Läufen und verspricht 95 %. Die Demo zeigt, was davon zugesagt ist (richtige
Wahl nur in der Indifferenzzone, gute Wahl überall), rechnet es für normale Läufe exakt, prüft es an einer simulierten Lkw-Abfertigung und
vergleicht mit Bechhofer (bekannte Streuung) und einem Verfahren ohne Indifferenzzone.

Lauffähig mit: streamlit run app.py
"""

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import pandas as pd
import streamlit as st

import asz_constants as C
import asz_evaluation as ev
import asz_rinott as RI
import asz_vehikel as V
from asz_format import anteil, ganz, kurz, zahl
from asz_layout import dunkles_design, kopf_css
from asz_pdf_export import erstelle_pdf
from asz_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)
from asz_visualization import (
    build_herkunft,
    build_kurve_n0,
    build_lauf,
    build_ohne_delta,
    build_ordnen_balken,
    build_ordnen_lkw,
    build_vehikel_delta,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Was wird eigentlich zugesagt? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _lauf(settings):
    return ev.ein_lauf(settings)


@st.cache_data(show_spinner=False)
def _zusage(lage, k, delta, n0, laut, seed):
    return ev.zusage_lage(lage, k, delta, n0, laut, seed)


@st.cache_data(show_spinner=False)
def _zufall(k, delta, n0, laut, seed):
    return ev.zusage_zufall(k, delta, n0, laut, seed)


@st.cache_data(show_spinner=False)
def _kurve(lage, k, delta, laut, seed):
    return ev.kurve_n0(lage, k, delta, laut, seed)


@st.cache_data(show_spinner=False)
def _ordnen(lage, k, delta):
    return ev.ordnen_synthetisch(lage, k, delta)


@st.cache_data(show_spinner=False)
def _vehikel(k, delta, seed):
    return ev.vehikel_zeilen(k, delta, seed)


@st.cache_data(show_spinner=False)
def _vehikel_ein_lauf(k, delta, n0, seed):
    return ev.ein_lauf(ev.Settings(lage="lkw", k_lkw=k, delta_lkw=delta, n0=n0, seed=seed))


@st.cache_data(show_spinner=False)
def _herkunft(k, n0, sigma):
    return ev.herkunft(k, n0, sigma)


@st.cache_data(show_spinner=False)
def _preis():
    return ev.preis_tabelle()


@st.cache_data(show_spinner=False)
def _ohne_delta(gap, seed):
    return ev.ohne_delta_zeilen(gap, seed)


@st.cache_data(show_spinner=False)
def _kn_passend(gap, seed):
    return ev.kn_passend(gap, seed)


def _tabelle(df):
    st.dataframe(df, hide_index=True, width="stretch")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in asz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎯 Was wird eigentlich zugesagt?")
st.markdown(
    """
Eine Simulation liefert zu jeder Variante nur **verrauschte Läufe**. Wer die beste Variante sucht, fragt: Welche nimmt man, und was ist die Zusage „das ist die beste“ wert?
**Rinotts Verfahren** verspricht 95 %. Genau gelesen sind das zwei Zusagen: die **richtige Wahl** nur, wenn die beste mindestens **δ** vorn liegt, und eine **gute Wahl** in jeder Lage.
Unten folgen fünf Experimente, der Abschnitt **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/beste-variante-zusage-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Mehrere Varianten eines Ablaufs sollen verglichen werden, aber jede Probe in der Simulation fällt etwas anders aus. Welche nimmt man, und wie sicher ist die Wahl? **Rinotts Verfahren** probiert jede Variante erst ein paar Mal, gibt stärker schwankenden mehr Läufe und wählt das beste Mittel.

Dazu gehören zwei Zusagen. Liegt die beste klar vorn, wird sie sehr wahrscheinlich gewählt. In jeder Lage wird sehr wahrscheinlich eine gewählt, die **fast so gut** ist. Wie groß „klar vorn“ ist, legt man vorher fest. Beides gilt nur unter Annahmen an die Läufe. Dass die gewählte sehr wahrscheinlich die beste ist, folgt daraus nicht.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/beste-variante-zusage-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Rinott", expanded=True):
    st.markdown(
        """
1. **δ festlegen:** den Abstand, ab dem ein Unterschied zählt (**Indifferenzzone**, englisch indifference zone).
2. **Erste Stufe:** Jede Variante bekommt n0 Läufe; daraus wird ihre Stichprobenvarianz S² geschätzt.
3. **Zweite Stufe:** Variante i bekommt insgesamt N = max(n0, ⌈(h·S/δ)²⌉) Läufe (⌈ ⌉: aufrunden). Rinotts Konstante h hängt an n0, der Zahl der Varianten k und den 95 %.
4. **Wählen:** die Variante mit dem größten Mittel aus allen ihren Läufen. Nichts wird vorher gestrichen.

**Die zwei Zusagen**, beide nur für je Variante unabhängige, normalverteilte Läufe, unabhängige Varianten und ohne Aussieben:

* **PCS** (probability of correct selection, Wahrscheinlichkeit der richtigen Wahl): mindestens 95 %, **wenn die beste mindestens δ vorn liegt**.
* **PGS(δ)** (probability of good selection, gute Wahl): mit mindestens 95 % eine Variante, die **weniger als δ** hinter der besten liegt, **in jeder Lage**.

„Mit 95 % ist das die beste“ folgt daraus **nicht**.
"""
    )
    _tabelle(pd.DataFrame(
        [("Rinott", "zweistufig, mehr Läufe für stärker streuende Varianten, streicht nichts", "PCS in der Indifferenzzone, PGS(δ) in jeder Lage", "Hauptverfahren"),
         ("Bechhofer", "einstufig, gleich viele Läufe je Variante; die gemeinsame Streuung muss bekannt sein", "wie Rinott, wenn die angenommene Streuung stimmt",
          "Experiment 4"),
         ("KN (Kim und Nelson)", "streicht fortlaufend Varianten, braucht δ", "PCS in der Indifferenzzone; hier keine Zusage der guten Wahl", "Vergleich in Experiment 5"),
         ("ohne δ (Fan und Hong)", "streicht fortlaufend, mit einer Grenze, die mit der Laufzahl wächst; kein δ", "PCS ohne Abstandsangabe, nur asymptotisch bewiesen",
          "Experiment 5")],
        columns=["Verfahren", "was es tut", "Zusage", "wo in dieser Demo"]))
    st.caption("Dudewicz–Dalal ist ein verwandtes zweistufiges Verfahren mit gewichtetem Mittel und anderer Konstante. Es ist nicht Rinott und wird hier nicht gerechnet.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Beispiel für den Lauf oben und Experiment 2**")
    lage = st.selectbox("Beispiel", C.LAGEN, format_func=lambda x: C.LAGE_NAMEN[x], key="lage_wahl")
    st.caption(C.LAGE_KURZ[lage])
    if lage == "lkw":
        seed_widget("k_lkw")
        merke("k_lkw", st.radio("Zahl der Verteilungen", C.K_LKW_WERTE, key="k_lkw", horizontal=True,
                                help="15: jede Stufe mindestens 2 Arbeitskräfte; 36: jede Stufe mindestens 1."))
        seed_widget("delta_lkw")
        merke("delta_lkw", st.select_slider("δ in Kosten je Schicht", C.DELTA_LKW_WERTE, key="delta_lkw"))
    else:
        seed_widget("k_synth")
        merke("k_synth", st.select_slider("Varianten k", C.K_WERTE, key="k_synth"))
        seed_widget("delta_synth")
        merke("delta_synth", st.select_slider("δ (in Streuungen eines Laufs)", C.DELTA_WERTE, key="delta_synth", format_func=kurz))
        seed_widget("laut")
        merke("laut", st.checkbox("Die beste streut doppelt so stark", key="laut", help="Rinott darf das (ungleiche Streuungen sind erlaubt)."))
    st.select_slider("n0: Läufe je Variante in der ersten Stufe", C.N0_WERTE, key="n0_wahl",
                     help="Rinotts Zusage gilt für jedes n0 ab 2; n0 bestimmt, wie viele Läufe insgesamt nötig werden.")
    st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

sync_query_params()

settings = ev.Settings(lage=wert("lage_wahl"), k=int(wert("k_synth")), delta=float(wert("delta_synth")), n0=int(wert("n0_wahl")),
                       laut=bool(wert("laut")), k_lkw=int(wert("k_lkw")), delta_lkw=int(wert("delta_lkw")), seed=int(wert("seed_input")))
tab = ev.tabellen()
vorrat = ev.vorrat()


def _pool_satz(k):
    shift = float(abs(vorrat.verschiebung[vorrat.spalten(k)]).max())
    return (f"Vorrat: je Verteilung 20 000 unabhängig simulierte Schichten, jede Spalte auf die exakte Wahrheit verschoben (größte Verschiebung bei diesen {k} "
            f"Verteilungen {zahl(shift)}); gezogen wird mit Zurücklegen.")


# --- Primäransicht: ein Lauf ------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ein Lauf von Rinott")
with st.spinner("Rinott läuft …"):
    lauf = _lauf(settings)
fehler = RI.pruefe_ergebnis(lauf.ergebnis)
if fehler:
    st.error("Das Ergebnis verletzt eine Regel des Verfahrens: " + "; ".join(fehler))
e = lauf.ergebnis
wahr = lauf.anzeige(lauf.wahr)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gewählt", lauf.namen[lauf.wahl], delta="die beste" if lauf.ist_beste else ("gute Wahl" if lauf.ist_gut else "keine gute Wahl"), delta_color="off")
m2.metric(("Wahre Kosten" if lauf.lkw else "Wahrer Wert") + " der gewählten", zahl(wahr[lauf.wahl]),
          delta=f"{'+' if lauf.lkw else '-'}{zahl(lauf.abstand)} zur besten" if lauf.abstand > 0 else "beste", delta_color="off")
m3.metric("Läufe in diesem Lauf", ganz(e.laeufe[0]), delta="über alle Varianten", delta_color="off")
m4.metric("Rinotts h", zahl(e.h, 3), delta=f"k = {len(lauf.namen)}, n0 = {settings.n0}", delta_color="off")
kind, text = ev.verdict_lauf(lauf.namen[lauf.wahl], lauf.ist_beste, lauf.ist_gut, zahl(lauf.abstand), kurz(lauf.delta), lauf.namen[lauf.erste])
getattr(st, kind)(text)
st.plotly_chart(build_lauf(lauf), width="stretch", key="lauf_chart")
st.caption("Strich: wahrer " + ("Kostenwert" if lauf.lkw else "Wert") + "; Kreis: Mittel der ersten Stufe; Punkt: Gesamtmittel (rot: gewählt, grün: die beste). "
           "Grünes Band: weniger als δ hinter der besten. Unten die Läufe N je Variante."
           + (" " + _pool_satz(settings.k_lkw) if lauf.lkw else ""))
_tabelle(pd.DataFrame({
    "Variante": lauf.namen,
    "wahre Kosten" if lauf.lkw else "wahrer Wert": [zahl(v) for v in wahr],
    "Mittel Stufe 1": [zahl(v) for v in lauf.anzeige(e.mittel1[0])],
    "S² (Stufe 1)": [zahl(v, 3 if not lauf.lkw else 0) for v in e.s2[0]],
    "Läufe N": [ganz(v) for v in e.N[0]],
    "Gesamtmittel": [zahl(v) for v in lauf.anzeige(e.mittel[0])],
    "gewählt": ["✓" if i == lauf.wahl else "" for i in range(len(lauf.namen))],
}))
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    einstellungen = [("Beispiel", C.LAGE_NAMEN[settings.lage]), ("Varianten", str(len(lauf.namen))), ("delta", kurz(lauf.delta)),
                     ("n0", str(settings.n0)), ("Zufalls-Seed", str(settings.seed))]
    zusatz = []
    if not lauf.lkw and settings.lage != "zufall":
        z = _zusage(settings.lage, settings.k, settings.delta, settings.n0, settings.laut, settings.seed)
        zusatz.append(f"Exakt für diese Lage: PCS {anteil(z['pcs'])}, PGS {anteil(z['pgs'])}, erwartete Läufe {ganz(z['laeufe'])}.")
    st.session_state["pdf"] = (settings, erstelle_pdf("Was wird eigentlich zugesagt?", einstellungen, lauf, zusatz))
if st.session_state.get("pdf") and st.session_state["pdf"][0] == settings:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][1], file_name="auswahlzusage.pdf", mime="application/pdf", key="pdf_download")

st.markdown("---")

# --- Experiment 1: Ordnen und Messen -------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Ordnen und Messen sind zwei Genauigkeiten")
st.markdown("Jede Variante bekommt gleich viele Läufe n (kein Rinott). Wie viele braucht man für **95 %** richtige Wahl, für eine **gute** Wahl, dafür, dass das "
            "gemeldete Mittel **der gewählten** höchstens δ neben ihrem wahren Wert liegt, oder dasselbe für **alle** Varianten? Synthetisch: normale Läufe mit Streuung 1, "
            "exakt gerechnet (Quadratur, kein Zufall).")
s1, s2, s3 = st.columns(3)
e1_lage = s1.selectbox("Lage", C.E1_LAGEN, format_func=lambda x: C.E1_LAGE_NAMEN[x], key="e1_lage")
e1_k = s2.slider("Varianten k", *bounds("e1_k"), key="e1_k")
e1_delta = s3.select_slider("δ", C.E1_DELTA_WERTE, key="e1_delta", format_func=kurz)
r1 = _ordnen(e1_lage, e1_k, e1_delta)
st.plotly_chart(build_ordnen_balken(r1), width="stretch", key="e1_balken")
kind, text = ev.verdict_ordnen(r1["wahl"], r1["gut"], r1["wert"], r1["grenze"])
getattr(st, kind)(text)

st.markdown(f"**An der Lkw-Abfertigung** (15 Verteilungen, vorgerechnet aus dem Vorrat, {ganz(tab['ordnen_vehikel']['M'])} Wiederholungen, "
            f"bis {ganz(C.ORDNEN_MAX_LKW)} Schichten je Verteilung)")
e1_dl = st.select_slider("δ an der Lkw-Abfertigung (Kosten je Schicht)", C.DELTA_LKW_WERTE, key="e1_delta_lkw")
r2 = ev.ordnen_lkw(e1_dl)
c1, c2 = st.columns([2, 3])
c1.plotly_chart(build_ordnen_balken(r2), width="stretch", key="e1_lkw_balken")
c2.plotly_chart(build_ordnen_lkw(tab["ordnen_vehikel"], e1_dl), width="stretch", key="e1_lkw_kurven")
kind, text = ev.verdict_ordnen(r2["wahl"], r2["gut"], r2["wert"], r2["grenze"])
getattr(st, kind)(text)
fluch = tab["ordnen_vehikel"]["gewinnerfluch_n10"]
weitere = tab["ordnen_vehikel"]["innerhalb"][str(e1_dl)] - 1                    # die gespeicherte Zahl zählt die beste mit
st.caption(f"Neben der besten {'liegt' if weitere == 1 else 'liegen'} {weitere} weitere der 15 Verteilungen weniger als δ = {e1_dl} hinter ihr. "
           f"Bei 1 300 Schichten je Verteilung trifft die richtige Wahl erst {anteil(tab['ordnen_vehikel']['pcs_ende'])}. "
           f"Nebenbei der Gewinnerfluch (winner's curse): Mit 10 unabhängigen Schichten je Verteilung sind die gemeldeten Kosten der gewählten im Mittel "
           f"{zahl(fluch['mittel'], 1)} zu niedrig (Bestwert {zahl(tab['ordnen_vehikel']['kosten_beste'], 1)}). Wie oft eine Wahl aus Szenarien falsch ist und was das "
           "kostet, zeigt für eine stetige Nachfrage [stichprobenbaum-demo](https://github.com/sebastian-hanisch/stichprobenbaum-demo); hier geht es um die Zusage.")

st.markdown("---")

# --- Experiment 2: was die 95 % zusagen --------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Was die 95 % zusagen")
st.markdown("**Die Falle:** „95 %“ als „die gewählte ist mit 95 % die beste“ lesen. Hier wird für die Lage aus der Seitenleiste **exakt** gerechnet, wie oft Rinott "
            "die beste (PCS) und wie oft eine gute Variante (PGS) wählt.")
if settings.lage == "lkw":
    st.info("Dieses Experiment rechnet nur synthetische Lagen mit normalen Läufen exakt; die Schichtkosten sind nicht normal. Wählen Sie links eine synthetische "
            "Lage; für die Lkw-Abfertigung gilt Experiment 3.")
elif settings.lage == "zufall":
    st.caption(f"Das Diagramm oben zeigt eine gezogene Lage mit δ-Band. Hier: Mittel über {C.ZUFALL_LAGEN} gezogene Lagen (Mittel aus N(0, 1)), jede exakt gerechnet.")
    with st.spinner(f"{C.ZUFALL_LAGEN} Lagen exakt rechnen (wenige Sekunden) …"):
        z = _zufall(settings.k, settings.delta, settings.n0, settings.laut, settings.seed)
    a1, a2, a3 = st.columns(3)
    a1.metric("PCS im Mittel", anteil(z["pcs"]), delta=f"Standardfehler {zahl(100 * z['se_pcs'], 1)} Punkte", delta_color="off")
    a2.metric("PGS(δ) im Mittel", anteil(z["pgs"]), delta=f"kleinste Lage {anteil(z['pgs_min'])}", delta_color="off")
    a3.metric("erwartete Läufe", ganz(z["laeufe"]), delta=f"h = {zahl(z['h'], 3)}", delta_color="off")
    kind, text = ev.verdict_zufall(z["pcs"], z["se_pcs"], z["pgs"], z["anteil_zugesagt"], z["lagen"])
    getattr(st, kind)(text)
    if settings.laut:
        st.caption("Die Kurve über n0 ist nur für gleiche Streuungen vorgerechnet; mit doppelt streuender bester wird sie nicht gezeigt.")
    else:
        zeilen = ev.kurve_zufall_eingefroren(settings.k, settings.delta)
        st.plotly_chart(build_kurve_n0(zeilen, settings.n0), width="stretch", key="e2_kurve")
        st.caption(f"Vorgerechnet: Mittel über {C.ZUFALL_LAGEN} Lagen je n0 (eigener Zufalls-Seed der Messung).")
else:
    z = _zusage(settings.lage, settings.k, settings.delta, settings.n0, settings.laut, settings.seed)
    a1, a2, a3 = st.columns(3)
    a1.metric("PCS (exakt)", anteil(z["pcs"]), delta="zugesagt" if z["zugesagt"] else "nicht zugesagt", delta_color="off")
    a2.metric("PGS(δ) (exakt)", anteil(z["pgs"]), delta="zugesagt", delta_color="off")
    a3.metric("erwartete Läufe", ganz(z["laeufe"]), delta=f"h = {zahl(z['h'], 3)}", delta_color="off")
    kind, text = ev.verdict_zusage(z["zugesagt"], z["pcs"], z["pgs"], z["innerhalb"])
    getattr(st, kind)(text)
    with st.spinner("Kurve über n0 …"):
        zeilen = _kurve(settings.lage, settings.k, settings.delta, settings.laut, settings.seed)
    st.plotly_chart(build_kurve_n0(zeilen, settings.n0), width="stretch", key="e2_kurve")
    st.caption("Exakt gerechnet für jedes n0. Die Mittel mit δ-Band zeigt das Diagramm oben. Mehr Läufe in der ersten Stufe machen h kleiner; "
               "verlangt n0 allein schon mehr Läufe, als die Formel bräuchte, steigt die Zahl der Läufe insgesamt wieder.")

st.markdown("---")

# --- Experiment 3: Lkw-Abfertigung ----------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: An der Lkw-Abfertigung")
st.markdown("Drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8 und 8; 18 Lkw je Stunde, je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde; eine "
            "8-Stunden-Schicht ab leerem Gate. 10 Arbeitskräfte werden auf die Stufen verteilt. Kosten je Schicht: Lkw-Stunden plus 3 je an der vollen Einfahrt "
            "abgewiesenem Lkw. Die erwarteten Kosten jeder Verteilung sind **exakt** bekannt (instationäre Markov-Kette); die Läufe sind **nicht** normal.")
v1, v2 = st.columns(2)
e3_k = v1.radio("Verteilungen", C.K_LKW_WERTE, key="e3_k", horizontal=True)
e3_delta = v2.select_slider("δ (Kosten je Schicht)", C.DELTA_LKW_WERTE, key="e3_delta")
beste_name = V.name(vorrat.verteilungen[int(vorrat.wahrheit.argmin())])
ordnung = sorted(vorrat.wahrheit[vorrat.spalten(e3_k)])
with st.spinner("200 Wiederholungen je Einstellung (wenige Sekunden) …"):
    zeilen3, live3 = _vehikel(e3_k, e3_delta, settings.seed)
if not zeilen3:
    st.info(f"Für {e3_k} Verteilungen mit δ = {e3_delta} sind die Quoten **nicht gemessen** (zu viele Schichten je Auswahl für die Vorrechnung). "
            "Unten wird ein einzelner Lauf live gerechnet.")
    lauf_zeilen = [{"n0": n0, "label": f"n0 = {n0}"} for n0 in (C.E3_N0_STANDARD, C.N0_WERTE[-1])]
else:
    lauf_zeilen = zeilen3
    _tabelle(pd.DataFrame([{
        "Einstellung": z["label"],
        "beste (3,3,4) gewählt": f"{ganz(z['x'])} von {ganz(z['M'])} ({anteil(z['x'] / z['M'])})",
        "gute Wahl (weniger als δ)": f"{ganz(z['y'])} von {ganz(z['M'])} ({anteil(z['y'] / z['M'])})",
        "Schichten je Auswahl (Mittel)": ganz(z["laeufe"]),
    } for z in zeilen3]))
    st.caption(("Live gerechnet mit dem Zufalls-Seed aus der Seitenleiste. " if live3 else
                "Vorgerechnet (eigener Zufalls-Seed der Messung); nur k = 15 mit δ = 5, 10, 20 rechnet die App live. ")
               + "„abgestimmt“: n0 aus 10 bis 640 auf einem getrennten Zufalls-Seed so gewählt, dass die mittlere Zahl der Schichten am kleinsten ist. "
               + _pool_satz(e3_k))
    kind, text = ev.verdict_vehikel(zeilen3, float(ordnung[1] - ordnung[0]), float(e3_delta), beste_name)
    getattr(st, kind)(text)
st.markdown("**Ein Lauf** mit dem Zufalls-Seed der Seitenleiste (auch für δ = 1 und 2 live):")
for z in lauf_zeilen:
    el = _vehikel_ein_lauf(e3_k, e3_delta, z["n0"], settings.seed)
    st.markdown(f"* {z['label']}: gewählt **{el.namen[el.wahl]}** (wahre Kosten {zahl(-el.wahr[el.wahl])}), {ganz(el.ergebnis.laeufe[0])} Schichten.")

st.plotly_chart(build_vehikel_delta(tab["vehikel_rinott"], tab["abstimmung_vehikel"], e3_k), width="stretch", key="e3_delta_kurve")
neg = tab["vehikel_rinott"][f"15|1"][str(tab["abstimmung_vehikel"]["15|1"]["n0"])]
st.caption(f"Vorgerechnet: je Zelle {ganz(tab['vehikel_rinott'][f'{e3_k}|20']['20']['M'])} Wiederholungen (bei δ = 1 und bei k = 36 mit δ = 2 je 2 000).")
st.markdown(f"**Ein Negativbefund:** Auch im Mittel {ganz(neg['laeufe'])} Schichten je Auswahl (k = 15, δ = 1, abgestimmt, {ganz(neg['M'])} Wiederholungen) "
            f"bringen nur PCS {anteil(neg['x'] / neg['M'])}: Die zwei besten Verteilungen liegen nur {zahl(ordnung[1] - ordnung[0])} auseinander, "
            "bei diesem δ greift keine PCS-Zusage.")

with st.expander("Gegenprobe mit frisch simulierten Schichten (vorgerechnet)"):
    zeilen_f = []
    for key, f in tab["frisch"].items():
        v = tab["vehikel_rinott"][f"15|{f['delta']}"][str(f["n0"])]
        zeilen_f.append({"k = 15, δ": f["delta"], "n0": f["n0"],
                         "frisch: PCS": f"{f['x']} von {f['M']} ({anteil(f['x'] / f['M'])})", "Vorrat: PCS": anteil(v["x"] / v["M"]),
                         "frisch: gute Wahl": f"{f['y']} von {f['M']}", "Vorrat: gute Wahl": anteil(v["y"] / v["M"]),
                         "frisch: Schichten": ganz(f["laeufe"]), "Vorrat: Schichten": ganz(v["laeufe"])})
    _tabelle(pd.DataFrame(zeilen_f))
    st.markdown("Hier wird jede Schicht neu simuliert, höchstens einmal benutzt und **nicht** auf die Wahrheit verschoben. Bei δ = 2 sind es nur "
                f"{tab['frisch']['15|2|640']['M']} Wiederholungen: Der Standardfehler der frischen PCS liegt dort bei rund "
                f"{ev.standardfehler_punkte(tab['frisch']['15|2|640']['x'], tab['frisch']['15|2|640']['M'])} Prozentpunkten, "
                "der Vergleich mit dem Vorrat ist also nur grob.")

with st.expander("Andere Kennzahl und konstruierte Lage (vorgerechnet): in einzelnen Einstellungen Quoten unter 95 %"):
    a = tab["andere_kennzahl"]
    k10 = tab["konstruiert"]
    n10, n20 = a["n0"]["10"], a["n0"]["20"]
    st.markdown(
        f"Die Zusagen sind für normale Läufe bewiesen. Dass bei den **Kosten** der Lkw-Abfertigung, so wie sie ist, die gute Wahl fast immer gelingt, ist gemessen, "
        f"nicht zugesagt. Zwei Beispiele an derselben Anlage, in denen einzelne Einstellungen unter 95 % liegen (bei den abgewiesenen Lkw nur n0 = 10, in der "
        f"konstruierten Lage n0 = 10 und 20; Zählweise „weniger als δ“):\n\n"
        f"* **Kennzahl „abgewiesene Lkw“** (k = 15, δ = {zahl(a['delta'], 3)} = Abstand zur Zweitbesten, die PCS-Zusage gälte für normale Läufe; in "
        f"{anteil(a['anteil_null_beste'])} der Schichten der besten wird niemand abgewiesen): Rinott mit n0 = 10 wählt in {n10['x']} von {ganz(n10['M'])} Fällen "
        f"die beste ({anteil(n10['x'] / n10['M'])}), mit n0 = 20 in {anteil(n20['x'] / n20['M'])}. Weil die Zweitbeste genau δ zurückliegt, ist das zugleich die PGS "
        f"(mit „höchstens δ“ gezählt wären es {anteil(n10['hoechstens'] / n10['M'])}). Gezogen aus einem eigenen, verschobenen Vorrat mit {ganz(a['zeilen'])} Schichten je "
        "Verteilung; ohne frische Gegenprobe.\n"
        f"* **Konstruierte ungünstigste Lage** (10 Varianten: einmal (3,3,4), neunmal dieselbe Besetzung mit langsamerer Laderampe, {zahl(k10['rate_laderampe'], 3)} statt 6 "
        f"Bedienungen je Stunde und Kraft; die Kosten liegen damit 20 % = {zahl(k10['delta'])} höher; frisch simulierte Schichten): bei den Kosten wählt Rinott mit "
        f"n0 = 10 in {k10['n0']['10']['x']} von {ganz(k10['n0']['10']['M'])} Fällen die beste ({anteil(k10['n0']['10']['x'] / k10['n0']['10']['M'])}), mit n0 = 20 in "
        f"{anteil(k10['n0']['20']['x'] / k10['n0']['20']['M'])}. Alle anderen liegen genau δ zurück, die PGS ist also dieselbe Zahl."
    )

st.markdown("---")

# --- Experiment 4: Bechhofer gegen Rinott -----------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Woher die Zusage kommt")
st.markdown("**Bechhofer** darf die Streuung als bekannt (hier 1) voraussetzen und gibt jeder Variante dieselbe Zahl Läufe in einer Stufe. **Rinott** kennt keine "
            "Streuung und schätzt sie in der ersten Stufe. Beide in der ungünstigsten Lage mit δ = 0,5, exakt gerechnet. Rechnet Bechhofer mit 1, die beste streut aber "
            "doppelt, ist seine Annahme verletzt, Rinotts nicht.")
b1, b2, b3 = st.columns(3)
e4_k = b1.select_slider("Varianten k", C.E4_K_WERTE, key="e4_k")
e4_n0 = b2.select_slider("n0 für Rinott", C.E4_N0_WERTE, key="e4_n0")
e4_sigma = b3.radio("Streuung der besten (σ)", C.E4_SIGMA_WERTE, key="e4_sigma", horizontal=True)
h4 = _herkunft(e4_k, e4_n0, e4_sigma)
w1, w2, w3, w4 = st.columns(4)
w1.metric("Bechhofer: PCS", anteil(h4["bech_pcs"]), delta=f"n = {h4['bech_n']} je Variante", delta_color="off")
w2.metric("Rinott: PCS", anteil(h4["rinott_pcs"]), delta=f"n0 = {e4_n0}", delta_color="off")
w3.metric("Läufe Bechhofer", ganz(h4["bech_laeufe"]), delta="fest", delta_color="off")
w4.metric("Läufe Rinott (erwartet)", ganz(h4["rinott_laeufe"]), delta="über alle Varianten", delta_color="off")
st.plotly_chart(build_herkunft(h4), width="stretch", key="e4_chart")
kind, text = ev.verdict_herkunft(e4_sigma, h4["bech_pcs"], h4["rinott_pcs"], h4["verhaeltnis"])
getattr(st, kind)(text)
st.markdown("**Preis der unbekannten Streuung** (ungünstigste Lage, δ = 0,5, σ = 1 für alle; Rinotts erwartete Läufe geteilt durch Bechhofers Läufe, exakt):")
_tabelle(pd.DataFrame([{"k": z["k"], "Bechhofer-Läufe": ganz(z["bech"]), "Rinott/Bechhofer, n0 = 5": zahl(z["n0_5"], 2),
                        "bestes n0 aus 5 bis 160": f"{zahl(z['best'], 2)} (n0 = {z['best_n0']})"} for z in _preis()]))

st.markdown("---")

# --- Experiment 5: ohne Indifferenzzone ---------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Und wenn man kein δ angeben will?")
n_kn = tab["ohne_delta"]["n0_kn"]
st.markdown(f"10 Varianten, ungünstigste Lage: Alle anderen liegen den **wahren Abstand** hinter der besten. Das Verfahren von Fan und Hong bekommt kein δ. Daneben "
            f"**KN**, gebaut für δ = 0,5 (n0 = {n_kn}, auf getrenntem Zufalls-Seed für die Lage „Abstand = δ“ abgestimmt); KN streicht fortlaufend und sagt die PCS "
            "nur zu, wenn der Abstand mindestens δ ist. Ohne δ bricht die App eine Wiederholung bei 20 000 Läufen je Variante ab und wählt dann das größte Mittel. "
            "Beim Abstand 1 ist ein auf δ = 0,5 eingestelltes KN **vorsichtiger als nötig**; dort steht zusätzlich ein auf δ = 1 eingestelltes KN in der Tabelle.")
e5_gap = st.select_slider("wahrer Abstand der besten", C.E5_GAPS, key="e5_gap", format_func=lambda x: kurz(x, 4))
with st.spinner("200 Wiederholungen je Verfahren (wenige Sekunden) …"):
    zeilen5, kn5, od5, live5 = _ohne_delta(e5_gap, settings.seed)
    passend5 = _kn_passend(e5_gap, settings.seed)
_tabelle(pd.DataFrame([{
    "Verfahren": z["label"], "PCS": anteil(z["pcs"]), "Läufe (Mittel)": ganz(z["laeufe"]), "Läufe (Median)": ganz(z["median"]),
    "abgebrochen": anteil(z["abbruch"]), "Wiederholungen": ganz(z["M"]), "Herkunft": z["quelle"],
} for z in zeilen5 + passend5]))
kind, text = ev.verdict_ohne_delta(e5_gap, C.E5_DELTA, kn5, od5, passend5)
getattr(st, kind)(text)
if passend5:
    unter = tab["ohne_delta_zusatz"]["kn_delta1"]["0.5"]
    st.caption("Der Preis eines passenden δ: Das auf δ = 1 eingestellte KN sagt nichts mehr zu, wenn der wahre Abstand kleiner ist. Beim Abstand 0,5 traf "
               f"es in den vorgerechneten {ganz(unter['10']['M'])} Wiederholungen die beste in {anteil(unter['10']['pcs'])} (n0 = 10) bzw. "
               f"{anteil(unter['20']['pcs'])} (n0 = 20) der Fälle.")
if live5:
    od10 = tab["ohne_delta"]["zellen"]["0.5"]["ohne_10"]
    weitere = [tab["ohne_delta_zusatz"]["seeds"][s]["ohne_10"] for s in ("777", "12345")]
    st.caption(f"Live: KN und das Verfahren ohne δ mit n0 = 20. Ohne δ mit n0 = 10 ist vorgerechnet: Einzelne sehr lange Wiederholungen lassen sein Mittel stark "
               f"schwanken. Beim Abstand 0,5 lag es in {ganz(od10['M'])} Wiederholungen je nach Zufalls-Seed bei "
               f"{ganz(od10['laeufe'])}, {ganz(weitere[0]['laeufe'])} und {ganz(weitere[1]['laeufe'])} Läufen (Standardfehler "
               f"{ganz(od10['se_laeufe'])}, {ganz(weitere[0]['se_laeufe'])} und {ganz(weitere[1]['se_laeufe'])}), der Median bei "
               f"{ganz(od10['median'])}, {ganz(weitere[0]['median'])} und {ganz(weitere[1]['median'])}.")
else:
    st.caption("Vorgerechnet: Bei diesen Abständen dauern die Wiederholungen zu lange für einen Live-Lauf.")
st.plotly_chart(build_ohne_delta(tab["ohne_delta"], n_kn, e5_gap, tab["ohne_delta_zusatz"]["kn_delta1"]["1.0"]), width="stretch", key="e5_chart")
st.caption(f"Vorgerechnet: je Punkt {ganz(tab['ohne_delta']['zellen']['1.0']['ohne_20']['M'])} Wiederholungen, beim Abstand 0,0625 "
           f"{ganz(tab['ohne_delta']['zellen']['0.0625']['ohne_20']['M'])}. Bei Abbrüchen ist das Mittel nur eine Untergrenze.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Normale Läufe** | Bei schiefen Läufen folgt auch die PGS nicht aus dem Satz: An der Lkw-Abfertigung ist sie nur gemessen. In einzelnen Einstellungen liegt sie unter 95 %: bei der Kennzahl „abgewiesene Lkw“ nur mit n0 = 10, in einer konstruierten Lage mit n0 = 10 und 20 (Experiment 3). | [schiefe-laeufe-demo](https://github.com/sebastian-hanisch/schiefe-laeufe-demo) |
| **Unabhängige Läufe, unabhängige Varianten** | Gemeinsame Zufallszahlen verletzen Rinotts Voraussetzung; diese Demo benutzt sie nicht. | [auswahl-zufallszahlen-demo](https://github.com/sebastian-hanisch/auswahl-zufallszahlen-demo) |
| **Nur 95 %** | Alle Rechnungen und Messungen hier gelten für 95 %. | - |
| **k fest, alle Varianten bekannt** | Wer Varianten erst suchen muss, braucht eine Suche; Auswahl unter endlich vielen ist ein Teilschritt. Verrauschte Auswertungen bei einer Suche: [noisy-bo-demo](https://github.com/sebastian-hanisch/noisy-bo-demo). | - |
| **Das Simulationsmodell ist richtig** | Zugesagt wird nur etwas über das Modell, aus dem simuliert wird, nicht über die Wirklichkeit. | [eingabemodell-auswahl-demo](https://github.com/sebastian-hanisch/eingabemodell-auswahl-demo) |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/beste-variante-zusage-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $k$ Varianten, von denen jede nur verrauschte Läufe liefert, ein selbst gewählter Abstand $\delta$ und ein Umfang $n_0$ der ersten Stufe. Gesucht ist die Variante mit dem größten Erwartungswert (Kosten zählen als negativer Ertrag). Die beiden Zusagen von Rinott setzen je Variante unabhängige, normalverteilte Läufe, voneinander unabhängige Varianten und kein Aussieben voraus.

| Symbol | Bedeutung |
|---|---|
| $k$, $\mu_i$, $\sigma_i$ | Zahl der Varianten; wahrer Mittelwert und wahre Streuung eines Laufs der Variante $i$ |
| $X_{ij}$ | Ergebnis des Laufs $j$ der Variante $i$ |
| $\mu^*$, $S$ | größter wahrer Mittelwert; $S$ ohne Index ist die gewählte Variante |
| $\delta$ | Abstand, ab dem ein Unterschied zählt (Indifferenzzone) |
| PCS, PGS($\delta$) | Wahrscheinlichkeit, die beste zu wählen bzw. eine, die weniger als $\delta$ hinter ihr liegt |
| $n_0$, $S_i^2$, $N_i$ | Läufe der ersten Stufe, Stichprobenvarianz daraus (mit Index $i$) und Läufe der Variante $i$ insgesamt |
| $h$, $\nu$, $f_\nu$, $\Phi$ | Rinotts Konstante; $\nu = n_0 - 1$; Dichte der Chi-Quadrat-Verteilung mit $\nu$ Freiheitsgraden; Verteilungsfunktion der Standardnormalverteilung |
| $f_i$, $F_i$ | Dichte und Verteilungsfunktion von Gesamtmittel minus wahrem Mittelwert der Variante $i$ |
| $h_B$, $\sigma$ | Bechhofers Konstante und die dort als bekannt vorausgesetzte gemeinsame Streuung |
| $\eta$, $h^2$, $S_{il}^2$, $W_{il}(r)$ | Größen von KN: das $h$ dort ist eine andere Konstante als bei Rinott; $S_{il}^2$ Varianz der Differenzen, $W_{il}(r)$ Streichgrenze nach $r$ Läufen |
| $Z_{ij}(n)$, $S_{ij}^2(n)$, $a$ | Verfahren ohne $\delta$: aufsummierte Differenz, laufend geschätzte Varianz der Differenzen und eine Konstante |
| $\alpha$ | zugelassene Fehlerwahrscheinlichkeit, hier 5 % |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/beste-variante-zusage-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Aufgabe.** $k$ Varianten, Variante $i$ liefert Läufe $X_{i1}, X_{i2}, \dots$ mit unbekanntem Mittel $\mu_i$. Gesucht ist das größte $\mu_i$ (Kosten werden als Ertrag $=$ minus Kosten gerechnet).
Annahme für alle Zusagen unten: $X_{ij} \sim N(\mu_i, \sigma_i^2)$, unabhängig.

**Zwei Wahrscheinlichkeiten** über Wiederholungen des ganzen Verfahrens ($S$ die gewählte Variante, $\mu^* = \max_i \mu_i$):

$$\mathrm{PCS} = P(\mu_S = \mu^*)$$

$$\mathrm{PGS}(\delta) = P(\mu_S > \mu^* - \delta)$$

**Rinott.** Erste Stufe mit $n_0$ Läufen und Stichprobenvarianz $S_i^2$, dann

$$N_i = \max\left(n_0, \left\lceil \left(\frac{h\,S_i}{\delta}\right)^2 \right\rceil\right)$$

und gewählt wird das größte Gesamtmittel $\bar X_i(N_i)$. $h$ löst mit $\nu = n_0 - 1$, der $\chi^2_\nu$-Dichte $f_\nu$ und der Verteilungsfunktion $\Phi$ der Standardnormalverteilung

$$\int_0^\infty \left[ \int_0^\infty \Phi\!\left(\frac{h}{\sqrt{\nu\,(1/x + 1/y)}}\right) f_\nu(x)\,dx \right]^{k-1} f_\nu(y)\,dy = 0{,}95$$

Zusage: $\mathrm{PCS} \ge 95\,\%$, wenn $\mu^* - \mu_i \ge \delta$ für alle anderen $i$, und $\mathrm{PGS}(\delta) \ge 95\,\%$ für jede Lage der $\mu_i$.

**Exakte Rechnung (Experimente 2 und 4).** $(n_0-1)S_i^2/\sigma_i^2$ ist $\chi^2_{n_0-1}$-verteilt und unabhängig vom Mittel der ersten Stufe; damit ist die Verteilung von $N_i$ bekannt und das
Gesamtmittel bei gegebenem $N_i$ normal mit Varianz $\sigma_i^2/N_i$. Mit der Dichte $f_i$ und Verteilungsfunktion $F_i$ von $\bar X_i - \mu_i$ (Mischung über $N_i$) ist

$$P(S = i) = \int f_i(u) \prod_{j \ne i} F_j(u + \mu_i - \mu_j)\,du$$

**Bechhofer** (gemeinsame bekannte Streuung $\sigma$): $n = \lceil 2 h_B^2 \sigma^2/\delta^2 \rceil$ Läufe je Variante, $h_B$ das 95-%-Quantil des Maximums von $k-1$ Standardnormalen mit paarweiser Korrelation $1/2$.

**KN** (Kim und Nelson, Vergleich in Experiment 5): $\eta = \tfrac12\left[(2\alpha/(k-1))^{-2/(n_0-1)} - 1\right]$, $h^2 = 2\eta(n_0-1)$, $S_{il}^2$ die Varianz der Differenzen in der ersten Stufe.
Bei $r$ Läufen scheidet $i$ aus, wenn für ein verbliebenes $l$ gilt $\bar X_i(r) < \bar X_l(r) - W_{il}(r)$ mit

$$W_{il}(r) = \max\left\{0,\ \frac{\delta}{2r}\left(\frac{h^2 S_{il}^2}{\delta^2} - r\right)\right\}$$

KN endet, sobald eine Variante übrig ist. Sind alle Grenzen zwischen den verbliebenen null und trotzdem mehrere übrig, liegen sie exakt gleichauf; dann endet KN ebenfalls, und unter ihnen entscheidet der Zufall (so hier festgelegt; bei stetig verteilten Läufen praktisch nur, wenn ihre Läufe identisch sind).

**Ohne Indifferenzzone** (Fan und Hong, Procedure 2): $a = -2\ln(2\alpha/(k-1))$, $Z_{ij}(n) = \sum_{r \le n}(X_{ir}-X_{jr})$, $S_{ij}^2(n)$ die laufend geschätzte Varianz der Differenzen. $i$ scheidet aus, wenn für ein verbliebenes $j$

$$Z_{ij}(n) < -\sqrt{S_{ij}^2(n)\,[a + \ln(n+1)]\,(n+1)}$$

Die Zusage $\mathrm{PCS} \ge 1-\alpha$ ohne Abstandsangabe ist dort nur asymptotisch ($\alpha \to 0$) bewiesen, für unabhängige Läufe mit endlicher Varianz und eindeutig bester Variante.

**Gewinnerfluch von Hand:** Bei zwei gleich guten Varianten mit unabhängigen, normalverteilten Läufen gleicher Streuung liegt das gemeldete Mittel der gewählten im Erwartungswert $1/\sqrt{\pi} \approx 0{,}564$ Standardfehler zu hoch.

**Literatur.** Rinotts Verfahren in der Fassung von Kim und Nelson, „Recent Advances in Ranking and Selection“, Winter Simulation Conference 2007
(dort auch der einstufige Fall bei bekannter, gleicher Varianz, auf dem der Vergleich mit Bechhofer beruht, und KN). Zusagen der guten Wahl: Eckman und Henderson, „Guarantees on the Probability of Good Selection“, Winter Simulation Conference 2018, Abschnitt 3.2 (dort auch für Bechhofer und
Dudewicz–Dalal; für KN nennen sie die vorgebrachten Beweise fehlerhaft, ohne eine Verletzung zu zeigen). Dudewicz–Dalal mit gewichtetem Mittel und eigener Konstante: Jacobovic und Zuk, arXiv:1707.00314, Abschnitte 4.2 und 4.3. Ohne δ: Fan und Hong, Winter Simulation Conference 2014.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
