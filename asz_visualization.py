"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import asz_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _band(fig, wahr_anzeige, delta, lkw, row=None):
    """Bereich „weniger als δ hinter der besten“ als waagerechtes Band."""
    beste = float(np.min(wahr_anzeige) if lkw else np.max(wahr_anzeige))
    lo, hi = (beste, beste + delta) if lkw else (beste - delta, beste)
    kw = {} if row is None else {"row": row, "col": 1}
    fig.add_hrect(y0=lo, y1=hi, fillcolor=C.COLOR_BAND, line_width=0, layer="below", **kw)


def build_lauf(lauf):
    """Oben: wahre Mittel mit δ-Band, Mittel der ersten Stufe und Gesamtmittel; unten: Läufe je Variante."""
    e = lauf.ergebnis
    namen = lauf.namen
    wahr = lauf.anzeige(lauf.wahr)
    m1 = lauf.anzeige(e.mittel1[0])
    gm = lauf.anzeige(e.mittel[0])
    farben = [C.COLOR_CHOSEN if i == lauf.wahl else (C.COLOR_BEST if i == lauf.beste else C.COLOR_OTHER) for i in range(len(namen))]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    _band(fig, wahr, lauf.delta, lauf.lkw, row=1)
    fig.add_trace(go.Scatter(x=namen, y=wahr, mode="markers", name="wahrer Wert", marker=dict(symbol="line-ew-open", size=18, line=dict(width=3), color=C.COLOR_BEST),
                             hovertemplate="%{x}: wahr %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=namen, y=m1, mode="markers", name="Mittel der ersten Stufe", marker=dict(symbol="circle-open", size=9, color=C.COLOR_OTHER),
                             hovertemplate="%{x}: erste Stufe %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=namen, y=gm, mode="markers", name="Gesamtmittel (rot: gewählt)", marker=dict(size=10, color=farben),
                             hovertemplate="%{x}: Gesamtmittel %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=namen, y=e.N[0], marker_color=farben, name="Läufe N", showlegend=False, hovertemplate="%{x}: N = %{y}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Kosten je Schicht" if lauf.lkw else "Ertrag", row=1, col=1)
    fig.update_yaxes(title_text="Läufe N", row=2, col=1)
    fig.update_xaxes(type="category")
    return _base(fig, 520)


def build_kurve_n0(zeilen, n0_aktuell=None):
    """PCS und PGS (links) sowie erwartete Läufe (rechts) über n0."""
    xs = [str(z["n0"]) for z in zeilen]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Wahrscheinlichkeit", "erwartete Läufe"), horizontal_spacing=0.12)
    fig.add_trace(go.Scatter(x=xs, y=[100 * z["pcs"] for z in zeilen], mode="lines+markers", name="PCS", line=dict(color=C.COLOR_PCS, width=3),
                             hovertemplate="n0 = %{x}: PCS %{y:.1f} %<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=[100 * z["pgs"] for z in zeilen], mode="lines+markers", name="PGS(δ)", line=dict(color=C.COLOR_PGS, width=3, dash="dot"),
                             hovertemplate="n0 = %{x}: PGS %{y:.1f} %<extra></extra>"), row=1, col=1)
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=[z["laeufe"] for z in zeilen], mode="lines+markers", name="Läufe", line=dict(color=C.COLOR_OTHER, width=3),
                             showlegend=False, hovertemplate="n0 = %{x}: %{y:.0f} Läufe<extra></extra>"), row=1, col=2)
    if n0_aktuell is not None and str(n0_aktuell) in xs:
        for col in (1, 2):
            fig.add_vline(x=xs.index(str(n0_aktuell)), line=dict(color="rgba(228,87,86,0.55)", width=1), row=1, col=col)
    fig.update_xaxes(title_text="n0 (Läufe der ersten Stufe)", type="category")
    fig.update_yaxes(title_text="%", row=1, col=1)
    return _base(fig, 340)


def build_ordnen_balken(r):
    """Nötige Läufe je Variante (log-Achse); nicht erreichte Größen als Balken an der Grenze mit Beschriftung."""
    namen = ["richtige Wahl", "gute Wahl", "Wert der gewählten", "alle Werte"]
    werte = [r["wahl"], r["gut"], r["wert"], r["alle"]]
    grenze = r.get("grenze")
    hoehen = [w if w is not None else grenze for w in werte]
    texte = [str(w) if w is not None else f"> {grenze}" for w in werte]
    farben = [C.COLOR_PCS, C.COLOR_PGS, C.COLOR_CHOSEN, C.COLOR_OTHER]
    fig = go.Figure(go.Bar(x=namen, y=hoehen, text=texte, textposition="outside", marker_color=farben,
                           marker_pattern_shape=["/" if w is None else "" for w in werte], hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(title_text="Läufe je Variante (log)", type="log", range=[0, np.log10(max(hoehen) * 3.5)])
    return _base(fig, 330)


def build_ordnen_lkw(tab, delta):
    """Anteile über die Schichten je Verteilung (vorgerechnet, 15 Verteilungen)."""
    kurven = tab["kurven"]
    xs = [z["n"] for z in kurven]
    fig = go.Figure()
    for name, key, farbe, strich in (("richtige Wahl (PCS)", "pcs", C.COLOR_PCS, "solid"), (f"gute Wahl, δ = {delta}", f"gut_{delta}", C.COLOR_PGS, "dot"),
                                      (f"Wert der gewählten ±{delta}", f"wert_{delta}", C.COLOR_CHOSEN, "dash"),
                                      (f"alle Werte ±{delta}", f"alle_{delta}", C.COLOR_OTHER, "dashdot")):
        fig.add_trace(go.Scatter(x=xs, y=[100 * z[key] for z in kurven], mode="lines", name=name, line=dict(color=farbe, width=3, dash=strich),
                                 hovertemplate=name + ", n = %{x}: %{y:.1f} %<extra></extra>"))
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1))
    fig.update_xaxes(title_text="Schichten je Verteilung (log)", type="log")
    fig.update_yaxes(title_text="% der Wiederholungen", range=[0, 102])
    return _base(fig, 360)


def build_vehikel_delta(tab, abstimmung, k):
    """Rinott an der Lkw-Abfertigung: PCS und Läufe über δ (vorgerechnet)."""
    deltas = sorted({int(key.split("|")[1]) for key in tab if key.startswith(f"{k}|")})
    xs = [str(d) for d in deltas]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("richtige Wahl (PCS)", "Läufe je Auswahl (log)"), horizontal_spacing=0.12)
    for label, n0_von, strich in (("n0 = 20", lambda d: 20, "dot"), ("n0 abgestimmt", lambda d: abstimmung[f"{k}|{d}"]["n0"], "solid")):
        zeilen = [tab[f"{k}|{d}"][str(n0_von(d))] for d in deltas]
        fig.add_trace(go.Scatter(x=xs, y=[100 * z["x"] / z["M"] for z in zeilen], mode="lines+markers", name=label, line=dict(dash=strich, width=3, color=C.COLOR_PCS),
                                 hovertemplate="δ = %{x}: PCS %{y:.1f} %<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=[z["laeufe"] for z in zeilen], mode="lines+markers", name=label, showlegend=False,
                                 line=dict(dash=strich, width=3, color=C.COLOR_RINOTT), hovertemplate="δ = %{x}: %{y:,.0f} Läufe<extra></extra>"), row=1, col=2)
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1), row=1, col=1)
    fig.update_xaxes(title_text="δ (Kosten)", type="category")
    fig.update_yaxes(range=[0, 102], row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    return _base(fig, 340)


def build_herkunft(h):
    """Bechhofer gegen Rinott: PCS (links) und Läufe (rechts)."""
    namen = ["Bechhofer", "Rinott"]
    farben = [C.COLOR_BECHHOFER, C.COLOR_RINOTT]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("PCS (exakt)", "erwartete Läufe"), horizontal_spacing=0.14)
    fig.add_trace(go.Bar(x=namen, y=[100 * h["bech_pcs"], 100 * h["rinott_pcs"]], marker_color=farben, showlegend=False,
                         hovertemplate="%{x}: %{y:.2f} %<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=namen, y=[h["bech_laeufe"], h["rinott_laeufe"]], marker_color=farben, showlegend=False,
                         hovertemplate="%{x}: %{y:.0f} Läufe<extra></extra>"), row=1, col=2)
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1), row=1, col=1)
    fig.update_yaxes(range=[min(75.0, 100 * h["bech_pcs"] - 3), 101], row=1, col=1)
    return _base(fig, 320)


def build_ohne_delta(tab, n_kn, gap, passend=None):
    """Läufe (Mittel) und PCS über den wahren Abstand, vorgerechnet; senkrechte Linie am gewählten Abstand. passend: {n0: Statistik} eines auf
    δ = 1 eingestellten KN beim Abstand 1 (Rauten)."""
    gaps = [g for g in C.E5_GAPS]
    xs = [str(g).replace(".", ",") for g in gaps]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("PCS", "mittlere Läufe (log)"), horizontal_spacing=0.12)
    for name, key, farbe, strich in ((f"KN (δ = 0,5), n0 = {n_kn}", f"kn_{n_kn}", C.COLOR_RINOTT, "solid"), ("ohne δ, n0 = 10", "ohne_10", C.COLOR_CHOSEN, "dot"),
                                      ("ohne δ, n0 = 20", "ohne_20", C.COLOR_CHOSEN, "solid")):
        zeilen = [tab["zellen"][str(g)][key] for g in gaps]
        fig.add_trace(go.Scatter(x=xs, y=[100 * z["pcs"] for z in zeilen], mode="lines+markers", name=name, line=dict(color=farbe, width=3, dash=strich),
                                 hovertemplate=name + ", Abstand %{x}: %{y:.1f} %<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=[z["laeufe"] for z in zeilen], mode="lines+markers", name=name, showlegend=False,
                                 line=dict(color=farbe, width=3, dash=strich), hovertemplate=name + ", Abstand %{x}: %{y:,.0f} Läufe<extra></extra>"), row=1, col=2)
    for n0, z in (passend or {}).items():
        name = f"KN (δ = 1), n0 = {n0}"
        zeichen = dict(symbol="diamond" if n0 == "10" else "diamond-open", size=11, color=C.COLOR_RINOTT)
        fig.add_trace(go.Scatter(x=["1,0"], y=[100 * z["pcs"]], mode="markers", name=name, marker=zeichen,
                                 hovertemplate=name + ", Abstand %{x}: %{y:.1f} %<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=["1,0"], y=[z["laeufe"]], mode="markers", name=name, showlegend=False, marker=zeichen,
                                 hovertemplate=name + ", Abstand %{x}: %{y:,.0f} Läufe<extra></extra>"), row=1, col=2)
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1), row=1, col=1)
    xi = xs.index(str(gap).replace(".", ","))
    for col in (1, 2):
        fig.add_vline(x=xi, line=dict(color="rgba(228,87,86,0.55)", width=1), row=1, col=col)
    fig.update_xaxes(title_text="wahrer Abstand der besten", type="category")
    fig.update_yaxes(range=[0, 102], row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    return _base(fig, 360)
