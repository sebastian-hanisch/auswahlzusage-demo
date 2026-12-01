"""Rechnet alle eingefrorenen Messungen der Demo und schreibt `data/asz_tabellen.json`.

    python tools/asz_make_tables.py <Teil> [<Teil> ...]   # einzelne Teile neu rechnen (Teilergebnisse in data/teile/)
    python tools/asz_make_tables.py alle                  # alle Teile nacheinander (zusammen mehr als eine halbe Stunde)
    python tools/asz_make_tables.py bauen                 # aus den Teilen data/asz_tabellen.json mit Prüfsumme schreiben
    python tools/asz_make_tables.py --check               # Form, Prüfsumme und eine kleine neu gerechnete Teilmenge

Seeds: ABSTIMM_SEED (n0 wählen), MESS_SEED (messen), FRISCH_SEED (frisch simulierte, höchstens einmal benutzte Schichten)."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import asz_constants as C  # noqa: E402
import asz_evaluation as ev  # noqa: E402
import asz_exakt as E  # noqa: E402
import asz_kn as KN  # noqa: E402
import asz_konstanten as K  # noqa: E402
import asz_ordnen as O  # noqa: E402
import asz_quellen as Q  # noqa: E402
import asz_rinott as RI  # noqa: E402
import asz_rng as R  # noqa: E402
import asz_scenario as S  # noqa: E402
import asz_vehikel as V  # noqa: E402
import asz_vorrat as W  # noqa: E402

TEILE = ROOT / "data" / "teile"
ZIEL_DATEI = ev.TABELLEN

N0_RASTER_LKW = (10, 20, 40, 80, 160, 320, 640)
N0_RASTER_E5 = (10, 20, 40, 80)
ZELLEN = [(15, d) for d in (20, 10, 5, 2, 1)] + [(36, d) for d in (20, 10, 5, 2)]
M_ABSTIMMEN = 1000
M_MESSEN = {(15, 1): 2000, (36, 2): 2000}
M_STANDARD = 4000
M_E5 = 2000
SEEDS_E5_WEITERE = (777, 12345)      # Seed-Empfindlichkeit des Verfahrens ohne δ mit n0 = 10
ORDNEN_M = 20000
ORDNEN_PUNKTE = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80, 100, 130, 160, 200, 260, 320, 400, 500, 640, 800, 1000, 1300)
FRISCH = {"5": 600, "2": 150}
FRISCH_STAPEL = 50
ZEITGRENZE = 380        # Sekunden je Aufruf der Gegenprobe


def log(*a):
    """Eine Protokollzeile. Kann die Ausgabe ein Zeichen nicht darstellen (Windows, umgeleitet in cp1252: etwa δ), wird es ersetzt statt abzubrechen."""
    text = " ".join(str(x) for x in a)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        kodierung = sys.stdout.encoding or "ascii"
        print(text.encode(kodierung, "replace").decode(kodierung), flush=True)


# --- 1) Abstimmen: n0 an der Lkw-Abfertigung (kleinste mittlere Läufe über die erste Stufe) -------------------------------------------------
def erwartete_laeufe_aus_stufe1(quelle, M, k, delta, n0):
    h = K.rinott_h(k, n0)
    gesamt = np.empty(M)
    schritt = max(1, 1_000_000 // (k * n0))
    for a in range(0, M, schritt):
        wdh = np.arange(a, min(a + schritt, M))
        x = Q.block(quelle, wdh, k, 0, n0)
        _, s2 = RI.kennwerte(x)
        gesamt[wdh] = RI.umfang(s2, h, delta, n0).sum(axis=1)
    return float(gesamt.mean())


def teil_abstimmung():
    v = ev.vorrat()
    aus = {}
    for k, d in ZELLEN:
        q = v.quelle(k, C.ABSTIMM_SEED)
        werte = {n0: erwartete_laeufe_aus_stufe1(q, M_ABSTIMMEN, k, float(d), n0) for n0 in N0_RASTER_LKW}
        best = min(werte, key=werte.get)
        aus[f"{k}|{d}"] = {"n0": best, "am_rand": best == N0_RASTER_LKW[-1], "laeufe_je_n0": {str(n): round(w, 1) for n, w in werte.items()}}
        log(k, d, best, {n: round(w) for n, w in werte.items()})
    return {"abstimmung_vehikel": aus}


# --- 2) Rinott an der Lkw-Abfertigung (Vorrat), Standard n0 = 20 und abgestimmt ------------------------------------------------------------
def teil_vehikel(zellen=None):
    teil = lade_teil("vehikel") or {}
    aus = teil.get("vehikel_rinott", {})
    abst = lade_teil("abstimmung")["abstimmung_vehikel"]
    for k, d in ZELLEN:
        key = f"{k}|{d}"
        if zellen and key not in zellen:
            continue
        for n0 in sorted({C.E3_N0_STANDARD, abst[key]["n0"]}):
            if str(n0) in aus.get(key, {}):
                continue
            M = M_MESSEN.get((k, d), M_STANDARD)
            t = time.time()
            q = ev.vorrat()
            wahr = q.wahrheit_ertrag(k)
            gut = E.gute_menge(wahr, float(d))
            x = y = 0
            laeufe = []
            for a in range(0, M, 500):
                m = min(500, M - a)
                e = RI.rinott(q.quelle(k, C.MESS_SEED), m, k, float(d), n0, tie_seed=C.MESS_SEED, wdh0=a)
                x += int(np.sum(e.wahl == int(np.argmax(wahr))))
                y += int(np.sum(gut[e.wahl]))
                laeufe.append(e.laeufe)
            laeufe = np.concatenate(laeufe)
            aus.setdefault(key, {})[str(n0)] = {"n0": n0, "M": M, "x": x, "y": y, "laeufe": float(laeufe.mean()),
                                                "se_laeufe": float(laeufe.std(ddof=1) / np.sqrt(M))}
            log(key, n0, aus[key][str(n0)], round(time.time() - t, 1), "s")
            speichere_teil("vehikel", {"vehikel_rinott": aus})
    return {"vehikel_rinott": aus}


# --- 3) Ordnen und Messen an der Lkw-Abfertigung ------------------------------------------------------------------------------------------
def teil_ordnen():
    v = ev.vorrat()
    k = 15
    wahr = v.wahrheit_ertrag(k)
    q = v.quelle(k, C.MESS_SEED + 7)
    M = ORDNEN_M
    wdh = np.repeat(np.arange(M), k)
    var = np.tile(np.arange(k), M)
    starts = q.starts(wdh, var)
    u = RI.gleichstand_zahlen(C.MESS_SEED + 7, np.arange(M), k)
    deltas = C.DELTA_LKW_WERTE
    gut_mengen = {d: E.gute_menge(wahr, float(d)) for d in deltas}
    summe = np.zeros((M, k))
    best = int(np.argmax(wahr))
    noetig = {str(d): {"gut": None, "wert": None, "alle": None} for d in deltas}
    wahl_n = None
    kurven = []
    fluch10 = None
    pcs_ende = None
    t = time.time()
    for n in range(1, C.ORDNEN_MAX_LKW + 1):
        summe += q.aus_start(starts, var, n - 1).reshape(M, k)
        mittel = summe / n
        wahl = RI.waehle(mittel, u)
        pcs = float(np.mean(wahl == best))
        abw_gewaehlt = np.abs(mittel[np.arange(M), wahl] - wahr[wahl])
        abw_alle = np.abs(mittel - wahr).max(axis=1)
        zeile = {"n": n, "pcs": pcs}
        for d in deltas:
            pg = float(np.mean(gut_mengen[d][wahl]))
            pw = float(np.mean(abw_gewaehlt <= d))
            pa = float(np.mean(abw_alle <= d))
            zeile[f"gut_{d}"], zeile[f"wert_{d}"], zeile[f"alle_{d}"] = pg, pw, pa
            z = noetig[str(d)]
            for name, p in (("gut", pg), ("wert", pw), ("alle", pa)):
                if z[name] is None and p >= C.ZIEL:
                    z[name] = n
        if wahl_n is None and pcs >= C.ZIEL:
            wahl_n = n
        if n == 10:
            # gemeldeter Ertrag minus wahrer Ertrag der gewählten: in Kosten „zu niedrig“ um denselben Betrag
            diff = mittel[np.arange(M), wahl] - wahr[wahl]
            fluch10 = {"mittel": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(M)), "pcs": pcs}
        if n in ORDNEN_PUNKTE:
            kurven.append(zeile)
            log(n, round(pcs, 4), {d: (round(zeile[f'gut_{d}'], 3), round(zeile[f'wert_{d}'], 3)) for d in (2, 5)}, round(time.time() - t, 1))
        pcs_ende = pcs
    return {"ordnen_vehikel": {"k": k, "M": M, "grenze": C.ORDNEN_MAX_LKW, "wahl": wahl_n, "noetig": noetig, "kurven": kurven,
                               "gewinnerfluch_n10": fluch10, "pcs_ende": pcs_ende,
                               "kosten_beste": float(-wahr[best]),
                               "innerhalb": {str(d): int(E.gute_menge(wahr, float(d)).sum()) for d in deltas}}}


# --- 4) Gegenprobe mit frisch simulierten Schichten (unverschoben, jede höchstens einmal benutzt) ---------------------------------------------
def frisch_rinott(vert, wahr_ertrag, delta, n0, M, seed, stueck=60_000):
    k = len(vert)
    h = K.rinott_h(k, n0)
    N = np.empty((M, k), np.int64)
    summe = np.zeros((M, k))
    for i, s in enumerate(vert):
        erste = np.concatenate([-V.simuliere_schichten(s, min(stueck, M * n0 - a), seed, 1000 + a // stueck)[0]
                                for a in range(0, M * n0, stueck)]).reshape(M, n0)
        m1, s2 = RI.kennwerte(erste)
        N[:, i] = RI.umfang(s2, h, delta, n0)
        summe[:, i] = erste.sum(axis=1)
        rest = N[:, i] - n0
        gesamt = int(rest.sum())
        zugehoerig = np.repeat(np.arange(M), rest)
        a = 0
        block = 0
        while a < gesamt:
            m = min(stueck, gesamt - a)
            x = -V.simuliere_schichten(s, m, seed, 5000 + block)[0]
            summe[:, i] += np.bincount(zugehoerig[a:a + m], weights=x, minlength=M)
            a += m
            block += 1
    mittel = summe / N
    wahl = RI.waehle(mittel, RI.gleichstand_zahlen(seed, np.arange(M), k))
    return wahl, N


def teil_frisch(nur=None):
    start = time.time()
    teil = lade_teil("frisch") or {}
    aus = teil.get("frisch", {})
    abst = lade_teil("abstimmung")["abstimmung_vehikel"]
    vert = V.verteilungen(15)
    wahr = V.ertrag(V.wahrheit_alle(vert))
    best = int(np.argmax(wahr))
    for d in ("5", "2"):
        if nur and d not in nur:
            continue
        n0 = abst[f"15|{d}"]["n0"]
        key = f"15|{d}|{n0}"
        if key in aus:
            continue
        M = FRISCH[d]
        gut = E.gute_menge(wahr, float(d))
        stapel = teil.get("stapel", {}).get(key, [])
        # in Stapeln zu 50 Wiederholungen (je eigener Seed), damit ein Aufruf nicht zu lange läuft
        while len(stapel) * FRISCH_STAPEL < M:
            if time.time() - start > ZEITGRENZE:
                log("Zeitgrenze erreicht, erneut aufrufen")
                break
            b = len(stapel)
            t = time.time()
            wahl, N = frisch_rinott(vert, wahr, float(d), n0, FRISCH_STAPEL, C.FRISCH_SEED + 100 * int(d) + b)
            stapel.append({"x": int(np.sum(wahl == best)), "y": int(np.sum(gut[wahl])), "laeufe": [int(v) for v in N.sum(axis=1)]})
            log(key, "Stapel", b, stapel[-1]["x"], stapel[-1]["y"], round(time.time() - t, 1), "s")
            teil.setdefault("stapel", {})[key] = stapel
            speichere_teil("frisch", {"frisch": aus, "stapel": teil["stapel"]})
        if len(stapel) * FRISCH_STAPEL >= M:
            laeufe = np.concatenate([np.array(s["laeufe"]) for s in stapel])
            aus[key] = {"delta": int(d), "n0": n0, "M": int(laeufe.size), "x": sum(s["x"] for s in stapel), "y": sum(s["y"] for s in stapel),
                        "laeufe": float(laeufe.mean()), "se_laeufe": float(laeufe.std(ddof=1) / np.sqrt(laeufe.size))}
            log(key, aus[key])
            speichere_teil("frisch", {"frisch": aus, "stapel": teil.get("stapel", {})})
    return {"frisch": aus, "stapel": teil.get("stapel", {})}


# --- 5) Andere Kennzahl: abgewiesene Lkw (k = 15, δ = Abstand zur Zweitbesten) --------------------------------------------------------------
def teil_andere():
    vert = V.verteilungen(15)
    zeilen = 100_000
    roh = np.empty((zeilen, len(vert)))
    t = time.time()
    for i, s in enumerate(vert):
        roh[:, i] = np.concatenate([V.simuliere_schichten(s, 20_000, C.MESS_SEED + 31, b)[1] for b in range(zeilen // 20_000)])
    wahr = V.wahrheit_alle(vert, "abgewiesen")
    log("Vorrat abgewiesene Lkw", round(time.time() - t), "s")
    verschoben, shift = W.verschiebe_auf_wahrheit(roh, wahr)
    ertrag = -verschoben
    wahr_e = -wahr
    ordnung = np.argsort(-wahr_e)
    delta = float(wahr_e[ordnung[0]] - wahr_e[ordnung[1]])
    best = int(ordnung[0])
    gut = E.gute_menge(wahr_e, delta)
    hoechstens = wahr_e >= wahr_e.max() - delta - 1e-9
    aus = {"delta": delta, "zeilen": zeilen, "max_verschiebung": float(np.abs(shift).max()),
           "anteil_null_beste": float(np.mean(roh[:, best] == 0)), "beste": V.name(vert[best]), "zweite": V.name(vert[int(ordnung[1])]),
           "n0": {}}
    M = 4000
    for n0 in (10, 20):
        t = time.time()
        x = y = z = 0
        laeufe = []
        for a in range(0, M, 500):
            e = RI.rinott(Q.VorratQuelle(ertrag, C.MESS_SEED + 32), min(500, M - a), 15, delta, n0, tie_seed=C.MESS_SEED + 32, wdh0=a)
            x += int(np.sum(e.wahl == best))
            y += int(np.sum(gut[e.wahl]))
            z += int(np.sum(hoechstens[e.wahl]))
            laeufe.append(e.laeufe)
        laeufe = np.concatenate(laeufe)
        aus["n0"][str(n0)] = {"M": M, "x": x, "y": y, "hoechstens": z, "laeufe": float(laeufe.mean())}
        log(n0, aus["n0"][str(n0)], round(time.time() - t), "s")
    return {"andere_kennzahl": aus}


# --- 6) Konstruierte ungünstigste Lage an der Lkw-Abfertigung (Kosten, frisch simuliert) ------------------------------------------------------
def teil_konstruiert():
    beste_s = (3, 3, 4)
    c0 = V.wahrheit(beste_s)
    ziel = 1.2 * c0
    lo, hi = 4.0, 6.0
    for _ in range(60):
        mitte = (lo + hi) / 2
        if V.wahrheit(beste_s, raten=(12.0, 8.0, mitte)) > ziel:
            lo = mitte
        else:
            hi = mitte
    mu3 = (lo + hi) / 2
    c1 = V.wahrheit(beste_s, raten=(12.0, 8.0, mu3))
    delta = c1 - c0
    k = 10
    wahr = -np.array([c0] + [c1] * (k - 1))
    aus = {"rate_laderampe": mu3, "kosten_beste": c0, "kosten_andere": c1, "delta": delta, "k": k, "n0": {}}
    M = 3000
    for n0 in (10, 20):
        t = time.time()
        h = K.rinott_h(k, n0)
        N = np.empty((M, k), np.int64)
        summe = np.zeros((M, k))
        for i in range(k):
            raten = V.RATEN if i == 0 else (12.0, 8.0, mu3)
            zweck = 41 + (i > 0)
            stueck = 60_000

            def sim(anzahl, block):
                start = R.strom_start(C.FRISCH_SEED + n0, zweck, i, block)
                return -V.simuliere(beste_s, anzahl, start, raten=raten)[0]

            erste = np.concatenate([sim(min(stueck, M * n0 - a), a // stueck) for a in range(0, M * n0, stueck)]).reshape(M, n0)
            m1, s2 = RI.kennwerte(erste)
            N[:, i] = RI.umfang(s2, h, delta, n0)
            summe[:, i] = erste.sum(axis=1)
            rest = N[:, i] - n0
            zug = np.repeat(np.arange(M), rest)
            a = block = 0
            while a < zug.size:
                m = min(stueck, zug.size - a)
                summe[:, i] += np.bincount(zug[a:a + m], weights=sim(m, 1000 + block), minlength=M)
                a += m
                block += 1
        wahl = RI.waehle(summe / N, RI.gleichstand_zahlen(C.FRISCH_SEED + n0, np.arange(M), k))
        gut = E.gute_menge(wahr, delta)
        aus["n0"][str(n0)] = {"M": M, "x": int(np.sum(wahl == 0)), "y": int(np.sum(gut[wahl])),
                              "laeufe": float(N.sum(axis=1).mean()), "laeufe_je_variante": float(N.mean())}
        log(n0, aus["n0"][str(n0)], round(time.time() - t), "s")
    return {"konstruiert": aus}


# --- 7) Ohne Indifferenzzone: Abstimmen und Messen --------------------------------------------------------------------------------------------
def teil_ohne_delta(gaps=None):
    teil = lade_teil("ohne_delta") or {}
    aus = teil.get("ohne_delta") or {}
    if "n0_kn" not in aus:
        kn_t = {n0: ev.lauf_kn(C.E5_DELTA, n0, M_E5, C.ABSTIMM_SEED) for n0 in N0_RASTER_E5}
        od_t = {n0: ev.lauf_ohne(C.E5_DELTA, n0, M_E5, C.ABSTIMM_SEED) for n0 in N0_RASTER_E5}
        aus["abstimmung"] = {"kn": {str(n): {"laeufe": z["laeufe"], "pcs": z["pcs"]} for n, z in kn_t.items()},
                             "ohne": {str(n): {"laeufe": z["laeufe"], "se_laeufe": z["se_laeufe"], "pcs": z["pcs"]} for n, z in od_t.items()}}
        aus["n0_kn"] = min(kn_t, key=lambda n: kn_t[n]["laeufe"])
        aus["n0_ohne"] = min(od_t, key=lambda n: od_t[n]["laeufe"])
        log("Abstimmung KN", {n: round(z["laeufe"]) for n, z in kn_t.items()}, "->", aus["n0_kn"])
        log("Abstimmung ohne δ", {n: round(z["laeufe"]) for n, z in od_t.items()}, "->", aus["n0_ohne"])
        aus["zellen"] = {}
        speichere_teil("ohne_delta", {"ohne_delta": aus})
    for gap in C.E5_GAPS:
        if gaps and str(gap) not in gaps:
            continue
        M = 1000 if gap < 0.1 else M_E5
        zelle = aus["zellen"].setdefault(str(gap), {})
        namen = {f"kn_{aus['n0_kn']}": lambda: ev.lauf_kn(gap, aus["n0_kn"], M, C.MESS_SEED),
                 "kn_20": lambda: ev.lauf_kn(gap, 20, M, C.MESS_SEED),
                 "ohne_10": lambda: ev.lauf_ohne(gap, 10, M, C.MESS_SEED),
                 "ohne_20": lambda: ev.lauf_ohne(gap, 20, M, C.MESS_SEED),
                 f"ohne_{aus['n0_ohne']}": lambda: ev.lauf_ohne(gap, aus["n0_ohne"], M, C.MESS_SEED)}
        for name, f in namen.items():
            if name in zelle:
                continue
            t = time.time()
            zelle[name] = f()
            log(gap, name, {a: round(b, 4) if isinstance(b, float) else b for a, b in zelle[name].items()}, round(time.time() - t, 1), "s")
            speichere_teil("ohne_delta", {"ohne_delta": aus})
    return {"ohne_delta": aus}


# --- 7b) Ergänzung: KN auf den größeren Abstand eingestellt; weitere Zufalls-Seeds beim Abstand δ ------------------------------------------
def teil_ohne_delta_zusatz():
    gross = 1.0
    abst = {n0: ev.lauf_kn(gross, n0, M_E5, C.ABSTIMM_SEED, delta=gross) for n0 in N0_RASTER_E5}
    aus = {"abstimmung_kn_delta1": {str(n): {"laeufe": z["laeufe"], "pcs": z["pcs"]} for n, z in abst.items()},
           "n0_kn_delta1": min(abst, key=lambda n: abst[n]["laeufe"]), "kn_delta1": {}, "seeds": {}}
    log("Abstimmung KN δ = 1", {n: round(z["laeufe"]) for n, z in abst.items()}, "->", aus["n0_kn_delta1"])
    for gap in (gross, C.E5_DELTA):
        aus["kn_delta1"][str(gap)] = {str(n0): ev.lauf_kn(gap, n0, M_E5, C.MESS_SEED, delta=gross) for n0 in C.E5_N0_PASSEND}
        log("KN δ = 1 beim Abstand", gap, {n: (round(z["laeufe"], 1), z["pcs"]) for n, z in aus["kn_delta1"][str(gap)].items()})
    for seed in SEEDS_E5_WEITERE:
        aus["seeds"][str(seed)] = {"ohne_10": ev.lauf_ohne(C.E5_DELTA, 10, M_E5, seed), "kn_20": ev.lauf_kn(C.E5_DELTA, 20, M_E5, seed)}
        log("Seed", seed, {n: (round(z["laeufe"], 1), round(z["se_laeufe"], 1), z["median"]) for n, z in aus["seeds"][str(seed)].items()})
    return {"ohne_delta_zusatz": aus}


# --- 8) Exakte Rechnungen: Zusage in vielen Lagen, Kurven bei zufälligen Mitteln -------------------------------------------------------------
def teil_synthetisch():
    t = time.time()
    min_pgs, min_pcs_zugesagt, n_lagen, unter, n_zug = 1.0, 1.0, 0, 0, 0
    je_lage = []
    for k in C.K_WERTE:
        for delta in C.DELTA_WERTE:
            for n0 in (5, 10, 20, 40):
                for laut in (False, True):
                    h = K.rinott_h(k, n0)
                    lagen = [("zufall", i) for i in range(40)] + [(name, 0) for name in ("lfc", "knapp", "weit", "treppe")]
                    for name, i in lagen:
                        mu = S.mittel_lage(name, k, delta, C.LAGEN_SEED, i)
                        r = E.RinottExakt(k, n0, delta, sigma=S.streuung(mu, laut), h=h)
                        P = E.wahl_wahrscheinlichkeiten(mu, r.verteilungen, aussen_schritt=8)
                        pcs, pgs = E.pcs_pgs(P, mu, delta)
                        n_lagen += 1
                        min_pgs = min(min_pgs, pgs)
                        unter += pgs < C.ZIEL - 1e-6
                        if E.ist_zugesagt(mu, delta):
                            n_zug += 1
                            min_pcs_zugesagt = min(min_pcs_zugesagt, pcs)
        log("k", k, round(time.time() - t), "s")
    # Gegenlagen bei n0 = 20, gleiche Streuungen
    for name in ("lfc", "knapp", "weit", "treppe"):
        for k in C.K_WERTE:
            for delta in C.DELTA_WERTE:
                z = ev.zusage_lage(name, k, delta, 20, False)
                je_lage.append({"lage": name, "k": k, "delta": delta, "pcs": z["pcs"], "pgs": z["pgs"]})
    zufall_kurven, zufall_mittel = {}, []
    for k in C.K_WERTE:
        for delta in C.DELTA_WERTE:
            zeilen = []
            for n0 in C.N0_KURVE:
                z = ev.zusage_zufall(k, delta, n0, False, C.LAGEN_SEED)
                zeilen.append({"n0": n0, "pcs": z["pcs"], "pgs": z["pgs"], "laeufe": z["laeufe"], "se_pcs": z["se_pcs"]})
                if n0 == 20:
                    zufall_mittel.append({"k": k, "delta": delta, "pcs": z["pcs"], "se_pcs": z["se_pcs"], "pgs": z["pgs"],
                                          "pgs_min": z["pgs_min"], "anteil_zugesagt": z["anteil_zugesagt"]})
            zufall_kurven[f"{k}|{delta}"] = zeilen
        log("Kurven k", k, round(time.time() - t), "s")
    return {"synthetisch": {"lagen": n_lagen, "min_pgs": min_pgs, "unter_marke": int(unter), "zugesagt": n_zug,
                            "min_pcs_zugesagt": min_pcs_zugesagt, "je_lage": je_lage, "zufall_mittel": zufall_mittel},
            "zufall_kurven": zufall_kurven}


# --- Verwaltung -----------------------------------------------------------------------------------------------------------------------------
FUNKTIONEN = {"abstimmung": teil_abstimmung, "vehikel": teil_vehikel, "ordnen": teil_ordnen, "frisch": teil_frisch,
              "andere": teil_andere, "konstruiert": teil_konstruiert, "ohne_delta": teil_ohne_delta, "ohne_delta_zusatz": teil_ohne_delta_zusatz,
              "synthetisch": teil_synthetisch}


def lade_teil(name):
    p = TEILE / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def speichere_teil(name, daten):
    TEILE.mkdir(parents=True, exist_ok=True)
    (TEILE / f"{name}.json").write_text(json.dumps(daten, ensure_ascii=False), encoding="utf-8")


def pruefsumme(daten: dict) -> str:
    ohne = {k: v for k, v in daten.items() if k != "pruefsumme"}
    return hashlib.sha256(json.dumps(ohne, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def bauen():
    daten = {}
    for name in FUNKTIONEN:
        teil = lade_teil(name)
        if teil is None:
            raise SystemExit(f"Teil {name} fehlt")
        daten.update({k: v for k, v in teil.items() if k != "stapel"})
    daten["meta"] = {"seeds": {"abstimmen": C.ABSTIMM_SEED, "messen": C.MESS_SEED, "frisch": C.FRISCH_SEED, "lagen": C.LAGEN_SEED},
                     "vorrat_pruefsumme": W.pruefsumme(np.load(W.DATEI)["kosten"])}
    daten["pruefsumme"] = pruefsumme(daten)
    ZIEL_DATEI.parent.mkdir(exist_ok=True)
    ZIEL_DATEI.write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    log("geschrieben:", ZIEL_DATEI, ZIEL_DATEI.stat().st_size, "Byte")


def pruefe() -> int:
    d = json.loads(ZIEL_DATEI.read_text(encoding="utf-8"))
    fehler = []
    soll = {"abstimmung_vehikel", "vehikel_rinott", "ordnen_vehikel", "frisch", "andere_kennzahl", "konstruiert", "ohne_delta",
            "ohne_delta_zusatz", "synthetisch", "zufall_kurven", "meta", "pruefsumme"}
    if set(d) != soll:
        fehler.append(f"Datenform: {sorted(set(d) ^ soll)}")
    if pruefsumme(d) != d.get("pruefsumme"):
        fehler.append("Prüfsumme stimmt nicht")
    if len(d["vehikel_rinott"]) != len(ZELLEN) or len(d["zufall_kurven"]) != len(C.K_WERTE) * len(C.DELTA_WERTE):
        fehler.append("fehlende Zellen")
    if d["meta"]["vorrat_pruefsumme"] != W.pruefsumme(np.load(W.DATEI)["kosten"]):
        fehler.append("anderer Vorrat")
    # kleine Teilmenge neu rechnen
    z = d["vehikel_rinott"]["15|20"][str(C.E3_N0_STANDARD)]
    v = ev.vorrat()
    wahr = v.wahrheit_ertrag(15)
    gut = E.gute_menge(wahr, 20.0)
    e = RI.rinott(v.quelle(15, C.MESS_SEED), 500, 15, 20.0, 20, tie_seed=C.MESS_SEED)
    e2 = RI.rinott(v.quelle(15, C.MESS_SEED), z["M"] - 500, 15, 20.0, 20, tie_seed=C.MESS_SEED, wdh0=500)
    x = int(np.sum(np.concatenate([e.wahl, e2.wahl]) == int(np.argmax(wahr))))
    y = int(np.sum(gut[np.concatenate([e.wahl, e2.wahl])]))
    log(f"Lkw (15, δ = 20, n0 = 20): x {x} (gespeichert {z['x']}), y {y} (gespeichert {z['y']})")
    if abs(x - z["x"]) > 2 or abs(y - z["y"]) > 2:
        fehler.append("Lkw-Zelle weicht ab")
    gap1 = d["ohne_delta"]["zellen"]["1.0"]["kn_20"]
    neu = ev.lauf_kn(1.0, 20, gap1["M"], C.MESS_SEED)
    log(f"KN gap 1: Läufe {neu['laeufe']:.1f} (gespeichert {gap1['laeufe']:.1f})")
    if abs(neu["laeufe"] - gap1["laeufe"]) > 0.01 * gap1["laeufe"]:
        fehler.append("KN-Zelle weicht ab")
    alt = d.get("ohne_delta_zusatz", {}).get("kn_delta1", {}).get("1.0", {}).get("10")
    if alt is None:
        fehler.append("Ergänzung zu KN für δ = 1 fehlt")
    else:
        neu = ev.lauf_kn(1.0, 10, alt["M"], C.MESS_SEED, delta=1.0)
        log(f"KN für δ = 1, n0 = 10: Läufe {neu['laeufe']:.1f} (gespeichert {alt['laeufe']:.1f})")
        if abs(neu["laeufe"] - alt["laeufe"]) > 0.01 * alt["laeufe"]:
            fehler.append("Ergänzung KN für δ = 1 weicht ab")
    zm = d["zufall_kurven"]["10|0.5"][2]
    neu = ev.zusage_zufall(10, 0.5, zm["n0"], False, C.LAGEN_SEED)
    log(f"zufällige Mittel k = 10: PCS {neu['pcs']:.6f} (gespeichert {zm['pcs']:.6f})")
    if abs(neu["pcs"] - zm["pcs"]) > 1e-6:
        fehler.append("zufällige Lagen weichen ab")
    n_o = d["ordnen_vehikel"]
    if n_o["M"] != ORDNEN_M or n_o["grenze"] != C.ORDNEN_MAX_LKW:
        fehler.append("Ordnen: andere Einstellungen")
    log("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


def main(argv):
    if "--check" in argv:
        return pruefe()
    if argv and argv[0] == "bauen":
        bauen()
        return 0
    namen = list(FUNKTIONEN) if argv == ["alle"] else argv
    for eintrag in namen:
        name, _, auswahl = eintrag.partition(":")
        t = time.time()
        if auswahl:
            daten = FUNKTIONEN[name](auswahl.split(","))
        else:
            daten = FUNKTIONEN[name]()
        speichere_teil(name, daten)
        log(f"Teil {name} fertig ({time.time() - t:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
