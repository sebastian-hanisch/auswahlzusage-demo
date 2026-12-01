"""Je Einheit ein Mini-Test von Hand (SplitMix64, Verteilungen, Konstanten, Rinott, KN, ohne δ, exakte Rechnung, Ordnen, Vehikel, Vorrat)."""

import math

import numpy as np
import pytest

import asz_bechhofer as B
import asz_exakt as E
import asz_kn as KN
import asz_konstanten as K
import asz_ohne_delta as OD
import asz_ordnen as O
import asz_quellen as Q
import asz_rinott as RI
import asz_rng as R
import asz_scenario as S
import asz_vehikel as V
import asz_vorrat as W
from conftest import ERSTE_STUFE, UMFANG_HAND, FesteQuelle


# --- Zufall ------------------------------------------------------------------------------------------------------------------------------------
def test_vektorisierte_fassung_gibt_dieselbe_ganzzahlfolge_wie_splitmix64():
    s = R.SplitMix64(123456789)
    soll = [s.next_u64() for _ in range(64)]
    assert [int(v) for v in R.u64_bei(np.uint64(123456789), np.arange(64))] == soll
    assert [int(v) for v in R.Strom(np.uint64(123456789)).u64(64)] == soll


def test_uniform_ganzzahl_und_normal_folgen_der_skalaren_klasse():
    s = R.SplitMix64(7)
    u = [s.random() for _ in range(40)]
    assert list(R.uniform_bei(np.uint64(7), np.arange(40))) == u
    s = R.SplitMix64(7)
    b = [s.below(1000) for _ in range(40)]
    assert list(R.ganzzahl_bei(np.uint64(7), np.arange(40), 1000)) == b
    s = R.SplitMix64(7)
    n = [s.normal() for _ in range(200)]
    # numpy-Logarithmus und -Kosinus: letzte Binärstelle je Plattform, deshalb Toleranz
    assert np.max(np.abs(R.normal_bei(np.uint64(7), np.arange(200)) - n)) < 1e-12
    assert np.max(np.abs(R.Strom(np.uint64(7)).normal(200) - n)) < 1e-12


def test_strom_rueckt_den_zeiger_weiter():
    a = R.Strom(np.uint64(99))
    teile = np.concatenate([a.uniform(3), a.uniform(5)])
    assert np.array_equal(teile, R.Strom(np.uint64(99)).uniform(8))


def test_teilstroeme_unterscheiden_sich_je_schluessel_und_werden_gebroadcastet():
    starts = R.strom_start(5, 1, np.arange(3)[:, None], np.arange(4)[None, :])
    assert starts.shape == (3, 4) and len(set(starts.ravel().tolist())) == 12
    assert int(R.strom_start(5, 1, 2, 3)) == int(starts[2, 3])
    assert int(R.strom_start(5, 1, 3, 2)) != int(starts[2, 3])


# --- Verteilungen und Konstanten -------------------------------------------------------------------------------------------------------------------
def test_chi2_geschlossen_fuer_zwei_freiheitsgrade():
    assert float(K.chi2_cdf(1.7, 2)) == pytest.approx(1 - math.exp(-0.85), abs=1e-12)
    # ein Freiheitsgrad: P(Z² <= y) = erf(sqrt(y/2))
    assert float(K.chi2_cdf(3.0, 1)) == pytest.approx(math.erf(math.sqrt(1.5)), abs=1e-12)


@pytest.mark.parametrize("nu", [1, 4, 9, 19, 99])
def test_chi2_knoten_haben_gewichtssumme_eins_und_erwartungswert_nu(nu):
    y, w = K.chi2_knoten(nu)
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(w @ y) == pytest.approx(nu, abs=1e-6)


def test_phi_tabelle_gegen_math_erf():
    x = np.linspace(-8.7, 8.7, 4001)
    soll = [0.5 + 0.5 * math.erf(v / math.sqrt(2)) for v in x]
    assert np.max(np.abs(K.Phi(x) - soll)) < 1e-11
    assert float(K.Phi(-30.0)) < 1e-15 and float(K.Phi(30.0)) == pytest.approx(1.0, abs=1e-15)


def test_rinott_h_geschlossen_im_cauchy_fall():
    # k = 2, n0 = 2: t mit einem Freiheitsgrad ist Cauchy, die Differenz zweier ist Cauchy mit Skala 2
    assert K.rinott_h(2, 2) == pytest.approx(2 * math.tan(0.45 * math.pi), abs=2e-4)


@pytest.mark.parametrize("k,n0,soll", [(2, 10, 2.6141), (3, 10, 3.1657), (10, 10, 4.2895), (10, 20, 3.8753), (10, 40, 3.7157), (100, 40, 4.8856)])
def test_rinott_h_gegen_die_eigenen_literaturwerte(k, n0, soll):
    assert K.rinott_h(k, n0) == pytest.approx(soll, abs=3e-4)


def test_rinott_h_reicht_mit_200_knoten_auch_bei_grossem_k():
    assert K.rinott_h(500, 5, p=0.975) == pytest.approx(K.rinott_h(500, 5, p=0.975, knoten=500), abs=1e-6)
    assert K.rinott_h(500, 5, p=0.975) == pytest.approx(16.309, abs=2e-3)


@pytest.mark.parametrize("args", [(1, 10), (3, 1), (3, 10, 0.2), (3, 10, 1.0)])
def test_rinott_h_lehnt_ungueltige_eingaben_ab(args):
    with pytest.raises(ValueError):
        K.rinott_h(*args)


def test_bechhofer_h_bei_zwei_varianten_ist_das_normalquantil():
    assert K.bechhofer_h(2) == pytest.approx(1.6448536, abs=1e-5)
    assert B.umfang(2, 0.5) == 22


def test_bechhofer_von_hand_bei_zwei_varianten():
    pcs, pgs, n = B.pcs_pgs([0.0, -0.5], 0.5, 1.0)
    assert n == 22 and pcs == pytest.approx(0.9514, abs=1e-4) and pgs == pytest.approx(pcs, abs=1e-12)
    # streut die beste doppelt so stark, ist die PCS Φ(0,5·√(22/5))
    verletzt, _, _ = B.pcs_pgs([0.0, -0.5], 0.5, [2.0, 1.0])
    assert verletzt == pytest.approx(float(K.Phi(0.5 * math.sqrt(22 / 5))), abs=1e-8)
    assert verletzt == pytest.approx(0.853, abs=1e-3)


# --- Rinott ------------------------------------------------------------------------------------------------------------------------------------
def test_erste_stufe_von_hand():
    m, s2 = RI.kennwerte(np.array([ERSTE_STUFE[n] for n in "ABC"], float))
    assert list(m) == [12.0, 11.0, 10.0]
    assert list(s2) == pytest.approx([2.0, 6.5, 0.5])


def test_umfang_von_hand():
    h = K.rinott_h(3, 5)
    assert h == pytest.approx(3.9048, abs=1e-4)
    assert list(RI.umfang(np.array([2.0, 6.5, 0.5]), h, 1.0, 5)) == [UMFANG_HAND[n] for n in "ABC"]


def test_umfang_ohne_streuung_ist_n0_und_ganzzahlige_werte_werden_nicht_aufgerundet():
    assert int(RI.umfang(0.0, 4.0, 1.0, 5)) == 5
    # h²S²/δ² = 16 exakt (bis auf Rundungsrauschen) darf nicht 17 werden
    assert int(RI.umfang(1.0 + 1e-15, 4.0, 1.0, 5)) == 16
    with pytest.raises(ValueError):
        RI.umfang(1.0, 4.0, 0.0, 5)


def test_gleichstand_wird_durch_die_zufallszahl_entschieden():
    werte = np.array([[1.0, 3.0, 3.0]])
    assert int(RI.waehle(werte, np.array([[0.0, 0.9, 0.1]]))[0]) == 1
    assert int(RI.waehle(werte, np.array([[0.0, 0.1, 0.9]]))[0]) == 2
    assert int(RI.waehle(werte, np.array([[0.99, 0.1, 0.2]]), gueltig=np.array([[True, False, True]]))[0]) == 2


def test_rinott_von_hand(handinstanz):
    e = RI.rinott(handinstanz, 1, 3, 1.0, 5, h=K.rinott_h(3, 5))
    assert list(e.N[0]) == [31, 100, 8] and int(e.laeufe[0]) == 139
    assert list(e.mittel[0]) == pytest.approx([366 / 31, 12.35, 81 / 8])
    assert int(e.wahl[0]) == 1                       # B, obwohl nach der ersten Stufe A vorn lag
    assert int(np.argmax(e.mittel1[0])) == 0
    assert RI.pruefe_ergebnis(e) == []


def test_pruefer_meldet_verfaelschte_ergebnisse(handinstanz):
    e = RI.rinott(handinstanz, 1, 3, 1.0, 5, h=K.rinott_h(3, 5))
    e.N[0, 2] = 4
    assert any("weniger als n0" in f for f in RI.pruefe_ergebnis(e))
    e.N[0, 2] = 8
    e.wahl[0] = 0
    assert any("größte Gesamtmittel" in f for f in RI.pruefe_ergebnis(e))


def test_rinott_n_max_bricht_ab(handinstanz):
    with pytest.raises(ValueError, match="N_max"):
        RI.rinott(handinstanz, 1, 3, 1.0, 5, h=K.rinott_h(3, 5), N_max=50)


# --- KN ------------------------------------------------------------------------------------------------------------------------------------------
def test_kn_h2_von_hand():
    # k = 3, n0 = 5, α = 0,05: η = ½((0,05)^(-1/2) − 1), h² = 8η
    eta = 0.5 * (0.05 ** -0.5 - 1)
    assert KN.kn_h2(3, 5) == pytest.approx(8 * eta)


def test_kn_grenze_faellt_auf_null():
    S2 = np.array(4.0)
    assert float(KN.kn_grenze(S2, 5, 10.0, 1.0)) == pytest.approx(1.0 / 10 * (40 - 5))
    assert float(KN.kn_grenze(S2, 40, 10.0, 1.0)) == 0.0 and float(KN.kn_grenze(S2, 41, 10.0, 1.0)) == 0.0


def test_kn_schritt_scheidet_gleichzeitig_aus():
    summen = np.array([[10.0, 7.0, 9.0]])
    aktiv = np.array([[True, True, True]])
    rW = np.full((1, 3, 3), 1.5)
    # V2 liegt 3 hinter V1 (> 1,5), V3 nur 1
    assert KN.kn_schritt(summen, aktiv, rW).tolist() == [[True, False, True]]
    assert KN.kn_schritt(summen, np.array([[False, True, True]]), rW).tolist() == [[False, False, True]]


def test_differenz_varianzen_von_hand():
    x = np.array([[[1.0, 2.0, 3.0], [1.0, 1.0, 4.0]]])
    # Differenzen 0, 1, -1: Mittel 0, Varianz 1
    assert KN.differenz_varianzen(x)[0, 0, 1] == pytest.approx(1.0)
    assert KN.differenz_varianzen(x)[0, 0, 0] == pytest.approx(0.0, abs=1e-12)


def test_kn_mit_festen_werten_und_spur():
    # V1 liegt in jedem Lauf klar vorn: V2 und V3 scheiden nach der ersten Stufe aus
    daten = [[10, 11, 10, 11] + [10.5] * 10, [1, 2, 1, 2] + [1.5] * 10, [2, 1, 2, 1] + [1.5] * 10]
    e = KN.kn(FesteQuelle(daten), 1, 3, 1.0, 4, spur=True)
    assert int(e.wahl[0]) == 0 and e.spur[0]["r"] == 4 and e.spur[0]["ausgeschieden"] == [1, 2]
    assert e.N[0].tolist() == [4, 4, 4]
    with pytest.raises(ValueError):
        KN.kn(FesteQuelle(daten), 2, 3, 1.0, 4, spur=True)


def test_kn_bricht_bei_max_r_ab_und_waehlt_das_groesste_mittel():
    # Differenzen der ersten Stufe −1 und +1: S² = 2, h² = 99, bei δ = 1 ist die Grenze bis r = 197 positiv, und niemand liegt so weit zurück
    daten = [[1.0, 2.0] * 20, [2.0, 1.0] * 20]
    e = KN.kn(FesteQuelle(daten), 1, 2, 1.0, 2, max_r=9)     # bei r = 9 liegt die zweite Variante um 1 in der Summe vorn
    assert bool(e.abgeschnitten[0]) and e.N[0].tolist() == [9, 9] and int(e.wahl[0]) == 1


def test_kn_identische_varianten_enden_nach_der_ersten_stufe_und_der_zufall_entscheidet():
    # gleiche Läufe: S² = 0, also W = 0, und die Summen sind exakt gleich; die Siebregel streicht keine, die Grenze ist aber schon geschlossen
    daten = [[1.0, 2.0, 4.0] * 10, [1.0, 2.0, 4.0] * 10]
    e = KN.kn(FesteQuelle(daten), 400, 2, 1.0, 3, max_r=30, tie_seed=5)
    assert not e.abgeschnitten.any() and (e.N == 3).all()
    assert 150 < int((e.wahl == 0).sum()) < 250             # je Wiederholung eigene Zufallszahlen: ungefähr die Hälfte je Variante
    assert np.array_equal(e.wahl, KN.kn(FesteQuelle(daten), 400, 2, 1.0, 3, max_r=30, tie_seed=5).wahl)


def test_kn_identisches_paar_wartet_auf_die_dritte_und_endet_dann():
    # A = B = 3 in jedem Lauf; C = 1, 4, dann 2. k = 3, n0 = 2: h² = 399, S²_AC = 4,5, bei δ = 10 ist r·W = 89,775 − 5r.
    # C liegt bei r Läufen um r − 1 zurück: erstmals mehr als r·W bei r = 16. Danach sind nur A und B übrig, ihre Grenze ist null.
    a = [3.0] * 40
    e = KN.kn(FesteQuelle([a, a, [1.0, 4.0] + [2.0] * 38]), 1, 3, 10.0, 2, max_r=30, spur=True)
    assert KN.kn_h2(3, 2) == pytest.approx(399.0) and e.S2[0, 2] == pytest.approx(4.5) and e.S2[0, 1] == 0.0
    assert not e.abgeschnitten[0] and e.N[0].tolist() == [16, 16, 16] and int(e.wahl[0]) in (0, 1)
    assert e.spur[-1]["r"] == 16 and e.spur[-1]["ausgeschieden"] == [2] and e.spur[-1]["aktiv"] == [0, 1, 2]


def test_kn_gleichstand_erst_am_ende_der_grenze_beendet_das_verfahren():
    # S² = 2, h² = 99, δ = 8: h²·S²/δ² = 3,09. Gleiche Summen bei r = 2 und 3 (Grenze noch offen: weiter), bei r = 4 ist die Grenze null.
    # Was danach käme (A holt 5), gehört nicht mehr zum Verfahren.
    daten = [[1.0, 0.0, 0.0, 0.0, 5.0, 5.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    e = KN.kn(FesteQuelle(daten), 200, 2, 8.0, 2, max_r=6, tie_seed=1)
    assert float(KN.kn_grenze(2.0, 3, 99.0, 8.0)) > 0.0 == float(KN.kn_grenze(2.0, 4, 99.0, 8.0))
    assert not e.abgeschnitten.any() and (e.N == 4).all() and 60 < int((e.wahl == 0).sum()) < 140
    # liegt das Ende der Grenze genau auf max_r, ist das kein Abbruch
    knapp = KN.kn(FesteQuelle(daten), 1, 2, 8.0, 2, max_r=4)
    assert not knapp.abgeschnitten[0] and knapp.N[0].tolist() == [4, 4]


def test_kn_endet_spaetestens_wo_alle_grenzen_null_sind():
    # Eigenschaft aus der Definition, mit gerundeten Läufen (viele exakte Gleichstände): nie mehr Läufe als r* = max(n0, ⌈h²·S²_il/δ²⌉)
    class Gerundet(Q.NormalQuelle):
        def aus_start(self, start, var, j, wdh=None):
            return np.round(super().aus_start(start, var, j, wdh) / 2.0)

    q = Gerundet([0.0, 0.0, 0.0, -0.5], 2.0, seed=8)
    n0, delta = 4, 1.0
    e = KN.kn(q, 300, 4, delta, n0, max_r=100_000)
    S2 = KN.differenz_varianzen(Q.block(q, np.arange(300), 4, 0, n0))
    grenze = np.maximum(n0, np.ceil(KN.kn_h2(4, n0) * S2.max(axis=(1, 2)) / delta ** 2))
    assert not e.abgeschnitten.any() and np.all(e.N.max(axis=1) <= grenze)


def test_kn_beendete_wiederholungen_im_stapel_bleiben_unberuehrt():
    # eine per Gleichstand beendete Wiederholung hat noch mehrere Varianten; die übrigen Wiederholungen im Stapel dürfen an ihr nichts mehr ändern
    class Gerundet(Q.NormalQuelle):
        def aus_start(self, start, var, j, wdh=None):
            return np.round(super().aus_start(start, var, j, wdh) / 2.0)

    q = Gerundet([0.0, 0.0, -0.5], 2.0, seed=8)
    stapel = KN.kn(q, 120, 3, 4.0, 4, tie_seed=9)
    einzeln = KN.kn(q, 120, 3, 4.0, 4, tie_seed=9, stueck=1)        # jede Wiederholung für sich
    gleichauf_moeglich = KN.kn(q, 120, 3, 1.0, 4, tie_seed=9)
    assert np.array_equal(gleichauf_moeglich.N, KN.kn(q, 120, 3, 1.0, 4, tie_seed=9, stueck=1).N)
    assert np.array_equal(stapel.N, einzeln.N) and np.array_equal(stapel.wahl, einzeln.wahl)


def test_kn_vorauslesen_ist_ein_parameter_und_aendert_nur_die_blockgroesse():
    class Mitschrift(Q.NormalQuelle):
        breiten: list

        def aus_start(self, start, var, j, wdh=None):
            self.breiten.append(np.shape(j)[-1])
            return super().aus_start(start, var, j, wdh)

    ergebnisse = {}
    for breite in (None, 1, 5, 200):
        q = Mitschrift([0.0, -0.3, -0.6, -0.9], 1.0, seed=12)
        q.breiten = []
        e = KN.kn(q, 25, 4, 0.5, 6) if breite is None else KN.kn(q, 25, 4, 0.5, 6, vorauslesen=breite)
        soll = KN.PUFFER if breite is None else breite
        assert q.breiten[0] == 6 and max(q.breiten[1:]) == soll == (64 if breite is None else breite)     # erste Stufe, dann die Blöcke
        ergebnisse[breite] = (e.wahl.tolist(), e.N.tolist())
    assert all(v == ergebnisse[None] for v in ergebnisse.values())
    with pytest.raises(ValueError):
        KN.kn(Q.NormalQuelle([0.0, -1.0], 1.0, seed=1), 1, 2, 0.5, 5, vorauslesen=0)


# --- ohne Indifferenzzone ---------------------------------------------------------------------------------------------------------------------
def test_grenze_ohne_delta_bei_einem_lauf():
    a = OD.konstante_a(2)
    assert a == pytest.approx(-2 * math.log(0.1))
    # S² = 2 (Summe zweier Streuungen 1), n = 1
    assert float(OD.grenze(2.0, 1, a)) == pytest.approx(math.sqrt(4 * (a + math.log(2))))


def test_grenze_ohne_delta_waechst_mit_n():
    a = OD.konstante_a(10)
    werte = [float(OD.grenze(2.0, n, a)) for n in range(2, 500)]
    assert all(b > x for x, b in zip(werte, werte[1:]))


def test_schritt_ohne_delta_von_hand():
    summen = np.array([[10.0, 4.0]])
    aktiv = np.array([[True, True]])
    assert OD.schritt(summen, aktiv, np.full((1, 2, 2), 5.0)).tolist() == [[True, False]]
    assert OD.schritt(summen, aktiv, np.full((1, 2, 2), 7.0)).tolist() == [[True, True]]


def test_paar_varianzen_aus_kreuzprodukten():
    x = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 4.0]])
    Q2 = (x @ x.T)[None, :, :]
    assert OD.paar_varianzen(Q2, x.sum(axis=1)[None, :], 3)[0, 0, 1] == pytest.approx(1.0)


# --- exakte Rechnung ------------------------------------------------------------------------------------------------------------------------
def test_verteilung_von_n_summiert_sich_zu_eins_und_beginnt_bei_n0():
    n, p, erwartet = E.n_verteilung(10, 0.5, K.rinott_h(3, 10), 1.0)
    assert n.min() == 10 and p.sum() == pytest.approx(1.0) and erwartet >= 10


def test_bei_zwei_varianten_mit_festem_n_ist_die_pcs_phi():
    v = E.normal_verteilung(87.0, 1.0)
    P = E.wahl_wahrscheinlichkeiten([0.0, -0.25], [v, v])
    assert P[0] == pytest.approx(float(K.Phi(0.25 * math.sqrt(87 / 2))), abs=1e-9)
    assert P.sum() == pytest.approx(1.0, abs=1e-9)


def test_gute_menge_zaehlt_genau_delta_nicht():
    assert E.gute_menge([0.0, -0.5, -0.4999], 0.5).tolist() == [True, False, True]
    # Gleitkomma: 0,3 − 0,2 ist nicht exakt 0,1
    assert E.gute_menge([0.3, 0.2], 0.1).tolist() == [True, False]
    assert E.ist_zugesagt([1.0, 0.5], 0.5) and not E.ist_zugesagt([1.0, 0.51], 0.5)


def test_verteilung_ist_symmetrisch_und_stuetzt_sich_auf_die_richtige_breite():
    v = E.normal_verteilung(25.0, 1.0)
    assert float(v.cdf(0.0)) == pytest.approx(0.5, abs=1e-12)
    assert float(v.cdf(0.2)) == pytest.approx(float(K.Phi(1.0)), abs=1e-9)


# --- Ordnen -------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k,soll", [(2, (87, 62, 81)), (10, (187, 94, 126)), (50, (265, 138, 173))])
def test_ordnen_und_messen_von_hand(k, soll):
    r = O.noetige_laeufe(S.mittel_lage("lfc", k, 0.25), 0.25)
    assert (r["wahl"], r["wert"], r["alle"]) == soll and r["gut"] == r["wahl"]


def test_p_alle_ist_die_potenz():
    assert O.p_alle([0.0] * 3, 4, 0.5) == pytest.approx((2 * float(K.Phi(1.0)) - 1) ** 3)


def test_kleinstes_n_findet_die_schwelle():
    assert O.kleinstes_n(lambda n: n / 100, 0.95) == 95
    assert O.kleinstes_n(lambda n: 1.0, 0.95) == 1
    assert O.kleinstes_n(lambda n: 0.0, 0.95, grenze=1000) is None


def test_gewinnerfluch_bei_zwei_gleich_guten():
    z = np.linspace(-9, 9, 3601)
    emax = np.trapezoid(z * 2 * K.phi(z) * K.Phi(z), z)
    assert emax == pytest.approx(1 / math.sqrt(math.pi), abs=1e-6)


# --- Szenarien -------------------------------------------------------------------------------------------------------------------------------------
def test_lagen_von_hand():
    assert S.mittel_lage("lfc", 3, 0.5).tolist() == [0.0, -0.5, -0.5]
    assert S.mittel_lage("knapp", 3, 0.5).tolist() == pytest.approx([0.0, -0.1, -0.2])
    assert S.mittel_lage("weit", 3, 0.5).tolist() == [0.0, -1.5, -1.5]
    assert S.mittel_lage("treppe", 3, 0.5).tolist() == [0.0, -0.5, -1.0]
    assert S.mittel_lage("treppe2", 3, 0.1).tolist() == pytest.approx([0.0, -0.2, -0.4])
    assert S.streuung([0.0, 1.0, 0.5], True).tolist() == [1.0, 2.0, 1.0]
    with pytest.raises(ValueError):
        S.mittel_lage("nichts", 3, 0.5)


def test_zufaellige_lage_haengt_an_seed_und_ziehung():
    a = S.mittel_lage("zufall", 5, 0.5, 3, 0)
    assert np.array_equal(a, S.mittel_lage("zufall", 5, 0.5, 3, 0))
    assert not np.array_equal(a, S.mittel_lage("zufall", 5, 0.5, 3, 1))
    assert not np.array_equal(a, S.mittel_lage("zufall", 5, 0.5, 4, 0))


# --- Quellen -------------------------------------------------------------------------------------------------------------------------------------
def test_summen_gleich_der_summe_einzelner_beobachtungen():
    q = Q.NormalQuelle([0.0, 1.0], [1.0, 2.0], seed=3)
    wdh, var, von, bis = np.array([0, 5, 5]), np.array([1, 0, 1]), np.array([2, 0, 4]), np.array([9, 6, 4])
    soll = [float(Q.werte(q, w, v, np.arange(a, b)).sum()) if b > a else 0.0 for w, v, a, b in zip(wdh, var, von, bis)]
    assert Q.summen(q, wdh, var, von, bis) == pytest.approx(soll, rel=1e-12)
    # in kleinen Blöcken dasselbe, auch wenn eine einzelne Zelle größer als der Block ist
    assert Q.summen(q, wdh, var, von, bis, stueck=3) == pytest.approx(soll, rel=1e-12)


def test_block_und_werte_stimmen_ueberein():
    q = Q.NormalQuelle([0.0, 1.0, 2.0], 1.0, seed=3)
    b = Q.block(q, np.arange(2), 3, 4, 5)
    assert b.shape == (2, 3, 5)
    assert float(b[1, 2, 3]) == pytest.approx(float(Q.werte(q, 1, 2, 7)), abs=1e-15)


def test_normalquelle_mit_mitteln_je_wiederholung():
    mu = np.array([[0.0, 0.0], [10.0, 0.0]])
    q = Q.NormalQuelle(mu, 1.0, seed=1)
    x = Q.block(q, np.arange(2), 2, 0, 50).mean(axis=2)
    assert x[1, 0] - x[0, 0] > 8
    e = RI.rinott(q, 2, 2, 5.0, 5)
    assert int(e.wahl[1]) == 0


def test_vorratquelle_unabhaengig_und_gemeinsam():
    daten = np.arange(40.0).reshape(20, 2)
    unab = Q.VorratQuelle(daten, seed=1)
    gem = Q.VorratQuelle(daten, seed=1, gemeinsam=True)
    a = Q.werte(gem, 0, np.array([0, 1]), np.arange(30)[:, None])
    assert np.all(a[:, 1] - a[:, 0] == 1.0)                      # gleiche Zeile für beide Varianten
    b = Q.werte(unab, 0, np.array([0, 1]), np.arange(30)[:, None])
    assert not np.all(b[:, 1] - b[:, 0] == 1.0)
    assert np.all(b[:, 0] % 2 == 0) and np.all(b[:, 1] % 2 == 1)   # richtige Spalte


# --- Vehikel und Vorrat ------------------------------------------------------------------------------------------------------------------
def test_36_und_15_verteilungen():
    assert len(V.alle_verteilungen()) == 36 and len(V.verteilungen(15)) == 15
    assert all(sum(s) == 10 and min(s) >= 1 for s in V.alle_verteilungen())
    assert all(min(s) >= 2 for s in V.verteilungen(15))
    with pytest.raises(ValueError):
        V.verteilungen(20)


def test_ertrag_dreht_das_vorzeichen():
    assert V.ertrag(np.array([80.0, 90.0])).tolist() == [-80.0, -90.0]


def test_blockierte_stufen_bedienen_nicht():
    (n1, n2, n3), ankunft, r1, r2, r3 = V.uebergangsraten((3, 3, 4))
    i = (5, V.C2, 0)                        # Prüfung voll: Einfahrt kann nichts abgeben
    assert r1[i] == 0 and r2[i] == 3 * 8.0
    j = (5, 7, 0)                           # genau ein freier Platz: nur eine Bedienung an der Einfahrt
    assert r1[j] == 12.0
    assert ankunft[(V.C1, 0, 0)] == 0 and ankunft[(0, 0, 0)] == 18.0
    assert r3[(0, 0, 7)] == 4 * 6.0 and r2[(0, 5, V.C3)] == 0


def test_wahrheit_der_besten_verteilungen():
    # Gegenproben: Kosten von (3,3,4) = 80,488; Abstände zur zweit- und drittbesten 0,111 und 3,231
    w = {s: V.wahrheit(s) for s in V.verteilungen(15)}
    rang = sorted(w, key=w.get)
    assert rang[:3] == [(3, 3, 4), (2, 4, 4), (2, 3, 5)]
    assert w[(3, 3, 4)] == pytest.approx(80.488, abs=2e-3)
    assert w[(2, 4, 4)] - w[(3, 3, 4)] == pytest.approx(0.111, abs=2e-3)
    assert w[(2, 3, 5)] - w[(3, 3, 4)] == pytest.approx(3.231, abs=2e-3)


def test_wahrheit_kennzahl_abgewiesen_und_ungueltig():
    assert V.wahrheit((3, 3, 4), "abgewiesen") == pytest.approx(1.3207, abs=1e-3)
    with pytest.raises(ValueError):
        V.wahrheit((3, 3, 4), "anderes")
    stunden, abgewiesen, masse = V.erwartete_integrale((3, 3, 4))
    assert masse == pytest.approx(1.0, abs=1e-9)
    assert stunden + 3 * abgewiesen == pytest.approx(V.wahrheit((3, 3, 4)), rel=1e-12)


def test_simulation_gleich_der_schleifenfassung():
    for i in range(10):
        start = R.strom_start(5, 3, i)
        k, a = V.simuliere((3, 3, 4), 1, start)
        ks, as_ = V.simuliere_langsam((3, 3, 4), start)
        assert k[0] == pytest.approx(ks, abs=1e-9) and int(a[0]) == as_


def test_simulationsmittel_liegt_bei_der_exakten_wahrheit():
    kosten, abgewiesen = V.simuliere_schichten((2, 4, 4), 20000, seed=77)
    se = kosten.std(ddof=1) / math.sqrt(kosten.size)
    assert abs(kosten.mean() - V.wahrheit((2, 4, 4))) < 4 * se
    se_a = abgewiesen.std(ddof=1) / math.sqrt(abgewiesen.size)
    assert abs(abgewiesen.mean() - V.wahrheit((2, 4, 4), "abgewiesen")) < 4 * se_a


def test_verschieben_setzt_die_spaltenmittel_exakt():
    roh = np.array([[1.0, 5.0], [3.0, 9.0]])
    neu, shift = W.verschiebe_auf_wahrheit(roh, [10.0, 0.0])
    assert neu.mean(axis=0).tolist() == [10.0, 0.0] and shift.tolist() == [8.0, -7.0]
    assert np.ptp(neu, axis=0).tolist() == np.ptp(roh, axis=0).tolist()      # Form unverändert


def test_vorrat_hat_36_spalten_mit_exakten_mitteln():
    v = W.lade()
    assert v.kosten.shape == (W.ZEILEN, 36)
    assert np.allclose(v.kosten.mean(axis=0), v.wahrheit, atol=1e-9)
    assert np.allclose(v.wahrheit, V.wahrheit_alle(V.alle_verteilungen()), atol=1e-8)
    assert v.ertrag(15).shape == (W.ZEILEN, 15)
    assert np.allclose(v.ertrag(15).mean(axis=0), v.wahrheit_ertrag(15), atol=1e-9)
    assert np.array_equal(v.ertrag(36), -v.kosten)
    roh = W.lade(roh=True)
    assert not np.allclose(roh.kosten.mean(axis=0), roh.wahrheit, atol=1e-3)


def test_spalten_sind_die_richtigen_verteilungen():
    v = W.lade()
    assert [v.verteilungen[i] for i in v.spalten(15)] == V.verteilungen(15)
