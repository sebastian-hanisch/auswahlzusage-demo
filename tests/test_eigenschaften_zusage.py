"""Eigenschaften, die aus den Definitionen folgen, und Randfälle."""

import math

import numpy as np
import pytest

import asz_exakt as E
import asz_kn as KN
import asz_konstanten as K
import asz_ohne_delta as OD
import asz_quellen as Q
import asz_rinott as RI
import asz_scenario as S


def _lagen(k, n=25, seed=1):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(k) * rng.choice([0.3, 1.0]) for _ in range(n)]


def test_alle_mittel_verschieben_aendert_nichts():
    r = E.RinottExakt(5, 10, 0.5)
    for mu in _lagen(5):
        assert r.pcs_pgs(mu) == pytest.approx(r.pcs_pgs(mu + 7.5), abs=1e-9)


def test_mittel_streuung_und_delta_gemeinsam_skalieren_aendert_nichts():
    a = E.RinottExakt(5, 10, 0.5, sigma=[1, 2, 1, 1, 1.5])
    b = E.RinottExakt(5, 10, 2.0, sigma=[4, 8, 4, 4, 6])
    for mu in _lagen(5, 15):
        assert a.pcs_pgs(mu) == pytest.approx(b.pcs_pgs(4 * mu), abs=1e-7)
    assert a.erwartete_laeufe == pytest.approx(b.erwartete_laeufe, rel=1e-9)


def test_pcs_hoechstens_pgs_und_gleich_ohne_gegner_innerhalb_delta():
    r = E.RinottExakt(6, 8, 0.5)
    for mu in _lagen(6, 40):
        pcs, pgs = r.pcs_pgs(mu)
        assert pcs <= pgs + 1e-12
        if E.ist_zugesagt(mu, 0.5):
            assert pcs == pytest.approx(pgs, abs=1e-12)


def test_mehr_abstand_senkt_die_pcs_nicht():
    r = E.RinottExakt(5, 10, 0.5)
    werte = [r.pcs_pgs(np.array([0.0] + [-d] * 4))[0] for d in np.linspace(0.01, 2.0, 21)]
    assert all(b >= a - 1e-9 for a, b in zip(werte, werte[1:]))
    # bei Abstand 0 sind alle beste, die PCS springt dort auf 1
    assert r.pcs_pgs(np.zeros(5))[0] == pytest.approx(1.0, abs=1e-9)


def test_umnummerieren_vertauscht_nur_die_wahrscheinlichkeiten():
    r = E.RinottExakt(4, 10, 0.5, sigma=[1, 2, 1.5, 0.5])
    mu = np.array([0.0, -0.2, -0.6, -0.1])
    perm = [2, 0, 3, 1]
    r2 = E.RinottExakt(4, 10, 0.5, sigma=r.sigma[perm])
    assert r2.wahrscheinlichkeiten(mu[perm]) == pytest.approx(r.wahrscheinlichkeiten(mu)[perm], abs=1e-9)


def test_alle_gleich_pgs_ist_eins():
    pcs, pgs = E.RinottExakt(6, 5, 1.0).pcs_pgs(np.zeros(6))
    assert pgs == pytest.approx(1.0, abs=1e-9) and pcs == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("k,n0", [(2, 2), (2, 5), (3, 2), (25, 640), (100, 40)])
def test_raender_exakt(k, n0):
    pcs, pgs = E.RinottExakt(k, n0, 1.0).pcs_pgs(S.mittel_lage("lfc", k, 1.0))
    assert 0.95 - 1e-6 <= pcs <= 1.0 + 1e-9 and pcs == pytest.approx(pgs)


def test_genau_delta_dahinter_zaehlt_nicht_zur_guten_wahl():
    r = E.RinottExakt(2, 10, 0.3)
    mu = np.array([0.3, 0.0])                  # Gleitkomma: 0,3 − 0,3 = 0, Abstand genau δ
    P = r.wahrscheinlichkeiten(mu)
    assert r.pcs_pgs(mu)[1] == pytest.approx(P[0])


def test_varianz_null_in_der_ersten_stufe_gibt_n0():
    from conftest import FesteQuelle
    daten = [[1.0] * 8, [0.0] * 8]
    e = RI.rinott(FesteQuelle(daten), 1, 2, 0.5, 5)
    assert e.N[0].tolist() == [5, 5] and int(e.wahl[0]) == 0


def test_verschiebung_der_beobachtungen_aendert_kn_nicht():
    mu = S.mittel_lage("knapp", 6, 0.5)
    a = KN.kn(Q.NormalQuelle(mu, 1.0, seed=3), 40, 6, 0.5, 10)
    b = KN.kn(Q.NormalQuelle(mu + 100.0, 1.0, seed=3), 40, 6, 0.5, 10)
    assert np.array_equal(a.wahl, b.wahl) and np.array_equal(a.N, b.N)


def test_verschiebung_der_beobachtungen_aendert_ohne_delta_nicht():
    mu = S.mittel_lage("lfc", 4, 1.0)
    a = OD.ohne_delta(Q.NormalQuelle(mu, 1.0, seed=3), 20, 4, 10)
    b = OD.ohne_delta(Q.NormalQuelle(mu + 5.0, 1.0, seed=3), 20, 4, 10)
    assert np.array_equal(a.wahl, b.wahl) and np.array_equal(a.N, b.N)


def test_kn_und_ohne_delta_haben_mindestens_n0_laeufe():
    q = Q.NormalQuelle(S.mittel_lage("weit", 5, 1.0), 1.0, seed=4)
    e = KN.kn(q, 30, 5, 1.0, 12)
    f = OD.ohne_delta(q, 30, 5, 12)
    assert e.N.min() >= 12 and f.N.min() >= 12
    assert np.all((e.N == e.N.max(axis=1, keepdims=True))[np.arange(30), e.wahl])     # die Gewählte läuft bis zum Ende


def test_ergebnis_haengt_nicht_an_der_stueckelung_der_wiederholungen():
    q = Q.NormalQuelle(S.mittel_lage("lfc", 5, 0.5), 1.0, seed=6)
    ganz = RI.rinott(q, 30, 5, 0.5, 10)
    teile = np.concatenate([RI.rinott(q, 10, 5, 0.5, 10, wdh0=a).N for a in (0, 10, 20)])
    assert np.array_equal(ganz.N, teile)
    kn_ganz = KN.kn(q, 30, 5, 0.5, 10)
    kn_teile = np.concatenate([KN.kn(q, 10, 5, 0.5, 10, wdh0=a).wahl for a in (0, 10, 20)])
    assert np.array_equal(kn_ganz.wahl, kn_teile)


def test_wiederholbar_mit_gleichem_seed_und_anders_mit_anderem():
    mu = S.mittel_lage("lfc", 5, 0.5)
    a = RI.rinott(Q.NormalQuelle(mu, 1.0, seed=8), 20, 5, 0.5, 10).N
    assert np.array_equal(a, RI.rinott(Q.NormalQuelle(mu, 1.0, seed=8), 20, 5, 0.5, 10).N)
    assert not np.array_equal(a, RI.rinott(Q.NormalQuelle(mu, 1.0, seed=9), 20, 5, 0.5, 10).N)


def test_h_waechst_mit_k_und_faellt_mit_n0():
    assert K.rinott_h(5, 10) < K.rinott_h(10, 10) < K.rinott_h(100, 10)
    assert K.rinott_h(10, 5) > K.rinott_h(10, 10) > K.rinott_h(10, 40) > K.rinott_h(10, 640)
    # Grenzfall n0 → ∞: die Doppelintegration wird zu Φ(h/√2)^(k−1) = 0,95 (k−1 unabhängige Vergleiche)
    h_grenz = math.sqrt(2) * K.loese_steigend(lambda x: float(K.Phi(x)) - 0.95 ** (1 / 9), 0.0, 8.0)
    assert K.rinott_h(10, 640) == pytest.approx(h_grenz, rel=0.01)
    assert K.rinott_h(10, 640) > math.sqrt(2) * K.bechhofer_h(10)          # Bechhofer nutzt die Korrelation 1/2 der Vergleiche
