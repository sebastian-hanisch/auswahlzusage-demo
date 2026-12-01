"""Zweig-Tests: Jede Variante weicht auf mindestens einer Instanz ab (sonst liefe ein Zweig nie)."""

import numpy as np

import asz_bechhofer as B
import asz_exakt as E
import asz_kn as KN
import asz_konstanten as K
import asz_ohne_delta as OD
import asz_quellen as Q
import asz_rinott as RI
import asz_scenario as S


def test_rinott_weicht_von_bechhofer_ab():
    mu = S.mittel_lage("lfc", 10, 0.5)
    sigma = np.array([2.0] + [1.0] * 9)
    rinott = E.RinottExakt(10, 20, 0.5, sigma=sigma).pcs_pgs(mu)[0]
    bech = B.pcs_pgs(mu, 0.5, sigma, 1.0)[0]
    assert rinott - bech > 0.1


def test_mit_und_ohne_delta_weichen_ab():
    q = Q.NormalQuelle(S.mittel_lage("lfc", 10, 0.5), 1.0, seed=5)
    mit = KN.kn(q, 100, 10, 0.5, 20)
    ohne = OD.ohne_delta(q, 100, 10, 20)
    assert ohne.laeufe.mean() > 2 * mit.laeufe.mean()


def test_pcs_und_pgs_zaehlung_weichen_ab():
    pcs, pgs = E.RinottExakt(10, 20, 0.5).pcs_pgs(S.mittel_lage("knapp", 10, 0.5))
    assert pgs - pcs > 0.3


def test_gemeinsame_und_unabhaengige_vorratsziehung_weichen_ab():
    daten = np.random.default_rng(1).standard_normal((300, 4))
    a = KN.kn(Q.VorratQuelle(daten, seed=1), 20, 4, 0.5, 10)
    b = KN.kn(Q.VorratQuelle(daten, seed=1, gemeinsam=True), 20, 4, 0.5, 10)
    assert not np.array_equal(a.N, b.N)


def test_laute_beste_aendert_rinott():
    leise = E.RinottExakt(10, 20, 0.5)
    laut = E.RinottExakt(10, 20, 0.5, sigma=[2.0] + [1.0] * 9)
    assert laut.erwartete_laeufe > leise.erwartete_laeufe * 1.2


def test_kn_siebt_und_rinott_nicht():
    q = Q.NormalQuelle(S.mittel_lage("weit", 10, 1.0), 1.0, seed=2)
    k_ = KN.kn(q, 20, 10, 1.0, 10)
    r = RI.rinott(q, 20, 10, 1.0, 10)
    assert k_.N.min() < k_.N.max() and k_.laeufe.mean() < r.laeufe.mean()


def test_bechhofer_h_ist_nicht_rinotts_h():
    assert abs(K.bechhofer_h(10) - K.rinott_h(10, 640)) > 0.5
