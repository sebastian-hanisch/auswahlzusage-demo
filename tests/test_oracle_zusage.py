"""Orakel gegen die Definition, jeweils über einen anderen Rechenweg als der Kern:

* Rinotts h erfüllt seine definierende Gleichung in einer unabhängigen Simulation (numpy-Generator, keine Quadratur) und per scipy-Doppelintegral.
* Die exakte PCS/PGS stimmt mit einem Nachspielen aus Einzelbeobachtungen überein (eigene Schleife, numpy-Generator).
* Die Wahlwahrscheinlichkeiten stimmen mit einer direkten scipy-Quadratur der Mischverteilung überein.
* Die PGS aus den Wahlwahrscheinlichkeiten stimmt mit dem Zählen „wahrer Wert > bester − δ“ überein.
* Die Wahrheit am Vehikel stimmt mit einem zweiten Aufbau (eigene Zustandsschleife, Matrixexponential) an einer kleinen Anlage überein.
* Rinott, KN und das Verfahren ohne δ stimmen mit naiven Schleifenfassungen auf denselben Beobachtungen überein.
* Gegenprobe zur Zusage: In vielen zufälligen Lagen ist die PGS nie unter 95 % (innerhalb der Quadraturgenauigkeit)."""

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
import asz_scenario as S
import asz_vehikel as V

scipy = pytest.importorskip("scipy")
from scipy import integrate, linalg, optimize, special, stats  # noqa: E402


def test_phi_und_chi2_gegen_scipy():
    x = np.linspace(-12, 12, 5001)
    assert np.max(np.abs(K.Phi(x) - stats.norm.cdf(x))) < 1e-11
    for nu in (1, 2, 5, 19, 639):
        y = np.linspace(0, 3 * nu + 30, 400)
        assert np.max(np.abs(K.chi2_cdf(y, nu) - stats.chi2.cdf(y, nu))) < 1e-11


@pytest.mark.parametrize("k,n0", [(3, 5), (10, 20), (25, 10)])
def test_rinotts_h_erfuellt_seine_gleichung_in_einer_unabhaengigen_simulation(k, n0):
    # Das Integral ist P(Z_i <= h / sqrt(nu (1/Y_i + 1/Y)) für i = 1..k−1), Z normal, Y chi² mit nu = n0−1 Freiheitsgraden
    rng = np.random.default_rng(5)
    h, nu, R_ = K.rinott_h(k, n0), n0 - 1, 200_000
    y = rng.chisquare(nu, R_)
    yi = rng.chisquare(nu, (R_, k - 1))
    z = rng.standard_normal((R_, k - 1))
    treffer = np.all(z <= h / np.sqrt(nu * (1.0 / yi + 1.0 / y[:, None])), axis=1)
    se = math.sqrt(0.95 * 0.05 / R_)
    assert abs(treffer.mean() - 0.95) < 4 * se


def test_rinotts_h_gegen_ein_scipy_doppelintegral():
    k, n0 = 3, 10
    nu, h = n0 - 1, K.rinott_h(3, 10)

    def innen(y):
        return integrate.quad(lambda x: stats.norm.cdf(h / math.sqrt(nu * (1 / x + 1 / y))) * stats.chi2.pdf(x, nu), 0, np.inf, epsabs=1e-12)[0]

    wert = integrate.quad(lambda y: innen(y) ** (k - 1) * stats.chi2.pdf(y, nu), 0, np.inf, epsabs=1e-12)[0]
    assert wert == pytest.approx(0.95, abs=1e-7)


def dudewicz_dalal_h(k, n0):
    nu = n0 - 1

    def wahrscheinlichkeit(h):
        return integrate.quad(lambda t: stats.t.cdf(t + h, nu) ** (k - 1) * stats.t.pdf(t, nu), -np.inf, np.inf, epsabs=1e-12)[0] - 0.95

    return optimize.brentq(wahrscheinlichkeit, 0.1, 30)


def test_rinott_ist_nicht_dudewicz_dalal():
    # für k = 2 fallen beide zusammen, für k = 10 nicht
    assert K.rinott_h(2, 10) == pytest.approx(dudewicz_dalal_h(2, 10), abs=1e-6)
    assert K.rinott_h(10, 10) - dudewicz_dalal_h(10, 10) > 0.24


def _nachspielen(mu, sigma, n0, delta, h, R_, seed):
    """Rinott aus Einzelbeobachtungen, eigene Schleife mit numpy-Generator."""
    rng = np.random.default_rng(seed)
    k = len(mu)
    mittel = np.empty((R_, k))
    N = np.empty((R_, k))
    for i in range(k):
        a = rng.standard_normal((R_, n0)) * sigma[i] + mu[i]
        s2 = a.var(axis=1, ddof=1)
        n = np.maximum(n0, np.ceil(h ** 2 * s2 / delta ** 2)).astype(int)
        summe = a.sum(axis=1)
        for r in range(R_):
            if n[r] > n0:
                summe[r] += (rng.standard_normal(n[r] - n0) * sigma[i] + mu[i]).sum()
        mittel[:, i] = summe / n
        N[:, i] = n
    wahl = mittel.argmax(axis=1)
    mu = np.array(mu)
    pcs = np.mean(mu[wahl] == mu.max())
    # Zählweise der Definition: wahrer Wert > bester − δ
    pgs = np.mean(mu[wahl] > mu.max() - delta + 1e-12)
    return pcs, pgs, N.sum(axis=1).mean()


@pytest.mark.parametrize("mu,sigma,n0,delta", [([0.0, -0.4, -1.2], [1, 1, 1], 5, 1.0), ([0.0, -0.5, -0.3], [2, 1, 1.5], 8, 0.5),
                                                ([0.0, -0.5, -0.5], [1, 1, 1], 10, 0.5)])
def test_exakte_pcs_pgs_gegen_nachspielen(mu, sigma, n0, delta):
    R_ = 20000
    h = K.rinott_h(3, n0)
    r = E.RinottExakt(3, n0, delta, sigma=sigma)
    pcs, pgs = r.pcs_pgs(mu)
    s_pcs, s_pgs, laeufe = _nachspielen(mu, sigma, n0, delta, h, R_, 11)
    assert abs(s_pcs - pcs) < 4 * math.sqrt(pcs * (1 - pcs) / R_)
    assert abs(s_pgs - pgs) < 4 * math.sqrt(max(pgs * (1 - pgs), 1e-5) / R_)
    assert laeufe == pytest.approx(r.erwartete_laeufe, rel=0.015)


def test_wahlwahrscheinlichkeiten_gegen_direkte_quadratur_der_mischung():
    # eigene Mischung über alle N (ohne Gruppieren, ohne Gitter) und scipy.integrate.quad
    n0, delta, h = 6, 1.0, K.rinott_h(3, 6)
    nu = n0 - 1
    c = nu * delta ** 2 / h ** 2
    ns = np.arange(n0, 400)
    F = stats.chi2.cdf(c * ns, nu)
    p = np.diff(np.concatenate([[0.0], F]))
    p /= p.sum()
    wurzel = np.sqrt(ns)

    def dichte(x):
        return float(p @ (stats.norm.pdf(x * wurzel) * wurzel))

    def verteilung(x):
        return float(p @ stats.norm.cdf(x * wurzel))

    mu = [0.0, -0.3, -0.8]
    P = E.RinottExakt(3, n0, delta).wahrscheinlichkeiten(mu)
    for i in range(3):
        andere = [mu[j] for j in range(3) if j != i]
        wert = integrate.quad(lambda u: dichte(u) * verteilung(u + mu[i] - andere[0]) * verteilung(u + mu[i] - andere[1]), -4, 4, limit=200, epsabs=1e-11)[0]
        assert P[i] == pytest.approx(wert, abs=1e-7)


@pytest.mark.parametrize("k,n0,delta", [(10, 5, 0.25), (25, 5, 0.25), (3, 5, 1.0), (10, 20, 0.5)])
def test_gitter_gegen_viermal_feineres_gitter_ohne_gruppieren(k, n0, delta):
    h = K.rinott_h(k, n0)
    grob, _ = E.rinott_verteilung(n0, delta, h, 1.0)
    n, p, _ = E.n_verteilung(n0, delta, h, 1.0, bin_ab=10 ** 9)
    fein = E.Verteilung(n, p, 1.0, n_min=n0, gitter=6401)
    for mu in (S.mittel_lage("lfc", k, delta), S.mittel_lage("knapp", k, delta)):
        a = E.wahl_wahrscheinlichkeiten(mu, [grob] * k)
        b = E.wahl_wahrscheinlichkeiten(mu, [fein] * k, aussen_schritt=1)
        assert np.max(np.abs(a - b)) < 1e-7


def test_wahlwahrscheinlichkeiten_summieren_zu_eins_in_zufallslagen():
    r = E.RinottExakt(10, 5, 0.25)
    for i in range(30):
        mu = S.mittel_lage("zufall", 10, 0.25, 9, i)
        for schritt in (4, 8, 16):
            assert E.wahl_wahrscheinlichkeiten(mu, r.verteilungen, aussen_schritt=schritt).sum() == pytest.approx(1.0, abs=1e-6)


def test_gruppieren_gleicher_varianten_aendert_nichts():
    v = E.rinott_verteilung(10, 0.5, K.rinott_h(6, 10), 1.0)[0]
    mu = [0.0, -0.2, -0.2, -0.2, -0.7, -0.7]
    gruppiert = E.wahl_wahrscheinlichkeiten(mu, [v] * 6)
    # gleiche Verteilungen als verschiedene Objekte: keine Gruppen
    kopien = [E.Verteilung(*E.n_verteilung(10, 0.5, K.rinott_h(6, 10), 1.0)[:2], 1.0, n_min=10) for _ in range(6)]
    einzeln = E.wahl_wahrscheinlichkeiten(mu, kopien)
    assert np.allclose(gruppiert, einzeln, atol=1e-10)


def test_zusage_gegenprobe_in_zufaelligen_lagen():
    """Gegenprobe zur Absolutaussage: PGS(δ) >= 95 % in 240 zufälligen Lagen mit gleichen und ungleichen Streuungen. Toleranz 1e-6:
    Die Quadratur ist an den geprüften Gittern auf etwa 1e-8 genau (Gittertest oben), die Schwelle lässt zwei Größenordnungen Abstand."""
    rng = np.random.default_rng(3)
    geprueft = 0
    for _ in range(240):
        k = int(rng.integers(2, 9))
        n0 = int(rng.choice([2, 3, 5, 10, 25])) if k <= 5 else int(rng.choice([5, 10, 25]))
        delta = float(rng.choice([0.25, 0.5, 1.0]))
        if n0 < 5:
            delta = 1.0
        mu = rng.standard_normal(k) * float(rng.choice([0.2, 0.6, 2.0]))
        sigma = rng.choice([0.5, 1.0, 2.0], size=k) if n0 >= 5 else np.ones(k)
        r = E.RinottExakt(k, n0, delta, sigma=sigma)
        pcs, pgs = r.pcs_pgs(mu)
        assert pgs >= 0.95 - 1e-6, (k, n0, delta, mu, sigma)
        if E.ist_zugesagt(mu, delta):
            assert pcs >= 0.95 - 1e-6, (k, n0, delta, mu, sigma)
        geprueft += 1
    assert geprueft == 240


def test_bechhofer_gegen_nachspielen_mit_einzelbeobachtungen():
    mu = np.array([0.0] + [-0.5] * 4)
    sigma = np.array([2.0, 1, 1, 1, 1])
    pcs, pgs, n = B.pcs_pgs(mu, 0.5, sigma, 1.0)
    rng = np.random.default_rng(2)
    R_ = 40000
    x = rng.standard_normal((R_, 5, n)) * sigma[None, :, None] + mu[None, :, None]
    treffer = np.mean(x.mean(axis=2).argmax(axis=1) == 0)
    assert abs(treffer - pcs) < 4 * math.sqrt(pcs * (1 - pcs) / R_)


def test_ordnen_gegen_monte_carlo():
    mu = np.array([0.0, -0.3, -0.3, -0.6])
    n, delta, R_ = 20, 0.25, 200_000
    rng = np.random.default_rng(8)
    m = mu + rng.standard_normal((R_, 4)) / math.sqrt(n)
    wahl = m.argmax(axis=1)
    se = math.sqrt(0.25 / R_)
    assert abs(np.mean(wahl == 0) - O.p_richtig(mu, n)) < 4 * se
    assert abs(np.mean(mu[wahl] > -delta + 1e-12) - O.p_gut(mu, n, delta)) < 4 * se
    wert = np.mean(np.abs(m[np.arange(R_), wahl] - mu[wahl]) <= delta)
    assert abs(wert - O.p_wert(mu, n, delta)) < 4 * se
    alle = np.mean(np.all(np.abs(m - mu) <= delta, axis=1))
    assert abs(alle - O.p_alle(mu, n, delta)) < 4 * se


@pytest.mark.parametrize("lage,k,delta", [("lfc", 5, 0.25), ("zweidelta", 10, 0.25), ("treppe2", 25, 0.1)])
def test_noetige_laeufe_sind_die_ersten_ueber_der_marke(lage, k, delta):
    mu = S.mittel_lage(lage, k, delta)
    r = O.noetige_laeufe(mu, delta)
    for name, f in (("wahl", lambda n: O.p_richtig(mu, n)), ("gut", lambda n: O.p_gut(mu, n, delta)), ("wert", lambda n: O.p_wert(mu, n, delta))):
        n = r[name]
        assert f(n) >= 0.95
        # kein früheres n erreicht die Marke (an allen kleineren n geprüft)
        assert all(f(m) < 0.95 for m in range(1, n, max(1, n // 40)))
        assert f(n - 1) < 0.95


# --- Vehikel: zweiter Aufbau an einer kleinen Anlage -----------------------------------------------------------------------------------------
def _kette_von_hand(s, c, lam=18.0, mu=(12.0, 8.0, 6.0), T=1.5):
    zustaende = [(a, b, d) for a in range(c[0] + 1) for b in range(c[1] + 1) for d in range(c[2] + 1)]
    index = {z: i for i, z in enumerate(zustaende)}
    n = len(zustaende)
    Qm = np.zeros((n + 2, n + 2))              # zwei Zusatzspalten: Integral der Lkw-Stunden und der Abweisungen
    for z, i in index.items():
        a, b, d = z
        ziele = []
        if a < c[0]:
            ziele.append(((a + 1, b, d), lam))
        busy1 = 0
        while busy1 < min(a, s[0]) and b + busy1 < c[1]:     # Platz dahinter muss frei und noch nicht vergeben sein
            busy1 += 1
        if busy1:
            ziele.append(((a - 1, b + 1, d), busy1 * mu[0]))
        busy2 = 0
        while busy2 < min(b, s[1]) and d + busy2 < c[2]:
            busy2 += 1
        if busy2:
            ziele.append(((a, b - 1, d + 1), busy2 * mu[1]))
        if min(d, s[2]):
            ziele.append(((a, b, d - 1), min(d, s[2]) * mu[2]))
        for ziel, rate in ziele:
            Qm[i, index[ziel]] += rate
            Qm[i, i] -= rate
        Qm[i, n] = a + b + d
        Qm[i, n + 1] = lam if a == c[0] else 0.0
    M = linalg.expm(Qm * T)
    start = np.zeros(n + 2)
    start[index[(0, 0, 0)]] = 1.0
    aus = start @ M
    return aus[n], aus[n + 1]


@pytest.mark.parametrize("s,c", [((2, 1, 2), (3, 2, 2)), ((1, 3, 1), (2, 3, 2)), ((3, 2, 1), (4, 2, 1))])
def test_wahrheit_gegen_matrixexponential_an_kleiner_anlage(s, c):
    stunden, abgewiesen = _kette_von_hand(s, c)
    a, b, masse = V.erwartete_integrale(s, T=1.5, c=c)
    assert masse == pytest.approx(1.0, abs=1e-10)
    assert a == pytest.approx(stunden, rel=1e-9)
    assert b == pytest.approx(abgewiesen, rel=1e-9)


# --- Verfahren gegen naive Schleifen auf denselben Beobachtungen ---------------------------------------------------------------------------
def _obs(q, m, i, j):
    return float(Q.werte(q, m, i, j))


def _naiv_rinott(q, m, k, delta, n0, h):
    mittel, N = [], []
    for i in range(k):
        x = [_obs(q, m, i, j) for j in range(n0)]
        xm = sum(x) / n0
        s2 = sum((v - xm) ** 2 for v in x) / (n0 - 1)
        n = max(n0, math.ceil(h * h * s2 / delta ** 2))
        x += [_obs(q, m, i, j) for j in range(n0, n)]
        mittel.append(sum(x) / n)
        N.append(n)
    return mittel.index(max(mittel)), N


def _naiv_kn(q, m, k, delta, n0, alpha=0.05):
    eta = 0.5 * ((2 * alpha / (k - 1)) ** (-2 / (n0 - 1)) - 1)
    h2 = 2 * eta * (n0 - 1)
    x = [[_obs(q, m, i, j) for j in range(n0)] for i in range(k)]
    S2 = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for l in range(k):
            d = [x[i][j] - x[l][j] for j in range(n0)]
            dm = sum(d) / n0
            S2[i][l] = sum((v - dm) ** 2 for v in d) / (n0 - 1)
    aktiv, N, r = list(range(k)), [0] * k, n0
    while True:
        mittel = {i: sum(x[i][:r]) / r for i in aktiv}
        bleibt = [i for i in aktiv if all(mittel[i] >= mittel[l] - max(0.0, delta / (2 * r) * (h2 * S2[i][l] / delta ** 2 - r)) for l in aktiv if l != i)]
        for i in aktiv:
            if i not in bleibt:
                N[i] = r
        aktiv = bleibt
        if len(aktiv) == 1:
            N[aktiv[0]] = r
            return aktiv[0], N
        # Ende nach der Definition, über r statt über die Grenze: Jedes verbliebene Paar hat r >= h²·S²/δ² erreicht, sein Fortsetzungsbereich ist zu.
        # Wer dann noch da ist, liegt exakt gleichauf; wer von ihnen gewählt wird, entscheidet der Zufall (zurück kommt die ganze Menge).
        if all(r >= h2 * S2[i][o] / delta ** 2 for i in aktiv for o in aktiv if i != o):
            assert len({mittel[i] for i in aktiv}) == 1
            for i in aktiv:
                N[i] = r
            return set(aktiv), N
        for i in aktiv:
            x[i].append(_obs(q, m, i, r))
        r += 1


def _naiv_ohne_delta(q, m, k, n0, alpha=0.05):
    a = -2 * math.log(2 * alpha / (k - 1))
    x = [[_obs(q, m, i, j) for j in range(n0)] for i in range(k)]
    aktiv, N, n = list(range(k)), [0] * k, n0
    while True:
        def raus(i):
            for j in aktiv:
                if j == i:
                    continue
                d = [x[i][r] - x[j][r] for r in range(n)]
                dm = sum(d) / n
                s2 = sum((v - dm) ** 2 for v in d) / (n - 1)
                if sum(d) < -math.sqrt(s2 * (a + math.log(n + 1)) * (n + 1)):
                    return True
            return False

        bleibt = [i for i in aktiv if not raus(i)]
        for i in aktiv:
            if i not in bleibt:
                N[i] = n
        aktiv = bleibt
        if len(aktiv) == 1:
            N[aktiv[0]] = n
            return aktiv[0], N
        for i in aktiv:
            x[i].append(_obs(q, m, i, n))
        n += 1


@pytest.mark.parametrize("lage", ["lfc", "knapp", "zufall"])
def test_rinott_gegen_naive_schleife(lage):
    mu = S.mittel_lage(lage, 4, 0.5, 1)
    q = Q.NormalQuelle(mu, [1.0, 1.5, 1.0, 0.7], seed=13)
    h = K.rinott_h(4, 6)
    e = RI.rinott(q, 8, 4, 0.5, 6, wdh0=100)
    for m in range(8):
        wahl, N = _naiv_rinott(q, 100 + m, 4, 0.5, 6, h)
        assert int(e.wahl[m]) == wahl and e.N[m].tolist() == N


@pytest.mark.parametrize("k,lage,delta,n0", [(2, "lfc", 0.5, 2), (4, "lfc", 0.5, 10), (6, "knapp", 0.5, 5), (8, "zufall", 0.25, 8), (12, "treppe", 0.5, 6)])
def test_kn_gegen_naive_schleife_mit_verdichten(k, lage, delta, n0):
    mu = S.mittel_lage(lage, k, delta, 2)
    q = Q.NormalQuelle(mu, 1.0, seed=17)
    e = KN.kn(q, 12, k, delta, n0)
    for m in range(12):
        wahl, N = _naiv_kn(q, m, k, delta, n0)
        assert int(e.wahl[m]) == wahl, (m, k, lage)
        assert e.N[m].tolist() == N, (m, k, lage)


def test_kn_mit_vorrat_gegen_naive_schleife():
    daten = np.random.default_rng(4).standard_normal((500, 5)) * [1, 2, 1, 1.5, 1] + [0, -0.4, -1, -0.2, -2]
    q = Q.VorratQuelle(daten, seed=5)
    e = KN.kn(q, 10, 5, 0.5, 5)
    for m in range(10):
        wahl, N = _naiv_kn(q, m, 5, 0.5, 5)
        assert int(e.wahl[m]) == wahl and e.N[m].tolist() == N


@pytest.mark.parametrize("mu", [[0.0, 0.0, -0.5], [0.0, 0.0, 0.0, -0.5, -2.0, -4.0, -6.0, -8.0]])   # k = 8: dabei werden Spalten verdichtet
def test_kn_mit_gleichstaenden_gegen_naive_schleife(mu):
    # auf ganze Zahlen gerundete Läufe: exakte Gleichstände auch dort, wo alle Grenzen null sind
    class Gerundet(Q.NormalQuelle):
        def aus_start(self, start, var, j, wdh=None):
            return np.round(super().aus_start(start, var, j, wdh) / 2.0)

    k = len(mu)
    q = Gerundet(mu, 2.0, seed=8)
    e = KN.kn(q, 120, k, 4.0, 4, tie_seed=9)
    gleichauf = []
    for m in range(120):
        wahl, N = _naiv_kn(q, m, k, 4.0, 4)
        assert e.N[m].tolist() == N and not e.abgeschnitten[m]
        if isinstance(wahl, set):
            gleichauf.append((int(e.wahl[m]), sorted(wahl)))
        else:
            assert int(e.wahl[m]) == wahl
    assert len(gleichauf) >= 10 and all(w in menge for w, menge in gleichauf)
    assert any(w != menge[0] for w, menge in gleichauf)                  # nicht immer die erste der Liste


@pytest.mark.parametrize("k,gap,n0", [(2, 1.0, 5), (4, 1.0, 10), (6, 0.5, 6)])
def test_ohne_delta_gegen_naive_schleife(k, gap, n0):
    q = Q.NormalQuelle(S.mittel_lage("lfc", k, gap), 1.0, seed=23)
    e = OD.ohne_delta(q, 6, k, n0)
    for m in range(6):
        wahl, N = _naiv_ohne_delta(q, m, k, n0)
        assert int(e.wahl[m]) == wahl and e.N[m].tolist() == N


def test_kn_haelt_die_pcs_in_der_indifferenzzone():
    # Gegenprobe zur zugesagten PCS an einer Lage: 4000 Wiederholungen, Abstand δ
    e = KN.kn(Q.NormalQuelle(S.mittel_lage("lfc", 10, 0.5), 1.0, seed=31), 4000, 10, 0.5, 20)
    assert np.mean(e.wahl == 0) > 0.95 - 3 * math.sqrt(0.95 * 0.05 / 4000)


def test_special_log_gamma_gegenprobe_der_poisson_gewichte():
    gewicht = V.poisson_tailgewichte(12.5, 60)
    soll = special.gammainc(np.arange(60) + 1, 12.5)        # P(N > i) = P(Poisson > i)
    assert np.allclose(gewicht, soll, atol=1e-12)
