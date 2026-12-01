"""Tests del Simulator que no necesitan base de datos."""
import types

from mtpy.lib.simulator import Simulator


def test_dhondt_known_allocation():
    # Ejemplo clásico: 100.000 / 80.000 / 30.000 / 20.000 votos y 8 escaños -> 4 / 3 / 1 / 0
    seats = Simulator.alloc_dhondt({'A': 100000, 'B': 80000, 'C': 30000, 'D': 20000}, 8)
    assert seats == {'A': 4, 'B': 3, 'C': 1, 'D': 0}


def test_dhondt_single_seat_goes_to_plurality():
    assert Simulator.alloc_dhondt({'A': 51, 'B': 49}, 1) == {'A': 1, 'B': 0}


def test_threshold_excludes_party_below_3pct():
    """M1: la barrera del 3 % (art. 163.1.a LOREG) deja fuera del reparto a quien no la alcanza."""
    seats = Simulator.alloc_seats({'A': 60, 'B': 37, 'C': 2.9}, 37, valid_votes=100, threshold=3.0)
    assert seats['C'] == 0
    assert sum(seats.values()) == 37


def test_without_threshold_c_gets_a_seat():
    seats = Simulator.alloc_seats({'A': 60, 'B': 37, 'C': 2.9}, 37, valid_votes=100, threshold=None)
    assert seats['C'] == 1
    assert sum(seats.values()) == 37


def test_threshold_base_is_valid_votes_not_the_sum():
    # B tiene el 3,0 % de 100 votos válidos (elegible) pero el 2,97 % de 101 (excluido)
    assert Simulator.alloc_seats({'A': 60, 'B': 3}, 21, valid_votes=100, threshold=3.0)['B'] == 1
    assert Simulator.alloc_seats({'A': 60, 'B': 3}, 21, valid_votes=101, threshold=3.0)['B'] == 0


def test_no_eligible_party_allocates_nothing():
    seats = Simulator.alloc_seats({'A': 1, 'B': 1}, 1, valid_votes=100, threshold=3.0)
    assert seats == {'A': 0, 'B': 0}


# --- M2: resúmenes de la simulación (funciones puras, sin base de datos) ---

import numpy as np
import pandas as pd
import pytest

from mtpy.lib.utils import build_blocks


@pytest.fixture
def dist6():
    # Seis simulaciones de 10 escaños; mediana y media [6, 2, 2, 0]; mayoría absoluta = 6
    return pd.DataFrame({'A': [5, 6, 6, 7, 8, 4], 'B': [3, 2, 2, 1, 0, 4], 'C': [2] * 6, 'D': [0] * 6})


def test_round_proportional_exact_sums_and_zeros():
    rp = Simulator.round_proportional
    assert rp(pd.Series([1, 1, 1, 0]), 4).tolist() == [2, 1, 1, 0]
    assert rp(pd.Series([4.5, 3.5, 2.0]), 10).tolist() == [5, 3, 2]
    assert rp(pd.Series([50.6, 30.3, 19.1]), 100).tolist() == [51, 30, 19]
    assert rp(pd.Series([10, 10, 5]), 20).tolist() == [8, 8, 4]  # base mayor que el total
    assert rp(pd.Series([3, 3, 3]), 10).tolist() == [4, 3, 3]  # empate: posición
    assert rp(pd.Series([0, 0, 0]), 10).tolist() == [0, 0, 0]
    assert rp(pd.Series([2, np.nan, 2]), 4).tolist() == [2, 0, 2]  # NaN cuenta como 0


def test_round_proportional_ls_like_vector_keeps_zeros():
    """B2: la expansión proporcional nunca da escaños a partidos con 0 (antes los 'ciclos' daban +1 a todos)."""
    raw = pd.Series([126, 105, 61, 10, 9, 5, 4, 3, 2, 1, 0, 0, 0], index=list('ABCDEFGHIJKLM'))
    out = Simulator.round_proportional(raw, 350)
    assert int(out.sum()) == 350
    assert (out[raw == 0] == 0).all()
    scaled = raw * 350 / raw.sum()
    assert ((out >= np.floor(scaled)) & (out <= np.floor(scaled) + 1)).all()
    assert out.index.equals(raw.index) and out.dtype.kind == 'i'


def test_central_median_mean_and_error(dist6):
    assert Simulator.central(dist6).tolist() == [6, 2, 2, 0]
    assert Simulator.central(dist6, 'mean').tolist() == [6, 2, 2, 0]
    with pytest.raises(ValueError):
        Simulator.central(dist6, 'mode')


def test_describe_dist_columns_and_nan(dist6):
    desc = Simulator.describe_dist(dist6, alpha=0.05)
    assert list(desc.columns) == ['mean', 'median', 'lo', 'hi', 'min', 'max']
    assert desc.loc['A', ['lo', 'hi']].tolist() == [4, 8]  # con 6 filas el 95 % es mín-máx
    assert desc.loc['B', 'median'] == 2
    nan_col = dist6.assign(E=np.nan)
    assert Simulator.describe_dist(nan_col).loc['E'].isnull().all()


def test_summarize_seats_values(dist6):
    s = Simulator.summarize_seats(dist6, 10)
    assert list(s.columns) == [
        'seats', 'seats_mean', 'seats_median', 'seats_lo', 'seats_hi', 'seats_min', 'seats_max',
        'p_seats', 'p_majority', 'p_first'
    ]
    assert s['seats'].tolist() == [6, 2, 2, 0]
    assert s['p_seats'].tolist() == pytest.approx([1, 5 / 6, 1, 0])
    assert s['p_majority'].tolist() == pytest.approx([4 / 6, 0, 0, 0])
    assert s['p_first'].tolist() == pytest.approx([1, 0, 0, 0])
    assert ((s['seats_lo'] <= s['seats_median']) & (s['seats_median'] <= s['seats_hi'])).all()

    given = Simulator.summarize_seats(dist6, 10, headline=pd.Series({'A': 7, 'B': 1, 'C': 2, 'D': 0}))
    assert given['seats'].tolist() == [7, 1, 2, 0]

    blocks = dist6.assign(E=np.nan)  # un bloque sin partidos presentes
    s = Simulator.summarize_seats(blocks, 10)
    assert s.loc['E', ['p_seats', 'p_majority', 'p_first']].isnull().all()


def test_majority_probs_groups(dist6):
    p = Simulator.majority_probs(dist6, 8, groups={'AC': ['A', 'C'], 'BD': ['B', 'D']})
    assert p['AC'] == pytest.approx(4 / 6)
    assert p['BD'] == 0
    blocks = build_blocks({'AC': ['A', 'C'], 'BD': ['B', 'D']}, ['A', 'B', 'C', 'D'])
    assert Simulator.majority_probs(dist6, 8, groups=blocks).equals(p)
    assert np.isnan(Simulator.majority_probs(dist6, 8, groups={'X': ['Z']})['X'])
    overlap = Simulator.majority_probs(dist6, 8, groups={'AC': ['A', 'C'], 'ABC': ['A', 'B', 'C']})
    assert overlap['AC'] == pytest.approx(4 / 6) and overlap['ABC'] == 1  # los grupos pueden solaparse


def test_closest_simulation_ties(dist6):
    assert Simulator.closest_simulation(dist6, pd.Series([6, 2, 2, 0], index=list('ABCD'))) == 1
    two = pd.DataFrame({'A': [7, 8], 'B': [1, 2], 'C': [2, 2], 'D': [0, 0]})  # L1 = 2 y 2; L2 = 2 y 4
    assert Simulator.closest_simulation(two, pd.Series([6, 2, 2, 0], index=list('ABCD'))) == 0


# --- M4: sucesión de partidos en las encuestas ---

def test_poll_blocks_from_smap_agg_rules():
    names = ['PP', 'PSOE', 'SUMAR', 'ERC', 'NA+']
    smap = {
        'PP': [{'type': 'agg', 'names': ['Cs']}],
        'SUMAR': [{'type': 'agg', 'names': ['UP', 'MP', 'MES']}],
        'NA+': [{'type': 'agg', 'names': ['PP', 'Cs'], 'regions': ['31']}],   # regional: no aplica a encuestas
        'UP': [{'type': 'sub', 'names': ['SUMAR']}],                           # sub: no aplica
        'PRC': [{'type': 'split', 'names': ['PP', 'PSOE']}],                   # partido no simulado: se ignora
    }
    blocks = Simulator.poll_blocks(names, smap)
    assert list(blocks) == names
    assert blocks['PP'] == ['PP', 'Cs']
    assert blocks['SUMAR'] == ['SUMAR', 'UP', 'MP', 'MES']
    assert blocks['NA+'] == ['NA+'] and blocks['ERC'] == ['ERC']


def test_poll_blocks_counts_a_rule_that_only_excludes_some_provinces():
    # FA does not run in Valencia (Compromís does) but still continues Sumar's polls everywhere else
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR'], 'regions': {'exclude': ['3', '12', '46']}}],
            'COMPROMIS': [{'type': 'agg', 'names': ['SUMAR'], 'regions': ['3', '12', '46']}]}
    blocks = Simulator.poll_blocks(['FA', 'COMPROMIS'], smap)
    assert blocks == {'FA': ['FA', 'SUMAR'], 'COMPROMIS': ['COMPROMIS']}


def test_poll_blocks_never_absorbs_a_simulated_party():
    blocks = Simulator.poll_blocks(['A', 'B'], {'A': {'type': 'agg', 'names': ['B', 'C']}})
    assert blocks == {'A': ['A', 'C'], 'B': ['B']}


# --- M5: deriva de la opinión con el horizonte y fecha incierta (sin base de datos) ---

from mtpy.lib.computer import DriftEstimator


def _drift_table(k=1e-4, event_date='2023-07-23'):
    # Paseo aleatorio relativo: rms = level · sqrt(k · d) a partir de 60 días; por debajo la curva empírica
    # crece como d (artefacto de suavizado). Dos partidos de nivel muy distinto con la misma deriva relativa.
    horizons = [7, 14, 30, 60, 90, 180, 365]
    rows = []
    for party, level in [('A', 30.), ('B', 1.)]:
        for d in horizons:
            rms = level * (np.sqrt(k * d) if d >= 60 else 0.0035 * d)
            rows.append({'event_date': event_date, 'party': party, 'horizon': d, 'level': level, 'n': 100, 'rms': rms, 'bias': 0.})
    return pd.DataFrame(rows)


def test_drift_estimator_recovers_relative_random_walk_constant():
    est = DriftEstimator.fit(_drift_table(), d_min=60)
    assert est.k == pytest.approx(1e-4)
    assert est.sigma(0, 30.) == 0
    assert est.sigma(100, 30.) == pytest.approx(30 * np.sqrt(1e-2))   # 3 puntos para un partido al 30 %
    assert est.sigma(100, 1.) == pytest.approx(np.sqrt(1e-2))         # una décima para uno al 1 %
    sig = est.sigma(np.array([0, 7, 30, 90, 365]), 20.)
    assert (np.diff(sig) >= 0).all()
    vec = est.sigma(90, np.array([30., 1.]))
    assert vec.tolist() == pytest.approx([30 * np.sqrt(9e-3), np.sqrt(9e-3)])
    assert list(est.curve.index) == [7, 14, 30, 60, 90, 180, 365]
    assert est.curve.loc[90] == pytest.approx(np.sqrt(1e-4 * 90))       # deriva relativa a 90 días


def test_drift_estimator_ignores_short_horizons_and_is_geometric():
    table = _drift_table()
    table.loc[table['horizon'] < 60, 'rms'] *= 10  # los horizontes cortos no entran en el ajuste de k
    assert DriftEstimator.fit(table, d_min=60).k == pytest.approx(1e-4)
    # Con pesos distintos por fila el ajuste sigue siendo exacto porque los datos cumplen la ley
    table.loc[table['party'] == 'B', 'n'] = 5
    assert DriftEstimator.fit(table, d_min=60).k == pytest.approx(1e-4)
    # Media geométrica: un partido con deriva relativa 100 veces mayor (nacido en el ciclo) sólo la multiplica por 10;
    # la cuadrática (varianza media) la multiplica por 50,5
    table = _drift_table()
    table.loc[table['party'] == 'B', 'rms'] *= 10
    assert DriftEstimator.fit(table, d_min=60).k == pytest.approx(1e-4 * 10)
    assert DriftEstimator.fit(table, d_min=60, agg='quadratic').k == pytest.approx(1e-4 * 50.5)
    assert DriftEstimator.fit(_drift_table(), d_min=60, agg='quadratic').k == pytest.approx(1e-4)
    with pytest.raises(ValueError):
        DriftEstimator.fit(table, agg='harmonic')


def test_drift_estimator_year_decay_favours_recent_cycles():
    old = _drift_table(k=0.01, event_date='2011-11-20')
    new = _drift_table(k=0.09, event_date='2023-07-23')
    table = pd.concat([old, new], ignore_index=True)
    flat = DriftEstimator.fit(table, d_min=60).k
    decayed = DriftEstimator.fit(table, d_min=60, decay=0.9).k
    assert flat == pytest.approx(np.sqrt(0.01 * 0.09))        # mismo peso: media geométrica de los dos ciclos
    assert flat < decayed < 0.09                               # con decaimiento pesa más el ciclo reciente
    w_old = 0.9 ** ((pd.Timestamp('2023-07-23') - pd.Timestamp('2011-11-20')).days / 365.25)
    assert decayed == pytest.approx(np.exp((np.log(0.01) * w_old + np.log(0.09)) / (1 + w_old)))
    assert DriftEstimator.fit(new, d_min=60, decay=0.9).k == pytest.approx(0.09)  # un solo ciclo: sin efecto


def test_drift_estimator_without_long_horizons_is_zero():
    table = _drift_table()
    table = table[table['horizon'] < 60]
    with pytest.warns(UserWarning):
        est = DriftEstimator.fit(table, d_min=60)
    assert np.isnan(est.k)
    assert est.sigma(100, 30.) == 0
    assert est.var(np.array([10, 20]), 30.).tolist() == [0., 0.]


def test_horizon_candidates_historical_prior():
    cands = Simulator.horizon_candidates('historical', 450, elapsed_days=1000, durations=[600, 1200, 1400, 1491])
    assert cands.tolist() == [200, 400, 450]  # 600 descartada (ya superada); 491 acotada por el límite


def test_horizon_candidates_deadline_uniform_and_array():
    assert Simulator.horizon_candidates('deadline', 332).tolist() == [332]
    uniform = Simulator.horizon_candidates('uniform', 5)
    assert uniform.tolist() == [0, 1, 2, 3, 4, 5]
    assert Simulator.horizon_candidates([-3, 10, 999], 100).tolist() == [0, 10, 100]
    with pytest.raises(ValueError):
        Simulator.horizon_candidates('tomorrow', 100)


def test_horizon_candidates_falls_back_to_uniform():
    with pytest.warns(UserWarning):
        cands = Simulator.horizon_candidates('historical', 300, elapsed_days=5000, durations=[600, 1491])
    assert cands.tolist() == list(range(301))


def test_horizon_sampler_stays_within_bounds_and_is_reproducible():
    sampler = Simulator.horizon_sampler('uniform', 50)
    draws = sampler(np.random.default_rng(0), 500)
    assert draws.shape == (500,)
    assert draws.min() >= 0 and draws.max() <= 50
    assert np.array_equal(draws, sampler(np.random.default_rng(0), 500))
    hist = Simulator.horizon_sampler('historical', 450, 1000, [600, 1200, 1400, 1491])(np.random.default_rng(1), 300)
    assert set(hist.tolist()) <= {200, 400, 450}


# --- M7: ruido conjunto composicional (funciones puras) ---

def test_equicorrelation_from_sum_variance_ratio():
    rho, corr = Simulator.equicorrelation(np.array([1., 1., 1., 1.]), 1.0)
    assert rho == 0 and np.array_equal(corr, np.eye(4))
    rho, corr = Simulator.equicorrelation(np.array([1., 1., 1., 1.]), 0.25)
    assert rho == pytest.approx(-0.25)
    assert corr[0, 1] == pytest.approx(-0.25) and corr[2, 2] == 1
    # Con varianzas distintas la varianza de la suma bajo R es exactamente r · Σσ²
    sig = np.array([3., 2., 1.])
    rho, corr = Simulator.equicorrelation(sig, 0.4)
    assert float(sig @ corr @ sig) == pytest.approx(0.4 * np.square(sig).sum())
    assert np.all(np.linalg.eigvalsh(corr) > 0)
    # Un partido sólo: sin correlación que imponer
    assert Simulator.equicorrelation(np.array([2.]), 0.2)[0] == 0


def test_equicorrelation_is_floored_to_keep_the_matrix_positive_definite():
    with pytest.warns(UserWarning):
        rho, corr = Simulator.equicorrelation(np.array([1., 1., 1.]), 0.0)
    assert rho == pytest.approx(-0.5, abs=1e-5) and rho > -0.5
    assert np.all(np.linalg.eigvalsh(corr) > 0)


def test_draw_correlated_t_keeps_t_marginals_and_imposes_correlation():
    corr = np.array([[1., -0.3, 0.], [-0.3, 1., 0.], [0., 0., 1.]])
    x = Simulator.draw_correlated_t(np.random.default_rng(0), np.array([30., 30., 30.]), corr, size=20000)
    assert x.shape == (20000, 3)
    c = np.corrcoef(x.T)
    assert c[0, 1] == pytest.approx(-0.3, abs=0.03) and abs(c[0, 2]) < 0.03
    assert x.std(axis=0)[0] == pytest.approx(np.sqrt(30 / 28), rel=0.03)
    assert abs(x.mean()) < 0.03
    # Con la identidad, sin correlación; y un solo sorteo devuelve un vector
    y = Simulator.draw_correlated_t(np.random.default_rng(1), np.array([5., 5.]), np.eye(2), size=20000)
    assert abs(np.corrcoef(y.T)[0, 1]) < 0.03
    assert Simulator.draw_correlated_t(np.random.default_rng(2), np.array([5., 5.]), np.eye(2)).shape == (2,)


# --- M8: multiplicador de deriva por edad del partido ---

def test_drift_estimator_age_multiplier_is_a_step():
    old = _drift_table(k=1e-4).assign(age=10.)                 # establecidos
    young = _drift_table(k=9e-4).assign(age=1.)                # jóvenes: deriva 3 veces mayor
    young['party'] = young['party'] + '_y'
    table = pd.concat([old, young], ignore_index=True)
    est = DriftEstimator.fit(table, d_min=60, age_max=4.)
    assert est.k == pytest.approx(1e-4) and est.k_young == pytest.approx(9e-4)
    assert est.multiplier == pytest.approx(3.) and est.age_max == 4.
    assert est.sigma(90, 10., age=1.) == pytest.approx(3 * est.sigma(90, 10., age=10.))
    assert est.sigma(90, 10., age=np.nan) == pytest.approx(est.sigma(90, 10.))   # sin edad: establecido
    vec = est.sigma(90, np.array([10., 10.]), age=np.array([1., 10.]))
    assert vec[0] == pytest.approx(3 * vec[1])
    assert est.var(90, 10., age=3.9) == pytest.approx(9 * est.var(90, 10., age=4.))


def test_drift_estimator_without_age_or_young_rows_keeps_single_k():
    est = DriftEstimator.fit(_drift_table(k=1e-4), d_min=60)
    assert est.multiplier == 1 and est.k == pytest.approx(1e-4) and np.isnan(est.k_young)
    old = _drift_table(k=1e-4).assign(age=10.)
    few = pd.concat([old, _drift_table(k=9e-4).assign(age=1.).iloc[:3]], ignore_index=True)  # jóvenes sólo a < 60 días
    with pytest.warns(UserWarning):
        est = DriftEstimator.fit(few, d_min=60, age_max=4., min_young=6)
    assert est.multiplier == 1 and est.k == pytest.approx(1e-4)
    # El multiplicador nunca baja de 1: unos jóvenes más tranquilos que los establecidos no se estrechan
    calm = pd.concat([old, _drift_table(k=2.5e-5).assign(age=1.).assign(party=lambda d: d.party + '_y')], ignore_index=True)
    assert DriftEstimator.fit(calm, d_min=60, age_max=4.).multiplier == 1


def test_drift_estimator_warns_when_the_age_column_is_all_missing():
    table = _drift_table(k=1e-4).assign(age=np.nan)
    with pytest.warns(UserWarning, match='age'):
        est = DriftEstimator.fit(table, d_min=60, age_max=4.)
    assert est.multiplier == 1 and est.k == pytest.approx(1e-4)


# --- M9: aplicación de las oscilaciones autonómicas y provinciales ---

def _swing_frame():
    # Tres provincias (dos de la misma comunidad), dos partidos y el residuo; cuotas ya normalizadas a 100
    shares = pd.DataFrame({'PP': [40., 30., 20.], 'PSOE': [30., 40., 50.], '-': [30., 30., 30.]}, index=pd.Index([1, 2, 3], name='region_id'))
    weights = pd.Series([100., 300., 600.], index=shares.index)
    groups = pd.Series({1: 'A', 2: 'A', 3: 'B'})
    target = (shares[['PP', 'PSOE']].mul(weights, axis=0).sum() / weights.sum())
    return shares, weights, groups, target


def test_apply_swing_noise_with_zero_shocks_is_the_identity():
    shares, weights, groups, target = _swing_frame()
    eps = pd.DataFrame(0., index=['A', 'B'], columns=['PP', 'PSOE'])
    eta = pd.DataFrame(0., index=shares.index, columns=['PP', 'PSOE'])
    out = Simulator.apply_swing_noise(shares, weights, target, eps, eta, groups, ['PP', 'PSOE'], '-')
    assert np.allclose(out.values, shares.values)


def test_apply_swing_noise_preserves_national_means_and_row_sums():
    shares, weights, groups, target = _swing_frame()
    eps = pd.DataFrame({'PP': [0.2, -0.1], 'PSOE': [-0.1, 0.05]}, index=['A', 'B'])
    eta = pd.DataFrame({'PP': [0.05, -0.05, 0.0], 'PSOE': [0.0, 0.02, -0.02]}, index=shares.index)
    out = Simulator.apply_swing_noise(shares, weights, target, eps, eta, groups, ['PP', 'PSOE'], '-')
    assert np.allclose(out.sum(axis=1), 100.)
    means = out[['PP', 'PSOE']].mul(weights, axis=0).sum() / weights.sum()
    assert np.allclose(means, target, atol=0.05)
    # Las provincias de la comunidad A suben en PP frente al swing y la de B baja (antes del reescalado común)
    ratio = out['PP'] / shares['PP']
    assert ratio[1] > ratio[3] and ratio[2] > ratio[3]
    assert not np.allclose(out.values, shares.values)


def test_apply_swing_noise_keeps_absent_parties_absent():
    shares, weights, groups, target = _swing_frame()
    shares.loc[3, 'PP'] = np.nan; shares.loc[3, '-'] = 50.
    target = shares[['PP', 'PSOE']].fillna(0).mul(weights, axis=0).sum() / weights.sum()
    eps = pd.DataFrame({'PP': [0.3, 0.3], 'PSOE': [0., 0.]}, index=['A', 'B'])
    eta = pd.DataFrame(0., index=shares.index, columns=['PP', 'PSOE'])
    out = Simulator.apply_swing_noise(shares, weights, target, eps, eta, groups, ['PP', 'PSOE'], '-')
    assert np.isnan(out.loc[3, 'PP']) and np.allclose(out.fillna(0).sum(axis=1), 100.)
    means = out[['PP', 'PSOE']].fillna(0).mul(weights, axis=0).sum() / weights.sum()
    assert np.allclose(means, target, atol=0.05)


def test_lognormal_shocks_have_unit_mean_multiplier():
    """M9: los choques se centran (ε − σ²/2) para que exp(ε) tenga media 1 y no comprima a los demás partidos."""
    rng = np.random.default_rng(0)
    sigma = np.array([[0.1, 0.3], [0.2, 0.05]])
    draws = np.stack([Simulator.lognormal_shocks(rng, sigma) for _ in range(20000)])
    mult = np.exp(draws).mean(axis=0)
    assert np.allclose(mult, 1., atol=0.02)
    assert draws[:, 0, 1].std() == pytest.approx(0.3, rel=0.03)
    assert Simulator.lognormal_shocks(rng, np.zeros((2, 2))).tolist() == [[0., 0.], [0., 0.]]


# --- M11: umbral por ámbito y umbral alternativo ---

def test_alloc_seats_alternative_scope_threshold():
    # Canarias: 15 % en la isla o 4 % en el conjunto
    votes, shares = {'A': 50, 'B': 36, 'C': 14}, {'A': 40., 'B': 30., 'C': 5.}
    assert Simulator.alloc_seats(votes, 10, valid_votes=100, threshold=15.0)['C'] == 0
    assert Simulator.alloc_seats(votes, 10, valid_votes=100, threshold=15.0, scope_shares=shares, threshold_scope=4.0) == {'A': 5, 'B': 4, 'C': 1}
    assert Simulator.alloc_seats(votes, 10, valid_votes=100, threshold=15.0, scope_shares={**shares, 'C': 3.9}, threshold_scope=4.0)['C'] == 0


def test_alloc_seats_scope_threshold_only():
    # Comunidad Valenciana: sólo 5 % autonómico
    votes = {'A': 60, 'B': 34, 'C': 6}
    below, above = {'A': 60., 'B': 35.1, 'C': 4.9}, {'A': 60., 'B': 34., 'C': 6.}
    assert Simulator.alloc_seats(votes, 20, valid_votes=100, scope_shares=below, threshold_scope=5.0)['C'] == 0
    assert Simulator.alloc_seats(votes, 20, valid_votes=100, scope_shares=above, threshold_scope=5.0) == {'A': 12, 'B': 7, 'C': 1}


# --- M11: estimadores con caída al ámbito padre y ruido sólo por circunscripción ---

def test_estimator_scope_falls_back_to_the_parent():
    """Validación del mínimo (M11): por defecto un ámbito con padre usa siempre los estimadores del padre;
    con `min_events`, los propios a partir de ese número de elecciones featured anteriores."""
    assert Simulator.estimator_scope('es-md', 'es', 5) == 'es'
    assert Simulator.estimator_scope('es-md', 'es', 2, min_events=3) == 'es'
    assert Simulator.estimator_scope('es-md', 'es', 3, min_events=3) == 'es-md'
    assert Simulator.estimator_scope('es', None, 0) == 'es'


def test_apply_swing_noise_without_regional_shocks_keeps_means():
    # Ámbito autonómico: sólo el choque por circunscripción; la cuota del ámbito se conserva
    shares = pd.DataFrame({'A': [40., 30., 20.], 'B': [30., 40., 50.], '-': [30., 30., 30.]}, index=[5, 9, 24])
    weights, groups = pd.Series([1., 2., 3.], index=shares.index), pd.Series(7, index=shares.index)
    target = shares[['A', 'B']].mul(weights, axis=0).sum() / weights.sum()
    eta = pd.DataFrame({'A': [.1, -.1, 0.], 'B': [0., .05, -.05]}, index=shares.index)
    out = Simulator.apply_swing_noise(shares, weights, target, pd.DataFrame(), eta, groups, ['A', 'B'], '-')
    assert np.allclose(out.sum(axis=1), 100)
    assert np.allclose(out[['A', 'B']].mul(weights, axis=0).sum() / weights.sum(), target, atol=0.1)
    assert not np.allclose(out['A'], shares['A'])


def test_require_forecast_rejects_an_average_without_values():
    # Con tres o cuatro sondeos en toda la legislatura el promedio no se puede ajustar: error claro, no ceros
    fc = pd.DataFrame({'mean': [30., 20., 50.]}, index=['PP', 'PSOE', '-'])
    assert Simulator.require_forecast(fc, 'es-md', '2027-05-23') is fc
    empty = pd.DataFrame({'mean': [np.nan, np.nan, 100.]}, index=['PP', 'PSOE', '-'])
    with pytest.raises(ValueError, match='Not enough polls to fit the average of es-cb 2027-05-23'):
        Simulator.require_forecast(empty, 'es-cb', '2027-05-23')


def test_swing_noise_leaves_the_regional_list_alone():
    # La lista autonómica canaria (100) la vota todo el archipiélago: no es una isla más del ruido M9
    from mtpy.lib.computer import SwingNoise
    sim = Simulator.__new__(Simulator)
    sim.default_region = 0
    sim.region_groups = {100: 5, 101: 5, 102: 5}
    sim.v2swing = SwingNoise(a_r=0.01, b_r=0.1, a_p=0.01, b_p=0.05, n=100)
    sim.rng_swing = np.random.default_rng(1)
    vpred = pd.DataFrame({'A': [35., 36., 40., 30.], 'B': [45., 44., 40., 50.], '-': [20.] * 4}, index=[0, 100, 101, 102])
    valid = pd.Series([1000., 1000., 600., 400.], index=[0, 100, 101, 102])
    out = sim._add_swing_noise(vpred, ['A', 'B'], valid)
    assert out.loc[100].equals(vpred.loc[100]) and out.loc[0].equals(vpred.loc[0])
    islands, w = [101, 102], valid.loc[[101, 102]]
    assert not np.allclose(out.loc[islands, 'A'], vpred.loc[islands, 'A'])
    assert (out.loc[islands, 'A'] * w).sum() / w.sum() == pytest.approx((vpred.loc[islands, 'A'] * w).sum() / w.sum(), abs=0.1)


# --- Modo nowcast / forecast ---

def test_unknown_mode_raises_before_touching_data():
    with pytest.raises(ValueError):
        Simulator(scope='es', event_date='2026-11-29', mode='tomorrow')


def test_block_variance_adds_the_covariance_of_the_national_parties():
    sd, national = np.array([3., 2., 1.]), np.array([True, True, False])
    assert Simulator.block_variance(sd, national) == pytest.approx(14.)  # independientes: suma de varianzas
    # rho = -0,25 entre los dos nacionales: 14 + 2 · (-0,25) · 3 · 2
    assert Simulator.block_variance(sd, national, rho=-0.25) == pytest.approx(11.)


@pytest.mark.parametrize('mode', ['nowcast', 'forecast'])
def test_projection_skips_a_block_without_members_present(mode):
    """Un bloque vacío (`Regionalista: []`) o sin partidos simulados no aparece y no rompe a los demás: antes la
    asignación de `national` reindexaba el marco vacío a filas de NaN y `export_projection` caía en `KeyError: 'var'`."""
    from tests.fakes import NAMES, synthetic_simulator

    sim = synthetic_simulator(mode=mode)
    first = NAMES[0]
    out = sim.projection({'A': [first], 'B': []})
    assert list(out.columns) == [('mean', 'A'), ('lo', 'A'), ('hi', 'A')]
    assert out[('mean', 'A')].notna().all()
    assert out.equals(sim.projection({'A': [first]}))
    assert sim.projection({'A': [first], 'C': ['NOEXISTE']}).equals(out)
    empty = sim.projection({'B': []})
    assert empty.empty and len(empty.columns) == 0


# --- Regla del swing: de la cuota nacional a las provincias (`Simulator.build_umat`) -------------------------

def test_unknown_swing_raises_before_touching_data():
    with pytest.raises(ValueError, match='`swing` must be one of'):
        Simulator(scope='es', event_date='2026-11-29', swing='uniform')


def _swing_simulator(swing):
    """Simulator mínimo (patrón `__new__`) con dos provincias iguales y un partido al 20 % y al 50 % (35 %
    nacional); el resto del voto es el residuo `'-'`, sin votos en blanco."""
    sim = Simulator.__new__(Simulator)
    sim.swing, sim.default_region, sim.verbose, sim.smap = swing, 0, 0, {}
    sim.regional_noise, sim.v2swing, sim.rng_swing, sim.rng_geo = False, None, None, None
    sim.geo_cache, sim.geo_summary = {}, {}
    sim.cols_unit = ['prev_pct', 'vpred_pct']
    regions = pd.Index([0, 1, 2], name='region_id')
    sim.params = {'names': ['A'], 'regions': [0, 1, 2], 'random': False}
    sim.prev_results = pd.concat({'pct': pd.DataFrame({'A': [35., 20., 50.]}, index=regions)}, axis=1)
    sim.prev_totals = pd.DataFrame({'votes': [200., 100., 100.], 'blank_pct': [0., 0., 0.]}, index=regions)
    return sim


def test_build_umat_swings_the_provinces_with_the_logistic_rule():
    """El partido sube del 35 % al 50 %: factor 2 sobre sus odds (0,25 y 1), 33,33 % y 66,67 %. El residuo baja
    del 65 % al 50 % con la misma regla (odds 4 y 1 por 0,5: 66,67 % y 33,33 %), así que cada provincia suma 100
    sin renormalizar."""
    frame = pd.DataFrame({'vpred': [50., 50.]}, index=['A', '-'])
    umat = _swing_simulator('logistic').build_umat(frame)['vpred_pct']
    assert umat['A'].tolist() == pytest.approx([50., 33.33, 66.67], abs=0.01)
    assert umat['-'].tolist() == pytest.approx([50., 66.67, 33.33], abs=0.01)


def test_build_umat_keeps_the_proportional_rule_as_an_option():
    """Con `swing='proportional'`, cuota anterior por la razón nacional (28,57 % y 71,43 %; residuo 61,54 % y
    38,46 %) y renormalización de cada provincia a 100: 31,71 % y 65 %."""
    frame = pd.DataFrame({'vpred': [50., 50.]}, index=['A', '-'])
    umat = _swing_simulator('proportional').build_umat(frame)['vpred_pct']
    assert umat['A'].tolist() == pytest.approx([50., 31.71, 65.], abs=0.01)
    assert umat['-'].tolist() == pytest.approx([50., 68.29, 35.], abs=0.01)


# --- Reglas del smap sobre las bases provinciales (`Simulator.apply_source_rules`) -----------------------

@pytest.fixture
def source_rules_case():
    regions = pd.Index([0, 8, 28, 46], name='region_id')  # total, Barcelona, Madrid, Valencia
    prev = pd.DataFrame({'SUMAR': [15., 20., 10., 15.], 'FA': 0., 'UP': 0., 'COMPROMIS': 0., 'PP': [30., 25., 35., 30.]}, index=regions)
    votes = pd.Series([100., 40., 40., 20.], index=regions)
    frame = pd.DataFrame({'vpred': [6., 3., 1., 30.]}, index=['FA', 'UP', 'COMPROMIS', 'PP'])
    return prev, votes, frame


def test_source_rules_agg_national_sums_the_sources(source_rules_case):
    prev, votes, frame = source_rules_case
    out = Simulator.apply_source_rules(prev, {'FA': [{'type': 'agg', 'names': ['SUMAR']}]}, frame, 0, votes)
    assert out['FA'].tolist() == [15., 20., 10., 15.]
    assert out['SUMAR'].tolist() == [15., 20., 10., 15.]
    assert prev['FA'].tolist() == [0., 0., 0., 0.]  # la entrada no se modifica


def test_source_rules_agg_regional_keeps_only_the_listed_provinces(source_rules_case):
    prev, votes, frame = source_rules_case
    out = Simulator.apply_source_rules(prev, {'COMPROMIS': [{'type': 'agg', 'names': ['SUMAR'], 'regions': ['46']}]}, frame, 0, votes)
    assert out['COMPROMIS'].tolist() == pytest.approx([3.0, 0., 0., 15.], abs=0.01)


def test_source_rules_sub_national_splits_in_proportion_to_the_forecasts(source_rules_case):
    prev, votes, frame = source_rules_case
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR']}], 'UP': [{'type': 'sub', 'names': ['FA']}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out['UP'].tolist() == pytest.approx([5.0, 6.67, 3.33, 5.0], abs=0.01)
    assert out['FA'].tolist() == pytest.approx([10.0, 13.33, 6.67, 10.0], abs=0.01)


def test_source_rules_sub_regional_inherits_only_where_the_party_runs(source_rules_case):
    # Podemos no concurre en Barcelona (8): FA conserva allí la base entera y las filas nacionales se
    # recalculan desde las provincias (ponderadas por votos), no restando en la fila nacional
    prev, votes, frame = source_rules_case
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR']}],
            'UP': [{'type': 'sub', 'names': ['FA'], 'regions': {'exclude': ['8']}}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out['UP'].tolist() == pytest.approx([2.33, 0., 3.33, 5.0], abs=0.01)
    assert out['FA'].tolist() == pytest.approx([12.67, 20., 6.67, 10.0], abs=0.01)
    assert (out['FA'] + out['UP']).loc[[8, 28, 46]].tolist() == pytest.approx([20., 10., 15.], abs=0.01)


def test_source_rules_sub_regional_with_an_empty_source_province(source_rules_case):
    # FA excluida de Valencia (46) y Podemos de Barcelona (8): en Valencia no hay nada que heredar
    prev, votes, frame = source_rules_case
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR']}, {'type': 'agg', 'names': [], 'regions': {'exclude': ['46']}}],
            'UP': [{'type': 'sub', 'names': ['FA'], 'regions': {'exclude': ['8']}}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out['UP'].tolist() == pytest.approx([1.33, 0., 3.33, 0.], abs=0.01)
    assert out['FA'].tolist() == pytest.approx([10.67, 20., 6.67, 0.], abs=0.01)


def test_source_rules_sub_regional_keep_adds_the_base_only_where_listed():
    # Vox no concurrió en Santa Cruz de Tenerife en 2023 (aquí, la provincia 46): con `keep` hereda del PP sólo
    # allí y conserva su base propia en el resto, en vez de quedarse sin base fuera de las provincias listadas
    regions = pd.Index([0, 8, 28, 46], name='region_id')
    prev = pd.DataFrame({'VOX': [9.2, 12., 11., 0.], 'PP': [30., 25., 35., 30.]}, index=regions)
    votes = pd.Series([100., 40., 40., 20.], index=regions)
    frame = pd.DataFrame({'vpred': [20., 30.]}, index=['VOX', 'PP'])
    smap = {'VOX': [{'type': 'sub', 'names': ['PP'], 'regions': ['46'], 'keep': True}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    # Hereda la parte que conserva el swing del bloque: ratios nacionales Vox 20 / 9,2, PP 30 / 30 y bloque
    # 50 / 39,2, así que la parte es (1,2755 - 1) / (2,1739 - 1) = 0,2347 de los 30 del PP en 46 (7,04); las
    # filas nacionales se recalculan desde las provincias
    assert out['VOX'].tolist() == pytest.approx([10.61, 12., 11., 7.04], abs=0.01)
    assert out['PP'].tolist() == pytest.approx([28.59, 25., 35., 22.96], abs=0.01)
    # Tras el swing proporcional, Vox + PP en 46 crece como el bloque nacional: 30 * 50 / 39,2
    swung = out.loc[46, 'VOX'] * 20 / 9.2 + out.loc[46, 'PP'] * 30 / 30
    assert swung == pytest.approx(30 * 50 / 39.2, abs=0.05)


def test_source_rules_sub_keep_without_own_base_falls_back_to_the_forecasts():
    # Sin base propia en ningún sitio no hay ratio del partido: reparte como un `sub` normal
    regions = pd.Index([0, 8, 46], name='region_id')
    prev = pd.DataFrame({'NEW': 0., 'PP': [30., 30., 30.]}, index=regions)
    votes = pd.Series([100., 50., 50.], index=regions)
    frame = pd.DataFrame({'vpred': [10., 30.]}, index=['NEW', 'PP'])
    smap = {'NEW': [{'type': 'sub', 'names': ['PP'], 'regions': ['46'], 'keep': True}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out['NEW'].tolist() == pytest.approx([3.75, 0., 7.5], abs=0.01)
    assert out['PP'].tolist() == pytest.approx([26.25, 30., 22.5], abs=0.01)


def test_source_rules_ignore_geo_rules(source_rules_case):
    # Una regla `geo` no mueve bases entre partidos: no se aplica aquí (ni deja a FA sin base fuera de `regions`)
    prev, votes, frame = source_rules_case
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR']}, {'type': 'geo', 'names': ['FV'], 'regions': ['46']}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out['FA'].tolist() == [15., 20., 10., 15.]


def test_poll_blocks_keep_the_agg_sources_with_a_geo_rule():
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR', 'FV']}, {'type': 'geo', 'names': ['FV'], 'regions': ['46']}]}
    assert Simulator.poll_blocks(['PP', 'FA'], smap) == {'PP': ['PP'], 'FA': ['FA', 'SUMAR', 'FV']}


# --- Regla `geo`: parte del voto de un partido en unas provincias, según los sondeos que la desglosan --------

def test_geo_poll_shares_only_polls_listing_the_part():
    labels = pd.DataFrame({'FA': [6., 7., 5., 6.], 'SUMAR': [np.nan] * 4, 'FV': [1.5, np.nan, 1.0, 2.0],
                           'weight': [1., 1., 2., 0.]})
    out = Simulator.geo_poll_shares(labels, ['FA', 'SUMAR', 'FV'], ['FV'])
    # El 2º no desglosa FV y el 4º no pesa: quedan el 1º (1,5 / 7,5) y el 3º (1 / 6)
    assert out['share'].tolist() == pytest.approx([0.2, 1 / 6])
    assert out['weight'].tolist() == [1., 2.]


def test_geo_share_estimate_shrinks_towards_the_prior():
    shares = pd.Series([0.10, 0.20, 0.15, 0.15])
    weights = pd.Series([1., 1., 1., 1.])
    share, sd, n_eff = Simulator.geo_share_estimate(shares, weights, prior=0.13, k=4)
    # Media 0,15 con n_eff 4 y 4 sondeos ficticios en 0,13: la mitad del camino
    assert n_eff == pytest.approx(4.)
    assert share == pytest.approx(0.14)
    # Error típico de la media ponderada (desviación 0,0354 / raíz de 4), encogido a la mitad
    assert sd == pytest.approx(0.5 * np.sqrt(0.00125) / 2, rel=1e-6)


def test_geo_share_estimate_without_polls_is_the_prior():
    assert Simulator.geo_share_estimate(pd.Series(dtype=float), pd.Series(dtype=float), prior=0.13) == (0.13, 0., 0.)


def test_apply_geo_share_moves_the_vote_between_the_two_areas():
    regions = pd.Index([0, 3, 46, 28], name='region_id')  # total, Alicante, Valencia, Madrid
    vpred = pd.DataFrame({'FA': [7., 6., 8., 10.], 'PP': [30., 33., 31., 37.]}, index=regions)
    valid = pd.Series([100., 20., 30., 50.], index=regions)
    out, base = Simulator.apply_geo_share(vpred, 'FA', [3, 46], 0.5, valid, 0)
    # Votos de FA: 1,2 + 2,4 en la zona (3,6) y 5 fuera; con s = 0,5 cada zona se queda 4,3
    assert base == pytest.approx(3.6 / 8.6)
    assert out.loc[[3, 46], 'FA'].tolist() == pytest.approx([6. * 4.3 / 3.6, 8. * 4.3 / 3.6])
    assert out.loc[28, 'FA'] == pytest.approx(10. * 4.3 / 5.)
    assert out.loc[0, 'FA'] == 7. and out['PP'].equals(vpred['PP'])
    assert (out.loc[[3, 46, 28], 'FA'] * valid.loc[[3, 46, 28]] / 100).sum() == pytest.approx(8.6)


def test_source_rules_split_shares_the_previous_vote_equally(source_rules_case):
    prev, votes, frame = source_rules_case
    out = Simulator.apply_source_rules(prev, {'SUMAR': [{'type': 'split', 'names': ['FA', 'UP']}]}, frame, 0, votes)
    assert out['FA'].tolist() == [7.5, 10., 5., 7.5]
    assert out['UP'].tolist() == [7.5, 10., 5., 7.5]


def test_source_rules_national_row_ignores_the_regional_list():
    # Canarias: la lista regional (100) recoge a los mismos votantes que las provincias; la fila nacional
    # se recalcula sólo desde las provincias, si no la base se cuenta dos veces
    regions = pd.Index([0, 35, 38, 100], name='region_id')
    prev = pd.DataFrame({'SUMAR': 10., 'FA': 0., 'UP': 0.}, index=regions)
    votes = pd.Series([100., 60., 40., 100.], index=regions)
    frame = pd.DataFrame({'vpred': [6., 3.]}, index=['FA', 'UP'])
    smap = {'FA': [{'type': 'agg', 'names': ['SUMAR']}],
            'UP': [{'type': 'sub', 'names': ['FA'], 'regions': {'exclude': ['38']}}]}
    out = Simulator.apply_source_rules(prev, smap, frame, 0, votes)
    assert out.loc[0, 'UP'] == pytest.approx(2.0, abs=0.01)
    assert out.loc[0, 'FA'] == pytest.approx(8.0, abs=0.01)


# --- Estimador de error de sondeos: ventana terminal fija, independiente del `drange` del run ---

def test_error_estimator_window_ignores_the_run_drange():
    """Un backfill o un backtest suben el `drange` del run para congelar los sondeos del ciclo, pero el error de
    sondeos se lee siempre a una semana (`TERMINAL_WEEKS`): el estimador se ajusta con la ventana terminal fija
    `ERROR_DRANGE`, no con la del run, que lo entrenaba solo con sondeos lejanos y le inflaba la constante."""
    import types
    calls = []
    comp = types.SimpleNamespace(get_error_estimator=lambda **kw: calls.append(kw) or 'estimator')
    sim = Simulator.__new__(Simulator)
    sim.drange, sim.n_last, sim.add_errors, sim.computer = (54, None), 1, True, comp
    sim.error_model = 'polls'
    assert sim.fit_error_estimator() == 'estimator'
    assert calls == [{'drange': (6, None), 'n_last': 1}]
    assert Simulator.ERROR_DRANGE == (7 * Simulator.TERMINAL_WEEKS - 1, None)


def test_error_estimator_is_skipped_without_errors_or_past_elections():
    sim = Simulator.__new__(Simulator)
    sim.drange, sim.n_last, sim.add_errors, sim.computer = (6, None), 1, False, object()
    assert sim.fit_error_estimator() is None
    sim.add_errors, sim.computer = True, None
    assert sim.fit_error_estimator() is None


from tests.fakes import NAMES, REGIONS, synthetic_simulator


def test_central_result_is_a_dhondt_allocation_of_the_central_vote():
    sim = synthetic_simulator()
    table = sim.central_result()
    assert list(table.columns) == NAMES and list(table.index) == ['es', 'Madrid', 'Barcelona']
    assert table.loc['es'].tolist() == [5, 4, 1]
    assert table.loc['Madrid'].tolist() == [3, 2, 1] and table.loc['Barcelona'].tolist() == [2, 2, 0]
    assert table.loc['es'].equals(table.loc[['Madrid', 'Barcelona']].sum())
    assert table.dtypes.eq(int).all()


def test_totals_is_the_central_allocation_and_keeps_the_old_statistics():
    sim = synthetic_simulator()
    assert sim.totals().tolist() == [5, 4, 1] and sim.totals().index.tolist() == NAMES
    assert sim.totals(sort=True).index.tolist() == ['PP', 'PSOE', 'VOX']
    expanded = Simulator.round_proportional(Simulator.central(sim.dist()), sim.n_seats)
    assert sim.totals(method='median').tolist() == expanded.loc[NAMES].tolist()
    assert int(sim.totals(method='mean').sum()) == 10
    with pytest.raises(ValueError):
        sim.totals(method='mode')


def test_central_result_leaves_the_simulations_and_the_generators_alone():
    a, b = synthetic_simulator(), synthetic_simulator()
    a.params['n_sim'] = b.params['n_sim'] = 5
    a.run(reset=False)
    b.totals()  # la pasada determinista entre medias no debe mover la secuencia aleatoria
    b.run(reset=False)
    assert np.array_equal(a.results, b.results) and b.params['random'] is True and b.rng is not None
    assert b.central_table is None  # `run` vacía la caché


def test_central_shares_are_the_vote_behind_the_central_allocation():
    """El voto central de cada región, repartido con D'Hondt, da exactamente el reparto central."""
    sim = synthetic_simulator()
    shares, central = sim.central_shares(), sim.central_result()
    assert list(shares.index) == REGIONS and list(shares.columns) == NAMES + ['-']
    for loc, region in enumerate(REGIONS[1:], start=1):
        valid = float(sim.prev_totals['votes'].loc[region])
        votes = np.round(shares.loc[region, NAMES].to_numpy() * valid / 100)
        seats = Simulator.alloc_seats(dict(zip(NAMES, votes.tolist())), int(sim.reg_totals['seats'].loc[region]),
                                      valid_votes=valid, threshold=sim.threshold)
        assert [seats[name] for name in NAMES] == central.iloc[loc].tolist()
    flat = synthetic_simulator()
    flat.params['split'] = False
    assert flat.central_shares() is None


def test_central_shares_leave_the_simulations_and_the_generators_alone():
    """Pedir el voto central no mueve los generadores: las simulaciones de `run` son las mismas."""
    a, b = synthetic_simulator(), synthetic_simulator()
    a.params['n_sim'] = b.params['n_sim'] = 5
    a.run(reset=False)
    b.central_shares()
    b.run(reset=False)
    assert np.array_equal(a.results, b.results) and b.params['random'] is True


def test_central_result_is_the_same_in_both_modes_and_cached():
    sim = synthetic_simulator()
    first = sim.central_result()
    assert sim.central_result() is not first and sim.central_result().equals(first)
    sim.run(reset=False, n_sim=5)
    now = sim.central_result()
    sim.run(reset=False, n_sim=5, horizon='deadline')
    assert sim.central_result().equals(now)
    sim.set_params(n_sim=7)
    assert sim.central_table is None


def test_central_result_applies_the_threshold_and_regression_mode_falls_back_to_the_median():
    sim = synthetic_simulator()
    sim.threshold = 20.0
    table = sim.central_result()
    assert (table['VOX'] == 0).all() and table.loc['es'].sum() == 10 and table.loc['Madrid'].sum() == 6
    flat = synthetic_simulator()
    flat.params['split'] = False
    assert flat.central_result() is None
    assert flat.totals().tolist() == flat.totals(method='median').tolist()


def test_summary_headline_is_the_central_allocation_and_blocks_add_up():
    sim = synthetic_simulator()
    parties = sim.summary()
    assert parties['seats'].tolist() == [5, 4, 1] and 'seats_median' in parties.columns
    blocks = sim.summary('vs')
    assert blocks.loc['Derecha', 'seats'] == 6 and blocks.loc['Izquierda', 'seats'] == 4


def test_unit_summary_carries_the_central_seats_and_the_median():
    sim = synthetic_simulator()
    madrid = sim.unit_summary(28)
    assert list(madrid.columns) == ['pct', 'pct_lo', 'pct_hi', 'seats', 'seats_median', 'seats_mean', 'seats_lo', 'seats_hi', 'p_seats']
    assert madrid['seats'].tolist() == [3, 2, 1]
    assert madrid['seats_median'].tolist() == pd.DataFrame(sim.results[:, 1, :], columns=NAMES).median().tolist()


def test_fan_carries_the_three_errors_and_the_dof():
    """El abanico conserva las tres piezas del margen (`err`, `pct_err`, `drift`) y los grados de libertad por
    horizonte (2026-10-25): `sd² = err² + pct_err² + drift²`, con `drift` 0 en el horizonte 0; la tabla ancha no cambia."""
    import math
    import types
    sim = synthetic_simulator()
    sim.v2err = types.SimpleNamespace(predict=lambda p: np.array([2.0]))
    sim.v2drift = types.SimpleNamespace(var=lambda d, level, age=None: 1e-4 * d * level ** 2)
    fan = sim.fan(horizons=[0, 55])
    assert list(fan.columns) == ['party', 'horizon', 'mean', 'err', 'pct_err', 'drift', 'sd', 'lo', 'hi', 'dof']
    pp0 = fan[(fan.party == 'PP') & (fan.horizon == 0)].iloc[0]
    pp55 = fan[(fan.party == 'PP') & (fan.horizon == 55)].iloc[0]
    assert (pp0.err, pp0.pct_err, pp0.drift, pp0.dof) == (1.5, 2.0, 0.0, 38.0)
    assert pp0.sd == pytest.approx(math.sqrt(1.5 ** 2 + 2.0 ** 2))
    assert pp55.drift == pytest.approx(40 * math.sqrt(1e-4 * 55))
    assert pp55.sd == pytest.approx(math.sqrt(pp55.err ** 2 + pp55.pct_err ** 2 + pp55.drift ** 2))
    wide = sim.fan(horizons=[0, 55], wide=True)
    assert list(wide.columns.get_level_values(0).unique()) == ['lo', 'hi']  # the wide table does not change


def test_error_events_lists_the_elections_of_the_error_estimator():
    """Las elecciones cuyos sondeos ajustan el estimador de error: las fechas de evento distintas de los sondeos que
    entran con `ERROR_DRANGE` y `n_last`; vacío sin estimador."""
    import types
    sim = synthetic_simulator()
    assert sim.error_events() == []  # no estimator
    sim.v2err = types.SimpleNamespace(predict=lambda p: np.array([2.0]))
    sim.n_last = 1
    index = pd.MultiIndex.from_tuples([(pd.Timestamp('2023-07-23'), pd.Timestamp('2023-07-16'), 1),
                                       (pd.Timestamp('2019-11-10'), pd.Timestamp('2019-11-03'), 1),
                                       (pd.Timestamp('2023-07-23'), pd.Timestamp('2023-07-15'), 2)],
                                      names=['event_date', 'date', 'pollster_id'])
    seen = {}

    def filter_polls(featured=True, **kwargs):
        seen.update(kwargs, featured=featured)
        return pd.DataFrame({'PP': [1., 2., 3.]}, index=index)

    sim.computer = types.SimpleNamespace(filter_polls=filter_polls)
    assert sim.error_events() == ['2019-11-10', '2023-07-23']
    assert seen == {'featured': True, 'drange': Simulator.ERROR_DRANGE, 'n_last': 1}


def anchor_simulator(last='2026-10-26', fit_last='2026-11-05', limit='2026-11-23', deadline='2026-11-29', today=None, as_of=None):
    """Simulador mínimo para `_set_anchor`: un promedio ajustado hasta `fit_last` y las fechas del ancla."""
    import types
    sim = Simulator.__new__(Simulator)
    dates = pd.date_range('2026-08-01', fit_last)
    sim.model = types.SimpleNamespace(forecast=pd.DataFrame({'PP': 30.}, index=dates), date_fit_last=pd.Timestamp(fit_last),
                                      date_last=pd.Timestamp(last))
    sim.limit_date, sim.deadline = limit, pd.Timestamp(deadline)
    sim._as_of = pd.Timestamp(as_of) if as_of is not None else None
    sim.today = today
    sim._set_anchor()
    return sim


def test_anchor_never_reads_the_average_in_the_future():
    """Luis, 2026-10-26: la estimación se lee hoy, no diez días por delante del último sondeo. `as_of` es el mínimo de
    la víspera de la veda, el último día ajustado y hoy; un `as_of` explícito sigue mandando."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    sim = anchor_simulator(today='2026-10-26')
    assert sim.as_of == pd.Timestamp('2026-10-26') and sim.horizon_max == 34
    assert anchor_simulator(today='2026-11-10').as_of == pd.Timestamp('2026-11-05')  # the fit ends before today
    assert anchor_simulator(fit_last='2026-11-28', today='2026-11-25').as_of == pd.Timestamp('2026-11-23')  # the eve of the ban
    assert anchor_simulator(last='2026-10-15', today='2026-10-26', as_of='2026-10-20').as_of == pd.Timestamp('2026-10-20')
    wall = anchor_simulator()  # without `today`: the clock of Europe/Madrid
    assert wall.as_of <= min(pd.Timestamp(datetime.now(ZoneInfo('Europe/Madrid')).date()), pd.Timestamp('2026-11-05'))


def test_anchor_before_the_last_poll_warns_even_by_default():
    """Un `today` anterior al último sondeo (un ensayo con fecha pasada, un sondeo fechado después del cálculo) deja el
    ancla antes del último sondeo: el kernel es bilateral y el valor leído usa sondeos posteriores. Avisa también por la
    ruta por defecto, no sólo con `as_of` explícito (revisión 2026-10-26)."""
    with pytest.warns(UserWarning, match='precedes the last poll'):
        sim = anchor_simulator(last='2026-10-26', today='2026-10-20')
    assert sim.as_of == pd.Timestamp('2026-10-20')


# --- Calibración (parte B): `error_model`, el error del propio promedio frente al de un sondeo suelto ---

# Centinela del estimador de sondeos (`Computer.get_error_estimator`): un error terminal fijo de 2 puntos, para
# que `build_frame` y `_fan` corran sobre el simulador del fixture
POLLS_ESTIMATOR = types.SimpleNamespace(predict=lambda p: np.full(len(p), 2.))


@pytest.fixture
def fake_simulator():
    """Fábrica de simuladores sintéticos (`tests.fakes.synthetic_simulator`) con `error_model`, `tail_dof` (validado
    con `Simulator._check_tail_dof`, como en el constructor) y un Computer de juguete: su
    `get_average_error_estimator` devuelve `average_estimator` y su `get_error_estimator`, el centinela
    `POLLS_ESTIMATOR`; anota las llamadas en `sim.computer.calls` y ajusta `v2err` con `fit_error_estimator`.
    Sin `error_model`, el de un sondeo suelto (`'polls'`, el de producción)."""

    def build(error_model='polls', average_estimator=None, tail_dof=None):
        sim = synthetic_simulator()
        sim.tail_dof = Simulator._check_tail_dof(tail_dof)
        sim.error_model, sim.error_model_used, sim.add_errors = error_model, None, True
        calls = []

        def get_average_error_estimator(horizon=6):
            calls.append(('average', {'horizon': horizon}))
            return average_estimator

        def get_error_estimator(**kwargs):
            calls.append(('polls', kwargs))
            return POLLS_ESTIMATOR

        sim.computer = types.SimpleNamespace(get_average_error_estimator=get_average_error_estimator,
                                             get_error_estimator=get_error_estimator, calls=calls)
        sim.v2err = sim.fit_error_estimator()
        return sim

    return build


def test_simulator_error_model_average_falls_back_to_polls_without_rows(fake_simulator):
    with pytest.warns(UserWarning, match='average'):
        sim = fake_simulator(error_model='average', average_estimator=None)
    assert sim.error_model_used == 'polls' and sim.v2err is POLLS_ESTIMATOR
    assert sim.computer.calls == [('average', {'horizon': Simulator.AVERAGE_ERROR_HORIZON}),
                                  ('polls', {'drange': Simulator.ERROR_DRANGE, 'n_last': 1})]


def test_simulator_error_model_average_uses_the_average_error_estimator(fake_simulator):
    import types
    average = types.SimpleNamespace(predict=lambda p: np.full(len(p), 1.2), events=['2019-11-10', '2023-07-23'])
    sim = fake_simulator(error_model='average', average_estimator=average)
    assert Simulator.AVERAGE_ERROR_HORIZON == 6
    assert sim.error_model_used == 'average' and sim.v2err is average
    assert sim.computer.calls == [('average', {'horizon': 6})]
    assert sim.error_events() == ['2019-11-10', '2023-07-23']  # las elecciones de las filas que lo ajustan


def test_simulator_error_model_polls_keeps_the_poll_estimator(fake_simulator):
    sim = fake_simulator(error_model='polls')
    assert sim.error_model_used == 'polls' and sim.v2err is POLLS_ESTIMATOR
    assert sim.computer.calls == [('polls', {'drange': Simulator.ERROR_DRANGE, 'n_last': 1})]


def test_simulator_error_model_without_errors_or_past_elections_is_polls():
    sim = synthetic_simulator()
    sim.error_model, sim.error_model_used, sim.add_errors = 'average', None, False
    assert sim.fit_error_estimator() is None and sim.error_model_used == 'polls'
    sim.add_errors, sim.computer, sim.error_model_used = True, None, None
    assert sim.fit_error_estimator() is None and sim.error_model_used == 'polls'


def test_simulator_rejects_an_unknown_error_model():
    with pytest.raises(ValueError, match='error_model'):
        Simulator('es', '2026-11-29', error_model='house')


# --- Calibración (parte B): `drift_scale`, el crecimiento del error del promedio con el horizonte ---

def test_simulator_passes_the_drift_scale_to_the_drift_estimator():
    import types
    calls = []
    sim = synthetic_simulator()
    sim.add_errors, sim.drift_scale = True, 'auto'
    sim.computer = types.SimpleNamespace(get_drift_estimator=lambda **kw: calls.append(kw) or 'drift')
    assert sim.fit_drift_estimator() == 'drift' and calls == [{'scale': 'auto'}]
    sim.drift_scale = None
    assert sim.fit_drift_estimator() == 'drift' and calls[-1] == {'scale': None}
    sim.add_errors = False
    assert sim.fit_drift_estimator() is None
    sim.add_errors, sim.computer = True, None
    assert sim.fit_drift_estimator() is None


@pytest.mark.parametrize('bad', ['x', 0, -1., float('nan'), True])
def test_simulator_rejects_a_bad_drift_scale(bad):
    with pytest.raises(ValueError, match='drift_scale'):
        Simulator('es', '2026-11-29', drift_scale=bad)


# --- Calibración (parte C): `tail_dof`, los grados de libertad fijos de la t del sorteo ---

def test_tail_dof_fixes_the_degrees_of_freedom_of_the_draw_and_the_fan(fake_simulator):
    sim = fake_simulator(tail_dof=5)
    frame = sim.build_frame()
    # `build_frame` guarda `dof` en el frame (columna nueva de `cols_frame`)
    assert (frame.loc[frame['pct'] > 0, 'dof'] == 5).all()
    assert (sim._fan([0])['dof'] == 5).all()
    assert fake_simulator(tail_dof=None).build_frame()['dof'].min() >= 3


@pytest.mark.parametrize('bad', [0, -1, 2.5, 'x'])
def test_tail_dof_rejects_bad_values(fake_simulator, bad):
    with pytest.raises(ValueError, match='tail_dof'):
        fake_simulator(tail_dof=bad)


def test_tail_dof_none_keeps_the_degrees_of_freedom_of_the_polls_and_the_draw(fake_simulator):
    """Sin `tail_dof`, `nobs - 2` con mínimo 3 (3 sin `nobs`), como hasta ahora, y el mismo sorteo: la columna `dof`
    sólo guarda lo que ya se usaba (spec 19, el camino `None` reproduce el backtest)."""
    sim = fake_simulator(tail_dof=None)
    frame = sim.build_frame()
    assert frame.loc[['PP', 'PSOE', 'VOX'], 'dof'].tolist() == [38., 38., 28.]
    assert sim._fan([0]).set_index('party')['dof'].to_dict() == {'PP': 38., 'PSOE': 38., 'VOX': 28.}
    sim.rng = np.random.default_rng(42)
    rand = sim.build_frame().loc[['PP', 'PSOE', 'VOX'], 'rand'].to_numpy()
    noise = np.random.default_rng(42).standard_t([38., 38., 28.])
    std_err = frame.loc[['PP', 'PSOE', 'VOX'], 'std_err'].to_numpy()
    assert rand == pytest.approx(np.clip([40., 30., 15.] + std_err * noise, 0, None))


@pytest.mark.parametrize('good', [None, 2, 5, np.int64(8)])
def test_tail_dof_accepts_none_or_an_integer_of_at_least_two(good):
    assert Simulator._check_tail_dof(good) == good and (good is None or type(Simulator._check_tail_dof(good)) is int)


@pytest.mark.parametrize('bad', [1, True, 5., float('nan')])
def test_tail_dof_rejects_one_booleans_and_floats(bad):
    with pytest.raises(ValueError, match='tail_dof'):
        Simulator._check_tail_dof(bad)


def test_simulator_rejects_a_bad_tail_dof_before_touching_data():
    with pytest.raises(ValueError, match='tail_dof'):
        Simulator('es', '2026-11-29', tail_dof=0)


# --- Backtest del peso del rating: `rating_exponent` ---

class _StopAfterForecaster(Exception):
    """Corta el constructor del Simulator justo después de construir el Forecaster."""


@pytest.mark.parametrize('kwargs, expected', [({'rating_exponent': 1.5}, 1.5), ({}, 1.0)])
def test_simulator_passes_rating_exponent_to_the_forecaster(monkeypatch, kwargs, expected):
    from mtpy.lib import simulator as simulator_module
    seen = {}

    class FakeForecaster:
        def __init__(self, **kw):
            seen.update(kw)
            raise _StopAfterForecaster

    monkeypatch.setattr(simulator_module, 'Forecaster', FakeForecaster)
    monkeypatch.setattr(simulator_module, 'get_event_params',
                        lambda *a, **k: {'parties': {'event': ['PP', 'PSOE']}, 'smap': {}})
    monkeypatch.setattr(simulator_module, 'get_scope_parent', lambda scope: None)
    with pytest.raises(_StopAfterForecaster):
        Simulator('es', '2026-11-29', threshold=3., **kwargs)
    assert seen['rating_exponent'] == expected


@pytest.mark.parametrize('kwargs, expected', [({'mtype_weights': {'online': 0.2}}, {'online': 0.2}), ({}, None)])
def test_simulator_passes_mtype_weights_to_the_forecaster(monkeypatch, kwargs, expected):
    """El descuento por tipo de método llega al Forecaster tal cual; sin él, `None` (el Forecaster pone los del modelo)."""
    from mtpy.lib import simulator as simulator_module
    seen = {}

    class FakeForecaster:
        def __init__(self, **kw):
            seen.update(kw)
            raise _StopAfterForecaster

    monkeypatch.setattr(simulator_module, 'Forecaster', FakeForecaster)
    monkeypatch.setattr(simulator_module, 'get_event_params',
                        lambda *a, **k: {'parties': {'event': ['PP', 'PSOE']}, 'smap': {}})
    monkeypatch.setattr(simulator_module, 'get_scope_parent', lambda scope: None)
    with pytest.raises(_StopAfterForecaster):
        Simulator('es', '2026-11-29', threshold=3., **kwargs)
    assert seen['mtype_weights'] == expected


@pytest.mark.parametrize('bad', [-1, float('nan'), float('inf')])
def test_simulator_rejects_a_bad_rating_exponent(bad):
    with pytest.raises(ValueError, match='rating_exponent: expected a finite number >= 0'):
        Simulator('es', '2026-11-29', rating_exponent=bad)


@pytest.mark.parametrize('kwargs, expected', [({'drop_ctypes': ['exit']}, ['exit']), ({}, ['wban', 'exit'])])
def test_simulator_passes_drop_ctypes_to_the_forecaster(monkeypatch, kwargs, expected):
    from mtpy.lib import simulator as simulator_module
    seen = {}

    class FakeForecaster:
        def __init__(self, **kw):
            seen.update(kw)
            raise _StopAfterForecaster

    monkeypatch.setattr(simulator_module, 'Forecaster', FakeForecaster)
    monkeypatch.setattr(simulator_module, 'get_event_params',
                        lambda *a, **k: {'parties': {'event': ['PP', 'PSOE']}, 'smap': {}})
    monkeypatch.setattr(simulator_module, 'get_scope_parent', lambda scope: None)
    with pytest.raises(_StopAfterForecaster):
        Simulator('es', '2026-11-29', threshold=3., **kwargs)
    assert seen['drop_ctypes'] == expected


def test_seat_reach_counts_the_simulations_that_reach_each_seat():
    sim = synthetic_simulator()
    sim.results = np.array([  # 4 simulations x [total, Madrid, Barcelona] x [PP, PSOE, VOX]
        [[5, 4, 1], [3, 2, 1], [2, 2, 0]],
        [[6, 3, 1], [4, 2, 0], [2, 1, 1]],
        [[5, 5, 0], [3, 3, 0], [2, 2, 0]],
        [[5, 4, 1], [3, 2, 1], [2, 2, 0]],
    ])
    assert sim.seat_reach(28) == {'PP': [4, 4, 4, 1], 'PSOE': [4, 4, 1], 'VOX': [2]}
    assert sim.seat_reach('Barcelona') == {'PP': [4, 4], 'PSOE': [4, 3], 'VOX': [1]}
    assert all(isinstance(n, int) for counts in sim.seat_reach(28).values() for n in counts)
    assert sum(sum(counts) for counts in sim.seat_reach(28).values()) == 4 * 6  # every simulation fills Madrid
    sim.results[:, 1, 2] = 0
    assert sim.seat_reach(28)['VOX'] == []
    sim.results = None
    with pytest.raises(ValueError):
        sim.seat_reach(28)
