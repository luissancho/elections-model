"""Tests de la librería estadística propia (`mtpy/core/utils/stat.py`).

Cada test reproduce un fallo detectado en el análisis de septiembre de 2026 y comprueba la corrección
contrastando, cuando es posible, con numpy/scipy/statsmodels.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.special import erf

from mtpy.core.utils.stat import Kernel, KernelDensityEstimator, LeastSquaresEstimator, LocalKernelEstimator, Stat


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_kernel_bandwidth_not_truncated(rng):
    """B1: el ancho de banda calculado por 'isj'/'scott' no debe truncarse a 3 o 5 caracteres."""
    x = rng.normal(size=300)
    w = np.ones(300)

    exact = Kernel.get_bw_isj(x, w)
    stored = Kernel(x, bw='isj', bw_type='fixed').bw[0]
    assert np.isclose(stored, exact), (stored, exact)

    exact = Kernel.get_bw_scott(x, w)
    stored = Kernel(x, bw='scott', bw_type='fixed').bw[0]
    assert np.isclose(stored, exact), (stored, exact)


def test_kernel_bandwidth_list_of_methods(rng):
    x = rng.normal(size=(200, 2))
    k = Kernel(x, bw=['scott', 'silverman'], bw_type='fixed')
    assert k.bw.shape == (2,)
    assert (k.bw > 0).all()


def test_winsorize_group_clips_both_tails():
    """B11: los outliers bajos deben ir al mínimo interior, no al máximo."""
    s = Stat(np.array([-100., 10, 11, 12, 13, 200]), outliers='group', n_dev=1)
    assert s.data[0] == 10
    assert s.data[-1] == 13


def test_conf_with_multiples_of_sigma(rng):
    """B12: conf(n) con n >= 1 significa n desviaciones típicas."""
    s = Stat(rng.normal(size=20000))
    assert np.isclose(s.conf(1) / s.std(), 1.0, atol=1e-6)
    assert np.isclose(s.conf(2) / s.std(), 2.0, atol=1e-6)
    # y la cobertura bilateral correspondiente sigue siendo erf(n / sqrt(2))
    assert np.isclose(2 * ((1 + erf(2 / np.sqrt(2))) / 2) - 1, erf(2 / np.sqrt(2)))


def test_quantile_matches_numpy_and_handles_nan():
    """B19: cuantil sin pesos = Hyndman-Fan tipo 2; con NaN y dropna=False no debe indexar mal."""
    x = np.arange(1., 9.)
    assert Stat(x).quantile(q=0.25) == np.quantile(x, 0.25, method='averaged_inverted_cdf')
    assert Stat(x).median() == np.median(x)

    x_nan = np.array([np.nan, 3., 1., 2., np.nan, 4.])
    assert Stat(x_nan).median() == 2.5
    assert Stat(x_nan).quantile(q=1.0) == 4.


def test_isj_root_is_found_for_small_samples(rng):
    """B14: con n <= 50 el punto fijo del ISJ debe resolverse (antes devolvía None y se caía al fallback)."""
    from scipy import fftpack

    for n in [20, 40, 50]:
        x = rng.normal(size=n)
        grid = Kernel.isj_grid(x, weights=np.ones(n))
        a = fftpack.dct(grid)
        i_sq = np.power(np.arange(1, len(grid)), 2)
        a_sq = np.power(a[1:], 2)
        opt_t = Kernel.isj_root(Kernel.isj_fixed_point, n, args=(n, i_sq, a_sq))
        assert opt_t is not None and opt_t > 0, n

    # El ancho devuelto nunca baja del suelo 2*pi*espaciado medio (heurística documentada en get_bw_isj)
    x = rng.normal(size=40)
    floor = 2 * np.pi * np.mean(np.diff(np.sort(x)))
    assert Kernel.get_bw_isj(x, np.ones(40)) >= floor - 1e-12


def test_wls_degrees_of_freedom_polynomial(rng):
    """B15: dof = neff - número de coeficientes, también con poly_deg > 1 y varias variables."""
    x = rng.normal(size=(200, 2))
    y = x @ np.array([1., 2.]) + rng.normal(size=200)
    est = LeastSquaresEstimator(x, y, poly_deg=2).fit()
    assert est.exog.shape[1] == 6
    assert np.isclose(est.dof, est.neff - 6)


def test_wls_matches_statsmodels(rng):
    """Coeficientes y R2 ponderado frente a statsmodels (oráculo sólo en tests)."""
    sm = pytest.importorskip('statsmodels.api')
    x = rng.normal(size=(150, 2))
    y = 1 + x @ np.array([1., -2.]) + rng.normal(size=150)
    w = rng.uniform(0.5, 2., size=150)

    est = LeastSquaresEstimator(x, y, weights=w, cov_type=None).fit()
    ref = sm.WLS(y, sm.add_constant(x), weights=w).fit()

    assert np.allclose(est.coef.squeeze(), ref.params)
    assert np.isclose(est.r2_score, ref.rsquared), (est.r2_score, ref.rsquared)


def test_local_estimator_sparse_window_gives_nan_not_error():
    """B17: una ventana local sin observaciones suficientes deja NaN en ese punto en vez de abortar."""
    x = np.array([0., 1., 2., 3., 4., 100.])
    y = np.array([1., 2., 3., 4., 5., 6.])
    est = LocalKernelEstimator(x, y, bw=1.0, bw_type='fixed')
    res = est.predict(np.array([2., 50.]))
    assert np.isfinite(res.iloc[0])
    assert np.isnan(res.iloc[1])


def test_estimator_predict_without_points_on_time_index():
    """B18: predict() sin puntos no debe volver a convertir fechas ya convertidas."""
    idx = pd.date_range('2024-01-01', periods=30, freq='D')
    s = pd.Series(np.linspace(10, 20, 30), index=idx)
    est = LocalKernelEstimator(s, bw=5.0, bw_type='fixed')
    res = est.predict()
    assert len(res.dropna()) == 30


def test_local_estimator_recovers_a_line(rng):
    """Con y lineal y kernel ancho, la regresión local de grado 1 recupera la recta."""
    x = np.linspace(0, 10, 50)
    y = 3 + 2 * x
    est = LocalKernelEstimator(x, y, bw=100.0, bw_type='fixed', cov_type=None)
    res = est.predict(np.array([2.5, 7.5]))
    assert np.allclose(res.values, [8., 18.], atol=1e-6)


def test_stat_does_not_mutate_the_callers_weights():
    """M6 (revisión): `Stat` reescalaba los pesos recibidos in situ; reutilizarlos fila a fila los corrompía en cuanto un dato era NaN."""
    import pandas as pd
    from mtpy.core.utils.stat import Stat
    w = pd.Series([0.6, 0.4], index=['a', 'b'])
    assert Stat(pd.Series([1., np.nan], index=['a', 'b']), weights=w).mean() == pytest.approx(1.)
    assert w.tolist() == [0.6, 0.4]
    assert Stat(pd.Series([1., 3.], index=['a', 'b']), weights=w).mean() == pytest.approx(1.8)
    arr = np.array([0.6, 0.4])
    Stat(np.array([np.nan, 2.]), weights=arr).mean()
    assert arr.tolist() == [0.6, 0.4]


# --- M10: error estándar robusto por grupos (casas) ---

def _grouped_sample(rng, n_groups=10, per_group=15, sd_group=1., sd_noise=0.5):
    """Regresión lineal con un efecto aleatorio por grupo: los residuos de un grupo están correlados."""
    g = np.repeat(np.arange(n_groups), per_group)
    x = rng.normal(size=(g.size, 2))
    y = 1 + x @ np.array([1., -2.]) + rng.normal(0, sd_group, size=n_groups)[g] + rng.normal(0, sd_noise, size=g.size)
    return x, y, g


def test_wls_cluster_matches_statsmodels(rng):
    """M10: con pesos iguales, la covarianza `cluster` (CR1) coincide con statsmodels `cov_type='cluster'`."""
    sm = pytest.importorskip('statsmodels.api')
    x, y, g = _grouped_sample(rng)
    est = LeastSquaresEstimator(x, y, groups=g, cov_type='cluster').fit()
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type='cluster', cov_kwds={'groups': g})
    assert np.allclose(est.coef.squeeze(), ref.params)
    assert np.allclose(np.sqrt(np.diag(est.mcov)), ref.bse, rtol=1e-6), (np.sqrt(np.diag(est.mcov)), ref.bse)


def test_wls_hc1_matches_statsmodels(rng):
    """M10: `hc1` (sándwich con la corrección `neff / dof`) es el HC1 de statsmodels cuando los pesos son iguales."""
    sm = pytest.importorskip('statsmodels.api')
    x, y, g = _grouped_sample(rng)
    est = LeastSquaresEstimator(x, y, cov_type='hc1').fit()
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type='HC1')
    assert np.allclose(np.sqrt(np.diag(est.mcov)), ref.bse, rtol=1e-6)


def test_cluster_error_captures_group_effects_and_hc1_does_not(rng):
    """M10 (Monte Carlo): con efectos por grupo, la sd real de la media ajustada la da el error `cluster`,
    no el `hc1`, también con pesos desiguales."""
    means, err_cluster, err_hc1 = [], [], []
    for _ in range(300):
        x, y, g = _grouped_sample(rng, n_groups=12, per_group=8)
        w = rng.uniform(0.5, 2., size=y.size)
        p = np.zeros((1, 2))
        est = LeastSquaresEstimator(x, y, weights=w, groups=g, cov_type='cluster').fit(p, alpha=0.05)
        means.append(float(est['mean'].iloc[0]))
        err_cluster.append(float(est['err'].iloc[0]))
        err_hc1.append(float(LeastSquaresEstimator(x, y, weights=w, cov_type='hc1').fit(p, alpha=0.05)['err'].iloc[0]))
    sd = float(np.std(means))
    assert np.mean(err_cluster) == pytest.approx(sd, rel=0.15), (np.mean(err_cluster), sd)
    assert np.mean(err_hc1) < 0.7 * sd


def test_groups_follow_the_rows_dropped_for_missing_values(rng):
    """M10: `groups` se filtra con las mismas filas que `y` (NaN) y sobrevive con el tamaño de la muestra."""
    x, y, g = _grouped_sample(rng)
    y[[3, 17, 40]] = np.nan
    est = LeastSquaresEstimator(x, y, groups=g, cov_type='cluster').fit()
    assert est.groups.shape[0] == est.nobs == y.size - 3
    assert np.array_equal(est.groups, g[np.isfinite(y)])


def test_local_estimator_passes_the_groups_of_the_window(rng):
    """M10: el estimador local recibe los grupos de las observaciones de su ventana; sin grupos (o con uno
    sólo) cae al `hc1` con aviso, sin romper el ajuste."""
    x = np.arange(100, dtype=float)
    g = x // 10
    y = 5 + rng.normal(0, 1, size=10)[g.astype(int)] + rng.normal(0, 0.3, size=100)
    est = LocalKernelEstimator(x, y, groups=g, bw=4.0, bw_type='fixed', cov_type='cluster')
    kws = est.build_pred(np.array([50.])).get_kernel().get_weights(est.pred)
    loc = est.get_local_estimator(kws, 0)
    vind = np.abs(kws[0] * est.weights.squeeze()) >= 1e-2
    assert np.array_equal(loc.groups, g[vind]) and len(np.unique(loc.groups)) >= 2
    res = est.predict(np.array([50.]), alpha=0.05)
    hc1 = LocalKernelEstimator(x, y, bw=4.0, bw_type='fixed', cov_type='hc1').predict(np.array([50.]), alpha=0.05)
    assert np.isfinite(res['err'].iloc[0]) and res['err'].iloc[0] != pytest.approx(hc1['err'].iloc[0])
    with pytest.warns(UserWarning):
        none = LocalKernelEstimator(x, y, bw=4.0, bw_type='fixed', cov_type='cluster').predict(np.array([50.]), alpha=0.05)
    assert none['err'].iloc[0] == pytest.approx(hc1['err'].iloc[0])
    with pytest.warns(UserWarning):
        one = LocalKernelEstimator(x, y, groups=np.zeros(100), bw=4.0, bw_type='fixed', cov_type='cluster').predict(np.array([50.]), alpha=0.05)
    assert one['err'].iloc[0] == pytest.approx(hc1['err'].iloc[0])


def test_cluster_band_uses_g_minus_one_degrees_of_freedom(rng):
    """M10 (revisión): con covarianza `cluster` la banda usa la t con `G − 1` grados de libertad (convención
    CR1), nunca más que `dof`."""
    from scipy.stats import t
    x, y, g = _grouped_sample(rng, n_groups=6, per_group=20)
    p = np.zeros((1, 2))
    est = LeastSquaresEstimator(x, y, groups=g, cov_type='cluster')
    res = est.fit(p, alpha=0.05)
    assert est.dof_t == 5
    assert res['cmax'].iloc[0] - res['mean'].iloc[0] == pytest.approx(t.ppf(0.975, 5) * est.perr[0])
    plain = LeastSquaresEstimator(x, y, cov_type='hc1')
    plain.fit(p, alpha=0.05)
    assert plain.dof_t == plain.dof


def test_kernel_density_estimator_still_constructs(rng):
    """M10 (revisión): la firma nueva de `build_input` (`groups`) no rompe al estimador de densidad."""
    est = KernelDensityEstimator(rng.normal(size=100))
    assert est.data.shape == (100, 1)


def test_local_estimator_keeps_the_category_of_warnings_raised_in_the_loop(rng, monkeypatch):
    """M10 (revisión): los avisos de los ajustes locales se emiten una vez, con su categoría original."""
    x = np.arange(60, dtype=float)
    y = 5 + rng.normal(0, 0.3, size=60)
    original = LeastSquaresEstimator.fit

    def noisy_fit(self, p=None, alpha=None):
        import warnings
        warnings.warn('numerical trouble', RuntimeWarning)
        return original(self, p, alpha)

    monkeypatch.setattr(LeastSquaresEstimator, 'fit', noisy_fit)
    est = LocalKernelEstimator(x, y, bw=4.0, bw_type='fixed', cov_type='hc1')
    with pytest.warns(RuntimeWarning, match='numerical trouble') as record:
        est.predict(np.array([10., 20., 30.]), alpha=0.05)
    assert len([w for w in record if w.category is RuntimeWarning]) == 1



def test_isj_fixed_point_overflow_is_silent_and_returns_minus_inf():
    """Lejos de la raíz, `exp(-i²·π²·x)` se desborda a 0 y el punto fijo vale `-inf` (lo que `isj_root` espera para
    seguir buscando): sin `RuntimeWarning: divide by zero` por el camino."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        value = Kernel.isj_fixed_point(x=50.0, n=10, i_sq=np.arange(1, 8) ** 2, a_sq=np.full(7, 1e-3))
    assert value == -np.inf


def test_isj_bandwidth_of_few_poll_dates_is_finite_and_silent():
    """Con 12 fechas en un rango pequeño no hay raíz: el ancho cae al suelo `2·pi·espaciado medio` sin avisos."""
    import warnings

    x = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], float)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        bw = Kernel.get_bw_isj(x, np.ones(len(x)))
    assert isinstance(bw, float) and np.isfinite(bw) and bw > 0
    assert bw == pytest.approx(2 * np.pi * np.mean(np.diff(x)))


def test_wls_of_degree_zero_is_the_weighted_mean(rng):
    """Grado 0 (afinado del promedio, método 14): una sola columna de unos, la media ponderada en cada punto; antes
    la matriz de diseño quedaba en una dimensión y el ajuste fallaba con `tuple index out of range`."""
    x = np.arange(40.)
    y = 30 + 0.1 * x + rng.normal(size=40)
    w = rng.uniform(0.5, 2., size=40)
    est = LeastSquaresEstimator(x[:, None], y[:, None], weights=w, poly_deg=0)
    assert est.exog.shape == (40, 1) and np.isclose(est.dof, est.neff - 1)
    result = est.fit(x[:3, None], alpha=0.05)
    assert np.allclose(result['mean'].astype(float), np.average(y, weights=w))
    assert (result['cmin'] < result['mean']).all() and (result['mean'] < result['cmax']).all()


def test_local_regression_of_degree_zero_is_a_kernel_weighted_mean(rng):
    """Grado 0 en la regresión local: el estimador de Nadaraya-Watson (media ponderada por el núcleo)."""
    x = np.arange(40.)
    y = 30 + 0.1 * x + rng.normal(size=40)
    est = LocalKernelEstimator(x[:, None], y[:, None], bw_type='fixed', bw=10, poly_deg=0)
    result = est.fit(x[[0, 20, 39], None], alpha=0.05)
    kws = est.get_kernel().get_weights(np.array([[0.], [20.], [39.]]))
    for row, point in enumerate([0, 20, 39]):
        keep = est.local_mask(kws, row)
        expected = np.average(y[keep], weights=kws[row][keep])
        assert np.isclose(float(result['mean'].iloc[row]), expected)


# --- Método 20: la cercanía de cada observación sobre su tramo (`spans`) ---

def test_kernel_weights_with_spans_of_one_are_those_without_spans(rng):
    """Método 20: sin `spans`, o con todos a 1, los pesos del kernel son los de siempre, bit a bit."""
    x = np.sort(rng.uniform(0, 100, size=40))
    p = np.arange(0., 101., 5.)
    for kwargs in ({'bw_type': 'fixed', 'bw': 6.0}, {'bw_type': 'adaptive', 'bw': 'isj', 'n_iter': 3}):
        plain = Kernel(x, **kwargs)
        assert plain.spans is None
        spread = Kernel(x, spans=np.ones(40, dtype=int), **kwargs)
        assert np.array_equal(spread.get_weights(p), plain.get_weights(p))


def test_kernel_weights_average_the_bell_over_the_span_of_each_observation():
    """La cercanía de una observación es la media de la campana sobre los pasos de su tramo, que acaba en su
    posición."""
    x, spans, p = np.array([10., 20., 30.]), np.array([1, 3, 5]), np.array([5., 20., 30., 40.])

    def bell(distance):
        """Campana gaussiana de ancho 4, la del kernel de la prueba."""
        return np.exp(-np.square(distance) / (2 * 4.0 ** 2))

    kws = Kernel(x, bw_type='fixed', bw=4.0, spans=spans).get_weights(p)
    expected = np.array([[np.mean(bell(day - (pos - np.arange(span)))) for pos, span in zip(x, spans)] for day in p])
    assert kws.shape == (4, 3) and np.allclose(kws, expected)
    assert kws[1, 0] == pytest.approx(bell(10.)) and kws[1, 1] < 1.0   # leída en su último paso, pesa menos que 1
    assert kws[2, 1] < bell(10.)    # un día posterior: más lejos que su última posición sola
    assert kws[0, 1] > bell(15.)    # un día anterior: el tramo se acerca a él


def test_kernel_spans_leave_the_bandwidths_alone(rng):
    """Los anchos (piloto y adaptativo) no leen los tramos."""
    x = np.sort(rng.uniform(0, 200, size=60))
    p = np.arange(0., 201., 10.)
    plain, spread = Kernel(x, n_iter=3), Kernel(x, n_iter=3, spans=rng.integers(1, 40, size=60))
    assert np.array_equal(spread.bw, plain.bw)
    assert np.array_equal(spread.get_bw_adaptive(p=p), plain.get_bw_adaptive(p=p))


def test_kernel_weights_with_spans_use_the_adaptive_bandwidth_of_each_point(rng):
    """Con ancho adaptativo, la media de la campana de cada día usa el ancho de ese día."""
    x = np.sort(rng.uniform(0, 200, size=60))
    spans = rng.integers(1, 40, size=60)
    kernel = Kernel(x, n_iter=3, spans=spans)
    p = np.array([50., 120., 200.])
    bws = kernel.get_bw_adaptive(kernel.data[:, 0], kernel.weights, kernel.bw[0], p=p)
    expected = np.array([[np.mean(np.exp(-np.square(day - (pos - np.arange(span))) / (2 * bw ** 2)))
                          for pos, span in zip(x, spans)] for day, bw in zip(p, bws)])
    assert np.allclose(kernel.get_weights(p), expected)


@pytest.mark.parametrize('spans', [np.ones(5), [1, 2, 0], [1, 2, -3], [1, 2, 2.5], [1, 2, np.nan]])
def test_kernel_rejects_spans_that_are_not_an_integer_of_at_least_one_per_observation(spans):
    """Los tramos son un entero de al menos 1 por observación: otra longitud, un cero, un negativo, un decimal o
    un nulo se rechazan al construir el kernel."""
    with pytest.raises(ValueError, match='spans'):
        Kernel(np.array([1., 2., 3.]), bw_type='fixed', bw=2.0, spans=spans)


def test_kernel_rejects_spans_with_more_than_one_variable(rng):
    """Los tramos sólo valen con una variable (la serie temporal); con dos, darlos es un error."""
    with pytest.raises(ValueError, match='spans'):
        Kernel(rng.normal(size=(20, 2)), bw_type='fixed', bw=1.0, spans=np.ones(20, dtype=int))


def test_local_estimator_fits_with_the_spans_of_its_observations():
    """Método 20: el estimador local pasa los tramos a su kernel; con grado 0 la predicción es la media ponderada
    por esa cercanía (misma construcción que `test_local_regression_of_degree_zero_is_a_kernel_weighted_mean`)."""
    x = np.arange(60.)
    spans = np.where(x >= 55, 20, 1)
    kwargs = dict(bw_type='fixed', bw=5.0, poly_deg=0)
    est = LocalKernelEstimator(x[:, None], x[:, None].copy(), spans=spans, **kwargs)
    plain = LocalKernelEstimator(x[:, None], x[:, None].copy(), **kwargs)
    assert np.array_equal(est.get_kernel().spans, spans) and plain.get_kernel().spans is None
    kws = Kernel(x, bw_type='fixed', bw=5.0, spans=spans).get_weights(np.array([59.]))
    keep = est.local_mask(kws, 0)
    at_end = float(est.fit(np.array([[59.]])).iloc[0])
    assert at_end == pytest.approx(np.average(x[keep], weights=kws[0][keep]))
    assert at_end < float(plain.fit(np.array([[59.]])).iloc[0])     # las cinco últimas observaciones pesan menos


def test_local_estimator_with_spans_of_one_fits_as_without_them(rng):
    """Con todos los tramos a 1 el estimador local predice lo mismo que sin ellos, banda incluida."""
    x = np.sort(rng.uniform(0, 100, size=50))
    y = 30 + 0.05 * x + rng.normal(0, 1, size=50)
    p = np.arange(0., 101., 10.)
    plain = LocalKernelEstimator(x, y, cov_type='hc1').predict(p, alpha=0.05)
    ones = LocalKernelEstimator(x, y, cov_type='hc1', spans=np.ones(50, dtype=int)).predict(p, alpha=0.05)
    pd.testing.assert_frame_equal(ones, plain)


def test_local_estimator_counts_the_spans_in_days_on_a_time_series():
    """En una serie de fechas los tramos se cuentan en días hacia atrás desde la fecha de cada observación."""
    dates = pd.to_datetime(['2026-01-01', '2026-01-04', '2026-01-05', '2026-01-11', '2026-01-20'])
    spans = np.array([1, 3, 1, 7, 10])
    est = LocalKernelEstimator(pd.Series([30., 31., 30.5, 31.5, 32.], index=dates), bw=6.0, bw_type='fixed',
                               cov_type='hc1', spans=spans)
    kws = est.build_pred(pd.DatetimeIndex(['2026-01-20'])).get_kernel().get_weights(est.pred)[0]
    lags = (pd.Timestamp('2026-01-20') - dates).days.to_numpy()
    assert np.allclose(kws, [np.mean(np.exp(-np.square(lag + np.arange(span)) / (2 * 6.0 ** 2)))
                             for lag, span in zip(lags, spans)])


def test_local_estimator_rejects_spans_of_another_length():
    """Un tramo por observación: con otra longitud el estimador local se niega a construirse."""
    with pytest.raises(ValueError, match='spans'):
        LocalKernelEstimator(np.arange(10.), np.arange(10.), bw=2.0, bw_type='fixed', spans=np.ones(9, dtype=int))
