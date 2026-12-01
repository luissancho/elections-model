# Average: the closeness of each poll is measured over its field days (method 20) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In the average of a day, the kernel weight of a poll becomes the mean of the bell of that day over the days of its fieldwork, so the last delivery of a tracking that accumulates interviews for weeks stops weighing as if all of them were of its last day.

**Architecture:** `Kernel.get_weights` learns to average the bell over a span of unit steps per observation (`spans`); `LocalKernelEstimator` carries the spans to its kernel; the `Forecaster` computes them from `start_date`/`end_date` behind a switch of `reg_params` (`field_days`) and builds its estimator in one place. The position of each poll, the bandwidths and every other user of the estimator stay as they are. Phase 1 ships the rule switched off and validates it with the backtest; phase 2 switches it on by default, removes the `ivr` discount (Luis, 2026-12-01; the plan first said «recomputes») and rewrites the public texts.

**Tech Stack:** Python 3.11 (numpy, pandas), Jinja2 templates of `web/templates`, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-promedio-cercania-dias-de-campo-design.md` (approved by Luis on 2026-11-30). Read it first: its tables are the figures the live check of Task 5 compares against.

## Global Constraints

- **Never commit, push, deploy, publish or write to the database.** Luis commits. The work stays in the working tree of `dev`, on top of the 33 uncommitted files of 2026-11-30 (the `ivr` discount, the overlapped deliveries in the house effects, their web layer), which touch several of the same files: edit, never revert or reformat what is there. Each task ends with a report of the files it touched instead of a commit.
- Luis works and launches jobs in this same tree: before touching a shared file look at `git status` and at the running jobs (`ps aux | grep -E "job.py|run_backtest"`). Never write to `backtest/results` (his jobs do); comparison tables go to `backtest/results_field_off` and `backtest/results_field_on` (git-ignored).
- Code inside `mtpy`; no loose scripts in the repository (throwaway scripts live outside it and are read-only against the database). PEP8, lines ≤ 120, a numpydoc docstring on every function, identifiers and comments in English; Spanish only in public texts and in the docstrings of the tests, as the neighbouring tests do.
- TDD: every test is written first and seen to fail for the expected reason before the code.
- Not touched: `mtpy/lib/computer.py` (its bias regression and the `Forecaster`s it builds), the ratings, `mtpy/core/utils/dataviz.py`, `mtpy/core/utils/dates.py`, the overlap rule and `wspan`, the sample cap (`ol_max`), the bandwidth selection, the charts of the web and the published runs.
- The position of a poll in the local line stays its last field day (`date == end_date`); only its kernel weight changes. The bandwidths (ISJ pilot, adaptive bandwidth of each day) are computed exactly as today and never read the field days.
- Public texts: «sólo» with its accent, «encuestadora» or «casa», never «empresa»; first person plural; the pages pass `assert_public_wording`. The Spanish copy given in Tasks 7 and 8 is the starting text, verbatim; it is mine and Luis corrects it afterwards.
- Tests never touch the network or a database. Run them with `python -m pytest` from the repository root. Baseline of the full suite on 2026-11-30: 2926 passed, 81 skipped, 1 failed (`tests/test_pages.py::test_shy_page_structure_and_wording`, date-dependent, already failing before this work). Any other failure is yours.
- The local `.env` points at the production database and S3: the backtest and the live check only read. A run that stays silent for minutes may be a dropped connection: check its log before waiting on it.

## Review Focus

- A prediction day before or inside the fieldwork of a poll (the historical series uses a two-sided bell): the mean runs over the field days wherever they fall, so an earlier day sees the poll closer than its last day alone would. (Task 1, `test_kernel_weights_average_the_bell_over_the_span_of_each_observation`.)
- A poll without a valid start of fieldwork (null, after its end, or a series without the columns, as the synthetic ones of the tests): it counts as one day, never as an error or a zero. (Task 3, `test_field_days_counts_the_days_of_the_fieldwork_and_one_without_valid_dates`.)
- A party some polls do not publish: the spans must be those of the polls that enter that fit, row by row, not of the whole series. (Task 3, `test_field_days_follow_the_polls_of_each_fit`.)
- A very long fieldwork far from the day read (144 days exist in the database): its closeness falls under the 0.01 cut and the poll leaves the local line; the fit and the window of `weights_at` must survive it. (Task 3, `test_a_poll_with_a_very_long_fieldwork_leaves_the_fit_without_breaking_it`.)
- A hand-written configuration with `"field_days": "true"` or `1`: refused before running, never read as on. (Task 3, `test_field_days_is_off_by_default_and_must_be_a_boolean`; Task 4, `test_backtest_rejects_a_field_days_that_is_not_a_boolean`.)

Known and out of scope: a series whose usable polls are all exactly seven days apart is read by the estimator in weeks and its daily fit fails today (`Estimator.build_input` infers the frequency). The spans are in the unit of the variable, days in every real series; do not fix the inference here, report it.

## File Structure

| File | Responsibility |
|---|---|
| `mtpy/core/utils/stat.py` | `Kernel(spans=)`: kernel weights averaged over the span of each observation; `LocalKernelEstimator(spans=)` carries them to its kernel |
| `mtpy/lib/forecaster.py` | switch `reg_params['field_days']`; `Forecaster.field_days` (days of fieldwork of each poll); `Forecaster._estimator` (the one place the estimator of the average is built), used by `_fit_column` and `weights_at` |
| `mtpy/jobs/Backtest.py` | `CONFIG_PARAMS['reg_params']` knows `field_days`; `_config` refuses a non-boolean |
| `mtpy/lib/mtypes.py` | `MTYPE_WEIGHTS` emptied: no type is discounted (phase 2; Luis, 2026-12-01) |
| `web/templates/metodo_promedio.html`, `web/templates/sondeo.html` | public texts of the closeness and of the discount (phase 2) |
| `docs/analisis-2026-09/metodo-20-campo.md` (new), `docs/web/contrato.md`, `deploy/README.md`, `backtest/README.md` | the method, the meaning of `weight_kernel`, the option |
| `tests/test_stat.py`, `tests/test_forecaster_unit.py`, `tests/test_jobs_backtest.py`, `tests/test_mtypes.py`, `tests/test_pages.py`, `tests/test_pages_ejemplo.py` | the tests of each task |

---

# Phase 1 — the rule, switched off, and its validation

### Task 1: `Kernel` averages the bell over the span of each observation

**Files:**
- Modify: `mtpy/core/utils/stat.py` (`Kernel.__init__`, `Kernel.get_weights`)
- Test: `tests/test_stat.py`

**Interfaces:**
- Produces: `Kernel(data, weights=None, kernel='gaussian', bw_type='adaptive', bw='isj', n_iter=1, min_delta=None, bw_cap=None, spans=None, verbose=0)`; attribute `Kernel.spans` (`None` or an int array, one per observation). `spans[i]` is the number of consecutive unit steps the observation covers, ending at its position: `x_i, x_i − 1, …, x_i − (spans[i] − 1)`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_stat.py`)

```python
def test_kernel_weights_with_spans_of_one_are_those_without_spans(rng):
    """Método 20: sin `spans`, o con todos a 1, los pesos del kernel son los de siempre, bit a bit."""
    x = np.sort(rng.uniform(0, 100, size=40))
    p = np.arange(0., 101., 5.)
    for kwargs in ({'bw_type': 'fixed', 'bw': 6.0}, {'bw_type': 'adaptive', 'bw': 'isj', 'n_iter': 3}):
        plain = Kernel(x, **kwargs)
        assert plain.spans is None
        assert np.array_equal(Kernel(x, spans=np.ones(40, dtype=int), **kwargs).get_weights(p), plain.get_weights(p))


def test_kernel_weights_average_the_bell_over_the_span_of_each_observation():
    """La cercanía de una observación es la media de la campana sobre los pasos de su tramo, que acaba en su posición."""
    x, spans, p = np.array([10., 20., 30.]), np.array([1, 3, 5]), np.array([5., 20., 30., 40.])

    def bell(distance):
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
    with pytest.raises(ValueError, match='spans'):
        Kernel(np.array([1., 2., 3.]), bw_type='fixed', bw=2.0, spans=spans)


def test_kernel_rejects_spans_with_more_than_one_variable(rng):
    with pytest.raises(ValueError, match='spans'):
        Kernel(rng.normal(size=(20, 2)), bw_type='fixed', bw=1.0, spans=np.ones(20, dtype=int))
```

- [ ] **Step 2: Run them and see them fail**

Run: `python -m pytest tests/test_stat.py -k "spans" -q`
Expected: every test fails with `TypeError: Kernel.__init__() got an unexpected keyword argument 'spans'` (the first one with `AttributeError: 'Kernel' object has no attribute 'spans'`).

- [ ] **Step 3: Implement `spans` in `Kernel`**

`__init__` takes `spans: Optional[np.ndarray] = None` between `bw_cap` and `verbose` (every caller uses keywords: check with `grep -rn "Kernel(" mtpy`). After `self.nobs, self.kvar` are known it stores `self.spans`: `None`, or the values as an int array of shape `(nobs,)`; it raises `ValueError('Param `spans` must have one integer of at least 1 per observation.')` on another length or on a value that is not finite, integer-valued and ≥ 1 (integer-valued floats such as `2.0` are accepted and cast), and `ValueError('Param `spans` needs a single variable.')` when `kvar != 1`.

`get_weights`: with `self.spans` set, the column of the single variable is, for each observation, the mean over `j = 0 … spans − 1` of `kernel_fn(data − j, pred, bws)`, with the same `bws` as today (fixed, or `get_bw_adaptive` called exactly as now). Loop over the distinct span lengths, not over the observations; with every span at 1 the result must be the array of today (the `j = 0` term alone, no division that changes a bit). `get_bw_fixed`, `get_bw_isj`, `get_bw_adaptive` and the rest are not touched. Document the parameter in a class docstring (the class has none: add one line for the class and the parameter).

- [ ] **Step 4: Run the tests of the module**

Run: `python -m pytest tests/test_stat.py tests/test_stat_unit.py -q`
Expected: all pass.

- [ ] **Step 5: Report** the files touched (`mtpy/core/utils/stat.py`, `tests/test_stat.py`). No commit.

### Task 2: `LocalKernelEstimator` carries the spans to its kernel

**Files:**
- Modify: `mtpy/core/utils/stat.py` (`LocalKernelEstimator.__init__`, `get_kernel`)
- Test: `tests/test_stat.py`

**Interfaces:**
- Consumes: `Kernel(spans=)` of Task 1.
- Produces: `LocalKernelEstimator(x, y=None, weights=None, groups=None, kernel=…, bw_type=…, bw=…, bw_kwargs=None, bw_cap=None, poly_deg=1, cov_type='hac', cov_kwargs=None, spans=None, verbose=0)`; attribute `spans`. On a time series the spans count steps of the unit of the variable (days in a daily series).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_stat.py`)

```python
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
    x = np.sort(rng.uniform(0, 100, size=50))
    y = 30 + 0.05 * x + rng.normal(0, 1, size=50)
    p = np.arange(0., 101., 10.)
    plain = LocalKernelEstimator(x, y, cov_type='hc1').predict(p, alpha=0.05)
    ones = LocalKernelEstimator(x, y, cov_type='hc1', spans=np.ones(50, dtype=int)).predict(p, alpha=0.05)
    pd.testing.assert_frame_equal(ones, plain)


def test_local_estimator_counts_the_spans_in_days_on_a_time_series():
    dates = pd.to_datetime(['2026-01-01', '2026-01-04', '2026-01-05', '2026-01-11', '2026-01-20'])
    spans = np.array([1, 3, 1, 7, 10])
    est = LocalKernelEstimator(pd.Series([30., 31., 30.5, 31.5, 32.], index=dates), bw=6.0, bw_type='fixed',
                               cov_type='hc1', spans=spans)
    kws = est.build_pred(pd.DatetimeIndex(['2026-01-20'])).get_kernel().get_weights(est.pred)[0]
    lags = (pd.Timestamp('2026-01-20') - dates).days.to_numpy()
    assert np.allclose(kws, [np.mean(np.exp(-np.square(lag + np.arange(span)) / (2 * 6.0 ** 2)))
                             for lag, span in zip(lags, spans)])


def test_local_estimator_rejects_spans_of_another_length():
    with pytest.raises(ValueError, match='spans'):
        LocalKernelEstimator(np.arange(10.), np.arange(10.), bw=2.0, bw_type='fixed', spans=np.ones(9, dtype=int))
```

- [ ] **Step 2: Run them and see them fail**

Run: `python -m pytest tests/test_stat.py -k "local_estimator and spans" -q`
Expected: 4 failed, `TypeError: … unexpected keyword argument 'spans'`.

- [ ] **Step 3: Implement**

`LocalKernelEstimator.__init__` takes `spans` between `cov_kwargs` and `verbose` (no positional caller reaches that far), keeps it in `self.spans` after `super().__init__` and, as `build_input` does with `groups`, raises `ValueError('Param `spans` must have one value per observation.')` when its length is not `nobs` (the kernel checks the values when it is built). `get_kernel` passes `spans=self.spans`. Do not touch `Estimator.build_input` (the density estimator overrides it) nor `KernelDensityEstimator`. The docstring of the class gains the parameter: one value per observation, the steps (days in a daily series) its fieldwork covers, ending at its position; `None`, every observation at its position.

- [ ] **Step 4: Run the tests of the module**

Run: `python -m pytest tests/test_stat.py tests/test_stat_unit.py -q`
Expected: all pass.

- [ ] **Step 5: Report** the files touched. No commit.

### Task 3: the `Forecaster` measures the closeness over the field days, behind a switch that is off

**Files:**
- Modify: `mtpy/lib/forecaster.py` (`set_reg_params`, `_fit_column`, `weights_at`; new `field_days`, `_estimator`; docstring of `reg_params` in `__init__`)
- Modify: `mtpy/jobs/Backtest.py` (`CONFIG_PARAMS['reg_params']`)
- Test: `tests/test_forecaster_unit.py`

**Interfaces:**
- Consumes: `LocalKernelEstimator(spans=)` of Task 2.
- Produces:
  - `Forecaster.set_reg_params(reg_params)` returns one more key, `'field_days'` (`bool`, **`False`** in this phase).
  - `Forecaster.field_days(polls: pd.DataFrame) -> np.ndarray` (static): for each row, `end_date − start_date` in days plus one; 1 when a date is missing or not a date, when the start is after the end, or when the frame lacks the columns. Int array, one per row.
  - `Forecaster._estimator(self, values: pd.Series, polls: pd.DataFrame) -> LocalKernelEstimator`: the estimator of the average for the usable polls `polls` (rows of `fc_series`: `weight`, `pollster_id` and, when they exist, `start_date` and `end_date`) and their values (same index).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_forecaster_unit.py`, under a comment line `# --- Método 20: la cercanía de cada sondeo sobre sus días de campo (`field_days`) ---`)

```python
def _field_forecaster(field_days, long_days=30):
    """`_synthetic_forecaster` con fechas de campo: un día en todos los sondeos menos los de la casa 4, `long_days`."""
    fc, _, _ = _synthetic_forecaster()
    series = fc.series_raw.copy()
    dates = series.index.get_level_values('date')
    length = np.where(series.index.get_level_values('pollster_id') == 4, long_days, 1)
    series['end_date'] = dates
    series['start_date'] = dates - pd.to_timedelta(length - 1, unit='D')
    fc.reg_params = Forecaster.set_reg_params(fc, {'field_days': field_days})
    fc.series_raw = None
    fc._set_series(series)
    return fc


def test_field_days_is_off_by_default_and_must_be_a_boolean():
    """Fase 1 del método 20: el interruptor nace apagado; quien da otros `reg_params` sin nombrarlo lo conserva."""
    bare = Forecaster.__new__(Forecaster)
    assert Forecaster.set_reg_params(bare, None)['field_days'] is False
    assert Forecaster.set_reg_params(bare, {'bw_cap': 1.5})['field_days'] is False
    assert Forecaster.set_reg_params(bare, {'field_days': True})['field_days'] is True
    for bad in (1, 0, 'true', None, 1.0):
        with pytest.raises(ValueError, match='field_days'):
            Forecaster.set_reg_params(bare, {'field_days': bad})


def test_field_days_counts_the_days_of_the_fieldwork_and_one_without_valid_dates():
    polls = pd.DataFrame({
        'start_date': pd.to_datetime(['2026-11-01', '2026-11-01', None, '2026-11-09', '2026-09-01']),
        'end_date': pd.to_datetime(['2026-11-01', '2026-11-05', '2026-11-05', '2026-11-05', '2026-11-23'])})
    days = Forecaster.field_days(polls)
    assert days.tolist() == [1, 5, 1, 1, 84] and days.dtype.kind == 'i'
    assert Forecaster.field_days(polls.astype(str)).tolist() == [1, 5, 1, 1, 84]          # fechas como texto
    assert Forecaster.field_days(polls.drop(columns='start_date')).tolist() == [1] * 5    # una serie sin la columna


def test_the_average_ignores_the_fieldwork_while_field_days_is_off():
    fc, _, _ = _synthetic_forecaster()
    pd.testing.assert_series_equal(_field_forecaster(False).fit('PP'), fc.fit('PP'))


def test_field_days_with_fieldworks_of_one_day_is_the_average_without_it():
    pd.testing.assert_series_equal(_field_forecaster(True, long_days=1).fit('PP'),
                                   _field_forecaster(False, long_days=1).fit('PP'))


def test_field_days_lowers_the_closeness_of_the_polls_with_a_long_fieldwork_and_of_no_other():
    on, off = _field_forecaster(True), _field_forecaster(False)
    last = on.fc_series.index[on.fc_series['pollster_id'] == 4].max()
    w_on, w_off = on.weights_at('PP', date=last), off.weights_at('PP', date=last)
    assert w_on['stats']['bandwidth'] == pytest.approx(w_off['stats']['bandwidth'])      # el ancho no lee el campo
    p_on, p_off = w_on['polls'], w_off['polls']
    long_on, long_off = p_on[p_on['pollster_id'] == 4], p_off[p_off['pollster_id'] == 4]
    assert long_off.loc[last, 'weight_kernel'] == pytest.approx(1.0) and long_on.loc[last, 'weight_kernel'] < 1.0
    assert (long_on['weight_kernel'] < long_off['weight_kernel'].reindex(long_on.index)).all()
    short = p_on[p_on['pollster_id'] != 4]
    assert np.allclose(short['weight_kernel'], p_off['weight_kernel'].reindex(short.index))
    assert on.fit('PP').loc[last] != pytest.approx(off.fit('PP').loc[last])


def test_weights_at_closeness_is_the_mean_of_the_bell_of_the_day_over_the_field_days():
    """El invariante de la parte `weights`: `weight_kernel` es la media de la campana publicada (`kernel`, con el
    ancho de `stats`) sobre los días de campo del sondeo; la campana y el ancho son los del día, como siempre."""
    fc = _field_forecaster(True)
    last = fc.fc_series.index.max()
    out = fc.weights_at('PP', date=last)
    polls, bell, bw = out['polls'], out['kernel'], out['stats']['bandwidth']
    starts = fc.fc_series.loc[polls.index, 'start_date']
    assert (starts.to_numpy() < polls.index.to_numpy()).any()
    for (day, row), start in zip(polls.iterrows(), starts):
        lags = (last - pd.date_range(start, day)).days.to_numpy()
        assert row['weight_kernel'] == pytest.approx(np.mean(np.exp(-np.square(lags) / (2 * bw ** 2))))
        if start >= bell.index[0]:
            assert row['weight_kernel'] == pytest.approx(bell.loc[start:day].mean())
    assert bell.loc[last] == pytest.approx(1.0)
    assert np.allclose(polls['weight'], polls['weight_kernel'] * polls['weight_over'] * polls['weight_sample']
                       * polls['weight_rating'])


def test_field_days_follow_the_polls_of_each_fit():
    """Un partido que una casa no publica: los días de campo son los de los sondeos que entran en ese ajuste."""
    fc = _field_forecaster(True)
    fc.series.loc[fc.series.index.get_level_values('pollster_id') == 3, 'PSOE'] = np.nan
    df = fc.fc_series[fc.fc_series['PSOE'].notnull()]
    px = fc.fc_index[(fc.fc_index >= df.index.min()) & (fc.fc_index <= df.index.max())]
    params = {k: v for k, v in fc.reg_params.items() if k != 'field_days'}
    direct = LocalKernelEstimator(df['PSOE'], weights=df.weight.values, groups=df['pollster_id'].to_numpy(),
                                  spans=Forecaster.field_days(df), **params).fit(px)
    assert np.allclose(fc.fit('PSOE').reindex(px), direct.reindex(px), equal_nan=True)


def test_a_poll_with_a_very_long_fieldwork_leaves_the_fit_without_breaking_it():
    fc = _field_forecaster(True, long_days=150)
    out = fc.weights_at('PP', date=fc.fc_series.index.max())
    assert np.isfinite(out['stats']['mean']) and out['line'].index[0] <= out['polls'].index[0]
    assert np.isfinite(fc.fit('PP').dropna()).all()


def test_the_house_effects_are_fitted_with_field_days_on():
    effects = _field_forecaster(True).fit_house_effects().xs('PP', level='name')
    assert np.isfinite(effects['effect']).all()
```

Also change the existing `test_bw_cap_defaults_to_none_and_reaches_the_kernel_of_the_average`: it expands the parameters of the `Forecaster` straight into the estimator, which the new key forbids. Its last three lines become:

```python
    x = pd.Series(np.linspace(30., 32., 40), index=pd.date_range('2026-01-01', periods=40, freq='3D'))
    fc.reg_params = params
    polls = pd.DataFrame({'weight': 1.0, 'pollster_id': np.arange(40) % 4}, index=x.index)
    assert fc._estimator(x, polls).get_kernel().bw_cap == 1.5
```

- [ ] **Step 2: Run them and see them fail**

Run: `python -m pytest tests/test_forecaster_unit.py -k "field or fieldwork or bw_cap_defaults" -q`
Expected: all fail (`KeyError: 'field_days'`, `AttributeError: … 'field_days'` / `'_estimator'`, or `TypeError: … unexpected keyword argument 'field_days'`).

- [ ] **Step 3: Implement in `mtpy/lib/forecaster.py`**

- `set_reg_params`: one more key, `'field_days'`, read with `reg_params.get('field_days', False)`; a value that is not a `bool` raises `ValueError('reg_params: `field_days` must be a boolean (got {!r}).')`. Comment on the key: the closeness of each poll is the mean of the bell of the day over the days of its fieldwork instead of its height on the last one (method 20). The docstrings of `set_reg_params` and of `reg_params` in `__init__` say that the key is read by the `Forecaster` and is not a parameter of the estimator.
- `field_days` (static) and `_estimator` as in **Interfaces**. `_estimator` builds `LocalKernelEstimator(values, weights=polls.weight.values, groups=…, spans=…, **rest)` where `groups` is `polls['pollster_id']` when `cov_type` is `'cluster'` (as today), `spans` is `self.field_days(polls)` when `self.reg_params['field_days']` and `None` otherwise, and `rest` is `self.reg_params` without `'field_days'`.
- `_fit_column` and `weights_at` build their estimator with `self._estimator(y, df)` / `self._estimator(df[name], df)` and nothing else changes in them: `kws`, `local_mask`, the window, `line`, the bell `kernel` and `stats['bandwidth']` are computed as today. The docstring of `weights_at` says what `weight_kernel` is with the switch on (the mean of the bell `kernel` over the field days of the poll) and that `kernel` and `bandwidth` do not depend on it.

In `mtpy/jobs/Backtest.py`, add `'field_days'` to `CONFIG_PARAMS['reg_params']` (the existing `test_backtest_config_inner_keys_are_those_of_the_forecaster_setters` ties the two).

- [ ] **Step 4: Run the tests of the model and of its callers**

Run: `python -m pytest tests/test_forecaster_unit.py tests/test_jobs_backtest.py tests/test_backtest_unit.py tests/test_tuning_unit.py tests/test_simulator_unit.py tests/test_publish_unit.py -q`
Expected: all pass (the fits with the switch off are those of before: no pinned figure moves).

- [ ] **Step 5: Report** the files touched. No commit.

### Task 4: the backtest configuration takes the switch and refuses a non-boolean

**Files:**
- Modify: `mtpy/jobs/Backtest.py` (`_config` and its docstring; the docstring of `run` where it lists the keys of `reg_params`)
- Modify: `backtest/README.md` (section of `--config`, around line 183)
- Test: `tests/test_jobs_backtest.py`

**Interfaces:**
- Consumes: `CONFIG_PARAMS['reg_params']` with `'field_days'` (Task 3).
- Produces: a configuration `{"reg_params": {"field_days": true}, …}` passes `Backtest._config`; any other type of value raises `ValueError('backtest: config reg_params field_days must be a boolean (got {!r})')`.

- [ ] **Step 1: Write the failing tests** (in `tests/test_jobs_backtest.py`, next to `test_backtest_rejects_a_bad_config_before_running`, with the helpers that module already has: `tuned_config`, `FakeRunner`, `stats`, `module`)

```python
def test_backtest_config_accepts_field_days_on_and_off():
    """Método 20: la configuración del promedio puede encender o apagar la cercanía por días de campo."""
    for value in (True, False):
        config = tuned_config(reg_params={'field_days': value})
        assert module.Backtest._config(config)['reg_params'] == {'field_days': value}


@pytest.mark.parametrize('bad', ['true', 1, 0, None, 1.0])
def test_backtest_rejects_a_field_days_that_is_not_a_boolean(fresh_app, patched, tmp_path, bad):
    runner = FakeRunner()
    with pytest.raises(ValueError, match='backtest: config reg_params field_days must be a boolean'):
        Backtest().run(scopes=['es'], out=str(tmp_path), config=tuned_config(reg_params={'field_days': bad}),
                       runner=runner, stats=stats)
    assert runner.calls == [] and not (tmp_path / 'run.json').exists()
```

- [ ] **Step 2: Run them and see the second fail**

Run: `python -m pytest tests/test_jobs_backtest.py -k "field_days" -q`
Expected: the five cases of the second test fail with `DID NOT RAISE` (or with the `Forecaster`'s own message, later than it should); the first passes already thanks to Task 3 — say so in the report instead of forcing a failure.

- [ ] **Step 3: Implement** the check in `Backtest._config`, after the unknown-keys loop and beside the `bw_kwargs` check. In `backtest/README.md`, one sentence in the `--config` section: `reg_params` admits `field_days` (`true`/`false`), the closeness of each poll measured over its field days (method 20). Check the `tune` job by reading `mtpy/lib/tuning.py` (`run_cut` hands `config['reg_params']` whole to the model and `GRID` does not list the key): it needs no change; say so in the report.

- [ ] **Step 4: Run** `python -m pytest tests/test_jobs_backtest.py tests/test_jobs_tune.py tests/test_tuning_unit.py tests/test_pipelines_backtest.py -q` — all pass.

- [ ] **Step 5: Run the full suite** `python -m pytest -q` — the baseline of **Global Constraints** plus the new tests; nothing else red.

- [ ] **Step 6: Report** the files touched. No commit.

### Task 5: validation — candidate backtest, acceptance rule, live check and table of changes

No production code. It needs the database (read-only) and about an hour of backtests; run them in the background and follow their logs.

**Files:**
- Create (git-ignored, never `backtest/results`): `backtest/results_field_off/`, `backtest/results_field_on/` and the two configurations inside them, `config.json`.
- Throwaway scripts: outside the repository.

- [ ] **Step 1: Write the two configurations.** Both are `mtpy.lib.tuning.default_config()` with `reg_params` set to `{"field_days": false}` (label `field_off`, in `backtest/results_field_off/config.json`) and `{"field_days": true}` (label `field_on`, in `backtest/results_field_on/config.json`). Nothing else differs.

- [ ] **Step 2: Run the two backtests of every scope** (first check that no other backtest is running):

```bash
python backtest/run_backtest.py --scope es --config backtest/results_field_off/config.json --out backtest/results_field_off
python backtest/run_backtest.py --scope es --config backtest/results_field_on/config.json --out backtest/results_field_on
python backtest/run_backtest.py --scopes all --config backtest/results_field_off/config.json --out backtest/results_field_off
python backtest/run_backtest.py --scopes all --config backtest/results_field_on/config.json --out backtest/results_field_on
```

Expected: `metrics.csv` at the root of each folder for `es` (28 cases) and in a subfolder for each regional scope with elections to evaluate (94 cases in all on 2026-11-30); the same cases in both folders. A scope that ends `skipped` in both is fine; one that fails in one only is a finding to report.

- [ ] **Step 3: Compare.**

```bash
python backtest/compare_results.py backtest/results_field_off backtest/results_field_on --label-a apagado --label-b encendido \
  --scopes es es-an es-ar es-as es-cb es-cl es-cm es-cn es-ct es-ex es-ga es-ib es-mc es-md es-nc es-pv es-ri es-vc
```

Keep the markdown table: it goes into the method document (Task 9) and to Luis.

- [ ] **Step 4: Apply the acceptance rule** (spec, «Validación», 2). The rule passes when, in the population «generales» and in «autonómicas» separately, none of MAE of the vote, CRPS of the seats, Brier of the majorities and coverage of the 95% band is worse with the rule than without it by more than 2% (lower is better for the first three, higher for the coverage). It does not have to improve. Write the eight relative differences down.

- [ ] **Step 5: Live check of `es` on 2026-11-23** with a throwaway read-only script: rebuild the model of the published run as `tracking_weights.py` of the session did (`fitted_simulator('es', '2026-11-29', 6, 0.05, 42, 10, dict(DEFAULT_CORRECTORS), today='2026-11-23')`, with `mtpy.lib.forecaster.get_poll_series` wrapped so that pollster 16, SW Demoscopia, is typed `ivr` in memory), once as it is and once with the rule on for the whole process (wrap `Forecaster.set_reg_params` so that it returns `field_days=True`). From `weights_at('PSOE', '2026-11-23')` of each: the bandwidth, the weight and the share of the weight of the last polls of Sigma Dos, 40dB, SocioMétrica, the CIS and SW Demoscopia, and the share of the polls with more than 10 field days. Expected, from the spec's table (computed there by reweighting by hand, so small differences are normal and a large one is a finding): bandwidth 6.09 without the rule; shares 10.4 → 11.6%, 10.0 → 7.2%, 8.9 → 1.2%, 0.8 → 0.6%, 0.7 → 0.3%; more than 10 days 21.6 → 10.0%. And the average of the last day and its prolongation to election day for PP, PSOE, VOX and FA against «Prueba desechable» of the spec (31.60 → 31.62, 29.56 → 29.59, 17.61 → 17.50, 6.58 → 6.65; prolongation 31.81 → 31.85, 30.59 → 30.65, 17.06 → 16.83, 6.51 → 6.65).

- [ ] **Step 6: Table of changes by published scope**, same script: for each of the 18 published scopes, rebuild the model of its `latest` run with the arguments its `meta` records (event date, day read, correctors) and give, for every party of its headline, the average of the day read and the prolongation with the rule and without it, and their difference. In memory; nothing is published or stored. No threshold: it is what Luis looks at before publishing.

- [ ] **Step 7: Gate.** Report to Luis the comparison table, the eight differences, the live check and the table of changes.
  - The rule of Step 4 **passes**: go on with phase 2.
  - It **does not pass**: stop here. The switch stays off, phase 2 is not done, and the figures go to Luis.

---

# Phase 2 — the rule on by default (only if Task 5 passed)

### Task 6: `field_days` on by default

**Files:**
- Modify: `mtpy/lib/forecaster.py` (`set_reg_params`: default and comment)
- Test: `tests/test_forecaster_unit.py`, and whatever pinned figure the full suite shows

**Interfaces:**
- Produces: `Forecaster.set_reg_params(None)['field_days'] is True`. Every `Forecaster` that does not name the key follows: the live model, the backtest, `tuning.default_config()` and the ones the `Computer` builds.

- [ ] **Step 1: Change the test first.** In `test_field_days_is_off_by_default_and_must_be_a_boolean`: rename it to `test_field_days_is_on_by_default_and_must_be_a_boolean`, its docstring to «Método 20: activo por defecto desde su validación con el backtest (decisión de Luis del 2026-11-30); quien da otros `reg_params` sin nombrarlo lo conserva y quien lo apaga lo tiene apagado.», and its first three assertions to `is True`, `is True` and `Forecaster.set_reg_params(bare, {'field_days': False})['field_days'] is False`. In `test_the_average_ignores_the_fieldwork_while_field_days_is_off` nothing changes (`_field_forecaster(False)` names the key; the plain synthetic series has no field dates).

- [ ] **Step 2: Run it and see it fail** — `python -m pytest tests/test_forecaster_unit.py -k "field_days_is_on" -q` → fails on the first assertion.

- [ ] **Step 3: Flip the default** to `True` in `set_reg_params` and say in its comment since when and why (method 20, validated with the backtest).

- [ ] **Step 4: Run the full suite** `python -m pytest -q`. A test that now fails does so because its fixture carries fieldworks of several days and pins a figure of the average: confirm that for each one (print the field days of its fixture), update the pinned figure, and list every such test in the report with the old and the new value. A failure of any other kind is a bug of this plan: stop and investigate.

- [ ] **Step 5: Report** the files touched and the list of Step 4. No commit.

### Task 7: no methodology type is discounted (the `ivr` factor goes)

Rewritten on 2026-12-01. Luis's decision of that day (spec, «El descuento `ivr`») replaces the one of 2026-11-30 (recompute the factor so that the last poll of SW Demoscopia weighed what the last poll of the CIS did; the search gave 0.27, table in the spec): «Lo de igual que el CIS no tiene que ser literal, me vale con el descuento propio del cambio de fechas de los trackings + darle menos quality de alguna manera». The factor goes; the quality is already in the rating of the house (16 points of 80, rating factor 1.02) and nothing new is built for it.

**Files:**
- Modify: `mtpy/lib/mtypes.py` (`MTYPE_WEIGHTS`, `STUDY_DROP_MTYPES` and their comments)
- Modify: `web/templates/metodo_promedio.html` (the bullet «Damos menos peso a los sondeos por llamadas automáticas» near line 89, the sentence of the fixed discount near 117, the `title` of the hidden column «Método» near 808, the sentence of that column near 827, the paragraph of the factor in the note `pesos` near 1028 and the mention in the note of the house effects near 1080)
- Modify: `web/templates/metodo_rating.html` (near line 86: «con el peso reducido»)
- Modify: `docs/web/contrato.md` (lines 167 and 226), `deploy/README.md` (line 737)
- Not modified (the machinery stays, dormant while no type has a factor): `Forecaster.mtype_weights` and `Simulator(mtype_weights=)`, the column `weight_mtype` of the series and of the published part, `pages/casas.py` (`discount`), `pages/sondeos.py` (`method`), `casa.html`, `sondeo.html`, `weights-example.js`, `charts/weights.js`, and the tests where 0.13 is the factor of a sample row or of an explicit `mtype_weights` (`tests/fakes.py`, `test_js_*`, `test_publish_unit.py`, the `weight_card` tests, `test_mtype_weights_discount_the_polls_of_a_methodology_type`)
- Test: `tests/test_mtypes.py`, `tests/test_forecaster_unit.py` (`test_mtype_weights_default_to_those_of_the_model_and_a_type_without_factor_weighs_one`), `tests/test_pages.py` (the card of the house near lines 2146–2159 and `test_the_pages_that_list_the_excluded_types_name_the_automated_calls` near 3983–4008)

**Interfaces:**
- Produces: `MTYPE_WEIGHTS == {}`; `STUDY_DROP_MTYPES == ('aggr', 'online', 'ivr')`, as before, now written out.

- [ ] **Step 1: Change the tests first.**
  - `tests/test_mtypes.py`: `MTYPE_WEIGHTS == {}` (docstring: no type is discounted since method 20, Luis's decision of 2026-12-01; the dict stays for a factor to come); `STUDY_DROP_MTYPES == ('aggr', 'online', 'ivr')` stays and the equality with `set(DROP_MTYPES) | set(MTYPE_WEIGHTS)` becomes `set(DROP_MTYPES) < set(STUDY_DROP_MTYPES)`.
  - `tests/test_forecaster_unit.py`, the default-factor test: without `mtype_weights` the poll of the `ivr` house carries `weight_mtype` 1.0 like the rest; and with `monkeypatch.setitem(MTYPE_WEIGHTS, 'ivr', 0.5)` it carries 0.5 (the default still follows the model's dict).
  - `tests/test_pages.py`, the card of the `ivr` house: by default `card['discount'] is None` and the page does not carry «con el peso multiplicado por»; with `monkeypatch.setitem(MTYPE_WEIGHTS, 'ivr', 0.5)` the card gives `'0,50'` and the page the sentence with «0,50» (the dormant sentence still works).
  - `tests/test_pages.py`, `test_the_pages_that_list_the_excluded_types_name_the_automated_calls`: the phrases of `/metodo/promedio` become the two new sentences of Step 3, and «Damos menos peso a los sondeos por llamadas automáticas», «con el peso multiplicado por», «descuento fijo», «un factor más, fijo» and «quedara por debajo del último del CIS» are asserted gone from that page; `/metodo/rating` carries «sus sondeos entran en el promedio como los demás» and not «con el peso reducido»; the assertion on `fmt_num(MTYPE_WEIGHTS['ivr'], 2)` goes.

- [ ] **Step 2: Run them and see them fail** — `python -m pytest tests/test_mtypes.py tests/test_forecaster_unit.py tests/test_pages.py -k "mtype or automated or excluded_types or discount" -q`.

- [ ] **Step 3: Implement.** `MTYPE_WEIGHTS = {}` with a comment that tells the story (dropped from 2026-11-12, a factor of 0.13 on 2026-11-30 that was never deployed, none since method 20: the closeness over the field days does what the factor was fixed for and the method counts in the prior quality of the house) and `STUDY_DROP_MTYPES = DROP_MTYPES + ('ivr',)`. Public texts, verbatim (starting texts of the builder, for Luis to correct):

  *`/metodo/promedio`, the bullet*:

  > **No damos un trato aparte a los sondeos por llamadas automáticas.** La etiqueta designa las encuestas en las que pregunta una grabación, sin entrevistador, como las de SW Demoscopia: responde quien decide no colgar. Entran en el promedio como las demás, sin un descuento propio: su método cuenta en la calidad previa de la encuestadora y, con ella, en su rating.

  The sentence «Los sondeos por llamadas automáticas llevan además un descuento fijo: …», the sentence «Si alguno de los sondeos está hecho con llamadas automáticas, aparece una columna más, Método, con su descuento.» and the paragraph of the note `pesos` («En los sondeos por llamadas automáticas el producto lleva un factor más…») are deleted. The `title` of the hidden column becomes «El descuento del tipo de sondeo; 1 si no lleva». In the note of the house effects, «sin el factor de sobrerrepresentación ni el descuento de las llamadas automáticas» becomes «sin el factor de sobrerrepresentación».

  *`/metodo/rating`*: «Las encuestadoras de llamadas automáticas sí reciben rating: sus sondeos entran en el promedio, con el peso reducido.» becomes «Las encuestadoras de llamadas automáticas sí reciben rating: sus sondeos entran en el promedio como los demás.»

  In `docs/web/contrato.md` and `deploy/README.md`: the factor of the methodology type is 1 for every poll since this amendment (no type is discounted); the field `weight_mtype` stays.

- [ ] **Step 4: Run** `python -m pytest tests/test_mtypes.py tests/test_forecaster_unit.py tests/test_pages.py tests/test_pages_ejemplo.py tests/test_herd_data.py tests/test_shy_data.py tests/test_publish_unit.py tests/test_js_weights_example.py tests/test_js_charts.py -q` — all pass but the known date-dependent failure.

- [ ] **Step 5: Report** the files touched and the texts. No commit.

### Task 8: the public texts of the closeness

**Files:**
- Modify: `web/templates/metodo_promedio.html` (card `regresion`, section «La campana que da más peso a lo cercano»; card `ejemplo`: the title of the column Cercanía and its two paragraphs; note `regresion`)
- Modify: `web/templates/sondeo.html` (the «cómo se calcula» block of the weight, around line 141)
- Not modified: `web/templates/metodo.html` (it does not summarise the closeness; checked on 2026-11-30) and `web/templates/metodo_rating.html` (its «más peso cuanto más cerca» is the consensus of the rating, which this method does not touch)
- Test: `tests/test_pages_ejemplo.py`, `tests/test_pages.py`

- [ ] **Step 1: Change and add the tests first.**

In `tests/test_pages_ejemplo.py`, `test_promedio_regression_card_explains_step_by_step`: the count of block formulas goes from 6 to 7 (comment: «ŷ, K(u), u, el factor temporal, su media sobre los días de campo, ω y el error del ajuste») and two assertions are added:

```python
    assert ('la cercanía de un sondeo es la altura media de la campana sobre los días de su trabajo de campo' in text
            and 'Una entrevista de ayer cuenta más que una de hace tres semanas.' in text)
    assert 'un sondeo que acumula entrevistas durante un mes no pesa como si todas fueran del último día' in text
```

In `test_promedio_page_shows_the_example_block`, after the lines that define `raw` (the page) and `text` (the page without its marks):

```python
    assert 'vale 1 el día leído' not in raw
    assert 'title="El factor temporal: la altura media de la campana sobre los días de campo del sondeo"' in raw
    assert ('Cercanía es el factor temporal, la altura media de la campana sobre los días de campo del sondeo; '
            'Solape, el de frecuencia') in text
```

A new test in `tests/test_pages_ejemplo.py` for the note and the wording:

```python
def test_promedio_page_explains_the_closeness_over_the_field_days_in_its_note(api):
    page = html(call(api, '/metodo/promedio')[2])
    text = plain(re.sub(r'<[^>]+>', '', page))
    assert 'el factor temporal de un sondeo es la media de ese kernel sobre los días de su trabajo de campo' in text
    assert 'El ancho de banda se sigue calculando con cada sondeo situado en su último día de campo' in text
    assert_public_wording(page, '/metodo/promedio')
```

In `tests/test_pages.py`, in the test of the poll page that reads the «cómo se calcula» block of `id="weight"` (`test_sondeo_page_shows_the_methodology_factor_of_a_poll_by_automated_calls` reads that block; add the assertion to both of its renders):

```python
    assert ('la altura media de la campana de ese día sobre los días del trabajo de campo del sondeo' in weight
            and 'vale 1 el día que se lee el promedio' not in weight)
```

- [ ] **Step 2: Run them and see them fail** — `python -m pytest tests/test_pages_ejemplo.py tests/test_pages.py -k "promedio or sondeo_page" -q`.

- [ ] **Step 3: Write the texts**, verbatim (MathML in the style of the neighbouring formulas, each with its `aria-label`).

*Card `regresion`, section «La campana que da más peso a lo cercano»*: after the paragraph that ends «Estos porcentajes no representan su participación directa en el resultado final.» and before «Cuando estimamos una fecha pasada…», insert:

> Un sondeo no se hace en un día. Su trabajo de campo dura casi siempre entre tres y ocho días, y algunos seguimientos acumulan entrevistas durante semanas. Por eso no medimos la proximidad sólo en la fecha del sondeo: **la cercanía de un sondeo es la altura media de la campana sobre los días de su trabajo de campo**. Una entrevista de ayer cuenta más que una de hace tres semanas.
>
> *(block formula)* Factor temporal<sub>i</sub> = (1 / L<sub>i</sub>) · Σ<sub>j = 0 … L<sub>i</sub> − 1</sub> e<sup>−(x<sub>i</sub> − j)² / (2h²)</sup>
>
> *L*<sub>i</sub> son los días de campo del sondeo y *x*<sub>i</sub> − *j*, la posición de cada uno, contando hacia atrás desde el último. Repartimos las entrevistas por igual entre esos días, porque las encuestadoras no publican cuántas hicieron cada día. En un sondeo de un día la fórmula es la anterior, y en uno de cinco casi no cambia. Así, un sondeo que acumula entrevistas durante un mes no pesa como si todas fueran del último día.

«Situamos cada encuesta en el último día de su trabajo de campo» (card `que-entra`) stays: it is still true of the position.

*Card `ejemplo`*: the `title` of the column Cercanía becomes «El factor temporal: la altura media de la campana sobre los días de campo del sondeo». In the paragraph of the chart, «…y la campana, de 0 a 1, es el factor temporal.» becomes «…y la campana, de 0 a 1, es el factor temporal de cada día: la Cercanía de un sondeo es su altura media sobre los días de su trabajo de campo, así que no coincide con la altura de la campana en su fecha.» In the paragraph of the table, «Cercanía es el factor temporal, que vale 1 el día leído;» becomes «Cercanía es el factor temporal, la altura media de la campana sobre los días de campo del sondeo;».

*Note `regresion`*: insert a paragraph of its own between the block formula of the minimisation (the `arg min`, which follows «Para los sondeos que superan el corte de peso, el problema es:») and the paragraph «Con *X*<sub>i</sub> = (1, Δ<sub>i</sub>) como fila de la matriz de diseño…»; nothing before it changes:

> *Días de campo.* Desde el `D` de `M` de 2026, el factor temporal de un sondeo es la media de ese kernel sobre los días de su trabajo de campo: *q*<sub>i</sub> = (1 / *L*<sub>i</sub>) Σ<sub>j</sub> exp(−(Δ<sub>i</sub> − *j*)² / (2*h*²)), con *j* de 0 a *L*<sub>i</sub> − 1 y *L*<sub>i</sub> el número de días entre el inicio y el fin del campo, ambos incluidos. Supone las entrevistas repartidas por igual entre esos días. El ancho de banda se sigue calculando con cada sondeo situado en su último día de campo, y la posición Δ<sub>i</sub> con la que entra en la recta no cambia. Hasta entonces *q*<sub>i</sub> era la altura del kernel en Δ<sub>i</sub>.

`D` de `M` is the day this task is done (the day the rule becomes the default in the code), written as the other notes write dates («30 de noviembre»).

*`sondeo.html`*: the sentence «…F(kernel), la cercanía: vale 1 el día que se lee el promedio y baja a medida que el sondeo se aleja de ese día, hasta que deja de contar.» becomes «…F(kernel), la cercanía: la altura media de la campana de ese día sobre los días del trabajo de campo del sondeo. Vale 1 si todo su campo cae en el día que se lee el promedio y baja a medida que sus entrevistas se alejan de él, hasta que deja de contar.» (the conditional words before «F(kernel)» stay).

- [ ] **Step 4: Run the page tests** — `python -m pytest tests/test_pages_ejemplo.py tests/test_pages.py tests/test_pages_descriptions.py tests/test_pages_structured.py tests/test_js_weights_example.py tests/test_js_charts.py -q` — all pass but the known date-dependent failure.

- [ ] **Step 5: Look at the two pages in the browser** (the project's way of running the web locally): `/metodo/promedio` (the new formula renders, the note opens, the example table shows its title) and one poll page. Say in the report what was looked at.

- [ ] **Step 6: Report** the files touched. No commit.

### Task 9: documentation and closing

**Files:**
- Create: `docs/analisis-2026-09/metodo-20-campo.md`
- Modify: `docs/web/contrato.md` (part `weights`, around lines 219–236), `deploy/README.md` (where it describes the average and its options; «Tras un cambio del modelo» is not changed), `backtest/README.md` (the sentence of Task 4 now says the default is on)

- [ ] **Step 1: Write `metodo-20-campo.md`** in Spanish with the structure of `metodo-19-censo-circunscripciones.md` (title with the date, «Cambios», the evidence, what does not change, what is pending): the rule and its formula; Luis's three decisions; the facts of the spec («Cuánto duran los campos», the series, the table of weights of 23-N, the stylised tracking); the comparison table of Task 5 with the eight differences and the rule of acceptance; the live check and the table of changes by scope; the `ivr` factor that goes, with the three-column table of the spec and the reading of the quality (Task 7); the tests whose pinned figures moved (Task 6); and what is left to Luis (commit, reference backtest and `backtest push`, deployment, SW Demoscopia back to `ivr` in the database only after deploying, `compute` and `publish` of the scopes, the published series of 29-N, and repeating the comparison once the results of 29-N are loaded).

- [ ] **Step 2: Amend the contract.** In the part `weights`: `weight_kernel` is, from the amendment of this date, the mean of the bell of the day (`kernel`) over the field days of the poll; `kernel` and `stats.bandwidth` keep their meaning; no field is added; the runs published before keep the value they were computed with. `deploy/README.md`: the option `reg_params['field_days']` where the average is described.

- [ ] **Step 3: Run the full suite** `python -m pytest -q` and compare with the baseline of **Global Constraints** (plus the new tests).

- [ ] **Step 4: Final report to Luis**, in Spanish: what changed and where; the figures (backtest, live check, changes by scope, the weight of SW Demoscopia without the discount); the public texts that are mine and wait for his correction (Tasks 7 and 8), each quoted; everything that is not done because it is his (`git status` as it stands, nothing committed; the publication steps of the spec); and the out-of-scope finding of **Review Focus**. No commit.
