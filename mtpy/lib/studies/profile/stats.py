"""
Statistics of the profiles of the study «Quién votó a quién el 29-N»: who votes for each party.

Pure functions on frames, with no I/O. Weighted shares by category with their linearisation standard error, the
independence test corrected for the design (Rao-Scott, first order), weighted logistic regressions with robust
covariance (each variable alone, and all together with the autonomous community as a control), relative risk and the
Holm correction for multiple comparisons.

Shares, standard errors and intervals are in percentage points; odds ratios are ratios (the interval of an odds ratio is
built on the log scale).
"""
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.api import families
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

Z95 = 1.959963984540054
CONTROL = 'CCAA'
IDEOLOGY = 'ESCIDEOL'
_PARAM = re.compile(r"^C\((\w+), Treatment\(reference='.*'\)\)\[T\.(.*)\]$", re.S)
LOGIT_COLUMNS = ['variable', 'category', 'odds_ratio', 'se', 'lo', 'hi', 'p']


def categorise(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Recode the raw columns of the respondents into the category labels of each variable.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents, with the raw survey columns.
    params : dict
        The study parameters; `params['variables'][name]` has `column`, `categories` and `reference`. A variable with
        `cuts` is an age: `categories` is then the list of labels of the bins that the cuts delimit (right-closed).

    Returns
    -------
    pd.DataFrame
        One column per variable name, on the index of `frame`: an ordered categorical with the reference first and the
        other labels in order of appearance in the parameters. A code that is not in the map is missing (NaN).
    """
    out = {}
    for name, spec in params['variables'].items():
        values = pd.to_numeric(frame[spec['column']], errors='coerce')
        if 'cuts' in spec:
            bins = [-np.inf, *spec['cuts'], np.inf]
            labels = list(spec['categories'])
            column = pd.cut(values, bins=bins, labels=labels).astype(object)
        else:
            mapping = {float(code): label for code, label in spec['categories'].items()}
            labels = list(dict.fromkeys(spec['categories'].values()))
            column = values.map(mapping)
        order = [spec['reference']] + [label for label in labels if label != spec['reference']]
        out[name] = pd.Categorical(column, categories=order, ordered=True)
    return pd.DataFrame(out, index=frame.index)


def category_shares(outcome: pd.Series, categories: pd.Series, weights: pd.Series) -> pd.DataFrame:
    """
    Weighted share of the outcome in each category.

    Parameters
    ----------
    outcome : pd.Series
        0/1 outcome per respondent.
    categories : pd.Series
        Category per respondent (categorical; missing ones are left out).
    weights : pd.Series
        Survey weights.

    Returns
    -------
    pd.DataFrame
        Index the categories (in their order, empty ones included), columns `n` (respondents), `pct` (weighted
        percentage of the outcome), `se` (linearisation standard error, in percentage points) and `lo`, `hi` (95 %
        interval, clipped to 0-100).
    """
    data = pd.DataFrame({'y': outcome.astype(float), 'c': categories, 'w': weights.astype(float)}).dropna()
    data['wy'] = data['w'] * data['y']
    sums = data.groupby('c', observed=False)[['w', 'wy']].sum()
    n = data.groupby('c', observed=False).size()
    p = (sums['wy'] / sums['w']).where(n > 0)
    data['p'] = data['c'].map(p).astype(float)
    data['u'] = (data['w'] * (data['y'] - data['p'])) ** 2
    var = data.groupby('c', observed=False)['u'].sum() / sums['w'] ** 2
    out = pd.DataFrame({'n': n.astype(int), 'pct': 100 * p, 'se': 100 * np.sqrt(var).where(n > 0)})
    out['lo'] = (out['pct'] - Z95 * out['se']).clip(lower=0)
    out['hi'] = (out['pct'] + Z95 * out['se']).clip(upper=100)
    return out


def _deff(z_sum_sq: pd.Series, total_sq: float, p: pd.Series, n: int) -> pd.Series:
    """Design effect of each estimated proportion `p` (1 where it is 0 or 1) from the squared weights."""
    var = (1 - p) ** 2 * z_sum_sq + p ** 2 * (total_sq - z_sum_sq)
    base = p * (1 - p) / n
    return (var / base).where(base > 0, 1.0)


def independence_test(outcome: pd.Series, categories: pd.Series, weights: pd.Series) -> dict:
    """
    Test of independence between the outcome and the categories, Rao-Scott first-order corrected.

    The Pearson chi-square of the weighted table is divided by the mean generalised design effect of the table (the
    one the weights alone produce), and compared with a chi-square of the same degrees of freedom.

    Parameters
    ----------
    outcome : pd.Series
        0/1 outcome per respondent.
    categories : pd.Series
        Category per respondent (missing ones are left out).
    weights : pd.Series
        Survey weights.

    Returns
    -------
    dict
        `{statistic, df, p}`; `None` for the statistic and the p-value when there are fewer than two categories
        or the outcome does not vary.
    """
    data = pd.DataFrame({'y': outcome.astype(int), 'c': categories, 'w': weights.astype(float)}).dropna()
    data['c'] = data['c'].astype(object)
    degenerate = {'statistic': None, 'df': 0, 'p': None}
    n = len(data)
    rows, cols = data['c'].nunique(), data['y'].nunique()
    if n < 2 or rows < 2 or cols < 2:
        return degenerate
    omega = data['w'] / data['w'].sum()
    data['o'] = omega
    data['o2'] = omega ** 2
    total_sq = data['o2'].sum()
    row = data.groupby('c')[['o', 'o2']].sum()
    col = data.groupby('y')[['o', 'o2']].sum()
    full = pd.MultiIndex.from_product([row.index, col.index], names=['c', 'y'])
    cell = data.groupby(['c', 'y'])[['o', 'o2']].sum().reindex(full, fill_value=0.0)
    p0 = pd.Series([row.loc[c, 'o'] * col.loc[y, 'o'] for c, y in full], index=full)
    statistic = n * ((cell['o'] - p0) ** 2 / p0).sum()
    df = (rows - 1) * (cols - 1)
    d_cell, d_row, d_col = (_deff(t['o2'], total_sq, t['o'], n) for t in (cell, row, col))
    delta = (((1 - cell['o']) * d_cell).sum() - ((1 - row['o']) * d_row).sum()
             - ((1 - col['o']) * d_col).sum()) / df
    if not np.isfinite(delta) or delta <= 0:
        delta = 1.0
    corrected = statistic / delta
    return {'statistic': float(corrected), 'df': int(df), 'p': float(sps.chi2.sf(corrected, df))}


def _sandwich(fit, weights: np.ndarray, y: np.ndarray) -> np.ndarray:
    """HC0 covariance of a weighted logit fit, with probability weights (squared in the meat)."""
    exog = fit.model.exog
    bread = fit.cov_params().to_numpy()
    scores = exog * (weights * (y - fit.fittedvalues.to_numpy()))[:, None]
    return bread @ (scores.T @ scores) @ bread


def fit_logit(frame: pd.DataFrame, outcome: str, terms: dict, weights: str, controls: tuple = ()):
    """
    Weighted logistic regression with robust (HC0) covariance.

    The covariance is the HC0 sandwich of survey (probability) weights, with the squared weights in the middle term;
    the one `statsmodels` gives for `freq_weights` treats them as replicated rows and understates the variance when the
    weights vary.

    Categories without variation in the outcome (no positives, or all) separate the model: before fitting, their rows
    are left out and their results are `None`. Rows with a missing value in any column used are left out too.

    Parameters
    ----------
    frame : pd.DataFrame
        Respondents with the outcome, the weights and the (already categorised) columns of `terms` and `controls`.
    outcome : str
        Name of the 0/1 outcome column.
    terms : dict
        Variable (column name) to its reference category.
    weights : str
        Name of the weights column; the weights are normalised to the number of rows used.
    controls : tuple
        Categorical columns added to the model whose coefficients are not returned.

    Returns
    -------
    pd.DataFrame or None
        One row per variable and non-reference category: `variable`, `category`, `odds_ratio`, `se` (of the log odds),
        `lo`, `hi` (95 %) and `p`, with `None` for a category that could not be estimated (`attrs['n']` is the
        number of rows the fit used). `None` as a whole when the model cannot be fitted (including a separated model).
    """
    columns = list(terms) + list(controls)
    data = frame[[outcome, weights] + columns].dropna()
    data = data[data[weights] > 0].copy()
    for column in columns:
        data[column] = data[column].astype(object)
    declared = {}
    for variable, reference in terms.items():
        source = frame[variable]
        levels = list(source.cat.categories) if isinstance(source.dtype, pd.CategoricalDtype) \
            else sorted(source.dropna().unique())
        declared[variable] = [level for level in levels if level != reference]
    unfit = {variable: set() for variable in terms}

    changed = True
    while changed and len(data):
        changed = False
        for column in columns:
            spread = data.groupby(column)[outcome].agg(['min', 'max'])
            flat = spread.index[spread['min'] == spread['max']]
            if column in terms and terms[column] in flat:
                return None
            flat = [level for level in flat if level != terms.get(column)]
            if flat:
                if column in terms:
                    unfit[column].update(flat)
                data = data[~data[column].isin(flat)]
                changed = True
    live = [variable for variable in terms if data[variable].nunique() > 1] if len(data) else []
    if not live or data[outcome].nunique() < 2:
        return None

    data['_w'] = data[weights] / data[weights].mean()
    parts = [f"C({variable}, Treatment(reference={terms[variable]!r}))" for variable in live]
    parts += [f"C({column})" for column in controls]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', PerfectSeparationWarning)
            fit = smf.glm(f"{outcome} ~ " + ' + '.join(parts), data=data, family=families.Binomial(),
                          freq_weights=data['_w']).fit()
        params = fit.params
        bse = pd.Series(np.sqrt(np.diag(_sandwich(fit, data['_w'].to_numpy(), data[outcome].to_numpy()))),
                        index=params.index)
    except (PerfectSeparationError, PerfectSeparationWarning, np.linalg.LinAlgError, ValueError):
        return None
    if not (np.isfinite(params).all() and np.isfinite(bse).all()):
        return None
    pvalues = pd.Series(2 * sps.norm.sf(np.abs(params / bse)), index=params.index)

    estimates = {}
    for name in fit.params.index:
        match = _PARAM.match(name)
        if match and match.group(1) in live:
            estimates[(match.group(1), match.group(2))] = name
    present = {variable: set(data[variable]) for variable in terms}
    rows = []
    for variable in terms:
        for category in declared[variable]:
            name = estimates.get((variable, str(category)))
            if variable not in live or category in unfit[variable] or category not in present[variable]:
                rows.append({'variable': variable, 'category': category, **dict.fromkeys(LOGIT_COLUMNS[2:])})
                continue
            if name is None:
                raise ValueError(f"no parameter matches the category {category!r} of {variable!r}")
            beta, se = float(params[name]), float(bse[name])
            rows.append({'variable': variable, 'category': category, 'odds_ratio': float(np.exp(beta)), 'se': se,
                         'lo': float(np.exp(beta - Z95 * se)), 'hi': float(np.exp(beta + Z95 * se)),
                         'p': float(pvalues[name])})
    result = pd.DataFrame(rows, columns=LOGIT_COLUMNS, dtype=object)
    result.attrs['n'] = len(data)
    return result


def relative_risk(shares: pd.DataFrame, reference: str) -> pd.Series:
    """
    Relative risk of each category: its percentage over that of the reference category.

    Parameters
    ----------
    shares : pd.DataFrame
        The output of `category_shares` (needs `pct`).
    reference : str
        The reference category.

    Returns
    -------
    pd.Series
        On the index of `shares`; NaN when the reference percentage is 0.
    """
    base = shares.loc[reference, 'pct']
    if not base > 0:
        return pd.Series(np.nan, index=shares.index)
    return shares['pct'] / base


def holm(p: pd.Series) -> pd.Series:
    """
    Holm-adjusted p-values (step-down), NaN-preserving.

    Parameters
    ----------
    p : pd.Series
        The p-values; NaN ones are left out of the family and stay NaN.

    Returns
    -------
    pd.Series
        The adjusted p-values on the same index.
    """
    p = pd.to_numeric(p, errors='coerce').astype(float)
    valid = p.dropna().sort_values(kind='stable')
    m = len(valid)
    adjusted = np.minimum(np.maximum.accumulate(valid.to_numpy() * (m - np.arange(m))), 1.0)
    out = pd.Series(np.nan, index=p.index)
    out.loc[valid.index] = adjusted
    return out


def _estimate(row) -> dict:
    """A row of `fit_logit` as the estimate dict of `profile`; every value None when it could not be estimated."""
    keys = ('odds_ratio', 'se', 'lo', 'hi', 'p')
    if row is None:
        return dict.fromkeys(keys + ('p_holm',))
    return {**{key: row[key] for key in keys}, 'p_holm': None}


def _outcome(votes: pd.Series, vote: str, blocks: dict) -> pd.Series:
    """0/1: the respondent voted for the party, or for one of the parties of the bloc `vote`."""
    return votes.isin(blocks.get(vote, [vote])).astype(int)


def _optional(value):
    """NaN as None, numbers as float."""
    return None if pd.isna(value) else float(value)


def profile(frame: pd.DataFrame, votes: pd.Series, weights: pd.Series, params: dict, blocks: dict):
    """
    Profile of the voters of each analysed vote by each sociodemographic variable.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents that vote for a candidature (raw survey columns, `CCAA` included).
    votes : pd.Series
        Vote label per respondent, on the index of `frame`.
    weights : pd.Series
        Final weights, on the same index.
    params : dict
        Study parameters (`variables`, `votes`, `alpha`).
    blocks : dict
        Bloc name to the list of its parties.

    Returns
    -------
    tuple
        `(rows, counts)`. `rows`: one dict per vote, variable and category with `n`, `pct`, `se`, `lo`, `hi`,
        `relative_risk`, `reference`, `alone` and `adjusted` (`{odds_ratio, se, lo, hi, p, p_holm}`, every value
        None for a category that could not be estimated; None for the reference), `test` (the independence test of
        the variable) and `fades` (it passes the Holm correction alone and not the significance level adjusted).
        The Holm correction runs over all the coefficients of all the votes, once for each of the two models.
        `counts`: per vote the
        respondents of the base (`n`) and those the adjusted fit used (`n_adjusted`: every variable answered, and
        without the categories left out for lack of variation; 0 when the fit failed).
    """
    alpha = params['alpha']
    data = categorise(frame, params)
    data[CONTROL] = pd.Categorical(frame[CONTROL])
    data['_w'] = weights.astype(float)
    references = {name: spec['reference'] for name, spec in params['variables'].items()}
    variables = list(references)

    rows, counts = [], []
    for vote in params['votes']:
        data['_y'] = _outcome(votes, vote, blocks)
        adjusted = fit_logit(data, '_y', references, '_w', controls=(CONTROL,))
        counts.append({'vote': vote, 'n': len(data), 'n_adjusted': 0 if adjusted is None else adjusted.attrs['n']})
        adjusted = {} if adjusted is None else {(r['variable'], r['category']): r for _, r in adjusted.iterrows()}
        for variable in variables:
            categories = data[variable]
            shares = category_shares(data['_y'], categories, data['_w'])
            risk = relative_risk(shares, references[variable])
            test = independence_test(data['_y'], categories, data['_w'])
            alone = fit_logit(data, '_y', {variable: references[variable]}, '_w')
            alone = {} if alone is None else {(r['variable'], r['category']): r for _, r in alone.iterrows()}
            for category, share in shares.iterrows():
                is_reference = category == references[variable]
                key = (variable, category)
                rows.append({
                    'vote': vote, 'variable': variable, 'category': category, 'n': int(share['n']),
                    'pct': _optional(share['pct']), 'se': _optional(share['se']), 'lo': _optional(share['lo']),
                    'hi': _optional(share['hi']), 'relative_risk': _optional(risk[category]),
                    'reference': is_reference,
                    'alone': None if is_reference else _estimate(alone.get(key)),
                    'adjusted': None if is_reference else _estimate(adjusted.get(key)),
                    'test': dict(test), 'fades': False,
                })
    for layer in ('alone', 'adjusted'):
        held = [row[layer] for row in rows if row[layer] is not None and row[layer]['p'] is not None]
        corrected = holm(pd.Series([est['p'] for est in held]))
        for est, value in zip(held, corrected):
            est['p_holm'] = _optional(value)
    for row in rows:
        if row['alone'] is not None and row['alone']['p_holm'] is not None and row['adjusted']['p'] is not None:
            row['fades'] = bool(row['alone']['p_holm'] < alpha and row['adjusted']['p'] >= alpha)
    return rows, counts


def ideology(frame: pd.DataFrame, votes: pd.Series, weights: pd.Series) -> list:
    """
    Weighted percentage of each vote at each position of the ideology scale (descriptive).

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents, with the `ESCIDEOL` column (1 left to 10 right; other codes and missing are left out).
    votes : pd.Series
        Vote label per respondent, on the index of `frame`.
    weights : pd.Series
        Final weights, on the same index.

    Returns
    -------
    list of dict
        One per position and vote label: `position`, `vote`, `n` (respondents) and `pct` (of the position's weight).
    """
    data = pd.DataFrame({'position': pd.to_numeric(frame[IDEOLOGY], errors='coerce'), 'vote': votes,
                         'w': weights.astype(float)})
    data = data[data['position'].between(1, 10)].dropna()
    data['position'] = data['position'].astype(int)
    grouped = data.groupby(['position', 'vote'])
    table = pd.DataFrame({'n': grouped.size(), 'w': grouped['w'].sum()})
    table['pct'] = 100 * table['w'] / table.groupby('position')['w'].transform('sum')
    return [{'position': int(position), 'vote': vote, 'n': int(r['n']), 'pct': float(r['pct'])}
            for (position, vote), r in table.iterrows()]
