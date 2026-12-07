"""
Weights of the study «Quién votó a quién el 29-N»: how a survey is «cooked».

Pure functions on frames, with no I/O: labelling of vote and recall codes, post-stratification of the weights to known
targets (to the 2023 vote recall, and to the real 2026 result), the turnout rule and the allocation of the undecided.
"""
import numpy as np
import pandas as pd

OTHER = 'OTHER'
SPECIAL_VOTES = ('BLANK', 'NULL', 'ABST', 'UND')


def _label_codes(codes: pd.Series, mapping: dict, kinds: dict, missing: str) -> pd.Series:
    """
    Translate numeric codes into labels.

    Parameters
    ----------
    codes : pd.Series
        The raw codes (numbers; NaN is a missing answer).
    mapping : dict
        `{'map': {code: sigla}, <kind>: [codes]}`; the keys of the codes are strings, as in the JSON file.
    kinds : dict
        Label for each list of codes of `mapping` (for instance `{'blank': 'BLANK'}`).
    missing : str
        Label of a missing code.

    Returns
    -------
    pd.Series
        The labels (object), on the index of `codes`.
    """
    lookup = {}
    for kind, label in kinds.items():
        lookup.update({str(code): label for code in mapping.get(kind, [])})
    lookup.update({str(code): sigla for code, sigla in mapping['map'].items()})

    def label(code):
        """The label of one raw code: the lookup, `missing` for a missing answer, `OTHER` for an unknown code."""
        if pd.isna(code):
            return missing
        return lookup.get(str(int(code)) if float(code).is_integer() else str(code), OTHER)

    return pd.Series([label(code) for code in codes], index=codes.index, dtype=object)


def label_votes(codes: pd.Series, mapping: dict) -> pd.Series:
    """
    Label the codes of a vote question.

    Parameters
    ----------
    codes : pd.Series
        The raw CIS codes.
    mapping : dict
        `params['vote_codes']`: `map` (code → sigla) and the lists `blank`, `null`, `abstention` and `undecided`.

    Returns
    -------
    pd.Series
        A sigla, `OTHER` (any other code), `BLANK`, `NULL`, `ABST` or `UND` (also for a missing answer).
    """
    kinds = {'blank': 'BLANK', 'null': 'NULL', 'abstention': 'ABST', 'undecided': 'UND'}
    return _label_codes(codes, mapping, kinds, 'UND')


def label_recall(codes: pd.Series, mapping: dict) -> pd.Series:
    """
    Label the codes of the vote recall question.

    Parameters
    ----------
    codes : pd.Series
        The raw CIS codes.
    mapping : dict
        `params['recall_codes']`: `map` (code → sigla) and the lists `abstention`, `new` and `unknown`.

    Returns
    -------
    pd.Series
        A sigla, `OTHER` (any other code), `ABST`, `NEW` or `UNK` (also for a missing answer).
    """
    kinds = {'abstention': 'ABST', 'new': 'NEW', 'unknown': 'UNK'}
    return _label_codes(codes, mapping, kinds, 'UNK')


def _rescale(shares: dict, sums: dict, total: float, bounds: tuple[float, float] | None) -> tuple[dict, set]:
    """
    Factors that give each cell its share of `total`, with the clamp loop.

    A factor outside `bounds` is clamped and its cell fixed; the free cells are re-scaled to the weight that is left
    until none of them leaves the bounds (at most as many rounds as cells).

    Raises
    ------
    ValueError
        If clamping leaves no weight, or no target mass, for the cells that are still free.

    Parameters
    ----------
    shares : dict
        Target share of each cell.
    sums : dict
        Current weight of each cell.
    total : float
        Weight to distribute.
    bounds : tuple[float, float] | None
        Lowest and highest factor, or None.

    Returns
    -------
    tuple[dict, set]
        The factor of each cell and the cells that were clamped.
    """
    factors = {}
    clamped = set()
    while True:
        free = [cell for cell in shares if cell not in clamped]
        left = total - sum(sums[cell] * factors[cell] for cell in clamped)
        mass = sum(shares[cell] for cell in free)
        if free and (left <= 0 or mass <= 0):
            raise ValueError('the bounds leave no weight or no target for the cells that are not clamped')
        for cell in free:
            factors[cell] = shares[cell] / mass * left / sums[cell]
        if bounds is None:
            return factors, clamped
        out = [cell for cell in free if not bounds[0] <= factors[cell] <= bounds[1]]
        if not out:
            return factors, clamped
        for cell in out:
            factors[cell] = min(max(factors[cell], bounds[0]), bounds[1])
            clamped.add(cell)


def calibrate(weights: pd.Series, groups: pd.Series, cells: pd.Series, targets: pd.DataFrame, min_n: int,
              bounds: tuple[float, float] | None, fixed: tuple[str, ...] = ()) -> tuple[pd.Series, pd.DataFrame]:
    """
    Post-stratify the weights within each group so the weighted share of each cell matches the targets.

    Within a group the rows of the cells in `fixed` keep their weight and the others share the rest of the group's
    weight, which is redistributed across cells in proportion to the targets: the total of the group does not change.
    A cell with fewer than `min_n` rows, or with a non-positive or missing target, folds into `OTHER` (its rows are
    weighted as `OTHER`, and its target is added to the `OTHER` one); so does the target of a cell with no rows. If
    `OTHER` ends with no rows its target is dropped and the rest are re-normalised. With `bounds`, a factor that leaves
    them is clamped and the other cells are re-scaled until the group total holds. Rows whose cell ends with no positive
    target (for instance `OTHER` when `targets` has no such column) keep their weight, like the fixed ones, and the
    other cells share the weight that is left.

    Parameters
    ----------
    weights : pd.Series
        Current weight of each row (its index must be unique).
    groups : pd.Series
        Group of each row (province). Rows with a missing group keep their weight.
    cells : pd.Series
        Cell of each row (recall or vote label).
    targets : pd.DataFrame
        Target of each cell: index group, one column per cell, any positive scale. An `OTHER` column is optional.
    min_n : int
        Minimum number of rows of a cell not to fold.
    bounds : tuple[float, float] | None
        Lowest and highest factor, or None for no limits.
    fixed : tuple[str, ...]
        Cells whose rows keep their weight.

    Returns
    -------
    tuple[pd.Series, pd.DataFrame]
        The new weights and a report with a row per group × cell: `n` (rows), `target` (share used among the adjusted
        cells; 0 for a folded cell, whose weight goes to `OTHER`; NaN for a fixed one), `factor`, `folded` and
        `clamped`.

    Raises
    ------
    ValueError
        If a group of the sample is not in `targets`, or the bounds leave no weight for the free cells.
    """
    cells = cells.astype(object).where(cells.notna(), OTHER)
    new = weights.astype(float).copy()
    rows = []
    for group in groups.dropna().unique():
        if group not in targets.index:
            raise ValueError('group {!r} has no targets'.format(group))
        in_group = (groups == group).to_numpy()
        free = in_group & ~cells.isin(fixed).to_numpy()
        free_cells = cells[free]
        free_w = weights[free].astype(float)
        counts = free_cells.value_counts()
        target = targets.loc[group].drop(labels=list(fixed), errors='ignore').astype(float)
        target = target.where(target > 0, 0.0)

        folded = {cell for cell in counts.index
                  if cell != OTHER and (counts[cell] < min_n or target.get(cell, 0.0) <= 0)}
        kept = [cell for cell in counts.index if cell not in folded and cell != OTHER]
        shares = {cell: float(target[cell]) for cell in kept}
        other_target = float(target.get(OTHER, 0.0)) + float(target.drop(labels=kept + [OTHER],
                                                                         errors='ignore').sum())
        if free_cells.isin(folded | {OTHER}).any() and other_target > 0:
            shares[OTHER] = other_target
        effective = free_cells.where(~free_cells.isin(folded), OTHER)
        sums = free_w.groupby(effective).sum().to_dict()
        shares = {cell: share for cell, share in shares.items() if sums.get(cell, 0.0) > 0}
        norm = sum(shares.values())
        shares = {cell: share / norm for cell, share in shares.items()} if norm > 0 else {}
        # Rows whose cell has no positive target keep their weight, like the fixed ones: the rest share what is left.
        untouched = sum(weight for cell, weight in sums.items() if cell not in shares)
        factors, clamped = (_rescale(shares, sums, float(free_w.sum()) - untouched, bounds) if shares
                            else ({}, set()))

        new.loc[free_cells.index] = free_w * effective.map(factors).fillna(1.0)
        for cell in sorted(set(cells[in_group]) | set(target.index) | set(fixed), key=str):
            n = int((cells[in_group] == cell).sum())
            if cell in fixed:
                rows.append((group, cell, n, np.nan, 1.0, False, False))
                continue
            was_folded = cell in folded or (n == 0 and cell != OTHER)
            key = OTHER if was_folded else cell
            rows.append((group, cell, n, 0.0 if was_folded else shares.get(cell, 0.0),
                         factors.get(key, 1.0) if n else np.nan, was_folded, key in clamped and not was_folded))
    report = pd.DataFrame(rows, columns=['group', 'cell', 'n', 'target', 'factor', 'folded', 'clamped'])
    return new, report


def turnout(prob: pd.Series, minimum: int) -> pd.Series:
    """
    Turnout rule: 1.0 for who says they will vote with at least `minimum` out of 10.

    Parameters
    ----------
    prob : pd.Series
        Probability of voting, 0-10; any other value (98, 99) or NaN is not an answer.
    minimum : int
        Lowest probability that counts as voting.

    Returns
    -------
    pd.Series
        1.0 where `prob` is between `minimum` and 10, else 0.0.
    """
    prob = pd.to_numeric(prob, errors='coerce')
    return ((prob >= minimum) & (prob <= 10)).astype(float)


def _party_probabilities(frame: pd.DataFrame, prob_columns: dict) -> pd.DataFrame:
    """
    Probability of voting for each sigla, the highest of its columns, with the values outside 0-10 as missing.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents.
    prob_columns : dict
        `params['prob_columns']`: column → sigla.

    Returns
    -------
    pd.DataFrame
        One column per sigla, on the index of `frame`.
    """
    probs = {}
    for column, sigla in prob_columns.items():
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce')
        values = values.where((values >= 0) & (values <= 10)).to_numpy(dtype=float)
        probs[sigla] = values if sigla not in probs else np.fmax(probs[sigla], values)
    return pd.DataFrame(probs, index=frame.index, dtype=float)


def _probability_winner(frame: pd.DataFrame, params: dict) -> pd.Series:
    """
    The party with the single highest probability, if it reaches `cooking.prob_min`.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents.
    params : dict
        The parameters of the study.

    Returns
    -------
    pd.Series
        The sigla, or None where all are missing, the top is lower than the minimum or it is a tie.
    """
    probs = _party_probabilities(frame, params['prob_columns'])
    winner = pd.Series(None, index=frame.index, dtype=object)
    if probs.empty:
        return winner
    values = probs.to_numpy()
    top = np.max(np.where(np.isnan(values), -1.0, values), axis=1)
    is_top = values == top[:, None]
    valid = (is_top.sum(axis=1) == 1) & (top >= params['cooking']['prob_min'])
    winner[valid] = probs.columns[np.argmax(is_top, axis=1)][valid]
    return winner


def assign_votes(frame: pd.DataFrame, params: dict) -> tuple[pd.Series, pd.Series]:
    """
    Allocate the undecided (M6): direct vote, then sympathy, then the highest probability, then closeness.

    Uses the recoded columns of `frame`: `INTENCIONGR`, `VOTOSIMG`, the `params['prob_columns']` and `CERCANIAR`, all
    labelled with `label_votes`. A step only gives a party when its label is a sigla or `OTHER`. Whoever answered
    blank, null or abstention in the direct question keeps it. The probability step needs a single party at the top,
    with at least `cooking.prob_min`; a tie or a lower top gives nothing.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents.
    params : dict
        The parameters of the study.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        The vote label and the step that gave it (`direct`, `sympathy`, `probability`, `closeness` or `none`).
    """
    mapping = params['vote_codes']
    votes = label_votes(frame['INTENCIONGR'], mapping)
    pending = votes == 'UND'
    steps = pd.Series(np.where(pending, 'none', 'direct'), index=frame.index, dtype=object)

    sympathy = label_votes(frame['VOTOSIMG'], mapping)
    closeness = label_votes(frame['CERCANIAR'], mapping)
    candidates = (('sympathy', sympathy), ('probability', _probability_winner(frame, params)),
                  ('closeness', closeness))
    for step, labels in candidates:
        take = pending & labels.notna() & ~labels.isin(SPECIAL_VOTES)
        votes[take] = labels[take]
        steps[take] = step
        pending = pending & ~take
    return votes, steps
