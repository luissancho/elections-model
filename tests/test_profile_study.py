"""Tests of the study «Quién votó a quién el 29-N» (`mtpy/lib/studies/profile/study.py`) on a synthetic bundle."""
import json
import math
import os

import pytest

from mtpy.core.io import FileSystem
from mtpy.lib import bundle
from mtpy.lib.studies.profile import study as study_module
from mtpy.lib.studies.profile.data import MissingInput, load_params
from mtpy.lib.studies.profile.estimate import EXCLUDED
from mtpy.lib.studies.profile.study import compute_profile
from tests.fakes import PROFILE_VOTES_2026, write_profile_bundle

SUMMARY_KEYS = [
    'recall_psoe_sample', 'recall_psoe_country', 'recall_pp_sample', 'recall_pp_country', 'psoe_pp_result',
    'psoe_pp_published', 'psoe_pp_raw', 'psoe_pp_cooked', 'block_margin_result', 'block_margin_published',
    'block_margin_raw', 'block_margin_cooked', 'block_margin_error_cooked', 'error_pp_cooked', 'error_vox_cooked',
    'n_effective_cis', 'n_effective_cooked', 'n_effective_profile', 'n_coefficients', 'n_holm_adjusted',
    'n_holm_alone', 'n_fades', 'recall_folded', 'recall_clamped', 'result_folded', 'result_clamped',
    'profile_counts']


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    fs = FileSystem(str(tmp_path_factory.mktemp('profile')))
    return fs, write_profile_bundle(fs)


@pytest.fixture(scope='module')
def captured(built):
    """The study, and the arguments `profile` was called with."""
    fs, info = built
    calls = []
    original = study_module.profile

    def spy(frame, votes, weights, params, blocks):
        calls.append((frame, votes, weights))
        return original(frame, votes, weights, params, blocks)

    study_module.profile = spy
    try:
        study = compute_profile(bundle.BundleReader(fs), info['data'])
    finally:
        study_module.profile = original
    return study, calls[0]


def has_nan(value):
    if isinstance(value, dict):
        return any(has_nan(item) for item in value.values())
    if isinstance(value, list):
        return any(has_nan(item) for item in value)
    return isinstance(value, float) and not math.isfinite(value)


def test_versions_and_summary_keys(captured):
    study, _ = captured
    assert set(study.estimate['versions']) == {'direct', 'raw', 'recall', 'recall_turnout', 'cooked'}
    assert not [key for key in SUMMARY_KEYS if key not in study.summary]
    assert [step['to'] for step in study.estimate['steps']] == ['recall', 'recall_turnout', 'cooked']
    assert set(study.estimate['steps'][0]['parties']) == {'PP', 'PSOE', 'VOX', 'FA'}
    assert study.summary['n_coefficients'] == len([row for row in study.profiles if not row['reference']])
    assert 0 < study.summary['n_effective_profile'] < study.summary['n_profile']
    assert study.estimate['seats']['cooked'] and sum(study.estimate['seats']['cooked'].values()) <= 15
    assert {item['party'] for item in study.estimate['province_errors']} == {'PP', 'PSOE', 'VOX'}


def test_the_dataclass_is_json_without_nan(captured):
    study, _ = captured
    assert not has_nan(vars(study))
    json.dumps(vars(study), allow_nan=False)


def test_profile_weights_reproduce_the_result_by_province(captured):
    _, (frame, votes, weights) = captured
    checked = 0
    for province, group in frame.groupby('PROV'):
        total = weights[group.index].sum()
        target = PROFILE_VOTES_2026[province]
        candidacy = sum(target.values())
        counts = votes[group.index].value_counts()
        for party, count in counts.items():
            if party == 'OTHER' or count < 15:
                continue
            share = weights[group.index][votes[group.index] == party].sum() / total
            assert share == pytest.approx(target[party] / candidacy, abs=1e-6)
            checked += 1
    assert checked >= 9
    assert not votes.isin(EXCLUDED).any() and not (votes == 'BLANK').any()


def test_provisional_follows_the_scrutiny(tmp_path):
    for scrutiny, expected in (('provisional', True), (None, False), ('final', False)):
        fs = FileSystem(str(tmp_path / str(scrutiny)))
        info = write_profile_bundle(fs, scrutiny=scrutiny)
        study = compute_profile(bundle.BundleReader(fs), info['data'])
        assert study.election['provisional'] is expected
        assert study.election['date'] == '2026-11-29'


def test_a_missing_part_names_it_and_the_event(tmp_path):
    fs = FileSystem(str(tmp_path))
    info = write_profile_bundle(fs)
    os.remove(fs.get_path(bundle.PREFIX + '/' + bundle.path_event('es', '2026-11-29', 'districts')))
    with pytest.raises(MissingInput, match=r'events/es/2026-11-29/districts.*districts part.*es 2026-11-29'):
        compute_profile(bundle.BundleReader(fs), info['data'])


def test_a_missing_respondents_file_names_it(tmp_path):
    fs = FileSystem(str(tmp_path))
    info = write_profile_bundle(fs)
    os.remove(info['data'].get_path('perfil-voto/respondents.csv'))
    with pytest.raises(MissingInput, match='respondents.csv'):
        compute_profile(bundle.BundleReader(fs), info['data'])


def test_two_runs_are_identical(built):
    fs, info = built
    first = compute_profile(bundle.BundleReader(fs), info['data'])
    second = compute_profile(bundle.BundleReader(fs), info['data'])
    assert vars(first) == vars(second)


def test_province_weight_shares_equal_the_real_vote_shares(captured):
    _, (frame, votes, weights) = captured
    real = {province: sum(parties.values()) for province, parties in PROFILE_VOTES_2026.items()}
    by_province = weights.groupby(frame['PROV']).sum()
    for province, total in real.items():
        assert by_province[province] / weights.sum() == pytest.approx(total / sum(real.values()), abs=1e-9)


def test_national_shares_reproduce_the_result_when_no_cell_folds(tmp_path):
    fs = FileSystem(str(tmp_path))
    info = write_profile_bundle(fs)
    params = load_params(info['data'])
    params['cooking']['result_min_n'] = 1
    calls = []
    original = study_module.profile

    def spy(frame, votes, weights, params, blocks):
        calls.append((votes, weights))
        return original(frame, votes, weights, params, blocks)

    study_module.profile = spy
    try:
        compute_profile(bundle.BundleReader(fs), info['data'], params)
    finally:
        study_module.profile = original
    votes, weights = calls[0]
    share = weights.groupby(votes).sum() / weights.sum()
    national = {}
    for parties in PROFILE_VOTES_2026.values():
        for party, count in parties.items():
            national[party] = national.get(party, 0) + count
    candidacy = sum(national.values())
    for party in ('PP', 'PSOE', 'VOX', 'FA'):
        assert share[party] == pytest.approx(national[party] / candidacy, abs=1e-6)
