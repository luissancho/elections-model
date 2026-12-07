"""Tests de `mtpy/lib/publish/profile.py`: los exportadores del estudio «Quién votó a quién el 29-N» y su publicación."""
import dataclasses
import json
import subprocess
import sys

import pandas as pd
import pytest

from mtpy.core.io import FileSystem
from mtpy.lib import bundle, publish
from mtpy.lib.studies.profile.study import compute_profile
from tests.fakes import write_profile_bundle
from tests.test_publish_unit import fake_prov, make_writer

ROOT = bundle.__file__.rsplit('/mtpy/', 1)[0]
PROFILE_COLUMNS = ['pct', 'se', 'relative_risk', 'or_alone', 'p_alone', 'p_alone_holm', 'or_adjusted', 'se_adjusted',
                   'lo_adjusted', 'hi_adjusted', 'p_adjusted', 'p_adjusted_holm', 'fades']
ORIGIN = 'Origen de los datos: Centro de Investigaciones Sociológicas'


def valid(schema, data):
    """El `data` exportado, limpio como lo escribe el paquete, pasa `validate` con el sobre de un estudio."""
    env = bundle.jsonable(bundle.envelope(schema, data, None, generated_at='2026-10-08T12:00:00Z'))
    return bundle.validate(schema, env)['data']


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """El paquete sintético, el estudio calculado una vez y lo que publica `publish_study` sobre un `FileSystem` local."""
    fs = FileSystem(str(tmp_path_factory.mktemp('profile')))
    made = write_profile_bundle(fs)
    study = compute_profile(bundle.BundleReader(fs), made['data'])
    out = FileSystem(str(tmp_path_factory.mktemp('published')))
    writer = make_writer(None, out)
    publish.publish_study('perfil-voto', writer, data=made['data'], compute=lambda data, w: study, prov=fake_prov)
    return {'study': study, 'fs': out, 'writer': writer, 'data': made['data'], 'bundle_fs': fs}


@pytest.fixture(scope='module')
def study(built):
    return built['study']


def test_publish_study_writes_the_six_parts_and_the_two_csv(built):
    reader = bundle.BundleReader(built['fs'])
    assert bundle.STUDY_PARTS['perfil-voto'] == ('meta', 'summary', 'sample', 'estimate', 'profiles', 'ideology')
    for part in bundle.STUDY_PARTS['perfil-voto']:
        name = bundle.STUDY_SCHEMAS['perfil-voto'][part]
        assert reader.read_json(bundle.path_study('perfil-voto', part))['schema'] == f'{name}@1'
    for name in ('estimate', 'profiles'):
        assert built['fs'].exists(built['writer'].path(bundle.path_study_csv('perfil-voto', name)))
    assert bundle.STUDY_CSV['perfil-voto'] == ('estimate', 'profiles')
    assert bundle.STUDY_CSV_OF['perfil-voto'] == {'estimate': ('estimate',), 'profiles': ('profiles',)}
    assert bundle.STUDIES[-1] == 'perfil-voto'


def test_every_part_validates_and_returns_its_csv_twins(study):
    for part in bundle.STUDY_PARTS['perfil-voto'][1:]:
        data, frames = publish.STUDY_EXPORTERS['perfil-voto'][part](study)
        valid(bundle.STUDY_SCHEMAS['perfil-voto'][part], data)
        assert set(frames) == set(bundle.STUDY_CSV_OF['perfil-voto'].get(part, ()))
    meta, frames = publish.export_profile_meta(study, prov=fake_prov())
    valid('perfil-voto-meta', meta)
    assert frames == {}


def test_exported_json_has_no_nan_and_survives_a_round_trip(study):
    meta, _ = publish.export_profile_meta(study, prov=fake_prov())
    exported = [meta] + [publish.STUDY_EXPORTERS['perfil-voto'][part](study)[0]
                         for part in bundle.STUDY_PARTS['perfil-voto'][1:]]
    for data in exported:
        assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_profiles_csv_has_one_row_per_vote_variable_category_and_every_statistic(study):
    data, frames = publish.export_profile_profiles(study)
    frame = frames['profiles']
    assert len(frame) == len(data['rows']) == len(study.profiles)
    assert not frame.duplicated(['vote', 'variable', 'category']).any()
    assert set(PROFILE_COLUMNS) <= set(frame.columns)
    assert {'vote', 'variable', 'category', 'n', 'lo', 'hi', 'reference', 'test_statistic', 'test_df', 'test_p',
            'se_alone', 'lo_alone', 'hi_alone'} <= set(frame.columns)
    row = next(r for r in study.profiles if not r['reference'] and r['alone'] and r['adjusted'])
    flat = frame[(frame['vote'] == row['vote']) & (frame['variable'] == row['variable'])
                 & (frame['category'] == row['category'])].iloc[0]
    assert flat['pct'] == pytest.approx(row['pct'], abs=1e-3)
    # the odds ratios are published with two decimals
    assert flat['or_alone'] == pytest.approx(row['alone']['odds_ratio'], abs=5e-3)
    assert flat['or_adjusted'] == pytest.approx(row['adjusted']['odds_ratio'], abs=5e-3)
    assert flat['p_adjusted_holm'] == pytest.approx(row['adjusted']['p_holm'], abs=1e-3)
    assert flat['test_p'] == pytest.approx(row['test']['p'], abs=1e-3)
    assert bool(flat['fades']) is row['fades']


def test_profiles_csv_leaves_the_estimates_of_a_reference_and_of_a_failed_model_empty(study):
    data, frames = publish.export_profile_profiles(study)
    frame = frames['profiles']
    reference = frame[frame['reference'].astype(bool)]
    assert len(reference) and reference['or_alone'].isna().all() and reference['or_adjusted'].isna().all()
    blank = dataclasses.replace(study, profiles=[dict(study.profiles[1], alone=None, adjusted=None,
                                                      test={'statistic': None, 'df': None, 'p': None})])
    data, frames = publish.export_profile_profiles(blank)
    valid('perfil-voto-profiles', data)
    assert frames['profiles'][['or_alone', 'or_adjusted', 'test_p']].isna().all().all()


def test_small_p_values_keep_three_significant_digits(study):
    tiny = dict(study.profiles[1])
    tiny['alone'] = dict(tiny['alone'], p=1.23456e-12, p_holm=4.56789e-10)
    data, frames = publish.export_profile_profiles(dataclasses.replace(study, profiles=[tiny]))
    assert data['rows'][0]['alone']['p'] == 1.23e-12
    assert frames['profiles'].iloc[0]['p_alone_holm'] == 4.57e-10


def bundle_versions():
    return ('direct', 'raw', 'recall', 'recall_turnout', 'cooked')


def test_multiplicative_figures_keep_three_significant_digits_and_percentages_keep_decimals(study):
    row = dict(study.profiles[1], relative_risk=0.00041234, pct=41.7504, lo=21.5473, hi=41.7504)
    row['alone'] = dict(row['alone'], odds_ratio=0.0004123, lo=0.00041234, hi=1234.5, se=0.35012)
    data, frames = publish.export_profile_profiles(dataclasses.replace(study, profiles=[row]))
    out = data['rows'][0]
    assert out['relative_risk'] == 0.000412 and out['alone']['odds_ratio'] == 0.000412
    assert out['alone']['lo'] == 0.000412 and out['alone']['hi'] == 1230.0 and out['alone']['se'] == 0.35
    assert out['pct'] == 41.75 and out['lo'] == 21.547 and out['hi'] == 41.75
    assert frames['profiles'].iloc[0]['lo_alone'] == 0.000412


def test_estimate_csv_raises_on_a_row_without_a_column(study):
    broken = dataclasses.replace(study, estimate=study.estimate | {'errors': [{'version': 'raw', 'party': 'PP'}]})
    with pytest.raises(KeyError):
        publish.export_profile_estimate(broken)


def test_estimate_csv_has_one_row_per_version_and_party(study):
    data, frames = publish.export_profile_estimate(study)
    frame = frames['estimate']
    assert list(frame.columns) == ['version', 'party', 'estimate', 'result', 'error']
    assert set(frame['version']) == set(bundle_versions()) | {'published'}
    assert not frame.duplicated(['version', 'party']).any()
    assert len(frame) == len(study.estimate['errors'])
    for key in ('versions', 'steps', 'errors', 'result', 'published', 'published_seats', 'seats', 'province_errors',
                'calibration', 'undecided'):
        assert key in data


def test_summary_sample_and_ideology_are_the_rows_of_the_study(study):
    assert publish.export_profile_summary(study)[0]['n_respondents'] == study.summary['n_respondents']
    assert publish.export_profile_summary(study)[0]['profile_counts'] == study.summary['profile_counts']
    data, frames = publish.export_profile_sample(study)
    assert frames == {} and [row['cell'] for row in data['rows']] == [row['cell'] for row in study.sample]
    assert data['rows'][0]['sample'] == pytest.approx(study.sample[0]['sample'], abs=1e-3)
    valid('perfil-voto-sample', data)
    data, frames = publish.export_profile_ideology(study)
    assert frames == {} and len(data['rows']) == len(study.ideology)


def test_meta_sources_carry_the_origin_and_the_inputs_say_whether_the_result_is_provisional(study):
    meta, _ = publish.export_profile_meta(study, prov=fake_prov(), seconds={'total': 1.0})
    assert meta['sources'][0]['label'] == ORIGIN
    assert any('Infoelectoral' in s['label'] for s in meta['sources'])
    assert meta['inputs']['provisional'] is True and meta['election']['provisional'] is True
    assert meta['title'] == 'Quién votó a quién el 29-N' and meta['study'] == 'perfil-voto'
    assert meta['commit'] == 'abc1234' and meta['seconds'] == {'total': 1.0}
    final = dataclasses.replace(study, election=study.election | {'provisional': False})
    assert publish.export_profile_meta(final, prov=fake_prov())[0]['inputs']['provisional'] is False


def test_meta_subtitle_states_the_two_errors_of_the_block_margin(study):
    summary = study.summary | {'block_margin_error_raw': 18.1, 'block_margin_error_cooked': -0.7}
    changed = dataclasses.replace(study, summary=summary)
    text = publish.export_profile_meta(changed, prov=fake_prov())[0]['subtitle']
    assert '18,1 puntos' in text and '0,7 puntos' in text and '-' not in text.replace('29-N', '')
    assert 'con los mismos datos pesados por el recuerdo de voto de 2023, 0,7 puntos' in text
    assert 'calibrados' not in text
    assert 'provisional' in text
    final = dataclasses.replace(changed, election=study.election | {'provisional': False})
    assert 'provisional' not in publish.export_profile_meta(final, prov=fake_prov())[0]['subtitle']


def test_meta_subtitle_without_the_margin_falls_back_on_a_plain_sentence(study):
    summary = study.summary | {'block_margin_error_raw': None}
    text = publish.export_profile_meta(dataclasses.replace(study, summary=summary), prov=fake_prov())[0]['subtitle']
    assert text and 'None' not in text and 'puntos' not in text


def test_public_strings_follow_the_wording_rules(study):
    meta, _ = publish.export_profile_meta(study, prov=fake_prov())
    text = ' '.join([meta['title'], meta['subtitle']] + [s['label'] for s in meta['sources']])
    assert 'empresa' not in text.lower() and ' solo ' not in text.lower() and '33,0' not in text


def test_profile_study_is_registered_but_not_live():
    assert publish.STUDY_RUNNERS['perfil-voto']['live'] is False
    assert publish.STUDY_RUNNERS['perfil-voto']['registrable'] is False
    assert publish.STUDY_TITLES['perfil-voto'] == ('Quién votó a quién el 29-N', None)
    assert publish.STUDY_RUNNERS['perfil-voto']['compute'] is publish.compute_profile_for_publish


def test_registered_study_is_not_republished_by_the_live_pipeline():
    live = [study for study in bundle.STUDIES if publish.STUDY_RUNNERS[study]['live']]
    assert 'perfil-voto' not in live


def test_compute_for_publish_reads_the_bundle_of_the_writer(built):
    from mtpy.lib.publish import profile as module
    writer = bundle.BundleWriter(built['bundle_fs'])
    study = module.compute_for_publish(built['data'], writer)
    assert study.summary['n_respondents'] == built['study'].summary['n_respondents']


def test_importing_publish_does_not_load_the_profile_package():
    code = ("import sys, mtpy.lib.publish; "
            "print(sorted(m for m in ('mtpy.lib.studies.profile', 'mtpy.lib.studies.profile.study', 'statsmodels.api') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == '[]'


def test_csv_written_by_publish_study_reads_back(built):
    frame = pd.read_csv(built['fs'].get_path(built['writer'].path(bundle.path_study_csv('perfil-voto', 'profiles'))))
    assert len(frame) == len(built['study'].profiles)
