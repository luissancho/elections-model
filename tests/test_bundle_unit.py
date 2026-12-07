"""Tests de `mtpy/lib/bundle.py`: disposición del paquete, sobre JSON y validación de esquemas."""
import copy
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mtpy.core.io import FileSystem
from mtpy.lib import bundle

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'bundle')


def load_fixture(name):
    with open(os.path.join(FIXTURES, name + '.json'), encoding='utf-8') as fh:
        return json.load(fh)


def fixed_clock():
    return datetime(2026, 10, 8, 12, 0, 0, tzinfo=timezone.utc)


def test_run_id_is_utc_and_fits_the_route_alias():
    rid = bundle.run_id(datetime(2026, 10, 8, 14, 15, 3, tzinfo=timezone.utc))
    assert rid == '20261008-141503'
    assert bundle.RUN_ID_RE.match(rid) and bundle.ROUTE_ALIAS_RE.match(rid)
    assert bundle.run_id(datetime(2026, 10, 8, 16, 0, 0, tzinfo=timezone(timedelta(hours=2)))) == '20261008-140000'
    assert bundle.RUN_ID_RE.match(bundle.run_id())
    assert bundle.iso_utc(datetime(2026, 10, 8, 14, 15, 3, tzinfo=timezone.utc)) == '2026-10-08T14:15:03Z'


def test_jsonable_cleans_nan_and_numpy_at_any_depth():
    value = {'a': np.int64(3), 'b': [float('nan'), np.float64(1.5), float('inf')], 'c': {np.int64(28): pd.Timestamp('2026-10-08')},
             'd': np.array([1.0, np.nan]), 'e': pd.NaT, 'f': (1, 2), 'g': True}
    assert bundle.jsonable(value) == {'a': 3, 'b': [None, 1.5, None], 'c': {'28': '2026-10-08'}, 'd': [1.0, None], 'e': None,
                                      'f': [1, 2], 'g': True}
    assert bundle.loads(bundle.dumps({'x': float('nan')})) == {'x': None}
    assert bundle.dumps({'a': 1}) == b'{"a":1}'
    with pytest.raises(TypeError, match='records'):
        bundle.jsonable({'df': pd.DataFrame({'a': [1]})})


def test_paths_follow_the_published_layout():
    assert bundle.path_manifest() == 'manifest.json'
    assert bundle.path_history('es') == 'runs/es/history.json'
    assert bundle.path_run('es-md', '20261008-141503') == 'runs/es-md/20261008-141503'
    assert bundle.path_part('es', '20261008-141503', 'meta') == 'runs/es/20261008-141503/meta.json'
    assert bundle.path_part('es', '20261008-141503', 'vote', mode='nowcast') == 'runs/es/20261008-141503/nowcast/vote.json'
    assert bundle.path_csv('es', '20261008-141503', 'series') == 'runs/es/20261008-141503/csv/series.csv'
    assert bundle.path_csv('es', '20261008-141503', 'vote', mode='forecast') == 'runs/es/20261008-141503/csv/forecast-vote.csv'


def test_analysis_paths_follow_the_published_layout_and_reject_bad_input():
    assert bundle.ANALYSIS_PARTS == ('meta', 'house-effects', 'herding', 'poll-errors', 'error-data', 'rating-check')
    assert set(bundle.ANALYSIS_SCHEMAS) == set(bundle.ANALYSIS_PARTS)
    assert all(name in bundle.SCHEMAS for name in bundle.ANALYSIS_SCHEMAS.values())
    assert bundle.path_analysis('es', 'meta') == 'analysis/es/meta.json'
    assert bundle.path_analysis('es-md', 'poll-errors') == 'analysis/es-md/poll-errors.json'
    assert bundle.path_analysis_csv('es', 'herding-events') == 'analysis/es/csv/herding-events.csv'
    assert bundle.path_analysis('es', 'rating-check') == 'analysis/es/rating-check.json'
    assert bundle.path_analysis_csv('es', 'rating-check-elections') == 'analysis/es/csv/rating-check-elections.csv'
    with pytest.raises(ValueError):
        bundle.path_analysis('es', 'nope')
    with pytest.raises(ValueError):
        bundle.path_analysis('es/..', 'meta')
    with pytest.raises(ValueError):
        bundle.path_analysis('es\n', 'meta')
    with pytest.raises(ValueError):
        bundle.path_analysis_csv('es', 'meta')
    with pytest.raises(ValueError):
        bundle.path_analysis_csv('ES', 'herding')


def test_analysis_exists_needs_the_meta(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    assert not writer.analysis_exists('es')
    writer.write_json(bundle.path_analysis('es', 'herding'), 'analysis-herding', load_fixture('analysis-herding')['data'], 'es')
    assert not writer.analysis_exists('es')
    writer.write_json(bundle.path_analysis('es', 'meta'), 'analysis-meta', load_fixture('analysis-meta')['data'], 'es')
    assert writer.analysis_exists('es') and not writer.analysis_exists('es-md')


def test_study_registry_is_per_study():
    assert bundle.STUDIES == ('voto-cera', 'sesgo-cis', 'rebano', 'voto-oculto', 'andorra', 'perfil-voto')
    assert bundle.STUDY_PARTS['voto-cera'] == ('meta', 'census', 'participation', 'vote', 'placement', 'prediction', 'sensitivity', 'majority', 'check')
    assert bundle.STUDY_PARTS['sesgo-cis'] == ('meta', 'summary', 'elections', 'houses', 'matrix', 'election')
    assert bundle.STUDY_SCHEMAS['voto-cera'] == {part: 'study-' + part for part in bundle.STUDY_PARTS['voto-cera']}
    assert bundle.STUDY_SCHEMAS['sesgo-cis'] == {part: 'sesgo-cis-' + part for part in bundle.STUDY_PARTS['sesgo-cis']}
    for study in bundle.STUDIES:
        assert all(name in bundle.SCHEMAS for name in bundle.STUDY_SCHEMAS[study].values())
        listed = [name for names in bundle.STUDY_CSV_OF[study].values() for name in names]
        assert sorted(listed) == sorted(bundle.STUDY_CSV[study]) and set(bundle.STUDY_CSV_OF[study]) <= set(bundle.STUDY_PARTS[study])
    assert bundle.STUDY_CSV['sesgo-cis'] == ('elections', 'houses', 'matrix', 'election-houses')
    assert bundle.path_study('sesgo-cis', 'matrix') == 'studies/sesgo-cis/matrix.json'
    assert bundle.path_study_csv('sesgo-cis', 'election-houses') == 'studies/sesgo-cis/csv/election-houses.csv'
    assert bundle.STUDY_PARTS['rebano'] == ('meta', 'summary', 'elections', 'current', 'weeks', 'chance')
    assert bundle.STUDY_SCHEMAS['rebano'] == {part: 'rebano-' + part for part in bundle.STUDY_PARTS['rebano']}
    assert bundle.STUDY_CSV['rebano'] == ('elections', 'weeks', 'robustness', 'chance')
    assert bundle.EVENT_PARTS == ('meta', 'pollsters', 'polls', 'cycle', 'ban', 'results', 'districts', 'model',
                                  'model-districts', 'series')
    assert 'districts' in bundle.EVENT_CSV and 'model-districts' in bundle.EVENT_CSV
    assert bundle.path_event('es', '2023-07-23', 'model-districts') == 'events/es/2023-07-23/model-districts.json'
    assert 'ban' in bundle.EVENT_CSV and 'ban-legal' in bundle.EVENT_CSV and 'model-ban' in bundle.EVENT_CSV
    assert bundle.SCHEMAS['event-ban'] == {'parties': list, 'columns': list, 'polls': list, 'legal': list}
    assert bundle.STUDIES[-2:] == ('andorra', 'perfil-voto')
    assert bundle.STUDY_PARTS['andorra'] == ('meta', 'summary', 'pairs', 'elections', 'cells', 'houses', 'latest')
    assert bundle.STUDY_SCHEMAS['andorra'] == {part: 'andorra-' + part for part in bundle.STUDY_PARTS['andorra']}
    assert bundle.STUDY_CSV['andorra'] == ('pairs', 'elections', 'cells', 'houses', 'latest-polls')
    assert bundle.path_study('andorra', 'pairs') == 'studies/andorra/pairs.json'
    assert bundle.path_event('es', '2023-07-23', 'ban') == 'events/es/2023-07-23/ban.json'
    assert bundle.path_study('rebano', 'current') == 'studies/rebano/current.json'
    assert bundle.path_study_csv('rebano', 'elections') == 'studies/rebano/csv/elections.csv'
    with pytest.raises(ValueError):
        bundle.path_study('rebano', 'matrix')
    assert 'voto-oculto' in bundle.STUDIES and bundle.STUDIES.index('voto-oculto') > bundle.STUDIES.index('rebano')
    assert bundle.STUDY_PARTS['voto-oculto'] == ('meta', 'summary', 'elections', 'groups')
    assert bundle.STUDY_SCHEMAS['voto-oculto'] == {part: 'voto-oculto-' + part for part in bundle.STUDY_PARTS['voto-oculto']}
    assert bundle.STUDY_CSV['voto-oculto'] == ('elections', 'groups')
    assert bundle.path_study('voto-oculto', 'groups') == 'studies/voto-oculto/groups.json'
    assert bundle.path_study_csv('voto-oculto', 'elections') == 'studies/voto-oculto/csv/elections.csv'
    with pytest.raises(ValueError):
        bundle.path_study('voto-oculto', 'houses')
    assert bundle.path_study('voto-cera', 'meta') == 'studies/voto-cera/meta.json'
    assert bundle.path_study_csv('voto-cera', 'last-seat') == 'studies/voto-cera/csv/last-seat.csv'
    for call in (lambda: bundle.path_study('nope', 'meta'), lambda: bundle.path_study('voto-cera', 'summary'),
                 lambda: bundle.path_study('sesgo-cis', 'census'), lambda: bundle.path_study('Voto-Cera', 'meta'),
                 lambda: bundle.path_study('voto-cera/..', 'meta'), lambda: bundle.path_study_csv('voto-cera\n', 'check'),
                 lambda: bundle.path_study_csv('sesgo-cis', 'check'), lambda: bundle.path_study_csv('voto-cera', 'houses')):
        with pytest.raises(ValueError):
            call()


def test_study_exists_needs_the_meta(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    assert not writer.study_exists('voto-cera')
    writer.write_json(bundle.path_study('voto-cera', 'census'), 'study-census', {
        'series': {}, 'marks': [], 'periods': {}, 'provinces': [], 'countries': [], 'origins': [], 'exposure': [],
        'election_provinces': [], 'election_countries': []}, None)
    assert not writer.study_exists('voto-cera')
    writer.write_json(bundle.path_study('voto-cera', 'meta'), 'study-meta', {
        'study': 'voto-cera', 'title': 't', 'subtitle': 's', 'election': {}, 'registered_at': None,
        'registered_commit': None, 'registered': None, 'registered_changed_at': None, 'checked_at': None,
        'params': {}, 'sources': [], 'series_last': '2026-09', 'regression': {}, 'commit': None, 'dirty': False,
        'versions': {}, 'seconds': {}}, None)
    assert writer.study_exists('voto-cera')


def test_event_paths_follow_the_published_layout_and_reject_bad_input():
    assert all(schema in bundle.SCHEMAS for schema in bundle.EVENT_SCHEMAS.values())
    assert bundle.path_event_csv('es', '2023-07-23', 'series') == 'events/es/2023-07-23/csv/series.csv'
    assert bundle.SCHEMAS['event-series'] == {'horizon': int, 'dates': list, 'parties': list, 'mean': dict, 'lo': dict, 'hi': dict,
                                              'blocks': dict, 'first_polls': dict}
    assert bundle.path_event('es', '2023-07-23', 'meta') == 'events/es/2023-07-23/meta.json'
    assert bundle.path_event_csv('es-md', '2023-07-23', 'model-shares') == 'events/es-md/2023-07-23/csv/model-shares.csv'
    for call in (lambda: bundle.path_event('es', '2023-7-23', 'meta'), lambda: bundle.path_event('es', '2023-07-23', 'nope'),
                 lambda: bundle.path_event_csv('es', '2023-07-23', 'meta'), lambda: bundle.path_event('ES', '2023-07-23', 'meta')):
        with pytest.raises(ValueError):
            call()


def test_list_events_and_event_exists_need_the_meta(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    assert writer.list_events('es') == [] and not writer.event_exists('es', '2023-07-23')
    data = load_fixture('event-results')['data']
    for date in ('2023-07-23', '2019-11-10'):
        writer.write_json(bundle.path_event('es', date, 'results'), 'event-results', data, 'es')
    assert writer.list_events('es') == [] and not writer.event_exists('es', '2023-07-23')
    for date in ('2023-07-23', '2019-11-10'):
        writer.write_json(bundle.path_event('es', date, 'meta'), 'event-meta', load_fixture('event-meta')['data'], 'es')
    assert writer.list_events('es') == ['2019-11-10', '2023-07-23'] and writer.event_exists('es', '2023-07-23')
    assert writer.list_events('es-md') == []


def test_list_event_dates_lists_the_date_folders_without_reading_metas(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    assert writer.list_event_dates('es') == []
    data = load_fixture('event-results')['data']
    for date in ('2023-07-23', '2019-11-10'):
        writer.write_json(bundle.path_event('es', date, 'results'), 'event-results', data, 'es')
    assert writer.list_event_dates('es') == ['2019-11-10', '2023-07-23'] and writer.list_events('es') == []
    with pytest.raises(ValueError):
        writer.list_event_dates('../x')


def test_envelope_has_the_common_keys():
    env = bundle.envelope('vote', {'x': 1}, 'es', run_id='20261008-141503', mode='nowcast', generated_at='2026-10-08T14:15:03Z')
    assert env == {'schema': 'vote@1', 'contract': 1, 'scope': 'es', 'run_id': '20261008-141503', 'mode': 'nowcast',
                   'generated_at': '2026-10-08T14:15:03Z', 'data': {'x': 1}}
    assert bundle.envelope('manifest', {}, None)['generated_at'].endswith('Z')


@pytest.mark.parametrize('name', sorted(bundle.SCHEMAS))
def test_validate_accepts_every_fixture_and_rejects_a_missing_key(name):
    obj = load_fixture(name)
    assert bundle.validate(name, obj) is obj
    broken = copy.deepcopy(obj)
    key = next(iter(bundle.SCHEMAS[name]))
    del broken['data'][key]
    with pytest.raises(ValueError, match='missing keys'):
        bundle.validate(name, broken)


def test_headline_requires_the_backfill_flag():
    obj = load_fixture('headline')
    del obj['data']['backfill']
    with pytest.raises(ValueError, match='missing keys'):
        bundle.validate('headline', obj)


def test_validate_checks_the_envelope():
    obj = load_fixture('vote')
    with pytest.raises(ValueError, match='schema'):
        bundle.validate('summary', obj)
    with pytest.raises(ValueError, match='run_id'):
        bundle.validate('vote', {**obj, 'run_id': '2026-10-08'})
    with pytest.raises(ValueError, match='mode'):
        bundle.validate('vote', {**obj, 'mode': None})
    with pytest.raises(ValueError, match='wrong type for horizon'):
        bundle.validate('vote', {**obj, 'data': {**obj['data'], 'horizon': '0'}})
    with pytest.raises(ValueError, match='unknown schema'):
        bundle.validate('nope', obj)


def test_writer_round_trip_and_csv(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)), clock=fixed_clock)
    data = load_fixture('vote')['data']
    name = writer.write_json(bundle.path_part('es', '20261008-120000', 'vote', 'nowcast'), 'vote', data, 'es',
                             run_id='20261008-120000', mode='nowcast')
    assert name == 'runs/es/20261008-120000/nowcast/vote.json'
    assert (tmp_path / 'site' / 'v1' / name).exists()
    env = bundle.BundleReader(FileSystem(str(tmp_path))).read_json(name)
    assert env['generated_at'] == '2026-10-08T12:00:00Z' and env['data'] == data
    writer.write_csv(bundle.path_csv('es', '20261008-120000', 'vote', 'nowcast'), pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']}))
    assert (tmp_path / 'site' / 'v1' / 'runs' / 'es' / '20261008-120000' / 'csv' / 'nowcast-vote.csv').read_bytes() == b'a,b\n1,x\n2,y\n'


def test_writer_validates_before_writing(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    with pytest.raises(ValueError, match='missing keys'):
        writer.write_json('runs/es/20261008-120000/nowcast/vote.json', 'vote', {'horizon': 0}, 'es', run_id='20261008-120000', mode='nowcast')
    assert not (tmp_path / 'site').exists()


def test_list_runs_keeps_only_complete_runs(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)), prefix=bundle.DRY_PREFIX)
    assert writer.list_runs('es') == []
    headline = load_fixture('headline')['data']
    for rid in ('20261008-120001', '20261007-090000'):
        writer.write_json(bundle.path_part('es', rid, 'headline'), 'headline', {**headline, 'run_id': rid}, 'es', run_id=rid)
    writer.write_json(bundle.path_part('es', '20261008-130000', 'meta'), 'meta', load_fixture('meta')['data'], 'es', run_id='20261008-130000')
    (tmp_path / 'site-dry' / 'v1' / 'runs' / 'es' / 'history.json').write_text('{}')
    assert writer.list_runs('es') == ['20261007-090000', '20261008-120001']
    assert writer.exists('runs/es/20261008-130000/meta.json')


def test_begin_run_refuses_an_existing_run(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    writer.begin_run('es', '20261008-120000')
    writer.write_json(bundle.path_part('es', '20261008-120000', 'meta'), 'meta', load_fixture('meta')['data'], 'es', run_id='20261008-120000')
    with pytest.raises(FileExistsError):
        writer.begin_run('es', '20261008-120000')
    writer.remove(bundle.path_run('es', '20261008-120000'))
    writer.begin_run('es', '20261008-120000')


def test_backtest_paths_follow_the_published_layout_and_reject_bad_input():
    assert bundle.BACKTEST_PARTS == ('meta', 'metrics', 'by-horizon', 'blocks', 'shares', 'seats', 'calibration')
    assert bundle.BACKTEST_CSV == ('metrics', 'by-horizon', 'blocks', 'shares', 'seats', 'calibration')
    assert bundle.path_backtest('es', 'meta') == 'backtest/es/meta.json'
    assert bundle.path_backtest('es-md', 'by-horizon') == 'backtest/es-md/by-horizon.json'
    assert bundle.path_backtest_csv('es', 'seats') == 'backtest/es/csv/seats.csv'
    with pytest.raises(ValueError, match='unknown backtest file'):
        bundle.path_backtest('es', 'nope')
    with pytest.raises(ValueError, match='invalid scope'):
        bundle.path_backtest('es/..', 'meta')
    with pytest.raises(ValueError):
        bundle.path_backtest_csv('es', 'meta')


def test_backtest_calibration_part_has_its_schema_and_its_csv_twin(tmp_path):
    """La parte `calibration` (el PIT de cada celda del backtest) se escribe y se lee como las demás tablas."""
    assert bundle.BACKTEST_SCHEMAS['calibration'] == 'backtest-calibration'
    assert bundle.path_backtest('es-md', 'calibration') == 'backtest/es-md/calibration.json'
    assert bundle.path_backtest_csv('es', 'calibration') == 'backtest/es/csv/calibration.csv'
    obj = load_fixture('backtest-calibration')
    assert bundle.validate('backtest-calibration', obj) is obj
    columns = set(obj['data']['columns'])
    assert {'event_date', 'horizon', 'kind', 'mode', 'party', 'main', 'official', 'model', 'pit'} <= columns
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)), clock=fixed_clock)
    writer.write_json(bundle.path_backtest('es', 'calibration'), 'backtest-calibration', obj['data'], 'es')
    assert writer.read_json(bundle.path_backtest('es', 'calibration'))['data'] == obj['data']
    bad = copy.deepcopy(obj)
    del bad['data']['rows']
    with pytest.raises(ValueError):
        bundle.validate('backtest-calibration', bad)


def test_list_backtests_lists_the_scopes_with_a_meta(tmp_path):
    reader = bundle.BundleReader(FileSystem(str(tmp_path)))
    assert reader.list_backtests() == []
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)), clock=fixed_clock)
    meta, seats = load_fixture('backtest-meta')['data'], load_fixture('backtest-seats')['data']
    for scope in ('es-md', 'es'):
        writer.write_json(bundle.path_backtest(scope, 'meta'), 'backtest-meta', meta, scope)
    writer.write_json(bundle.path_backtest('es-an', 'seats'), 'backtest-seats', seats, 'es-an')
    assert reader.list_backtests() == ['es', 'es-md']  # es-an, sin `meta`, está a medio publicar


def test_backtest_exists_needs_the_meta(tmp_path):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)), clock=fixed_clock)
    assert not writer.backtest_exists('es')
    writer.write_json(bundle.path_backtest('es', 'seats'), 'backtest-seats', load_fixture('backtest-seats')['data'], 'es')
    assert not writer.backtest_exists('es')
    writer.write_json(bundle.path_backtest('es', 'meta'), 'backtest-meta', load_fixture('backtest-meta')['data'], 'es')
    assert writer.backtest_exists('es') and not writer.backtest_exists('es-md')


@pytest.mark.parametrize('study, part', [(study, part) for study in bundle.STUDIES for part in bundle.STUDY_PARTS[study]],
                         ids=lambda value: value)
def test_study_schemas_validate_the_fixtures(study, part):
    name = bundle.STUDY_SCHEMAS[study][part]
    obj = load_fixture(name)
    assert bundle.validate(name, obj) is obj and obj['schema'] == f'{name}@1'
    assert obj['scope'] is None and obj['data']


def test_study_meta_rejects_a_registration_that_is_not_a_dict():
    obj = copy.deepcopy(load_fixture('study-meta'))
    obj['data']['registered'] = 'x'
    with pytest.raises(ValueError):
        bundle.validate('study-meta', obj)
