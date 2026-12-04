"""Tests de `mtpy/lib/publish/` sin base de datos: exportadores sobre el Simulator sintético de `tests/fakes.py`."""
import json
import math
import os
import warnings
import zoneinfo
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mtpy.core.io import FileSystem
from mtpy.lib import bundle, data, publish
from mtpy.lib.forecaster import NoPollsError
from tests.fakes import (BACKTEST_HORIZONS, BMAPS, NAMES, REGIONS, FakeComputer, FakePollSeries, FakeSimulator, RecordingFileSystem, synthetic_analysis, synthetic_provinces,
                         synthetic_backtest, synthetic_ban, synthetic_cycle, synthetic_legal, synthetic_event, synthetic_simulator, write_backtest_source, CYCLE_SEATS,
                         synthetic_rating_check)


def valid(name, data, mode='nowcast'):
    """El `data` exportado, limpio como lo escribe el paquete, pasa `validate` y vuelve sin NaN."""
    env = bundle.jsonable(bundle.envelope(name, data, 'es', run_id='20261008-120000', mode=mode,
                                          generated_at='2026-10-08T12:00:00Z'))
    return bundle.validate(name, env)['data']


def test_export_vote_rows_are_rounded_and_ordered():
    data, frame = publish.export_vote(synthetic_simulator())
    data = valid('vote', data)
    assert data['horizon'] == 0 and data['when'] == '2026-10-05'
    assert [r['name'] for r in data['rows']] == NAMES
    row = data['rows'][0]
    assert row['pct'] == 40.0 and row['lo'] <= row['pct'] <= row['hi']
    assert all(round(r['pct'], 2) == r['pct'] for r in data['rows'])
    assert list(frame.columns) == ['name', 'pct', 'sd', 'lo', 'hi']


def test_export_summary_groups_and_probabilities():
    sim = synthetic_simulator()
    data, frame = publish.export_summary(sim)
    data = valid('summary', data)
    assert data['n_seats'] == 10 and data['majority'] == 6
    assert [r['name'] for r in data['parties']] == NAMES
    assert sum(data['totals'].values()) == 10
    assert set(data['p_majority']) == {'Derecha', 'Izquierda'}
    assert all(0 <= p <= 1 for p in data['p_majority'].values())
    assert set(data['parties'][0]) == {'name', 'pct', 'pct_mean', 'pct_lo', 'pct_hi', 'seats', 'seats_mean', 'seats_median',
                                       'seats_lo', 'seats_hi', 'seats_min', 'seats_max', 'p_seats', 'p_majority', 'p_first'}
    assert all(round(r['p_first'], 3) == r['p_first'] for r in data['parties'])
    assert all(isinstance(r['seats'], int) for r in data['parties'])
    assert sorted(frame['group'].unique()) == ['blocks', 'parties', 'vs']


def test_export_summary_writes_null_for_a_block_without_parties():
    sim = synthetic_simulator()
    sim.model.bmaps = {**sim.model.bmaps, 'vs': {'Derecha': ['PP', 'VOX'], 'Nadie': ['UP']}}
    data, _ = publish.export_summary(sim)
    data = valid('summary', data)
    nobody = [r for r in data['vs'] if r['name'] == 'Nadie'][0]
    assert nobody['p_first'] is None and nobody['seats_mean'] is None
    assert nobody['seats'] is None
    assert data['p_majority']['Nadie'] is None


def test_export_dist_rows_sum_the_chamber():
    data, frame = publish.export_dist(synthetic_simulator(n_sim=50))
    data = valid('dist', data)
    assert data['parties'] == NAMES and len(data['seats']) == 50
    assert all(sum(row) == 10 for row in data['seats'])
    assert frame.shape == (50, 3)


def test_export_districts_excludes_the_total_region():
    data, frame = publish.export_districts(synthetic_simulator())
    data = valid('districts', data)
    assert [r['id'] for r in data['regions']] == [28, 8]
    assert [r['seats'] for r in data['regions']][0] == 6
    assert len(data['rows']) == 2 * len(NAMES)
    assert set(data['rows'][0]) == {'region_id', 'region', 'name', 'pct', 'pct_lo', 'pct_hi', 'seats', 'seats_median', 'seats_mean',
                                    'seats_lo', 'seats_hi', 'p_seats'}
    assert frame.shape[0] == 6
    assert all(isinstance(r['seats'], int) for r in data['rows'])
    assert all(isinstance(r['seats_median'], float) for r in data['rows'])


def test_export_districts_carries_the_community_and_the_votes():
    communities = {28: {'code': 13, 'name': 'Madrid'}, 8: {'code': 9, 'name': 'Cataluña'}}
    result = valid('districts', publish.export_districts(synthetic_simulator(), communities=communities)[0])
    assert result['regions'][0] == {'id': 28, 'name': 'Madrid', 'seats': 6, 'community': {'code': 13, 'name': 'Madrid'}, 'votes': 600}
    assert result['regions'][1]['community'] == {'code': 9, 'name': 'Cataluña'} and result['regions'][1]['votes'] == 400
    bare = valid('districts', publish.export_districts(synthetic_simulator())[0])
    assert bare['regions'][0]['community'] is None and bare['regions'][0]['votes'] == 600


def test_export_districts_takes_the_votes_from_the_previous_election():
    # The totals of the upcoming election carry no votes (the loader only fills its seats): the votes of
    # `districts.regions` are the valid votes of the previous election, `sim.prev_totals`, as integers
    sim = synthetic_simulator()
    assert sim.reg_totals['votes'].isnull().all()
    sim.prev_totals.loc[28, 'votes'] = 600.4
    result = valid('districts', publish.export_districts(sim)[0])
    assert [r['votes'] for r in result['regions']] == [600, 400]
    assert all(isinstance(r['votes'], int) for r in result['regions'])


def test_district_communities_come_from_the_catalogue_and_are_null_in_their_own_scope(fresh_app):
    fresh_app.set('data', FileSystem(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')))
    national = data.get_district_communities('es')
    assert len(national) == 52 and national[1] == {'code': 16, 'name': 'País Vasco'} and national[28] == {'code': 13, 'name': 'Madrid'}
    assert data.get_district_communities('es-pv') == {1: None, 20: None, 48: None}


def test_without_the_catalogue_the_districts_carry_no_community(fresh_app):
    assert publish.forecast.district_communities('es') == {}
    communities = publish.forecast.district_communities('es')
    regions = valid('districts', publish.export_districts(synthetic_simulator(), communities)[0])['regions']
    assert [r['community'] for r in regions] == [None, None] and [r['votes'] for r in regions] == [600, 400]


def test_a_missing_catalogue_raises_instead_of_falling_back(fresh_app, tmp_path):
    fresh_app.set('data', FileSystem(str(tmp_path)))
    with pytest.raises(FileNotFoundError):
        publish.forecast.district_communities('es')


def test_export_scenario_is_the_central_allocation_and_old_runs_still_validate():
    sim = synthetic_simulator()
    data, frame = publish.export_scenario(sim)
    data = valid('scenario', data)
    assert 'simulation' not in data
    assert [r['region_id'] for r in data['rows']] == REGIONS and data['rows'][0]['region'] == 'es'
    assert [r['seats'] for r in data['rows']] == [[5, 4, 1], [3, 2, 1], [2, 2, 0]]
    assert list(frame.columns) == ['region_id', 'region'] + NAMES
    old = valid('scenario', {'simulation': 0, 'parties': NAMES, 'rows': data['rows']})
    assert old['simulation'] == 0


def test_districts_seats_are_the_central_allocation_of_the_scenario():
    sim = synthetic_simulator()
    scenario = valid('scenario', publish.export_scenario(sim)[0])
    districts = valid('districts', publish.export_districts(sim)[0])
    summary = valid('summary', publish.export_summary(sim)[0])
    by_region = {r['region_id']: dict(zip(scenario['parties'], r['seats'])) for r in scenario['rows']}
    assert all(by_region[row['region_id']][row['name']] == row['seats'] for row in districts['rows'])
    assert summary['totals'] == by_region[0]


def test_export_projection_follows_the_mode():
    data, frame = publish.export_projection(synthetic_simulator())
    data = valid('projection', data)
    assert data['dates'] == ['2026-10-05'] and set(data['groups']) == {'parties', 'vs', 'blocks'}
    assert data['groups']['parties']['names'] == NAMES and len(data['groups']['parties']['mean']['PP']) == 1
    assert data['groups']['vs']['mean']['Derecha'][0] == pytest.approx(55.0, abs=0.01)
    data, frame = publish.export_projection(synthetic_simulator(mode='forecast'))
    data = valid('projection', data, mode='forecast')
    assert len(data['dates']) == 56 and data['dates'][-1] == '2026-11-29'
    assert list(frame.columns) == ['date', 'group', 'name', 'mean', 'lo', 'hi'] and frame.shape[0] == 56 * (3 + 2 + 3)


def test_headline_mode_combines_vote_and_seats():
    sim = synthetic_simulator(mode='forecast')
    head = bundle.jsonable(publish.headline_mode(sim))
    assert [p['name'] for p in head['parties']] == NAMES
    assert set(head['parties'][0]) == {'name', 'pct', 'lo', 'hi', 'seats', 'seats_lo', 'seats_hi', 'p_first'}
    assert sum(p['seats'] for p in head['parties']) == 10
    assert head['parties'][0]['hi'] > publish.export_vote(synthetic_simulator())[0]['rows'][0]['hi'] - 1e-9
    assert set(head['p_majority']) == {'Derecha', 'Izquierda'}


def test_export_series_stops_at_the_last_fitted_day():
    sim = synthetic_simulator()
    data, frame = publish.export_series(sim.model, NAMES)
    data = valid('series', data, mode=None)
    assert data['dates'][0] == '2026-09-01' and data['dates'][-1] == '2026-10-05'
    assert data['parties'] == NAMES and len(data['mean']['PP']) == len(data['dates'])
    assert data['lo']['PP'][0] == 38.0 and data['hi']['PP'][0] == 42.0
    assert list(frame.columns) == ['date', 'name', 'kind', 'mean', 'lo', 'hi'] and frame.shape[0] == 35 * 3


def test_export_series_publishes_the_fitted_blocks_and_the_entries():
    """Con bloques, la serie lleva Izquierda y Derecha ajustados (Otros no: lo calcula la web), alineados a las fechas
    de los partidos y ajustados con el mismo alcance (`max_fc`), y las entradas de partidos a mitad de ciclo."""
    sim = synthetic_simulator()
    blocks = {'Izquierda': ['PSOE'], 'Derecha': ['PP', 'VOX'], 'Otros': []}
    data, frame = publish.export_series(sim.model, NAMES, end='2026-10-03', blocks=blocks)
    data = valid('series', data, mode=None)
    assert data['blocks']['parties'] == ['Izquierda', 'Derecha']
    assert data['blocks']['mean']['Derecha'] == [55.0] * 33 and data['blocks']['lo']['Derecha'][0] == 54.0
    assert len(data['blocks']['mean']['Izquierda']) == len(data['dates'])
    assert data['first_polls'] == {'VOX': '2026-09-19'} and sim.model.calls[-1] == ('fit_groups', 10)
    assert list(frame.columns) == ['date', 'name', 'kind', 'mean', 'lo', 'hi']
    assert frame.shape[0] == 33 * 3 + 33 * 2 and list(frame['kind'].unique()) == ['party', 'block']


def test_export_series_does_not_mark_a_party_without_a_line():
    """Un partido sin línea (menos de tres sondeos) no tiene leyenda: su entrada no se marca."""
    sim = synthetic_simulator()
    sim.model.forecast['VOX'] = np.nan
    data, _ = publish.export_series(sim.model, NAMES, blocks={'Izquierda': ['PSOE'], 'Derecha': ['PP', 'VOX']})
    assert data['first_polls'] == {}


def test_export_series_without_blocks_has_empty_blocks_and_no_entries():
    data, frame = publish.export_series(synthetic_simulator().model, NAMES)
    data = valid('series', data, mode=None)
    assert data['blocks'] == {'parties': [], 'mean': {}, 'lo': {}, 'hi': {}} and data['first_polls'] == {}
    assert set(frame['kind']) == {'party'}


def test_export_series_without_statistics_gives_null_bounds():
    sim = synthetic_simulator()
    sim.model.fc_stat['VOX'] = None
    data, _ = publish.export_series(sim.model, NAMES)
    assert valid('series', data, mode=None)['lo']['VOX'] == [None] * 35


def test_export_series_cuts_at_the_end_given():
    """`end` corta la serie ese día incluido; un `end` posterior al último día ajustado no cambia nada."""
    sim = synthetic_simulator()
    data, frame = publish.export_series(sim.model, NAMES, end='2026-10-03')
    assert data['dates'][0] == '2026-09-01' and data['dates'][-1] == '2026-10-03' and len(data['dates']) == 33
    assert frame.shape[0] == 33 * 3 and frame['date'].max() == '2026-10-03'
    assert publish.export_series(sim.model, NAMES, end=pd.Timestamp('2026-12-31'))[0]['dates'][-1] == '2026-10-05'


def test_export_polls_keeps_the_published_figures_and_the_previous_result():
    sim = synthetic_simulator()
    data, frame = publish.export_polls(sim.model, NAMES)
    data = valid('polls', data, mode=None)
    assert data['columns'] == publish.RUN_POLL_COLUMNS and len(data['polls']) == 6
    first = data['polls'][0]
    assert first['date'] == '2026-09-05' and first['pollster'] == 'CIS' and first['sponsor'] is None and first['PP'] == 41.0
    assert data['polls'][2]['VOX'] is None
    assert data['results'] == [{'date': '2023-07-23', 'PP': 33.1, 'PSOE': 31.7, 'VOX': 12.4}]
    seat_columns = [c + n for n in NAMES for c in ('seats_min_', 'seats_max_')]
    assert sorted(frame.columns) == sorted(publish.RUN_POLL_COLUMNS + NAMES + seat_columns)
    assert all('seats' not in poll for poll in data['polls']) and frame['seats_min_PP'].isna().all()


def test_export_polls_carries_the_pollsters_seat_projections():
    sim = synthetic_simulator()
    seats = {('2026-09-05', 1, 0): {'PP': [140, 142], 'PSOE': [100, 100], 'OTRO': [1, 1]}, ('2026-09-12', 2, 0): {'VOX': [30, 30]}}
    data, frame = publish.export_polls(sim.model, NAMES, seats=seats)
    data = valid('polls', data, mode=None)
    assert data['polls'][0]['seats'] == {'PP': [140, 142], 'PSOE': [100, 100]}  # sólo los partidos exportados
    assert data['polls'][1]['seats'] == {'VOX': [30, 30]} and 'seats' not in data['polls'][2]
    assert frame.loc[0, 'seats_min_PP'] == 140 and frame.loc[0, 'seats_max_PP'] == 142 and pd.isna(frame.loc[0, 'seats_min_VOX'])
    assert frame.loc[1, 'seats_min_VOX'] == 30 and str(frame['seats_min_PP'].dtype) == 'Int64'
    # `poll_seats`: el doble sin `load_poll_seats` no publica nada; con él, lo que devuelva
    assert publish.poll_seats(sim.model) == {}
    sim.model.load_poll_seats = lambda: seats
    assert publish.poll_seats(sim.model) is seats


def test_export_poll_rows_builds_the_table_at_once_without_fragmenting_it():
    """Con más de cien partidos la tabla se monta de una vez (cuotas y escaños por `concat`), sin el
    `PerformanceWarning` de pandas por insertar columna a columna, y con el orden de columnas del contrato."""
    names = ['P%d' % i for i in range(120)]
    polls = pd.DataFrame({'date': pd.to_datetime(['2026-10-01', '2026-10-02']), 'pollster_id': [1, 2],
                          'sponsor_id': [None, 3], 'weight': [0.5, 0.25], **{n: [10.123, 20.456] for n in names}})
    seats = {('2026-10-01', 1, 0): {'P0': [1, 2]}, ('2026-10-02', 2, 3): {'P119': [5, 7]}}
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.PerformanceWarning)
        records, frame = publish.forecast.export_poll_rows(polls, names, seats=seats)
    assert records[0]['seats'] == {'P0': [1, 2]} and records[1]['seats'] == {'P119': [5, 7]}
    assert records[0]['P0'] == 10.12 and records[0]['sponsor'] is None
    assert list(frame.columns) == publish.POLL_COLUMNS + names + [c + n for n in names for c in ('seats_min_', 'seats_max_')]
    assert frame.loc[0, 'seats_max_P0'] == 2 and frame.loc[1, 'seats_min_P119'] == 5 and pd.isna(frame.loc[1, 'seats_min_P0'])
    assert str(frame['seats_min_P0'].dtype) == 'Int64' and frame.loc[1, 'weight'] == 0.25


def test_export_poll_rows_publishes_the_weight_factors_and_the_source():
    """Enmienda 2026-11-09: `polls` lleva los tres factores del peso (a 3 decimales) y la fuente; lo que la serie no
    trae sale nulo, así que un sondeo sin `url` ni factores se publica igual."""
    polls = pd.DataFrame({'date': pd.to_datetime(['2026-10-01', '2026-10-02']), 'pollster_id': [1, 2], 'sponsor_id': [None, 3],
                          'weight': [0.5, 0.25], 'weight_over': [1.0, 0.5], 'weight_sample': [0.51234, 0.5],
                          'weight_rating': [1.0, 1.0], 'url': ['https://x.test/a', None], 'PP': [30.0, 31.0]})
    records, frame = publish.forecast.export_poll_rows(polls, ['PP'])
    assert publish.POLL_COLUMNS == ['date', 'pollster_id', 'pollster', 'sponsor', 'start_date', 'end_date', 'sample_size',
                                    'mtype', 'rating', 'weight', 'weight_over', 'weight_sample', 'weight_rating', 'url']
    assert records[0]['weight_over'] == 1.0 and records[0]['weight_sample'] == 0.512 and records[0]['url'] == 'https://x.test/a'
    assert records[1]['url'] is None and records[1]['weight_rating'] == 1.0
    assert list(frame.columns)[:14] == publish.POLL_COLUMNS
    bare = pd.DataFrame({'date': pd.to_datetime(['2026-10-01']), 'pollster_id': [1], 'sponsor_id': [None], 'weight': [0.5], 'PP': [30.0]})
    records, _ = publish.forecast.export_poll_rows(bare, ['PP'])
    assert pd.isna(records[0]['weight_over']) and pd.isna(records[0]['weight_rating']) and records[0]['url'] is None


def test_export_polls_publishes_the_methodology_factor_of_the_polls_of_a_run():
    """Enmienda 2026-11-30: los sondeos de un run llevan además `weight_mtype`, el factor del tipo de metodología
    (0,13 en las llamadas automáticas, 1 en el resto), a 3 decimales y después de los otros factores; los sondeos de
    una elección pasada (`publish.events`) no tienen ese factor y conservan sus 14 columnas."""
    assert publish.RUN_POLL_COLUMNS == publish.POLL_COLUMNS + ['weight_mtype']
    polls = pd.DataFrame({'date': pd.to_datetime(['2026-10-01', '2026-10-02']), 'pollster_id': [1, 2], 'sponsor_id': [None, 3],
                          'weight': [0.13, 0.25], 'weight_over': [1.0, 0.5], 'weight_sample': [1.0, 0.5],
                          'weight_rating': [1.0, 1.0], 'weight_mtype': [0.13004, 1.0], 'PP': [30.0, 31.0]})
    records, frame = publish.forecast.export_poll_rows(polls, ['PP'], columns=publish.RUN_POLL_COLUMNS)
    assert [record['weight_mtype'] for record in records] == [0.13, 1.0]
    assert list(frame.columns)[:15] == publish.RUN_POLL_COLUMNS and list(frame.columns)[15] == 'PP'
    records, frame = publish.forecast.export_poll_rows(polls, ['PP'])
    assert 'weight_mtype' not in records[0] and list(frame.columns)[:14] == publish.POLL_COLUMNS
    # Una serie sin el factor (un promedio anterior a la enmienda) lo publica nulo, como los demás factores
    records, _ = publish.forecast.export_poll_rows(polls.drop(columns='weight_mtype'), ['PP'], columns=publish.RUN_POLL_COLUMNS)
    assert records[0]['weight_mtype'] is None or pd.isna(records[0]['weight_mtype'])

    sim = synthetic_simulator()
    series = sim.model.fc_series_raw
    series['weight_mtype'] = [1.0, 1.0, 1.0, 0.13, 1.0, 1.0]
    data, frame = publish.export_polls(sim.model, NAMES)
    data = valid('polls', data, mode=None)
    assert [poll['weight_mtype'] for poll in data['polls']] == [1.0, 1.0, 1.0, 0.13, 1.0, 1.0]
    assert frame['weight_mtype'].tolist() == [1.0, 1.0, 1.0, 0.13, 1.0, 1.0]


def test_forecaster_load_poll_seats_pairs_min_and_max_by_poll(monkeypatch):
    import types
    from mtpy.lib import forecaster as fc_module
    frames = {
        'seats_min': pd.DataFrame({'date': pd.to_datetime(['2026-09-05', '2026-09-12']), 'pollster_id': [1, 2], 'sponsor_id': [0, 5],
                                   'pollster': ['CIS', 'GAD3'], 'PP': [140, np.nan], 'PSOE': [100, np.nan]}),
        'seats_max': pd.DataFrame({'date': pd.to_datetime(['2026-09-05', '2026-09-12']), 'pollster_id': [1, 2], 'sponsor_id': [0, 5],
                                   'pollster': ['CIS', 'GAD3'], 'PP': [142, np.nan], 'PSOE': [np.nan, np.nan]}),
    }
    calls = []

    def fake_series(**kwargs):
        calls.append(kwargs)
        return frames[kwargs['metric']].copy()

    monkeypatch.setattr(fc_module, 'get_poll_series', fake_series)
    fake = types.SimpleNamespace(scope='es', date_end=pd.Timestamp('2026-11-29'), drange=(6, None), drop_mtypes=['exit'],
                                 parties=pd.DataFrame({'name': ['PP', 'PSOE', 'VOX']}))
    out = fc_module.Forecaster.load_poll_seats(fake)
    assert out == {('2026-09-05', 1, 0): {'PP': [140, 142], 'PSOE': [100, 100]}}  # sin máximo, el mínimo repetido
    assert [c['metric'] for c in calls] == ['seats_min', 'seats_max']
    assert calls[0]['scope'] == 'es' and calls[0]['event_dates'] == ['2026-11-29'] and calls[0]['drange'] == (6, None)
    assert calls[0]['drop_mtypes'] == ['exit']


def test_forecaster_load_poll_seats_sums_the_labels_of_each_block(monkeypatch):
    # Los escaños se publican por serie, como el porcentaje (`group_results`): FA suma las etiquetas que hereda
    # por el smap (SUMAR antes de existir FA, FV cuando la casa da Compromís aparte: 40dB 4-11, FA 4-8 + FV 3)
    import types
    from mtpy.lib import forecaster as fc_module
    dates = pd.to_datetime(['2026-10-11', '2026-11-04', '2026-11-05'])
    frames = {
        'seats_min': pd.DataFrame({'date': dates, 'pollster_id': [10, 15, 2], 'sponsor_id': [6, 11, 62],
                                   'FA': [np.nan, 4, 12], 'SUMAR': [8, np.nan, np.nan], 'FV': [np.nan, 3, np.nan],
                                   'UP': [2, 0, 1]}),
        'seats_max': pd.DataFrame({'date': dates, 'pollster_id': [10, 15, 2], 'sponsor_id': [6, 11, 62],
                                   'FA': [np.nan, 8, 12], 'SUMAR': [8, np.nan, np.nan], 'FV': [np.nan, 3, np.nan],
                                   'UP': [2, 0, 1]}),
    }
    monkeypatch.setattr(fc_module, 'get_poll_series', lambda **kwargs: frames[kwargs['metric']].copy())
    blocks = pd.DataFrame({'parties': [['FA', 'SUMAR', 'FV'], ['UP']]}, index=['FA', 'UP'])
    fake = types.SimpleNamespace(scope='es', date_end=pd.Timestamp('2026-11-29'), drange=None, drop_mtypes=None,
                                 parties=pd.DataFrame({'name': ['FA', 'SUMAR', 'FV', 'UP']}), blocks=blocks)
    out = fc_module.Forecaster.load_poll_seats(fake)
    assert out == {
        ('2026-10-11', 10, 6): {'FA': [8, 8], 'UP': [2, 2]},
        ('2026-11-04', 15, 11): {'FA': [7, 11], 'UP': [0, 0]},
        ('2026-11-05', 2, 62): {'FA': [12, 12], 'UP': [1, 1]},
    }


def test_export_fan_house_effects_and_dispersion():
    sim = synthetic_simulator()
    fan, _ = publish.export_fan(sim)
    fan = valid('fan', fan, mode=None)
    assert fan['horizons'] == [0, 7, 14, 30, 55] and len(fan['rows']) == 5 * 3
    # the three pieces of the margin and the dof travel with the fan (2026-10-25)
    assert set(fan['rows'][0]) == {'name', 'horizon', 'mean', 'sd', 'lo', 'hi', 'err', 'pct_err', 'drift', 'dof'}
    assert fan['rows'][0]['dof'] == 38 and fan['rows'][0]['drift'] == 0.0 and fan['rows'][0]['err'] == 1.5
    assert list(publish.export_fan(sim)[1].columns) == ['name', 'horizon', 'mean', 'sd', 'lo', 'hi', 'err', 'pct_err', 'drift', 'dof']
    he, frame = publish.export_house_effects(sim.model)
    he = valid('house-effects', he, mode=None)
    assert len(he['rows']) == 4 and he['rows'][1]['prior'] is None and he['rows'][0]['name'] == 'PP'
    assert list(frame.columns) == publish.HE_COLUMNS
    disp, frame = publish.export_dispersion(sim.model)
    disp = valid('dispersion', disp, mode=None)
    assert [r['pollster_id'] for r in disp['rows']] == [1, 2, 3] and disp['rows'][0]['herd_ratio'] is None
    sim.model.house_effects = sim.model.dispersion = None
    assert publish.export_house_effects(sim.model)[0] == {'rows': []}
    assert list(publish.export_dispersion(sim.model)[1].columns) == publish.DISP_COLUMNS


def test_export_weights_reads_the_as_of_day_and_writes_the_long_csv():
    sim = synthetic_simulator()
    data, frame = publish.export_weights(sim.model, NAMES, sim.as_of)
    data = valid('weights', data, mode=None)
    assert data['date'] == '2026-10-05' and data['parties'] == NAMES
    assert list(frame.columns) == publish.WEIGHTS_COLUMNS and len(frame) == 6 + 6 + 5
    assert publish.WEIGHTS_COLUMNS[-2:] == ['weight_rating', 'weight_mtype']
    # Enmienda 2026-11-30: cada fila lleva el factor del tipo de metodología de su sondeo, a 3 decimales
    assert {r['weight_mtype'] for r in data['rows'] if r['pollster'] == '40dB'} == {0.13}
    assert {r['weight_mtype'] for r in data['rows'] if r['pollster'] != '40dB'} == {1.0}
    row = data['rows'][0]
    assert row['name'] == 'PP' and row['date'] == '2026-09-05' and row['sponsor'] is None and row['pct'] == 41.0
    assert row['pct_adj'] == 40.7 and row['weight'] == round(0.4 * 1.2, 3) and row['weight_kernel'] == 0.4
    assert data['rows'][6]['name'] == 'PSOE' and {r['name'] for r in data['rows']} == set(NAMES)
    line = data['line']['PP']
    assert line['dates'][0] == '2026-09-05' and line['dates'][-1] == '2026-10-05' and len(line['dates']) == 31
    assert line['mean'][0] == 40.0 and line['lo'][0] == 38.0 and line['hi'][0] == 42.0
    kernel = data['kernel']['PP']
    assert kernel['dates'] == line['dates'] and kernel['values'][-1] == 1.0 and kernel['values'][0] < 1.0
    assert data['stats']['PP'] == {'date': '2026-10-05', 'mean': 40.0, 'lo': 38.0, 'hi': 42.0, 'err': 1.0, 'nobs': 6,
                                   'neff': 4.8, 'bandwidth': 30.0}
    assert data['stats']['VOX']['nobs'] == 5


def test_export_weights_skips_a_party_without_fit():
    sim = synthetic_simulator()
    original = sim.model.weights_at
    sim.model.weights_at = lambda name, date=None: None if name == 'VOX' else original(name, date)
    data, frame = publish.export_weights(sim.model, NAMES, sim.as_of)
    assert data['parties'] == ['PP', 'PSOE'] and set(data['stats']) == {'PP', 'PSOE'} and len(frame) == 12


def test_provenance_reads_git_or_the_image_env(monkeypatch):
    outputs = iter([b'abc1234\n', b' M mtpy/lib/publish.py\n'])
    monkeypatch.setattr(publish.common.subprocess, 'check_output', lambda *a, **k: next(outputs))
    prov = publish.provenance()
    assert prov['commit'] == 'abc1234' and prov['dirty'] is True
    assert set(prov['versions']) == {'python', 'numpy', 'pandas', 'scipy', 'statsmodels'}

    def boom(*a, **k):
        raise OSError('no git')
    monkeypatch.setattr(publish.common.subprocess, 'check_output', boom)
    monkeypatch.setenv('GIT_COMMIT', 'deadbee')
    prov = publish.provenance()
    assert prov['commit'] == 'deadbee' and prov['dirty'] is False


def test_provenance_from_ecs_takes_the_commit_of_the_task_env(monkeypatch):
    """En la imagen de ECS no hay `.git`: el commit sale de `GIT_COMMIT` de la tarea y `dirty` queda `False`."""
    def no_git(*a, **k):
        raise FileNotFoundError('git')
    monkeypatch.setattr(publish.common.subprocess, 'check_output', no_git)
    monkeypatch.setenv('GIT_COMMIT', 'abc1234')
    prov = publish.provenance()
    assert prov['commit'] == 'abc1234' and prov['dirty'] is False
    monkeypatch.delenv('GIT_COMMIT')
    assert publish.provenance()['commit'] is None


def test_next_event_date_forwards_date_from(monkeypatch):
    """`next_event_date` pasa `date_from` a `get_next_event_date` (por defecto `None`: desde ahora)."""
    seen = []
    monkeypatch.setattr(publish.common, 'get_next_event_date',
                        lambda scope, date_from=None: seen.append((scope, date_from)))
    publish.next_event_date('es')
    publish.next_event_date('es', date_from='2026-11-28')
    assert seen == [('es', None), ('es', '2026-11-28')]


def test_export_meta_and_headline():
    sim = synthetic_simulator()
    prov = {'commit': 'abc1234', 'dirty': False, 'versions': {'python': '3.11.9'}}
    meta = publish.export_meta(sim, '20261008-120000', '2026-10-08T12:00:00Z', n_sim=200, max_fc=10,
                               correctors=publish.DEFAULT_CORRECTORS, seconds={'init': 1.0, 'fit': 2.0, 'nowcast': 3.0,
                               'forecast': 3.0, 'export': 1.0, 'total': 10.0}, clip_rate={'nowcast': 0.0, 'forecast': 0.01},
                               db_polls=7, db_last_poll='2026-10-01', prov=prov, freeze=False)
    meta = valid('meta', meta, mode=None)
    assert meta['run_id'] == '20261008-120000' and meta['commit'] == 'abc1234' and meta['dirty'] is False
    assert meta['as_of'] == '2026-10-05' and meta['date_last'] == '2026-10-01' and meta['horizon_max'] == 55
    assert meta['drange'] == [6, None] and meta['n_polls'] == 6 and meta['n_pollsters'] == 3
    assert meta['n_seats'] == 10 and meta['majority'] == 6
    assert meta['parties'][0] == {'name': 'PP', 'id': 1, 'fullname': 'Partido Popular', 'color': '#1d84ce', 'block': 'Derecha', 'regional': 0}
    assert meta['regions'][1] == {'id': 28, 'name': 'Madrid', 'seats': 6}
    assert meta['diagnostics'] == {'drift_k': None, 'multiplier': None, 'ages': {'PP': 40.0, 'PSOE': 40.0, 'VOX': 12.0},
                                   'composition': 1.0, 'clip_rate': {'nowcast': 0.0, 'forecast': 0.01},
                                   'error_events': [], 'error_scope': 'es', 'error_model': 'polls',
                                   'drift_scale': None, 'drift_scale_rows': None, 'tail_dof': None}
    assert meta['smap'] == {'UP': [{'agg': ['UP', 'MP']}]} and 'vs' in meta['bmaps']

    head = publish.export_headline(sim, '20261008-120000', '2026-10-08T12:00:00Z', {'parties': [], 'p_majority': {}},
                                   {'parties': [], 'p_majority': {}})
    head = valid('headline', head, mode=None)
    assert head['as_of'] == '2026-10-05' and head['n_polls'] == 6 and head['event_date'] == '2026-11-29'


def test_web_blocks_puts_everything_outside_vs_in_otros():
    from mtpy.lib.utils import web_blocks
    vs = {'Derecha': ['PP', 'VOX', 'SALF'], 'Izquierda': ['PSOE', 'FA']}
    assert web_blocks(vs, ['PP', 'PSOE', 'VOX', 'FA', 'PNV', 'ERC']) == {
        'Izquierda': ['PSOE', 'FA'], 'Derecha': ['PP', 'VOX'], 'Otros': ['PNV', 'ERC']}
    assert list(web_blocks(vs, ['PP', 'PSOE'])) == ['Izquierda', 'Derecha', 'Otros']
    assert web_blocks({'Derecha': ['PP']}, ['PP']) is None and web_blocks({}, ['PP']) is None
    assert web_blocks({'Derecha': ['XX'], 'Izquierda': ['PSOE']}, ['PP', 'PSOE']) is None


def test_export_summary_blocks_are_left_right_and_the_rest():
    sim = synthetic_simulator()
    sim.model.bmaps = {**sim.model.bmaps, 'vs': {'Derecha': ['PP'], 'Izquierda': ['PSOE']}}
    data = valid('summary', publish.export_summary(sim)[0])
    rows = {r['name']: r for r in data['blocks']}
    assert [r['name'] for r in data['blocks']] == ['Izquierda', 'Derecha', 'Otros']
    assert rows['Otros']['p_majority'] is None
    for key in ('pct', 'pct_mean'):
        assert sum(r[key] for r in data['blocks']) == pytest.approx(100, abs=0.05)
    assert rows['Otros']['pct_lo'] < rows['Otros']['pct'] < rows['Otros']['pct_hi']   # a real range, residual included
    assert rows['Otros']['pct'] == pytest.approx(30.0, abs=0.01)   # VOX (15) + the residual '-' (15), not VOX alone
    assert sum(r['seats'] for r in data['blocks']) == 10
    assert set(data['p_majority']) == {'Derecha', 'Izquierda'}


def test_export_summary_otros_without_members_has_no_seats():
    data = valid('summary', publish.export_summary(synthetic_simulator())[0])
    rows = {r['name']: r for r in data['blocks']}
    assert rows['Otros']['seats'] == 0 and rows['Otros']['p_majority'] is None
    assert sum(r['seats'] for r in data['blocks']) == 10
    assert sum(r['pct'] for r in data['blocks']) == pytest.approx(100, abs=0.05)


def test_export_projection_otros_is_the_complement_of_left_and_right():
    sim = synthetic_simulator(mode='forecast')
    sim.model.bmaps = {**sim.model.bmaps, 'vs': {'Derecha': ['PP'], 'Izquierda': ['PSOE']}}
    data = valid('projection', publish.export_projection(sim)[0], mode='forecast')
    blocks = data['groups']['blocks']
    assert blocks['names'] == ['Izquierda', 'Derecha', 'Otros']
    for i in range(len(data['dates'])):
        assert sum(blocks['mean'][n][i] for n in blocks['names']) == pytest.approx(100, abs=0.05)
        assert 0 <= blocks['lo']['Otros'][i] <= blocks['mean']['Otros'][i] <= blocks['hi']['Otros'][i] <= 100


def test_empty_side_keeps_the_model_blocks_in_summary_and_projection():
    for mode in ('nowcast', 'forecast'):
        sim = synthetic_simulator(mode=mode)
        sim.model.bmaps = {**sim.model.bmaps, 'vs': {'Derecha': ['XX'], 'Izquierda': ['PSOE']}}
        summary = valid('summary', publish.export_summary(sim)[0], mode=mode)
        assert [r['name'] for r in summary['blocks']] == list(BMAPS['blocks'])
        projection = valid('projection', publish.export_projection(sim)[0], mode=mode)
        assert projection['groups']['blocks']['names'] == ['Izquierda', 'Derecha'] or set(
            projection['groups']['blocks']['names']) == set(BMAPS['blocks'])


def test_export_projection_otros_band_is_clipped_to_0_100():
    sim = synthetic_simulator(mode='forecast')
    real = sim.projection

    def wide(names=None, alpha=None):
        out = real(names)
        if isinstance(names, dict) and '__vs__' in names:
            out[('hi', '__vs__')] = 120.0
            out[('lo', '__vs__')] = -5.0
        return out

    sim.projection = wide
    blocks = valid('projection', publish.export_projection(sim)[0], mode='forecast')['groups']['blocks']
    assert min(blocks['lo']['Otros']) == 0 and max(blocks['hi']['Otros']) <= 100


def test_export_meta_writes_the_three_block_map():
    sim = synthetic_simulator()
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert meta['bmaps']['blocks'] == {'Izquierda': ['PSOE'], 'Derecha': ['PP', 'VOX'], 'Otros': []}
    assert meta['bmaps']['vs'] == BMAPS['vs'] and meta['bmaps']['main'] == BMAPS['main']


def test_export_summary_keeps_the_model_blocks_without_left_and_right():
    sim = synthetic_simulator()
    sim.model.bmaps = {**sim.model.bmaps, 'vs': {'Derecha': ['PP', 'VOX'], 'Nadie': ['UP']}}
    data = valid('summary', publish.export_summary(sim)[0])
    assert [r['name'] for r in data['blocks']] == list(BMAPS['blocks'])


def test_export_meta_records_the_error_model_used():
    """El diagnóstico del run lleva el modelo de error que se usó de verdad (`polls` también si `average` cayó)."""
    sim = synthetic_simulator()
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert meta['diagnostics']['error_model'] == 'polls'
    sim.error_model, sim.error_model_used = 'average', 'average'
    sim.v2err = type('Average', (), {'events': ['2023-07-23']})()
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert meta['diagnostics']['error_model'] == 'average' and meta['diagnostics']['error_events'] == ['2023-07-23']


def test_export_meta_records_the_drift_scale_used():
    """El diagnóstico del run lleva la escala de la deriva usada y las filas con que se ajustó (0 si no se
    ajustó)."""
    from mtpy.lib.computer import DriftEstimator
    sim = synthetic_simulator()
    sim.v2drift = DriftEstimator(k=4e-5, scale=1.8, scale_rows=27)
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert (meta['diagnostics']['drift_scale'], meta['diagnostics']['drift_scale_rows']) == (1.8, 27)
    sim.v2drift = DriftEstimator(k=4e-5)
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert (meta['diagnostics']['drift_scale'], meta['diagnostics']['drift_scale_rows']) == (1., 0)


def test_export_meta_records_the_tail_dof():
    """El diagnóstico del run lleva los grados de libertad fijos de la t del sorteo (`None`: `nobs - 2` por
    partido)."""
    sim = synthetic_simulator()
    sim.tail_dof = 5
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False)
    assert meta['diagnostics']['tail_dof'] == 5


def test_export_meta_and_headline_carry_the_backfill_keys():
    sim = synthetic_simulator()
    meta = publish.export_meta(sim, RUN, '2026-10-05T12:00:00Z', 50, 10, publish.DEFAULT_CORRECTORS, {}, {}, 0, None,
                               {'commit': None, 'dirty': False, 'versions': {}}, False, limit_date='2026-10-05')
    assert meta['limit_date'] == '2026-10-05' and meta['run_at'] == '2026-10-05T12:00:00Z'
    head = publish.export_headline(sim, RUN, '2026-10-05T12:00:00Z', {}, {}, backfill=True)
    assert head['backfill'] is True
    assert publish.export_headline(sim, RUN, '2026-10-05T12:00:00Z', {}, {})['backfill'] is False
    assert bundle.validate('headline', bundle.envelope('headline', head, 'es', run_id=RUN))  # claves nuevas en el esquema


RUN = '20261008-120000'


def fixed_clock():
    return datetime(2026, 10, 8, 12, 0, 0, tzinfo=timezone.utc)


def make_writer(tmp_path, fs=None):
    return bundle.BundleWriter(fs or FileSystem(str(tmp_path)), clock=fixed_clock)


def fake_stats(scope, event_date):
    return 7, '2026-10-01'


def fake_prov():
    return {'commit': 'abc1234', 'dirty': False, 'versions': {'python': '3.11.9'}}


def publish_es(tmp_path, run_id=RUN, fs=None, factory=None, **kwargs):
    writer = make_writer(tmp_path, fs)
    factory = factory or FakeSimulator()
    result = publish.publish_forecast('es', writer, run_id, '2026-11-29', n_sim=50, simulator=factory, stats=fake_stats, prov=fake_prov,
                                      **kwargs)
    return writer, factory, result


def test_publish_forecast_reads_the_average_today_and_cuts_the_series_at_the_anchor(tmp_path):
    """Luis, 2026-10-26: el promedio se lee hoy, nunca después. El job pasa `today` al Simulator y la parte `series`
    acaba en el ancla `as_of`, de donde arranca la proyección, aunque el ajuste llegue más lejos."""
    factory = FakeSimulator()

    def early(scope, event_date, **kwargs):
        sim = factory(scope, event_date, **kwargs)
        sim.as_of = pd.Timestamp('2026-10-03')  # read two days before the end of the fit (2026-10-05)
        return sim

    writer = make_writer(tmp_path)
    publish.publish_forecast('es', writer, RUN, '2026-11-29', n_sim=50, simulator=early, stats=fake_stats, prov=fake_prov,
                             today='2026-10-03')
    assert factory.calls[0][3]['today'] == '2026-10-03'
    series = writer.read_json(bundle.path_part('es', RUN, 'series'))['data']
    assert series['dates'][-1] == '2026-10-03'
    assert series['blocks']['parties'] == ['Izquierda', 'Derecha']
    assert len(series['blocks']['mean']['Derecha']) == len(series['dates'])
    assert writer.read_json(bundle.path_part('es', RUN, 'weights'))['data']['date'] == '2026-10-03'
    meta = writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']
    assert meta['as_of'] == '2026-10-03' and meta['date_fit_last'] == '2026-10-05'


def test_publish_forecast_builds_the_simulator_with_the_logistic_swing_and_records_it(tmp_path):
    """La regla del swing del run es la logística salvo que `correctors` pida otra; `meta.correctors` la guarda."""
    writer, factory, _ = publish_es(tmp_path)
    assert factory.calls[0][3]['swing'] == 'logistic'
    assert writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']['correctors']['swing'] == 'logistic'


def test_publish_forecast_takes_another_swing_rule_from_the_correctors(tmp_path):
    writer, factory, _ = publish_es(tmp_path, correctors={'swing': 'proportional'})
    assert factory.calls[0][3]['swing'] == 'proportional'
    assert writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']['correctors']['swing'] == 'proportional'


def test_publish_forecast_uses_the_census_weights_unless_the_correctors_turn_them_off(tmp_path):
    """El peso por censo (método 19) está activo salvo que `correctors` lo apague; `meta.correctors` lo guarda."""
    writer, factory, _ = publish_es(tmp_path)
    assert factory.calls[0][3]['census'] is True
    assert writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']['correctors']['census'] is True
    writer, factory, _ = publish_es(tmp_path / 'off', correctors={'census': False})
    assert factory.calls[0][3]['census'] is False
    assert writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']['correctors']['census'] is False


def test_export_backtest_meta_takes_a_run_without_swing_as_proportional():
    """Un `run.json` anterior a la regla logística se hizo con la proporcional; uno posterior lleva la suya."""
    tables = synthetic_backtest()
    older = publish.export_backtest_meta('es', tables.run, tables, 'x', fake_prov(), {})['params']
    assert older['swing'] == 'proportional'
    newer = publish.export_backtest_meta('es', {**tables.run, 'swing': 'logistic'}, tables, 'x', fake_prov(), {})['params']
    assert newer['swing'] == 'logistic'


def test_publish_forecast_writes_the_whole_layout_in_order(tmp_path):
    fs = RecordingFileSystem(str(tmp_path))
    writer, factory, result = publish_es(tmp_path, fs=fs)
    root = 'site/v1/runs/es/' + RUN + '/'
    expected = {root + p + '.json' for p in bundle.RUN_PARTS} | {root + 'csv/' + p + '.csv' for p in bundle.RUN_PARTS[2:]}
    for mode in bundle.MODES:
        expected |= {root + mode + '/' + p + '.json' for p in bundle.MODE_PARTS}
        expected |= {root + 'csv/' + mode + '-' + p + '.csv' for p in bundle.MODE_PARTS}
    assert set(fs.written) == expected
    assert fs.written[-1] == root + 'headline.json' and fs.written[-2] == root + 'meta.json'
    assert [c[0] for c in factory.calls] == ['init', 'fit_forecast', 'run', 'run']
    assert factory.calls[0][3]['mode'] == 'nowcast' and factory.calls[0][3]['house_effects'] is True
    assert factory.calls[1][1] == {'names': NAMES, 'max_fc': 10, 'fillna': True}
    assert factory.calls[2][1:] == ('nowcast', {'split': True, 'random': True, 'n_sim': 50})
    assert factory.calls[3][1:] == ('forecast', {'split': True, 'random': True, 'n_sim': 50, 'horizon': 'deadline'})
    assert result['entry'] == {'latest': RUN, 'run_at': '2026-10-08T12:00:00Z', 'event_date': '2026-11-29', 'as_of': '2026-10-05',
                               'date_last': '2026-10-01', 'n_polls': 6}
    assert set(result['seconds']) == {'init', 'fit', 'nowcast', 'forecast', 'export', 'total'}
    assert all(v >= 0 and round(v, 1) == v for v in result['seconds'].values())
    meta = writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']
    assert meta['n_sim'] == 50 and meta['db_polls'] == 7 and meta['commit'] == 'abc1234' and meta['freeze'] is False
    assert set(meta['diagnostics']['clip_rate']) == {'nowcast', 'forecast'}
    for name in fs.written:
        if name.endswith('.json'):
            env = bundle.loads(fs.read_bytes(name))
            bundle.validate(env['schema'].split('@')[0], env)
    assert not writer.exists(bundle.path_history('es')) and not writer.exists(bundle.path_manifest())


def test_publish_forecast_refuses_to_rewrite_a_run(tmp_path):
    publish_es(tmp_path)
    factory = FakeSimulator()
    with pytest.raises(FileExistsError):
        publish_es(tmp_path, factory=factory)
    assert factory.calls == []


def test_publish_forecast_backfill_freezes_the_polls_and_stamps_the_day(tmp_path):
    writer, factory, reader = make_writer(tmp_path), FakeSimulator(), FakePollSeries()
    out = publish.publish_forecast('es', writer, '20261005-120000', '2026-11-29', n_sim=50, simulator=factory,
                                   stats=fake_stats, prov=fake_prov, limit_date='2026-10-05', run_at='2026-10-05T12:00:00Z',
                                   polls=reader)
    assert factory.calls[0][3]['limit_date'] == '2026-10-05'
    assert factory.calls[0][3]['drange'] == (55, None)  # 2026-10-05 a 2026-11-29: sólo sondeos hasta ese día
    # el peso por solape también es el de ese día: se calcula con los sondeos de la ventana del run
    assert reader.calls == [('es', ['2026-11-29'], (55, None))]
    assert factory.calls[0][3]['weight_overrides']['weight_over'].to_dict() == {(pd.Timestamp('2026-10-01'), 3, 0): 1.0}
    meta = writer.read_json(bundle.path_part('es', '20261005-120000', 'meta'))['data']
    head = writer.read_json(bundle.path_part('es', '20261005-120000', 'headline'))['data']
    assert meta['limit_date'] == '2026-10-05' and meta['run_at'] == '2026-10-05T12:00:00Z'
    weights = writer.read_json(bundle.path_part('es', '20261005-120000', 'weights'))['data']
    assert weights['date'] == head['as_of'] == '2026-10-05'
    assert head['backfill'] is True and out['entry']['run_at'] == '2026-10-05T12:00:00Z'
    normal = publish.publish_forecast('es', writer, RUN, '2026-11-29', n_sim=50, simulator=factory, stats=fake_stats, prov=fake_prov,
                                      polls=reader)
    assert 'limit_date' not in [c for c in factory.calls if c[0] == 'init'][-1][3]
    # un run de hoy usa los pesos guardados: ni lee los sondeos ni sustituye nada
    assert 'weight_overrides' not in [c for c in factory.calls if c[0] == 'init'][-1][3] and len(reader.calls) == 1
    assert [c for c in factory.calls if c[0] == 'init'][-1][3]['drange'] == 6
    assert writer.read_json(bundle.path_part('es', RUN, 'headline'))['data']['backfill'] is False
    assert writer.read_json(bundle.path_part('es', RUN, 'meta'))['data']['limit_date'] is None
    assert normal['entry']['run_at'] == '2026-10-08T12:00:00Z'


def test_overlap_overrides_weigh_each_poll_with_the_polls_of_the_window_alone():
    """El peso por solape de un run retrospectivo no sabe lo que vino después: la ola de un tracking que acaba el
    día del run pesa 1 aunque hoy la base la tenga a 0 por la ola siguiente; la anterior sigue a 0 y dos sondeos
    de una casa sin solape y a tres días se reparten el peso de uno."""
    reader = FakePollSeries()
    out = publish.overlap_overrides('es', '2026-11-29', (11, None), polls=reader)  # hasta el 2026-11-18
    assert reader.calls == [('es', ['2026-11-29'], (11, None))]
    assert list(out.columns) == ['weight_over'] and list(out.index.names) == ['date', 'pollster_id', 'sponsor_id']
    assert out['weight_over'].to_dict() == {
        (pd.Timestamp('2026-11-17'), 1, 5): 0.0, (pd.Timestamp('2026-11-18'), 1, 5): 1.0,
        (pd.Timestamp('2026-11-05'), 2, 0): 0.5, (pd.Timestamp('2026-11-08'), 2, 0): 0.5,
        (pd.Timestamp('2026-10-01'), 3, 0): 1.0}
    # con la ventana de un run de hoy (un entero: hasta 6 días antes de la elección) sale el peso guardado
    whole = publish.overlap_overrides('es', '2026-11-29', 6, polls=reader)
    assert reader.calls[-1] == ('es', ['2026-11-29'], (6, None))
    assert whole['weight_over'].tolist() == [0.0, 0.0, 1.0, 0.5, 0.5, 1.0]


def test_overlap_overrides_are_none_without_polls_in_the_window():
    """Un día sin sondeos no tiene pesos que sustituir: el simulador dirá que no hay nada que publicar."""
    assert publish.overlap_overrides('es', '2026-11-29', (90, None), polls=FakePollSeries()) is None


def test_fitted_simulator_gives_a_retrospective_run_the_overlap_weights_of_its_day():
    """La receta compartida (publicar y reconstruir un run) pasa al simulador los pesos por solape del día del run
    sólo cuando el run es retrospectivo (`limit_date`); un run de hoy no lee los sondeos."""
    factory, reader = FakeSimulator(), FakePollSeries()
    publish.fitted_simulator('es', '2026-11-29', drange=(11, None), alpha=0.05, seed=42, max_fc=10,
                             correctors=dict(publish.DEFAULT_CORRECTORS), today='2026-11-23',
                             limit_date='2026-11-18', simulator=factory, polls=reader)
    init = factory.calls[0][3]
    assert init['limit_date'] == '2026-11-18' and reader.calls == [('es', ['2026-11-29'], (11, None))]
    assert init['weight_overrides']['weight_over'].to_dict()[(pd.Timestamp('2026-11-18'), 1, 5)] == 1.0
    assert len(init['weight_overrides']) == 5
    factory = FakeSimulator()
    publish.fitted_simulator('es', '2026-11-29', drange=6, alpha=0.05, seed=42, max_fc=10,
                             correctors=dict(publish.DEFAULT_CORRECTORS), today='2026-11-23', simulator=factory,
                             polls=reader)
    assert 'weight_overrides' not in factory.calls[0][3] and len(reader.calls) == 1


def test_history_is_rebuilt_from_complete_runs_and_is_idempotent(tmp_path):
    writer, _, _ = publish_es(tmp_path)
    publish_es(tmp_path, run_id='20261009-120000')
    writer.write_json(bundle.path_part('es', '20261010-120000', 'meta'), 'meta',
                      writer.read_json(bundle.path_part('es', RUN, 'meta'))['data'], 'es', run_id='20261010-120000')
    history = publish.rebuild_history(writer, 'es')
    assert [r['run_id'] for r in history['runs']] == [RUN, '20261009-120000']
    assert set(history['runs'][0]) >= {'nowcast', 'forecast', 'as_of', 'n_polls'}
    first = (tmp_path / 'site' / 'v1' / 'runs' / 'es' / 'history.json').read_bytes()
    publish.rebuild_history(writer, 'es')
    assert (tmp_path / 'site' / 'v1' / 'runs' / 'es' / 'history.json').read_bytes() == first


def test_manifest_merges_scopes_and_freeze(tmp_path):
    writer = make_writer(tmp_path)
    assert publish.read_manifest(writer)['scopes'] == {} and publish.read_manifest(writer)['freeze'] == {'active': False, 'message': None, 'since': None}
    publish.update_manifest(writer, {'es': {'latest': RUN}, 'es-md': {'latest': RUN}})
    data = publish.update_manifest(writer, {'es': {'latest': '20261009-120000'}})
    assert data['scopes'] == {'es': {'latest': '20261009-120000'}, 'es-md': {'latest': RUN}}
    assert data['updated_at'] == '2026-10-08T12:00:00Z' and data['attribution'] == publish.ATTRIBUTION
    data = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda electoral', 'since': '2026-11-23'})
    assert data['freeze'] == {'active': True, 'message': 'Veda electoral', 'since': '2026-11-23'} and len(data['scopes']) == 2
    assert publish.update_manifest(writer, freeze={'active': False})['freeze'] == {'active': False, 'message': None, 'since': None}
    with pytest.raises(ValueError, match='active'):
        publish.update_manifest(writer, freeze={'message': 'x'})
    bundle.validate('manifest', writer.read_json(bundle.path_manifest()))


def test_update_manifest_merges_studies(tmp_path):
    writer = make_writer(tmp_path)
    assert publish.read_manifest(writer)['studies'] == {}
    publish.update_manifest(writer, {'es': {'latest': RUN}})
    entry = {'published_at': '2026-10-19T12:00:00Z', 'registered_at': None, 'checked': False}
    data = publish.update_manifest(writer, studies={'voto-cera': entry})
    assert data['scopes'] == {'es': {'latest': RUN}} and data['studies'] == {'voto-cera': entry}
    data = publish.update_manifest(writer, studies={'otro': {'checked': True}})
    assert data['studies'] == {'voto-cera': entry, 'otro': {'checked': True}}
    bundle.validate('manifest', writer.read_json(bundle.path_manifest()))
    path = tmp_path / 'site' / 'v1' / 'manifest.json'
    raw = json.loads(path.read_text())
    del raw['data']['studies']
    path.write_text(json.dumps(raw))
    assert publish.read_manifest(writer)['studies'] == {}


def test_loreg_guard_covers_the_national_window_for_every_scope():
    with pytest.raises(publish.PublishRefused, match=r'es-md 2027-05-23: inside the LOREG window \(art\. 69\.7\) of es 2026-11-29'):
        publish.loreg_guard('es-md', '2027-05-23', today='2026-11-25', national='2026-11-29')
    assert publish.loreg_guard('es-md', '2027-05-23', today='2026-11-25', national='2026-11-29', force=True) is True
    assert publish.loreg_guard('es-md', '2027-05-23', today='2026-11-20', national='2026-11-29') is False
    with pytest.raises(publish.PublishRefused, match='of es-md 2026-11-27'):
        publish.loreg_guard('es-md', '2026-11-27', today='2026-11-25')
    with pytest.raises(publish.PublishRefused):
        publish.loreg_guard('es', '2026-11-29', today='2026-11-29')


def test_update_manifest_freezes_without_a_date_unless_one_is_given(tmp_path):
    """La congelación no lleva fecha («congelado desde …» no sale en la web) salvo que se pida una con `since`; lo
    guardado se conserva mientras siga activa, aunque cambie el mensaje, y se borra al descongelar."""
    writer = make_writer(tmp_path)
    assert publish.read_manifest(writer)['freeze'] == {'active': False, 'message': None, 'since': None}
    on = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda'})['freeze']
    assert on == {'active': True, 'message': 'Veda', 'since': None}
    again = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda (2)'})['freeze']
    assert again == {'active': True, 'message': 'Veda (2)', 'since': None}
    dated = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda', 'since': '2026-11-24'})['freeze']
    assert dated == {'active': True, 'message': 'Veda', 'since': '2026-11-24'}
    kept = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda (3)'})['freeze']
    assert kept == {'active': True, 'message': 'Veda (3)', 'since': '2026-11-24'}
    cleared = publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda (3)', 'since': None})['freeze']
    assert cleared['since'] is None
    publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda', 'since': '2026-11-24'})
    assert publish.update_manifest(writer, freeze={'active': False})['freeze'] == {'active': False, 'message': None, 'since': None}
    # tras descongelar no queda fecha que heredar
    assert publish.update_manifest(writer, freeze={'active': True, 'message': 'Otra'})['freeze']['since'] is None
    bundle.validate('manifest', writer.read_json(bundle.path_manifest()))


@pytest.mark.parametrize('since', ['24 de noviembre', '2026-11-31', 20261124, ''])
def test_update_manifest_refuses_a_freeze_date_that_is_not_a_day(tmp_path, since):
    """La web escribe esa fecha («congelado desde 24 nov 2026»): tiene que ser un día `YYYY-MM-DD` que exista."""
    writer = make_writer(tmp_path)
    with pytest.raises(ValueError, match='since'):
        publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda', 'since': since})
    assert not writer.exists(bundle.path_manifest())


def test_read_manifest_adds_since_to_an_old_manifest(tmp_path):
    writer = make_writer(tmp_path)
    writer.write_json(bundle.path_manifest(), 'manifest', {
        'contract': bundle.CONTRACT, 'updated_at': None, 'scopes': {}, 'studies': {},
        'freeze': {'active': True, 'message': 'x'},
        'attribution': dict(publish.ATTRIBUTION)}, scope=None)
    assert publish.read_manifest(writer)['freeze'] == {'active': True, 'message': 'x', 'since': None}


def test_point_and_unpublish(tmp_path):
    writer, _, first = publish_es(tmp_path)
    _, _, second = publish_es(tmp_path, run_id='20261009-120000')
    publish.rebuild_history(writer, 'es')
    publish.update_manifest(writer, {'es': second['entry']})
    with pytest.raises(ValueError, match='not found'):
        publish.point(writer, 'es', '20261010-120000')
    assert publish.point(writer, 'es', RUN)['scopes']['es'] == first['entry']
    publish.update_manifest(writer, {'es': second['entry'], 'es-md': {'latest': RUN}})
    out = publish.unpublish(writer, 'es', '20261009-120000')
    assert out == {'removed': '20261009-120000', 'latest': RUN}
    assert not writer.exists(bundle.path_run('es', '20261009-120000'))
    manifest = publish.read_manifest(writer)
    assert manifest['scopes']['es'] == first['entry'] and manifest['scopes']['es-md'] == {'latest': RUN}
    assert [r['run_id'] for r in writer.read_json(bundle.path_history('es'))['data']['runs']] == [RUN]
    assert publish.unpublish(writer, 'es', RUN) == {'removed': RUN, 'latest': None}
    assert 'es' not in publish.read_manifest(writer)['scopes']
    assert writer.read_json(bundle.path_history('es'))['data']['runs'] == []
    with pytest.raises(ValueError, match='not found'):
        publish.unpublish(writer, 'es', RUN)


def test_loreg_guard_blocks_an_election_in_the_five_days_before_it():
    assert publish.loreg_guard('es', '2026-11-29', today='2026-11-23') is False
    assert publish.loreg_guard('es-md', '2026-11-29', today='2026-11-18') is False
    with pytest.raises(publish.PublishRefused, match='LOREG'):
        publish.loreg_guard('es', '2026-11-29', today=date(2026, 11, 24))
    with pytest.raises(publish.PublishRefused):
        publish.loreg_guard('es', '2026-11-29', today='2026-11-29')
    assert publish.loreg_guard('es', '2026-11-29', today='2026-11-28', force=True) is True
    assert publish.loreg_guard('es', '2026-11-29', today='2026-11-30') is False


@pytest.mark.parametrize('spec, days', [
    ({'from': '2026-10-05', 'to': '2026-10-07'}, ['2026-10-05', '2026-10-06', '2026-10-07']),
    ({'from': '2026-10-05'}, ['2026-10-05']),
    ({'from': '2026-10-05', 'to': '2026-10-08'}, ['2026-10-05', '2026-10-06', '2026-10-07', '2026-10-08']),
])
def test_backfill_days_expands_the_range(spec, days):
    assert publish.backfill_days(spec, today='2026-10-09') == days
    assert publish.backfill_run_id('2026-10-05') == '20261005-120000'
    assert publish.backfill_run_at('2026-10-05') == '2026-10-05T12:00:00Z'


@pytest.mark.parametrize('spec', [
    {'from': '2026-10-07', 'to': '2026-10-05'}, {'from': '05/10/2026'}, {'to': '2026-10-05'}, 'ayer',
    {'from': '2026-10-05', 'to': '2026-10-10'}, {'from': '2026-10-05', 'to': '2026-10-09'}, {'from': '2026-10-09'},
])
def test_backfill_days_rejects_bad_ranges(spec):
    with pytest.raises(ValueError, match='publish: backfill'):
        publish.backfill_days(spec, today='2026-10-09')


def test_resolve_scopes_uses_the_catalogue():
    catalogue = pd.DataFrame({'parent': [None, 'es', 'es']}, index=pd.Index(['es', 'es-an', 'es-md'], name='scode'))
    assert publish.resolve_scopes('all', catalogue) == ['es', 'es-an', 'es-md']
    assert publish.resolve_scopes('es-md', catalogue) == ['es-md']
    assert publish.resolve_scopes(['es-md', 'es'], catalogue) == ['es-md', 'es']
    with pytest.raises(ValueError, match='es-xx'):
        publish.resolve_scopes(['es-xx'], catalogue)


def test_publish_forecast_turns_a_scope_without_polls_into_nothing_to_publish(tmp_path):
    """Un `ValueError` al construir o ajustar el promedio es `NothingToPublish` (ámbito omitido)."""
    factory = FakeSimulator(fail=ValueError('No polls for es-cb 2027-05-23: nothing to forecast'))
    with pytest.raises(publish.NothingToPublish, match='No polls for es-cb 2027-05-23: nothing to forecast'):
        publish_es(tmp_path, factory=factory)


def test_publish_forecast_lets_a_later_value_error_through(tmp_path, monkeypatch):
    """Un `ValueError` posterior al ajuste (validación del paquete) no se disfraza de `NothingToPublish`."""
    def broken(sim):
        raise ValueError('fan: missing keys [\'rows\']')

    monkeypatch.setattr(publish.forecast, 'export_fan', broken)
    with pytest.raises(ValueError, match='fan: missing keys') as info:
        publish_es(tmp_path)
    assert not isinstance(info.value, publish.NothingToPublish)


@pytest.mark.parametrize('bad', ['/', '..', '.', '2026-10-08'])
def test_point_and_unpublish_reject_an_invalid_run_id(tmp_path, bad):
    """Un `run_id` que no es `YYYYMMDD-HHMMSS` no llega a formar una ruta: `unpublish('/')` borraba el ámbito."""
    writer, _, _ = publish_es(tmp_path)
    publish_es(tmp_path, run_id='20261009-120000')
    for action in (publish.unpublish, publish.point):
        with pytest.raises(ValueError, match='invalid run id'):
            action(writer, 'es', bad)
    assert writer.exists(bundle.path_run('es', RUN)) and writer.exists(bundle.path_run('es', '20261009-120000'))
    assert writer.list_runs('es') == [RUN, '20261009-120000']


def test_point_and_unpublish_reject_an_invalid_scope(tmp_path):
    writer, _, _ = publish_es(tmp_path)
    for action in (publish.point, publish.unpublish):
        with pytest.raises(ValueError, match='invalid scope'):
            action(writer, 'es/..', RUN)
    assert writer.exists(bundle.path_run('es', RUN))


class UnreadableFileSystem(FileSystem):
    """FileSystem cuyo `exists` se traga el error (como fsspec) y cuya lectura falla con permisos."""

    def exists(self, name):
        return False

    def read_bytes(self, name):
        raise PermissionError(name)


def test_read_manifest_only_defaults_when_the_manifest_is_missing(tmp_path):
    """Un error de lectura se propaga: `update_manifest` no debe pisar el manifest real con el de defecto."""
    assert publish.read_manifest(make_writer(tmp_path))['scopes'] == {}
    with pytest.raises(PermissionError):
        publish.read_manifest(bundle.BundleReader(UnreadableFileSystem(str(tmp_path))))


def test_manifest_refreshes_the_attribution(tmp_path, monkeypatch):
    writer = make_writer(tmp_path)
    publish.update_manifest(writer, {'es': {'latest': RUN}})
    monkeypatch.setitem(publish.ATTRIBUTION, 'model', 'x')
    publish.update_manifest(writer, {'es-md': {'latest': RUN}})
    assert writer.read_json(bundle.path_manifest())['data']['attribution']['model'] == 'x'


def test_loreg_guard_normalises_a_datetime():
    with pytest.raises(publish.PublishRefused):
        publish.loreg_guard('es', '2026-11-29', today=datetime(2026, 11, 24, 23, 30, tzinfo=timezone.utc))


def test_madrid_time_zone_and_its_fallback(monkeypatch):
    """La guarda usa la fecha de Madrid; sin tzdata cae a UTC+1 fijo con un aviso."""
    assert publish.common._madrid_tz().utcoffset(datetime(2026, 11, 24, 12, 0)) == timedelta(hours=1)

    def missing(key):
        raise zoneinfo.ZoneInfoNotFoundError(key)

    monkeypatch.setattr(publish.common, 'ZoneInfo', missing)
    with pytest.warns(UserWarning, match='Europe/Madrid'):
        tz = publish.common._madrid_tz()
    assert tz.utcoffset(datetime(2026, 7, 1, 12, 0)) == timedelta(hours=1)


def test_check_run_rejects_a_trailing_newline(tmp_path):
    """Un `run_id` o un `scope` con salto de línea o espacio final se rechaza."""
    writer, _, _ = publish_es(tmp_path)
    for bad in ('20261008-120000\n', '20261008-120000 '):
        with pytest.raises(ValueError, match='invalid run id'):
            publish.point(writer, 'es', bad)
    with pytest.raises(ValueError, match='invalid scope'):
        publish.unpublish(writer, 'es\n', RUN)
    assert writer.exists(bundle.path_run('es', RUN))


def test_fit_forecast_value_error_is_nothing_to_publish(tmp_path):
    """El `ValueError` de `fit_forecast` se convierte en `NothingToPublish`."""
    factory = FakeSimulator()

    def failing(scope, event_date, **kwargs):
        sim = factory(scope, event_date, **kwargs)

        def fit_forecast(**kw):
            raise ValueError('Not enough polls to fit the average of es 2026-11-29')
        sim.fit_forecast = fit_forecast
        return sim
    with pytest.raises(publish.NothingToPublish, match='Not enough polls'):
        publish.publish_forecast('es', make_writer(tmp_path), RUN, '2026-11-29', n_sim=5, simulator=failing,
                                 stats=fake_stats, prov=fake_prov)


def test_analysis_exporters_round_convert_and_keep_the_nulls():
    """Los exportadores del análisis redondean (2 decimales en puntos, 3 en ratios y probabilidades), pasan
    fechas a ISO y enteros a int, y dejan null donde el modelo no tiene valor."""
    frames = synthetic_analysis()
    data, frame = publish.export_analysis_house_effects(frames.house_effects, NAMES + ['UP'], ['Derecha', 'Izquierda'])
    data = valid('analysis-house-effects', data, mode=None)
    assert data['parties'] == NAMES and data['blocks'] == ['Derecha', 'Izquierda'] and len(data['rows']) == 15
    rows = {(r['pollster'], r['name']): r for r in data['rows']}
    assert rows[('CIS', 'PP')] == {'pollster': 'CIS', 'name': 'PP', 'n_events': 2, 'hist': 1.23, 'trend': 0.35,
                                   'cycle': 1.01, 'n_cycle': 6}
    assert rows[('GAD3', 'PP')]['trend'] is None and rows[('GAD3', 'PP')]['n_cycle'] is None
    assert rows[('40dB', 'Derecha')]['n_events'] == 0 and rows[('40dB', 'Derecha')]['hist'] is None
    assert list(frame.columns) == ['pollster', 'name', 'n_events', 'hist', 'trend', 'cycle', 'n_cycle']

    data, summary, events = publish.export_analysis_herding(frames.herding_summary, frames.herding)
    data = valid('analysis-herding', data, mode=None)
    assert data['rows'][0] == {'pollster': '40dB', 'herding': 0.812, 'herding_last': 0.812, 'herding_p': 0.046,
                               'herding_n': 4, 'herding_events': 1}
    assert [(e['event_date'], e['pollster']) for e in data['events']] == [
        ('2023-07-23', 'CIS'), ('2023-07-23', 'GAD3'), ('2026-11-29', '40dB'), ('2026-11-29', 'CIS'), ('2026-11-29', 'GAD3')]
    assert data['events'][0] == {'event_date': '2023-07-23', 'pollster': 'CIS', 'n': 15, 'ratio': 0.999, 'p_value': 0.457}
    assert summary.shape[0] == 3 and list(events.columns) == ['event_date', 'pollster', 'n', 'ratio', 'p_value']

    data, frame = publish.export_poll_errors(frames.poll_errors, ['Derecha', 'Izquierda', 'Nadie'])
    data = valid('poll-errors', data, mode=None)
    assert data['blocks'] == ['Derecha', 'Izquierda']
    assert data['rows'][1] == {'event_date': '2023-07-23', 'event': '2023-23J', 'pollster': 'CIS', 'days': 13,
                               'sample_size': None, 'weight': 0.568, 'error_avg': 2.35, 'bias_avg': -0.57,
                               'error_blocks': 4.57, 'bias_blocks': -1.23, 'bias': -0.68, 'Derecha': -2.35, 'Izquierda': 2.22}
    assert data['rows'][0]['sample_size'] == 1200 and list(frame.columns) == list(data['rows'][0])

    data, frame = publish.export_error_data(frames.error_data)
    data = valid('error-data', data, mode=None)
    assert data['rows'][0] == {'date': '2023-07-15', 'pollster': '40dB', 'party': 'VOX', 'regional': 0, 'weeks': 1,
                               'weight': 0.81, 'pct': 12.35, 'error': 0.12}
    assert 'color' not in frame.columns

    meta = publish.export_analysis_meta('es', '2026-11-29', ['2023-07-23'], 3, {'bmap': 'vs'}, fake_prov(), {'total': 1.0})
    meta = valid('analysis-meta', meta, mode=None)
    assert meta['commit'] == 'abc1234' and meta['versions'] == {'python': '3.11.9'} and meta['n_pollsters'] == 3


def test_publish_analysis_writes_the_parts_and_meta_last(tmp_path):
    fs = RecordingFileSystem(str(tmp_path))
    writer = bundle.BundleWriter(fs)
    out = publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    assert out['scope'] == 'es' and out['n_pollsters'] == 3
    written = [p for p in fs.written if p.startswith('site/v1/analysis/es/')]
    assert written[-1].endswith('/meta.json') and len([p for p in written if p.endswith('.json')]) == 5
    assert len([p for p in written if p.endswith('.csv')]) == 5
    meta = writer.read_json(bundle.path_analysis('es', 'meta'))
    assert meta['schema'] == 'analysis-meta@1' and meta['run_id'] is None and meta['data']['event_date'] == '2026-11-29'
    he = writer.read_json(bundle.path_analysis('es', 'house-effects'))['data']
    assert he['blocks'] == ['Derecha', 'Izquierda'] and {'pollster', 'name', 'hist', 'trend', 'cycle', 'n_events', 'n_cycle'} <= set(he['rows'][0])
    herding = writer.read_json(bundle.path_analysis('es', 'herding'))['data']
    assert [r['pollster'] for r in herding['rows']] and herding['events'][0]['event_date'] == '2023-07-23'
    errors = writer.read_json(bundle.path_analysis('es', 'poll-errors'))['data']
    assert errors['rows'][0]['event_date'] == '2023-07-23' and 'Derecha' in errors['rows'][0]
    assert bundle.BundleReader(fs).analysis_exists('es')


def test_publish_analysis_records_its_parameters_and_the_database(tmp_path):
    """`meta` guarda los parámetros de los errores, las elecciones del Computer y el estado de la base; los
    errores se piden con `bmap='vs'`, `drange=(6, 42)` (la ventana de la recta final, `bundle.POLL_ERRORS_WINDOW`; Luis
    probó sin tope el 2026-11-06 y lo revirtió el mismo día) y `n_last=1`."""
    factory = FakeComputer()
    writer = make_writer(tmp_path)
    out = publish.publish_analysis('es', writer, computer=factory, stats=fake_stats, prov=fake_prov)
    assert factory.calls[0][:3] == ('init', 'es', '.')
    assert factory.calls[1] == ('get_polls_metric', 'error', 'vs', {'drange': (6, 42), 'n_last': 1, 'featured': 'results'})
    meta = writer.read_json(bundle.path_analysis('es', 'meta'))['data']
    assert meta['events'] == ['2019-11-10', '2023-07-23', '2026-11-29'] and meta['scope'] == 'es'
    assert meta['house_effects'] is True
    assert meta['params'] == {'bmap': 'vs', 'drange': [6, 42], 'n_last': 1, 'main': NAMES,
                              'blocks': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}, 'db_polls': 7,
                              'db_last_poll': '2026-10-01', 'rating_check': False}
    assert set(meta['seconds']) == {'build', 'house_effects', 'herding', 'poll_errors', 'error_data', 'total'}
    assert out['seconds'] == meta['seconds'] and out['event_date'] == '2026-11-29' and out['rating_check'] is False
    assert (tmp_path / 'site' / 'v1' / 'analysis' / 'es' / 'csv' / 'herding-events.csv').exists()
    assert 'rating_check_data' not in [c[0] for c in factory.calls]
    assert not writer.exists(bundle.path_analysis('es', 'rating-check'))
    assert bundle.POLL_ERRORS_WINDOW == (6, 42) and publish.POLL_ERRORS_PARAMS['drange'] == bundle.POLL_ERRORS_WINDOW


def test_publish_analysis_writes_rating_check_only_when_asked_and_only_nationally(tmp_path):
    factory = FakeComputer()
    writer = make_writer(tmp_path)
    out = publish.publish_analysis('es', writer, computer=factory, stats=fake_stats, prov=fake_prov, rating_check=True)
    assert out['rating_check'] is True and ('rating_check_data', 'all') in [c[:2] for c in factory.calls]
    part = writer.read_json(bundle.path_analysis('es', 'rating-check'))
    assert part['schema'] == 'analysis-rating-check@1' and set(part['data']) == {'summary', 'quarters', 'scatter', 'fit', 'dates', 'params'}
    assert (tmp_path / 'site/v1/analysis/es/csv/rating-check.csv').exists() and (tmp_path / 'site/v1/analysis/es/csv/rating-check-elections.csv').exists()
    meta = writer.read_json(bundle.path_analysis('es', 'meta'))['data']
    assert meta['params']['rating_check'] is True and 'rating_check' in meta['seconds']
    assert part['data']['params']['n_scopes'] == 2 and part['data']['params']['tau'] == 0.01
    out = publish.publish_analysis('es-md', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov, rating_check=True)
    assert out['rating_check'] is False and not writer.exists(bundle.path_analysis('es-md', 'rating-check'))
    meta = writer.read_json(bundle.path_analysis('es-md', 'meta'))['data']
    assert meta['params']['rating_check'] is False and 'rating_check' not in meta['seconds']


def test_publish_analysis_keeps_the_previous_rating_check_when_not_requested(tmp_path):
    writer = make_writer(tmp_path)
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov, rating_check=True)
    before = writer.read_json(bundle.path_analysis('es', 'rating-check'))
    csvs = [(tmp_path / 'site/v1/analysis/es/csv' / f'{name}.csv').read_bytes()
            for name in ('rating-check', 'rating-check-elections')]
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    assert writer.read_json(bundle.path_analysis('es', 'rating-check')) == before
    assert csvs == [(tmp_path / 'site/v1/analysis/es/csv' / f'{name}.csv').read_bytes()
                    for name in ('rating-check', 'rating-check-elections')]
    assert writer.read_json(bundle.path_analysis('es', 'meta'))['data']['params']['rating_check'] is False


def test_publish_analysis_failing_rating_check_leaves_the_published_analysis_untouched(tmp_path):
    """La validación del rating se calcula antes de la primera escritura: si `rating_check_data` falla, todas las
    partes publicadas antes (JSON y CSV) y `meta.json` quedan byte a byte como estaban."""
    writer = make_writer(tmp_path)
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov, rating_check=True)
    root = tmp_path / 'site/v1/analysis/es'
    before = {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}
    assert {'meta.json', 'rating-check.json', 'house-effects.json'} <= {str(p) for p in before}
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)  # una reescritura cambiaría `generated_at`
    broken = FakeComputer(fail_rating_check=RuntimeError('server closed the connection'))
    with pytest.raises(RuntimeError, match='server closed'):
        publish.publish_analysis('es', writer, computer=broken, stats=fake_stats, prov=fake_prov, rating_check=True)
    assert {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()} == before


def test_publish_analysis_computes_the_simple_average_once(tmp_path, monkeypatch):
    """El promedio simple por elección se calcula una vez y sirve al resumen y al CSV `rating-check-elections`."""
    calls = []
    real = publish.analysis.simple_average_errors

    def counted(polls, *args, **kwargs):
        calls.append(len(polls))
        return real(polls, *args, **kwargs)

    monkeypatch.setattr(publish.analysis, 'simple_average_errors', counted)
    monkeypatch.setattr('mtpy.lib.rating_check.simple_average_errors', counted)
    publish.publish_analysis('es', make_writer(tmp_path), computer=FakeComputer(), stats=fake_stats, prov=fake_prov,
                             rating_check=True)
    assert len(calls) == 1


def test_publish_analysis_rating_check_publishes_the_skills_without_the_mses(tmp_path):
    """Los MSE (del orden de 1e-4 en LOR²) no se publican: `skill` lleva sólo `skill_prior`, `skill_rating` y `n`."""
    writer = make_writer(tmp_path)
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov, rating_check=True)
    summary = writer.read_json(bundle.path_analysis('es', 'rating-check'))['data']['summary']
    assert all(set(summary[p]['skill']) == {'skill_prior', 'skill_rating', 'n'} for p in summary)


def test_export_rating_check_scales_the_pairs_and_turns_nan_into_null():
    """Los pares van al CSV con los diferenciales y los ratings ×100 a 2 decimales; las elecciones a 3 decimales; el
    `data` sale sin NaN ni infinitos (null en el JSON), también dentro de dicts y listas."""
    source = synthetic_rating_check()
    elections = pd.DataFrame({'event_scope': ['es'], 'event_date': ['2019-11-10'], 'population': ['generales'],
                              'n_polls': [3], 'n_pollsters': [3], 'mae_flat': [1.23456], 'mae_rated': [1.11111],
                              'diff': [-0.12345]})
    data = {'summary': {'all': {'spearman': {'value': float('nan'), 'lo': float('inf'), 'n': 0}}},
            'quarters': [{'q': 1, 'mean': float('nan')}], 'scatter': [], 'fit': None, 'dates': {}, 'params': {}}
    out, tables = publish.export_rating_check(data, source['pairs'], elections)
    assert out['summary']['all']['spearman'] == {'value': None, 'lo': None, 'n': 0}
    assert out['quarters'] == [{'q': 1, 'mean': None}] and out['fit'] is None
    pairs = tables['rating-check']
    assert list(pairs.columns) == ['event_scope', 'event_date', 'population', 'pollster', 'rating', 'rating_adj',
                                   'd_prev', 'd_obs', 'error_avg', 'num_events_w', 'quality', 'n_polls',
                                   'n_event_polls']
    first = pairs.iloc[0]
    assert first['rating'] == 80.0 and first['rating_adj'] == 79.0 and first['quality'] == 75.0
    assert first['d_obs'] == -1.0 and first['d_prev'] == -1.2 and first['error_avg'] == 2.0
    assert pairs['d_prev'].isna().sum() == 2
    assert tables['rating-check-elections'].to_dict(orient='records') == [
        {'event_scope': 'es', 'event_date': '2019-11-10', 'population': 'generales', 'n_polls': 3, 'n_pollsters': 3,
         'mae_flat': 1.235, 'mae_rated': 1.111, 'diff': -0.123}]


def test_publish_analysis_overwrites_and_keeps_the_old_meta_on_failure(tmp_path, monkeypatch):
    writer = bundle.BundleWriter(FileSystem(str(tmp_path)))
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    first = writer.read_json(bundle.path_analysis('es', 'meta'))['generated_at']
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)  # una reescritura cambiaría `generated_at`
    monkeypatch.setattr(publish.analysis, 'export_error_data', lambda frame: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError):
        publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    assert writer.read_json(bundle.path_analysis('es', 'meta'))['generated_at'] == first
    assert writer.read_json(bundle.path_analysis('es', 'house-effects'))['generated_at'] == '2030-01-01T00:00:00Z'


def test_publish_analysis_turns_a_computer_value_error_into_nothing_to_publish(tmp_path):
    with pytest.raises(publish.NothingToPublish, match='no events'):
        publish.publish_analysis('es-xx', make_writer(tmp_path), computer=FakeComputer(fail=ValueError('no events')),
                                 stats=fake_stats, prov=fake_prov)
    assert not (tmp_path / 'site').exists()


def test_publish_analysis_without_polls_in_the_current_event_publishes_the_past(tmp_path):
    """El `ValueError` de `print_house_effects` (evento en curso sin sondeos) no impide publicar las elecciones
    pasadas: rebaño, errores de sondeos y `meta` con `house_effects` falso, sin `house-effects`."""
    factory = FakeComputer(fail_effects=NoPollsError('No polls for es-cb 2027-05-23: nothing to forecast'))
    fs = RecordingFileSystem(str(tmp_path))
    writer = bundle.BundleWriter(fs)
    out = publish.publish_analysis('es-cb', writer, computer=factory, stats=fake_stats, prov=fake_prov)
    assert out['scope'] == 'es-cb' and 'house_effects' not in out['seconds']
    written = [p for p in fs.written if p.startswith('site/v1/analysis/es-cb/')]
    assert written[-1].endswith('/meta.json')
    assert sorted(p.rsplit('/', 1)[1] for p in written if p.endswith('.json')) == [
        'error-data.json', 'herding.json', 'meta.json', 'poll-errors.json']
    assert not writer.exists(bundle.path_analysis('es-cb', 'house-effects'))
    assert not writer.exists(bundle.path_analysis_csv('es-cb', 'house-effects'))
    assert writer.read_json(bundle.path_analysis('es-cb', 'meta'))['data']['house_effects'] is False
    assert writer.read_json(bundle.path_analysis('es-cb', 'poll-errors'))['data']['rows']


def test_publish_analysis_other_value_error_of_house_effects_propagates_and_keeps_the_published_file(tmp_path):
    """Sólo `NoPollsError` significa «sin sondeos»: otro `ValueError` de `print_house_effects` se propaga y no borra
    los efectos publicados antes."""
    writer = make_writer(tmp_path)
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    broken = FakeComputer(fail_effects=ValueError('bad parties'))
    with pytest.raises(ValueError, match='bad parties'):
        publish.publish_analysis('es', writer, computer=broken, stats=fake_stats, prov=fake_prov)
    assert writer.exists(bundle.path_analysis('es', 'house-effects'))
    assert writer.exists(bundle.path_analysis_csv('es', 'house-effects'))


def test_publish_analysis_without_cycle_removes_a_stale_house_effects(tmp_path):
    """Un `house-effects` publicado antes desaparece cuando el ciclo se queda sin sondeos; sin ficheros previos
    no falla."""
    writer = make_writer(tmp_path)
    publish.publish_analysis('es', writer, computer=FakeComputer(), stats=fake_stats, prov=fake_prov)
    assert writer.exists(bundle.path_analysis('es', 'house-effects'))
    assert writer.exists(bundle.path_analysis_csv('es', 'house-effects'))
    fail = FakeComputer(fail_effects=NoPollsError('No polls'))
    publish.publish_analysis('es', writer, computer=fail, stats=fake_stats, prov=fake_prov)
    assert not writer.exists(bundle.path_analysis('es', 'house-effects'))
    assert not writer.exists(bundle.path_analysis_csv('es', 'house-effects'))
    assert writer.read_json(bundle.path_analysis('es', 'meta'))['data']['house_effects'] is False
    publish.publish_analysis('es-xx', writer, computer=FakeComputer(fail_effects=NoPollsError('No polls')),
                             stats=fake_stats, prov=fake_prov)


def test_publish_backtest_writes_the_parts_and_meta_last(tmp_path):
    write_backtest_source(str(tmp_path / 'bt'))
    fs = RecordingFileSystem(str(tmp_path / 'site'))
    writer = bundle.BundleWriter(fs)
    out = publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    assert out['scope'] == 'es' and out['n_cases'] == 4 and out['n_events'] == 2
    written = [p for p in fs.written if p.startswith('site/v1/backtest/es/')]
    assert written[-1].endswith('/meta.json')
    assert sum(p.endswith('.json') for p in written) == 7 and sum(p.endswith('.csv') for p in written) == 6
    meta = writer.read_json(bundle.path_backtest('es', 'meta'))
    assert meta['schema'] == 'backtest-meta@1' and meta['run_id'] is None and meta['mode'] is None
    assert meta['data']['events'] == ['2019-11-10', '2023-07-23'] and meta['data']['horizons'] == [6, 30]
    assert meta['data']['params']['n_sim'] == 500 and 'note' not in meta['data']['params']
    assert meta['data']['n_seats_cases'] == 3 and meta['data']['published'] == fake_prov()
    hz = writer.read_json(bundle.path_backtest('es', 'by-horizon'))['data']
    assert hz['columns'][:3] == ['horizon', 'n_cases', 'n_seats_cases']
    assert hz['rows'][0] == {**hz['rows'][0], 'horizon': 6, 'mae_shares': 1.69, 'cov_shares95': 0.957, 'brier_vs': 0.037}
    seats = writer.read_json(bundle.path_backtest('es', 'seats'))['data']['rows']
    assert seats[0]['official'] == 120 and seats[0]['mean'] == 118.43 and seats[0]['seats_valid'] is True
    assert isinstance(seats[0]['official'], int) and isinstance(seats[0]['model'], int)
    assert '120.0' not in (tmp_path / 'site' / 'site' / 'v1' / 'backtest' / 'es' / 'csv' / 'seats.csv').read_text()
    assert seats[-1]['lo50'] is None
    assert bundle.BundleReader(fs).backtest_exists('es')


def test_publish_backtest_writes_the_calibration_part_and_its_csv(tmp_path):
    """La parte `calibration` lleva las filas de `calibration.csv` (el PIT de cada celda) con su CSV gemelo; el PIT sin
    redondear (redondeado, una celda podría cruzar el borde de una décima)."""
    write_backtest_source(str(tmp_path / 'bt'))
    writer = make_writer(tmp_path)
    publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    data = valid('backtest-calibration', writer.read_json(bundle.path_backtest('es', 'calibration'))['data'], mode=None)
    assert data['columns'] == ['scope', 'event_date', 'horizon', 'kind', 'mode', 'party', 'region_id', 'main',
                               'official', 'model', 'pit']
    first = data['rows'][0]
    assert first['kind'] == 'shares' and first['mode'] == 'now' and first['main'] is True and first['pit'] == 0.61234
    assert first['region_id'] is None and isinstance(first['horizon'], int)
    assert any(row['kind'] == 'prov_shares' and row['pit'] is None for row in data['rows'])
    assert writer.exists(bundle.path_backtest_csv('es', 'calibration'))


def test_publish_backtest_of_an_older_folder_without_calibration_removes_the_stale_part(tmp_path):
    """Una carpeta de antes del PIT (sin `calibration.csv`) se publica sin la parte, y borra la de una publicación
    anterior: la tarjeta «Fiabilidad» no mezcla un PIT viejo con un backtest nuevo."""
    folder = write_backtest_source(str(tmp_path / 'bt'))
    writer = make_writer(tmp_path)
    publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    assert writer.exists(bundle.path_backtest('es', 'calibration'))
    os.remove(os.path.join(folder, 'calibration.csv'))
    out = publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    assert out['n_cases'] == 4 and writer.exists(bundle.path_backtest('es', 'meta'))
    assert not writer.exists(bundle.path_backtest('es', 'calibration'))
    assert not writer.exists(bundle.path_backtest_csv('es', 'calibration'))


def test_export_backtest_table_drops_the_quantile_columns():
    """Las 38 columnas `q*` de los cuantiles (`q05`…`q95` y sus `_h`) no se publican: la web no las usa y el PIT
    va en la parte `calibration`; los CSV de `backtest/results` las conservan."""
    blocks = synthetic_backtest().blocks
    data, table = publish.export_backtest_table(blocks)
    assert {'q05', 'q50', 'q95', 'q50_h'} <= set(blocks.columns)
    assert not any(column.startswith('q') for column in data['columns']) and list(table.columns) == data['columns']
    assert 'p_majority_h' in data['columns'] and 'hi95' in data['columns'] and 'q05' in blocks.columns


def test_export_backtest_meta_carries_the_calibration_parameters():
    """`meta.params` lleva `error_model`, `drift_scale` y `tail_dof` del `run.json`; un `run.json` anterior a ellos
    los lleva con el comportamiento de entonces (`polls`, sin escala, grados de la regresión)."""
    tables = synthetic_backtest()
    run = {**tables.run, 'error_model': 'average', 'drift_scale': 'auto', 'tail_dof': 5}
    params = publish.export_backtest_meta('es', run, tables, 'x', fake_prov(), {})['params']
    assert (params['error_model'], params['drift_scale'], params['tail_dof']) == ('average', 'auto', 5)
    older = publish.export_backtest_meta('es', tables.run, tables, 'x', fake_prov(), {})['params']
    assert (older['error_model'], older['drift_scale'], older['tail_dof']) == ('polls', None, None)
    valid('backtest-meta', publish.export_backtest_meta('es', run, tables, 'x', fake_prov(), {'total': 1.0}), mode=None)


def test_publish_backtest_without_results_is_nothing_to_publish(tmp_path):
    with pytest.raises(publish.NothingToPublish, match='no backtest results for es-cb'):
        publish.publish_backtest('es-cb', make_writer(tmp_path), source=str(tmp_path / 'empty'))


def test_export_backtest_table_keeps_a_missing_boolean_as_null():
    frame = pd.DataFrame({'event_date': ['a', 'b', 'c'], 'seats_valid': [True, np.nan, False],
                          'majority': [False, True, np.nan]})
    data, table = publish.export_backtest_table(frame)
    assert [row['seats_valid'] for row in data['rows']] == [True, None, False]
    assert [row['majority'] for row in data['rows']] == [False, True, None]
    assert all(type(row['seats_valid']) in (bool, type(None)) for row in data['rows'])


def test_prob_columns_stay_float_when_integral():
    frame = pd.DataFrame({'event_date': ['a', 'b'], 'cov_seats95': [1.0, 1.0], 'n_cases': [2.0, 3.0]})
    data, table = publish.export_backtest_table(frame)
    assert [row['cov_seats95'] for row in data['rows']] == [1.0, 1.0]
    assert all(type(row['cov_seats95']) is float for row in data['rows'])
    assert [row['n_cases'] for row in data['rows']] == [2, 3] and table['cov_seats95'].tolist() == [1.0, 1.0]
    assert table.to_csv(index=False).splitlines()[1] == 'a,1.0,2'


def test_export_backtest_table_rounds_types_and_nulls():
    tables = synthetic_backtest()
    data, frame = publish.export_backtest_table(tables.metrics)
    assert data['columns'] == list(tables.metrics.columns) == list(frame.columns)
    first = data['rows'][0]
    assert first['mae_shares'] == 1.97 and first['cov_shares95'] == 0.933 and first['brier_vs'] == 0.037
    assert first['horizon'] == 6 and type(first['horizon']) is int and first['seats_valid'] is True
    assert pd.isna(first['mae_seats']) and frame['mae_shares'].iloc[0] == 1.97
    blocks, _ = publish.export_backtest_table(tables.blocks)
    assert blocks['rows'][0]['majority'] is False and blocks['rows'][0]['p_majority'] == 0.384
    assert blocks['rows'][0]['official_seats'] == 169
    valid('backtest-metrics', data, mode=None)
    assert valid('backtest-metrics', data, mode=None)['rows'][0]['mae_seats'] is None


def test_export_backtest_meta_without_run_json_takes_events_from_the_metrics():
    tables = synthetic_backtest()
    meta = publish.export_backtest_meta('es-cb', {}, tables, '/tmp/x', fake_prov(), {'total': 1.0})
    assert meta['events'] == ['2019-11-10', '2023-07-23'] and meta['horizons'] == [6, 30]
    assert meta['params'] == {} and meta['run_at'] is None and meta['commit'] is None
    assert meta['n_cases'] == 4 and meta['n_seats_cases'] == 3 and meta['source'] == '/tmp/x'
    valid('backtest-meta', meta, mode=None)


def test_publish_backtest_overwrites_and_keeps_the_old_meta_on_failure(tmp_path, monkeypatch):
    write_backtest_source(str(tmp_path / 'bt'))
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    first = writer.read_json(bundle.path_backtest('es', 'meta'))['generated_at']
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)
    real, calls = publish.export_backtest_table, []

    def broken(frame):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError('boom')
        return real(frame)

    monkeypatch.setattr(publish.backtest, 'export_backtest_table', broken)
    with pytest.raises(RuntimeError):
        publish.publish_backtest('es', writer, source=str(tmp_path / 'bt'), prov=fake_prov)
    assert writer.read_json(bundle.path_backtest('es', 'meta'))['generated_at'] == first
    assert writer.read_json(bundle.path_backtest('es', 'metrics'))['generated_at'] == '2030-01-01T00:00:00Z'
    assert writer.read_json(bundle.path_backtest('es', 'seats'))['generated_at'] == first


def test_publish_backtest_converts_the_repository_results(tmp_path):
    """La conversión real de `backtest/results` (datos del repositorio, sin base): seis JSON válidos."""
    root = os.path.join(publish.REPO_ROOT, 'backtest', 'results')
    if not os.path.isfile(os.path.join(root, 'metrics.csv')):
        pytest.skip('backtest/results no está en el repositorio')
    writer = make_writer(tmp_path)
    out = publish.publish_backtest('es', writer, source=root, prov=fake_prov)
    meta = writer.read_json(bundle.path_backtest('es', 'meta'))['data']
    assert out['n_events'] == len(meta['events']) == 6 and meta['source'] == 'backtest/results'
    assert sorted(meta['horizons']) == [6, 14, 30, 60, 90, 180]
    official = [row['official'] for row in writer.read_json(bundle.path_backtest('es', 'seats'))['data']['rows']]
    assert official and all(value is None or type(value) is int for value in official)


def test_publish_backtest_and_event_read_the_app_fs_without_source(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path / 'files')))
    write_backtest_source(str(tmp_path / 'files' / 'backtest' / 'results'))
    writer = make_writer(tmp_path)
    out = publish.publish_backtest('es', writer, prov=fake_prov)
    assert out['n_cases'] == 4 and writer.read_json(bundle.path_backtest('es', 'meta'))['data']['source'] == str(tmp_path / 'files' / 'backtest' / 'results')
    with pytest.raises(publish.NothingToPublish, match='no backtest results for es-cb'):
        publish.publish_backtest('es-cb', writer, prov=fake_prov)
    ev = synthetic_event()
    result = publish.publish_event('es-cb', '2023-07-23', writer, computer=FakeComputer(), prov=fake_prov, **event_readers(ev))
    assert result['has_model'] is False and result['has_series'] is False


def test_export_event_model_accepts_a_file_system_and_a_folder(tmp_path):
    folder = write_backtest_source(str(tmp_path / 'bt'))
    by_path, _ = publish.export_event_model(folder, '2023-07-23')
    by_fs, _ = publish.export_event_model((FileSystem(str(tmp_path / 'bt')), ''), '2023-07-23')
    assert repr(by_path) == repr(by_fs) and by_fs['horizons'] == [6, 30]  # repr: the NaN of a missing value is never equal
    assert publish.export_event_series((FileSystem(str(tmp_path / 'bt')), ''), '2023-07-23') == (None, None)


def test_export_event_model_exports_the_ban_rows_apart_from_the_horizons(tmp_path):
    folder = write_backtest_source(str(tmp_path / 'bt'), ban=True)
    data, frames = publish.export_event_model(folder, '2023-07-23')
    assert data['horizons'] == list(BACKTEST_HORIZONS) and {r['horizon'] for r in data['ban']} == {0}
    assert 'model-ban' in frames and {r['party'] for r in data['ban']} == set(NAMES)
    data, frames = publish.export_event_model(folder, '2019-11-10')
    assert 'ban' not in data and 'model-ban' not in frames
    data, frames = publish.export_event_model(write_backtest_source(str(tmp_path / 'nb')), '2023-07-23')
    assert 'ban' not in data and 'model-ban' not in frames


def test_publish_event_retires_a_stale_model_ban_csv(tmp_path):
    ev = synthetic_event()
    site = FileSystem(str(tmp_path / 'site'))
    writer = bundle.BundleWriter(site)
    for name, ban in (('with', True), ('without', False)):
        source = str(tmp_path / name)
        write_backtest_source(source, ban=ban)
        publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=source, prov=fake_prov,
                              **event_readers(ev))
        twin = bundle.path_event_csv('es', '2023-07-23', 'model-ban')
        model = writer.read_json(bundle.path_event('es', '2023-07-23', 'model'))['data']
        assert writer.exists(twin) is ban and ('ban' in model) is ban


def event_readers(ev, districts=True):
    """Lectores de la base de `publish_event` sobre `synthetic_event`: `results` da la región 0 o, con `None`, también
    las dos provincias (sin ellas con `districts=False`)."""
    def results(scope, date, region):
        every = pd.concat([ev.results, ev.districts]) if region is None and districts else ev.results
        return every.loc[every.date == date]

    return dict(events=lambda scope: ev.events, results=results, pollsters=lambda: ev.pollsters,
                seats=lambda scope, date, names: dict(CYCLE_SEATS),
                turnout=lambda scope, date: ev.turnout.loc[ev.turnout.date == date],
                communities=lambda scope: {28: {'code': 13, 'name': 'Comunidad de Madrid'},
                                           42: {'code': 7, 'name': 'Castilla y León'}})


def test_publish_event_writes_the_parts_and_meta_last(tmp_path):
    ev = synthetic_event()
    write_backtest_source(str(tmp_path / 'bt'))
    fs = RecordingFileSystem(str(tmp_path / 'site'))
    writer = bundle.BundleWriter(fs)
    out = publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=str(tmp_path / 'bt'),
                                prov=fake_prov, **event_readers(ev))
    assert out['n_polls'] == 3 and out['n_pollsters'] == 3 and out['has_model'] is True
    written = [p for p in fs.written if p.startswith('site/v1/events/es/2023-07-23/')]
    assert written[-1].endswith('/meta.json') and sum(p.endswith('.json') for p in written) == 8 and sum(p.endswith('.csv') for p in written) == 10
    meta = writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))
    assert meta['schema'] == 'event-meta@1' and meta['data']['name'] == 'Generales 2023' and meta['data']['horizons'] == [6, 30]
    assert meta['data']['featured'] is True
    assert set(meta['data']['summary']) == {'n_polls', 'n_pollsters', 'n_final', 'error_avg', 'error_blocks',
                                            'error_blocks_abs', 'bias_blocks', 'bias'}
    assert list(meta['data']['blocks']) == ['Derecha', 'Izquierda'] and meta['data']['main'] == list(BMAPS['main'])
    houses = writer.read_json(bundle.path_event('es', '2023-07-23', 'pollsters'))['data']['rows']
    assert [r['pollster'] for r in houses] == ['GAD3', '40dB', 'CIS']
    assert houses[0] == {**houses[0], 'pollster_id': 2, 'n_polls': 1, 'last_days': 7, 'last_Derecha': 0.68}
    polls = writer.read_json(bundle.path_event('es', '2023-07-23', 'polls'))['data']['rows']
    assert [r['days'] for r in polls] == [7, 8, 13] and polls[1]['pollster_id'] == 3
    cycle = writer.read_json(bundle.path_event('es', '2023-07-23', 'cycle'))
    assert cycle['schema'] == 'event-cycle@1' and cycle['data']['parties'] == NAMES and cycle['data']['columns'] == publish.POLL_COLUMNS
    rows = cycle['data']['polls']
    assert [(r['date'], r['pollster']) for r in rows] == [('2023-07-10', 'CIS'), ('2023-07-15', '40dB'), ('2023-07-16', 'GAD3')]
    assert rows[0]['sample_size'] is None and rows[1]['sponsor'] == 'El País' and rows[1]['sample_size'] == 1200
    assert rows[2]['seats'] == {'PP': [135, 140], 'PSOE': [120, 120]} and 'seats' not in rows[0] and rows[2]['VOX'] is None
    assert rows[0]['weight'] == round(0.81127 * 0.7, 3) and rows[0]['PP'] == 31.2
    twin = pd.read_csv(tmp_path / 'site' / 'site' / 'v1' / 'events' / 'es' / '2023-07-23' / 'csv' / 'cycle.csv')
    assert list(twin.columns)[:len(publish.POLL_COLUMNS)] == publish.POLL_COLUMNS and 'seats_min_PP' in twin.columns
    assert twin['seats_max_PP'].tolist()[-1] == 140 and pd.isna(twin['sample_size'].iloc[0])
    results = writer.read_json(bundle.path_event('es', '2023-07-23', 'results'))['data']
    assert results['n_seats'] == 350 and results['rows'][-1]['party'] == 'Cs' and results['rows'][0]['votes'] >= results['rows'][1]['votes']
    model = writer.read_json(bundle.path_event('es', '2023-07-23', 'model'))['data']
    assert {r['event_date'] for r in model['shares']} == {'2023-07-23'} and model['horizons'] == [6, 30]
    assert bundle.BundleReader(fs).list_events('es') == ['2023-07-23']
    assert not writer.exists(bundle.path_event('es', '2023-07-23', 'series'))  # el backtest sintético no trae serie


def test_export_participation_counts_the_turnout_blank_and_invalid_votes():
    ev = synthetic_event()
    out = publish.export_participation(ev.turnout.to_dict(orient='records')[0])
    assert out == {'registered': 37469458, 'voters': 24952447, 'valid': 24688087, 'blank': 200673, 'invalid': 264360,
                   'abstentions': 12517011, 'turnout': 66.59, 'blank_pct': 0.81, 'invalid_pct': 1.06, 'estimated': False}
    assert publish.export_participation(None) is None
    assert publish.export_participation({'registered': None, 'counted': float('nan'), 'votes': 10}) is None
    partial = publish.export_participation({'registered': float('nan'), 'counted': 100, 'votes': 98, 'blank': 2,
                                            'invalid': 2, 'abstentions': None, 'estimated': True})
    assert partial['turnout'] is None and partial['blank_pct'] == 2.04 and partial['estimated'] is True


def test_export_event_districts_has_the_shape_of_the_districts_of_a_run():
    ev = synthetic_event()
    every = pd.concat([ev.results, ev.districts])
    communities = {28: {'code': 13, 'name': 'Comunidad de Madrid'}, 42: {'code': 7, 'name': 'Castilla y León'}}
    data, frame = publish.export_event_districts(every, ev.turnout, communities)
    assert data['parties'] == ['PP', 'PSOE', 'VOX']  # Cs has neither a seat nor 1%; `-` is never a column
    madrid, soria = data['regions']
    assert (madrid['id'], madrid['name'], madrid['seats'], madrid['votes']) == (28, 'Madrid', 37, 3460000)
    assert madrid['community'] == communities[28] and madrid['participation']['turnout'] == 70.0
    # Soria has no row of the scrutiny: the seats and votes of its results, no participation
    assert (soria['seats'], soria['votes'], soria['participation']) == (2, 58000, None)
    assert [(r['region_id'], r['name']) for r in data['rows'][:5]] == [(28, 'PP'), (28, 'PSOE'), (28, 'VOX'), (28, '-'), (28, 'Cs')]
    assert data['rows'][0] == {'region_id': 28, 'region': 'Madrid', 'name': 'PP', 'votes': 1500000, 'pct': 50.46, 'seats': 17}
    assert list(frame.columns) == ['region_id', 'region', 'registered', 'voters', 'valid', 'blank', 'invalid',
                                   'abstentions', 'turnout', 'name', 'votes', 'pct', 'seats']
    assert len(frame) == 8 and frame.loc[frame.region_id == 42, 'registered'].isna().all()
    assert frame.loc[0, 'valid'] == 3460000 and frame.loc[0, 'votes'] == 1500000
    one = ev.districts.loc[ev.districts.region_id == 28]
    assert publish.export_event_districts(pd.concat([ev.results, one]), ev.turnout) == (None, None)


def test_export_event_model_districts_slices_the_provinces_of_the_backtest(tmp_path):
    folder = write_backtest_source(str(tmp_path / 'bt'), provinces=True)
    data, frame = publish.export_event_model_districts(folder, '2023-07-23')
    assert data['horizons'] == [6, 30] and len(data['rows']) == 12 and list(frame.columns) == publish.MODEL_DISTRICT_COLUMNS
    first = data['rows'][0]
    assert first == {'horizon': 6, 'region': 28, 'region_name': 'Madrid', 'party': 'PP', 'official_pct': 30.12,
                     'model_pct': 29.88, 'lo95_pct': 27.0, 'hi95_pct': 33.46, 'official_seats': 16, 'model_seats': 16,
                     'lo95_seats': 15, 'hi95_seats': 17}
    vox = [r for r in data['rows'] if r['horizon'] == 6 and r['region'] == 42 and r['party'] == 'VOX'][0]
    assert vox['official_seats'] == 0 and vox['lo95_seats'] == 0
    assert publish.export_event_model_districts(folder, '2019-11-10') == (None, None)
    # a party that did not stand in a district has no official seats in the table (Canarias 2023): 0
    table = synthetic_provinces()
    table.loc[0, 'official_seats'] = float('nan')
    table.loc[1, ['model_seats', 'lo95_seats']] = float('nan')
    table.to_csv(os.path.join(folder, publish.EVENT_PROVINCES_FILE), index=False)
    rows = publish.export_event_model_districts(folder, '2023-07-23')[0]['rows']
    pp = next(r for r in rows if (r['horizon'], r['region'], r['party']) == (6, 28, 'PP'))
    psoe = next(r for r in rows if (r['horizon'], r['region'], r['party']) == (6, 28, 'PSOE'))
    assert pp['official_seats'] == 0 and psoe['model_seats'] is None and psoe['lo95_seats'] is None
    assert publish.export_event_model_districts(write_backtest_source(str(tmp_path / 'np')), '2023-07-23') == (None, None)
    assert publish.export_event_model_districts(None, '2023-07-23') == (None, None)


def test_publish_event_writes_the_districts_and_the_participation_and_retires_them(tmp_path):
    ev = synthetic_event()
    writer = make_writer(tmp_path)
    source = write_backtest_source(str(tmp_path / 'bt'), provinces=True)
    out = publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=source, prov=fake_prov,
                                **event_readers(ev))
    assert out['has_districts'] is True and out['has_model_districts'] is True
    read = lambda part: writer.read_json(bundle.path_event('es', '2023-07-23', part))
    assert read('results')['data']['participation']['turnout'] == 66.59
    districts = read('districts')
    assert districts['schema'] == 'event-districts@1' and [r['id'] for r in districts['data']['regions']] == [28, 42]
    model = read('model-districts')
    assert model['schema'] == 'event-model-districts@1' and model['data']['horizons'] == [6, 30]
    for name in ('districts', 'model-districts'):
        assert writer.exists(bundle.path_event_csv('es', '2023-07-23', name))
    # a backtest without the provincial table and a result without districts: both parts go, with their twins
    out = publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(),
                                source=write_backtest_source(str(tmp_path / 'np')), prov=fake_prov,
                                **event_readers(ev, districts=False))
    assert out['has_districts'] is False and out['has_model_districts'] is False
    for name in ('districts', 'model-districts'):
        assert not writer.exists(bundle.path_event('es', '2023-07-23', name))
        assert not writer.exists(bundle.path_event_csv('es', '2023-07-23', name))
    assert writer.exists(bundle.path_event_csv('es', '2023-07-23', 'model-shares'))


def test_publish_event_without_counts_of_the_scrutiny_has_no_participation(tmp_path):
    ev = synthetic_event()
    writer = make_writer(tmp_path)
    readers = event_readers(ev) | {'turnout': lambda scope, date: ev.turnout.iloc[:0]}
    publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=str(tmp_path / 'none'),
                          prov=fake_prov, **readers)
    results = writer.read_json(bundle.path_event('es', '2023-07-23', 'results'))['data']
    assert results['participation'] is None
    regions = writer.read_json(bundle.path_event('es', '2023-07-23', 'districts'))['data']['regions']
    assert [r['participation'] for r in regions] == [None, None] and regions[0]['votes'] == 2946000


def test_export_event_ban_keeps_the_poll_shape_and_the_last_legal_of_each_house():
    data, frames = publish.export_event_ban(synthetic_ban().reset_index(), synthetic_legal().reset_index(), NAMES)
    assert data['columns'] == publish.BAN_COLUMNS and data['parties'] == list(NAMES)
    assert [(p['pollster'], p['days']) for p in data['polls']] == [('GAD3', 2), ('ElectoPanel', 2), ('GAD3', 1)]
    assert data['polls'][2]['error_avg'] == 2.1 and data['polls'][2]['sample_size'] == 10004
    assert [(p['pollster'], p['days']) for p in data['legal']] == [('GAD3', 7), ('ElectoPanel', 9)]  # 40dB and CIS have no clandestine poll
    assert set(frames) == {'ban', 'ban-legal'} and list(frames['ban'].columns[:len(publish.BAN_COLUMNS)]) == publish.BAN_COLUMNS


def test_export_event_ban_without_polls_is_empty():
    data, frames = publish.export_event_ban(synthetic_ban().iloc[:0].reset_index(), synthetic_legal().reset_index(), NAMES)
    assert data['polls'] == [] and data['legal'] == [] and frames['ban'].empty and frames['ban-legal'].empty


def test_publish_event_writes_the_ban_part_and_counts_it_in_meta(tmp_path):
    ev = synthetic_event()
    write_backtest_source(str(tmp_path / 'bt'))
    fs = RecordingFileSystem(str(tmp_path / 'site'))
    writer = bundle.BundleWriter(fs)
    comp = FakeComputer()
    out = publish.publish_event('es', '2023-07-23', writer, computer=comp, source=str(tmp_path / 'bt'),
                                prov=fake_prov, **event_readers(ev))
    parts = [p.rsplit('/', 1)[-1] for p in fs.written if p.startswith('site/v1/events/es/2023-07-23/') and p.endswith('.json')]
    assert parts.index('cycle.json') + 1 == parts.index('ban.json') and parts.index('ban.json') + 1 == parts.index('results.json')
    read = lambda path: writer.read_json(path)
    ban = read(bundle.path_event('es', '2023-07-23', 'ban'))['data']
    assert len(ban['polls']) == 3 and {row['pollster'] for row in ban['legal']} == {'GAD3', 'ElectoPanel'}
    assert read(bundle.path_event('es', '2023-07-23', 'meta'))['data']['n_ban'] == 3 and out['n_ban'] == 3
    assert writer.exists(bundle.path_event_csv('es', '2023-07-23', 'ban')) and writer.exists(bundle.path_event_csv('es', '2023-07-23', 'ban-legal'))
    cycle = read(bundle.path_event('es', '2023-07-23', 'cycle'))['data']['polls']
    assert len(cycle) == 3  # the ban polls stay out of the cycle
    assert ('filter_polls', 'results', {'drop_ctypes': ['exit']}) not in comp.calls
    assert any(row['pollster'] == 'GAD3' and row['days'] == 2 for row in ban['polls'])  # the zero-weight tracking row stays
    assert ('filter_polls', 'results', {'drop_mtypes': [], 'drop_ctypes': ['wban', 'exit']}) in comp.calls


def test_publish_event_without_backtest_has_an_empty_model(tmp_path):
    ev = synthetic_event()
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    write_backtest_source(str(tmp_path / 'bt'))
    publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=str(tmp_path / 'bt'),
                          prov=fake_prov, **event_readers(ev))
    assert writer.exists(bundle.path_event_csv('es', '2023-07-23', 'model-shares'))
    out = publish.publish_event('es', '2023-07-23', writer, computer=FakeComputer(), source=str(tmp_path / 'none'),
                                prov=fake_prov, force=True, **event_readers(ev))
    assert out['has_model'] is False
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'model'))['data'] == {
        'horizons': [], 'shares': [], 'seats': [], 'blocks': []}
    meta = writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['data']
    assert meta['has_model'] is False and meta['horizons'] == []
    for name in ('model-shares', 'model-seats', 'model-blocks'):
        assert not writer.exists(bundle.path_event_csv('es', '2023-07-23', name))


@pytest.mark.parametrize('date, reason', [('2019-11-10', 'no official results for es 2019-11-10'),
                                          ('2026-11-29', '2026-11-29 is not an election of es with official results'),
                                          ('2020-01-01', '2020-01-01 is not an election of es with official results')])
def test_publish_event_skips_what_cannot_be_published(tmp_path, date, reason):
    with pytest.raises(publish.NothingToPublish, match=reason):
        publish.publish_event('es', date, make_writer(tmp_path), computer=FakeComputer(), prov=fake_prov,
                              **event_readers(synthetic_event()))
    assert not (tmp_path / 'site').exists()


def test_publish_event_publishes_an_election_with_results_that_is_not_featured(fresh_app, tmp_path):
    """Una elección con resultado oficial pero menos de 10 sondeos útiles (no destacada) se publica: sus errores y
    su ciclo salen de la selección 'results' del Computer y la meta dice que no está analizada."""
    fresh_app.set('fs', FileSystem(str(tmp_path / 'files')))  # app fs without backtest tables
    ev = synthetic_event()
    ev.events.loc[ev.events['date'] == '2023-07-23', 'featured'] = False
    factory = FakeComputer()
    writer = make_writer(tmp_path)
    publish.publish_event('es', '2023-07-23', writer, computer=factory, prov=fake_prov, **event_readers(ev))
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['data']['featured'] is False
    assert ('filter_polls', 'results', {}) in factory.calls
    assert ('get_polls_metric', 'error', 'vs', {'featured': 'results'}) in factory.calls


def test_publish_event_turns_a_computer_value_error_into_nothing_to_publish(tmp_path):
    with pytest.raises(publish.NothingToPublish, match='no events'):
        publish.publish_event('es', '2023-07-23', make_writer(tmp_path), computer=FakeComputer(fail=ValueError('no events')),
                              prov=fake_prov, **event_readers(synthetic_event()))
    assert not (tmp_path / 'site').exists()


def test_publish_event_overwrites_and_keeps_the_old_meta_on_failure(tmp_path, monkeypatch):
    ev = synthetic_event()
    write_backtest_source(str(tmp_path / 'bt'))
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    args = dict(computer=FakeComputer(), source=str(tmp_path / 'bt'), prov=fake_prov, **event_readers(ev))
    writer.clock = lambda: datetime(2029, 1, 1, tzinfo=timezone.utc)  # every part of the first publication, the same second
    publish.publish_event('es', '2023-07-23', writer, **args)
    first = writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['generated_at']
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(publish.events, 'event_summary', lambda frame, blocks: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError):
        publish.publish_event('es', '2023-07-23', writer, **args)
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['generated_at'] == first
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'results'))['generated_at'] == '2030-01-01T00:00:00Z'
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'model'))['generated_at'] == '2030-01-01T00:00:00Z'


def test_publish_event_reads_the_backtest_before_writing_anything(tmp_path, monkeypatch):
    """Las tablas del backtest se leen antes de la primera escritura: si fallan, la publicación viva queda intacta."""
    ev = synthetic_event()
    write_backtest_source(str(tmp_path / 'bt'))
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    args = dict(computer=FakeComputer(), source=str(tmp_path / 'bt'), prov=fake_prov, **event_readers(ev))
    writer.clock = lambda: datetime(2029, 1, 1, tzinfo=timezone.utc)  # every part of the first publication, the same second
    publish.publish_event('es', '2023-07-23', writer, **args)
    first = writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['generated_at']
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(publish.events, 'export_event_model', lambda source, event_date: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError):
        publish.publish_event('es', '2023-07-23', writer, **args)
    for part in ('pollsters', 'results', 'model', 'meta'):
        assert writer.read_json(bundle.path_event('es', '2023-07-23', part))['generated_at'] == first


def write_series_source(folder):
    """Escribe en `folder` un `series.csv` del backtest: 2023-07-23 a 6 días (tres días, PP y PSOE, un hueco en la banda
    de PSOE el primer día, decimales de sobra el último) y 2019-11-10 a 30 días (un día)."""
    rows = [
        ('2023-07-23', 6, '2023-07-15', 'PP', 32.2, 31.1, 33.3), ('2023-07-23', 6, '2023-07-16', 'PP', 32.3, 31.2, 33.4),
        ('2023-07-23', 6, '2023-07-17', 'PP', 32.41234, 31.31234, 33.51234),
        ('2023-07-23', 6, '2023-07-15', 'PSOE', 31.1, None, 32.2), ('2023-07-23', 6, '2023-07-16', 'PSOE', 31.0, 29.9, 32.1),
        ('2023-07-23', 6, '2023-07-17', 'PSOE', 30.98765, 29.88765, 32.08765),
        ('2019-11-10', 30, '2019-11-04', 'PP', 20.5, 19.4, 21.6),
    ]
    pd.DataFrame(rows, columns=['event_date', 'horizon', 'date', 'name', 'mean', 'lo', 'hi']).to_csv(
        os.path.join(folder, 'series.csv'), index=False)


def test_export_event_series_pivots_the_series_of_the_election(tmp_path):
    write_series_source(str(tmp_path))
    data, frame = publish.export_event_series(str(tmp_path), '2023-07-23')
    assert set(data) == set(bundle.SCHEMAS['event-series']) and data['horizon'] == 6
    assert data['dates'] == ['2023-07-15', '2023-07-16', '2023-07-17'] and data['parties'] == ['PP', 'PSOE']
    assert data['mean']['PP'] == [32.2, 32.3, 32.41] and data['lo']['PSOE'] == [None, 29.9, 29.89] and data['hi']['PSOE'][-1] == 32.09
    assert list(frame.columns) == ['date', 'name', 'kind', 'mean', 'lo', 'hi'] and frame.shape[0] == 6 and pd.isna(frame['lo'].iloc[3])
    assert set(frame['kind']) == {'party'} and data['blocks']['parties'] == [] and data['first_polls'] == {}
    assert publish.export_event_series(str(tmp_path), '2015-12-20') == (None, None)
    assert publish.export_event_series(str(tmp_path / 'none'), '2023-07-23') == (None, None)
    assert publish.export_event_series(None, '2023-07-23') == (None, None)


def test_export_event_series_splits_parties_and_blocks_and_carries_the_entries(tmp_path):
    """Las filas `block` del backtest van a `blocks`; las demás (también las de tablas sin `kind`) son partidos."""
    write_series_source(str(tmp_path))
    path = tmp_path / 'series.csv'
    table = pd.read_csv(path)
    table['kind'] = 'party'
    blocks = table.loc[table['name'] == 'PP'].assign(name='Derecha', kind='block')
    pd.concat([table, blocks]).to_csv(path, index=False)
    data, frame = publish.export_event_series(str(tmp_path), '2023-07-23', first_polls={'SALF': '2023-03-01'})
    assert data['parties'] == ['PP', 'PSOE'] and data['blocks']['parties'] == ['Derecha']
    assert data['blocks']['mean']['Derecha'] == [32.2, 32.3, 32.41] and data['first_polls'] == {'SALF': '2023-03-01'}
    assert list(frame.columns) == ['date', 'name', 'kind', 'mean', 'lo', 'hi'] and frame['kind'].iloc[-1] == 'block'
    assert frame.shape[0] == 9 and list(frame['kind']) == ['party'] * 6 + ['block'] * 3


def test_event_entries_reads_the_simulated_parties_and_their_labels():
    """Los partidos de Izquierda/Derecha simulados en la elección, con las etiquetas que heredan por el `smap`."""
    import types
    polls = pd.DataFrame({'date': pd.to_datetime(['2023-01-01', '2023-06-01']), 'PP': [30., 31.], 'PSOE': [25., 26.],
                          'SUMAR': [12., 11.], 'UP': [None, 2.]}).set_index('date')
    comp = types.SimpleNamespace(event_params={'2023-07-23': {
        'parties': {'event': ['PP', 'PSOE', 'FA', 'UP']}, 'smap': {'FA': {'type': 'agg', 'names': ['SUMAR']}},
        'bmaps': {'vs': {'Izquierda': ['PSOE', 'FA', 'UP'], 'Derecha': ['PP']}}}})
    assert publish.event_entries(comp, '2023-07-23', polls) == {'UP': '2023-06-01'}
    assert publish.event_entries(comp, '2023-07-23', polls, known={'UP'}) == {}
    bare = types.SimpleNamespace(event_params={'2023-07-23': {'bmaps': {'vs': {}}}})
    assert publish.event_entries(bare, '2023-07-23', polls) == {}


def test_publish_event_writes_the_series_and_removes_it_when_the_backtest_lacks_it(tmp_path):
    ev = synthetic_event()
    folder = write_backtest_source(str(tmp_path / 'bt'))
    write_series_source(folder)
    fs = RecordingFileSystem(str(tmp_path / 'site'))
    writer = bundle.BundleWriter(fs)
    args = dict(computer=FakeComputer(), source=str(tmp_path / 'bt'), prov=fake_prov, **event_readers(ev))
    out = publish.publish_event('es', '2023-07-23', writer, **args)
    part = writer.read_json(bundle.path_event('es', '2023-07-23', 'series'))
    assert out['has_series'] is True and 'series' in out['seconds']
    assert part['schema'] == 'event-series@1' and part['data']['horizon'] == 6 and part['data']['dates'][-1] == '2023-07-17'
    assert part['data']['first_polls'] == {} and part['data']['blocks']['parties'] == []
    assert writer.exists(bundle.path_event_csv('es', '2023-07-23', 'series'))
    written = [p for p in fs.written if p.startswith('site/v1/events/es/2023-07-23/')]
    assert written[-1].endswith('/meta.json')
    assert written.index(next(p for p in written if p.endswith('/series.json'))) > written.index(next(p for p in written if p.endswith('/model.json')))
    os.remove(os.path.join(folder, 'series.csv'))
    out = publish.publish_event('es', '2023-07-23', writer, force=True, **args)
    assert out['has_series'] is False
    assert not writer.exists(bundle.path_event('es', '2023-07-23', 'series'))
    assert not writer.exists(bundle.path_event_csv('es', '2023-07-23', 'series'))
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['data']['has_model'] is True


def test_publish_event_refuses_to_drop_a_live_model_slice_unless_forced(tmp_path):
    """Sin las tablas del backtest (una fuente vacía, p. ej. un S3 sin `push`) no se borra la lámina del modelo ni la
    serie vivas: se rehúsa sin escribir nada, salvo `force`, que publica sin modelo y retira los gemelos viejos."""
    ev = synthetic_event()
    folder = write_backtest_source(str(tmp_path / 'bt'))
    write_series_source(folder)
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    args = dict(computer=FakeComputer(), prov=fake_prov, **event_readers(ev))
    publish.publish_event('es', '2023-07-23', writer, source=str(tmp_path / 'bt'), **args)
    parts = ('meta', 'model', 'series')
    twins = ('model-shares', 'model-seats', 'model-blocks', 'series')
    first = {part: writer.read_json(bundle.path_event('es', '2023-07-23', part))['generated_at'] for part in parts}
    before = {name: (tmp_path / 'site' / writer.prefix / bundle.path_event_csv('es', '2023-07-23', name)).read_bytes() for name in twins}
    writer.clock = lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(publish.PublishRefused, match='run backtest push'):
        publish.publish_event('es', '2023-07-23', writer, source=str(tmp_path / 'empty'), **args)
    assert {part: writer.read_json(bundle.path_event('es', '2023-07-23', part))['generated_at'] for part in parts} == first
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'results'))['generated_at'] == first['meta']
    assert {name: (tmp_path / 'site' / writer.prefix / bundle.path_event_csv('es', '2023-07-23', name)).read_bytes() for name in twins} == before
    out = publish.publish_event('es', '2023-07-23', writer, source=str(tmp_path / 'empty'), force=True, **args)
    assert out['has_model'] is False and out['has_series'] is False
    assert writer.read_json(bundle.path_event('es', '2023-07-23', 'meta'))['data']['has_model'] is False
    assert not writer.exists(bundle.path_event('es', '2023-07-23', 'series'))
    for name in twins:
        assert not writer.exists(bundle.path_event_csv('es', '2023-07-23', name))


def test_publish_event_without_a_live_model_publishes_has_model_false(tmp_path):
    """Un ámbito nunca publicado con modelo se publica sin él aunque la fuente esté vacía: no hay nada que perder."""
    ev = synthetic_event()
    writer = bundle.BundleWriter(FileSystem(str(tmp_path / 'site')))
    args = dict(computer=FakeComputer(), source=str(tmp_path / 'empty'), prov=fake_prov, **event_readers(ev))
    for _ in range(2):  # la segunda vez hay meta viva, pero sin modelo
        out = publish.publish_event('es-cb', '2023-07-23', writer, **args)
        assert out['has_model'] is False and out['has_series'] is False
    assert writer.read_json(bundle.path_event('es-cb', '2023-07-23', 'meta'))['data']['has_model'] is False


def test_event_dates_to_publish():
    ev = synthetic_event()
    assert publish.event_dates_to_publish('es', 'all', events=lambda scope: ev.events, today='2026-10-11') == ['2019-11-10', '2023-07-23']
    assert publish.event_dates_to_publish('es', '2023-07-23') == ['2023-07-23']
    assert publish.event_dates_to_publish('es', ['2023-07-23', '2019-11-10']) == ['2023-07-23', '2019-11-10']
    with pytest.raises(ValueError):
        publish.event_dates_to_publish('es', '2023-13-01')


def test_event_dates_to_publish_takes_the_past_elections_with_results():
    """`all` publica las elecciones pasadas con resultado oficial, destacadas o no; nunca hoy ni el futuro."""
    events = pd.DataFrame({'date': ['2019-11-10', '2023-07-23', '2026-11-29', '2027-01-01'], 'scope': 'es',
                           'name': None, 'featured': [False, True, False, False],
                           'has_results': [True, True, False, True]})
    assert publish.event_dates_to_publish('es', 'all', events=lambda scope: events, today='2026-10-11') == [
        '2019-11-10', '2023-07-23']


def test_event_summary_weights_by_poll_weight():
    frame = synthetic_analysis().poll_errors
    summary = publish.event_summary(frame, ['Derecha', 'Izquierda'])
    weights = frame['weight'].to_numpy()
    assert summary['n_polls'] == 3 and summary['n_pollsters'] == 3
    assert summary['error_blocks'] == round(float(np.average(frame['error_blocks'], weights=weights)), 2)
    assert summary['bias']['Derecha'] == round(float(np.average(frame['Derecha'], weights=weights)), 2)
    assert set(summary['bias']) == {'Derecha', 'Izquierda'}


def test_event_summary_measures_the_errors_in_the_final_stretch_and_the_block_error_without_sign():
    """Los errores del resumen son los de la recta final (6 a 42 días) y el error de bloques es la media sin signo, no
    el valor absoluto del sesgo (Luis, 2026-12-02); los recuentos siguen siendo del ciclo entero."""
    frame = synthetic_analysis().poll_errors.reset_index()
    frame['days'] = [8, 120, 30]
    frame['error_blocks'] = [2.0, 9.0, -4.0]
    frame['weight'] = [1.0, 1.0, 3.0]
    summary = publish.event_summary(frame.set_index(['event', 'pollster', 'days']), ['Derecha', 'Izquierda'])
    assert summary['n_polls'] == 3 and summary['n_pollsters'] == 3 and summary['n_final'] == 2
    assert summary['error_blocks'] == round((2.0 - 3 * 4.0) / 4, 2) == -2.5
    assert summary['error_blocks_abs'] == round((2.0 + 3 * 4.0) / 4, 2) == 3.5
    final = frame[frame['days'] != 120]
    assert summary['error_avg'] == round(float(np.average(final['error_avg'], weights=final['weight'])), 2)
    late = frame.assign(days=[2, 120, 50]).set_index(['event', 'pollster', 'days'])
    empty = publish.event_summary(late, ['Derecha', 'Izquierda'])
    assert empty['n_polls'] == 3 and empty['n_final'] == 0
    assert empty['error_avg'] is None and empty['error_blocks_abs'] is None and empty['bias']['Derecha'] is None


def test_export_event_cycle_keeps_the_shape_of_the_run_polls_and_skips_unknown_parties():
    data, table = publish.export_event_cycle(synthetic_cycle(), ['PP', 'VOX', 'Nadie'], {('2023-07-10', 1, 0): {'PP': [130, 130]}})
    assert data['parties'] == ['PP', 'VOX'] and set(data['polls'][0]) >= set(publish.POLL_COLUMNS) | {'PP', 'VOX', 'seats'}
    assert data['polls'][0]['seats'] == {'PP': [130, 130]} and all('seats' not in row for row in data['polls'][1:])
    assert [row['pollster_id'] for row in data['polls']] == [1, 3, 2] and data['polls'][0]['sponsor'] is None
    assert 'PSOE' not in data['polls'][0] and table['seats_min_PP'].tolist()[0] == 130 and 'seats_min_PSOE' not in table.columns
    empty, _ = publish.export_event_cycle(synthetic_cycle().iloc[:0], ['PP'])
    assert empty == {'parties': ['PP'], 'columns': publish.POLL_COLUMNS, 'polls': []}


def test_export_event_pollsters_orders_by_error_with_nulls_last():
    frame = synthetic_analysis().poll_errors.copy()
    extra = frame.iloc[[0]].rename(index={'40dB': 'IPSOS'}, level='pollster')
    extra['error_blocks'] = np.nan
    both = pd.concat([frame, extra])
    data, table = publish.export_event_pollsters(both, ['Derecha', 'Izquierda'], {'GAD3': 2})
    assert [r['pollster'] for r in data['rows']] == ['GAD3', '40dB', 'CIS', 'IPSOS']
    assert data['rows'][0]['pollster_id'] == 2 and data['rows'][1]['pollster_id'] is None
    assert list(table.columns) == publish.EVENT_POLLSTER_COLUMNS + ['last_Derecha', 'last_Izquierda']


def test_publish_package_layout():
    """Un submódulo por papel y ninguno tapado por un nombre exportado por el paquete."""
    import inspect
    import pkgutil
    names = sorted(m.name for m in pkgutil.iter_modules(publish.__path__))
    assert names == ['analysis', 'backtest', 'ban', 'common', 'events', 'forecast', 'herd', 'lean', 'parties', 'pointers',
                     'profile', 'shy', 'studies']
    for name in names:
        assert inspect.ismodule(getattr(publish, name)), name
    assert publish.loreg_guard.__module__ == 'mtpy.lib.publish.common'
    assert publish.publish_forecast.__module__ == 'mtpy.lib.publish.forecast'
    assert publish.publish_analysis.__module__ == 'mtpy.lib.publish.analysis'
    assert publish.publish_backtest.__module__ == 'mtpy.lib.publish.backtest'
    assert publish.publish_event.__module__ == 'mtpy.lib.publish.events'
    assert publish.publish_parties.__module__ == 'mtpy.lib.publish.parties'
    assert publish.update_manifest.__module__ == 'mtpy.lib.publish.pointers'
    assert publish.publish_study.__module__ == 'mtpy.lib.publish.studies'


def test_publish_forecast_reports_each_phase_as_it_ends(tmp_path):
    """`progress(step, seconds)` tras cada fase, en orden; `meta` llega con el titular ya escrito."""
    writer, steps = make_writer(tmp_path), []

    def progress(step, seconds):
        steps.append((step, seconds, writer.exists(bundle.path_part('es', RUN, 'headline'))))

    result = publish.publish_forecast('es', writer, RUN, '2026-11-29', n_sim=50, simulator=FakeSimulator(),
                                      stats=fake_stats, prov=fake_prov, progress=progress)
    assert [s[0] for s in steps] == ['init', 'fit', 'nowcast', 'export-nowcast', 'forecast', 'export', 'meta']
    assert all(s[1] >= 0 for s in steps) and [s[2] for s in steps] == [False] * 6 + [True]
    assert set(result['seconds']) == {'init', 'fit', 'nowcast', 'forecast', 'export', 'total'}
    exports = dict((s[0], s[1]) for s in steps)
    assert result['seconds']['export'] == round(exports['export-nowcast'] + exports['export'], 1)


def test_export_parties_rows_are_plain_and_in_table_order():
    """Las filas del catálogo salen limpias (enteros, nulos, booleanos) y en el orden de la tabla."""
    frame = pd.DataFrame({
        'id': [2, 5, 528], 'name': ['PP', 'SUMAR', 'FA'], 'fullname': ['Partido Popular', 'Sumar', np.nan],
        'parent_id': [np.nan, np.nan, 5.0], 'color': ['#1d84ce', '#ef4b91', None],
        'block': pd.Categorical(['Derecha', 'Izquierda', None]), 'regional': [False, False, np.nan],
    })
    data = publish.export_parties(frame)
    env = bundle.envelope('parties', data, None, generated_at='2026-10-19T12:00:00Z')
    rows = bundle.validate('parties', bundle.jsonable(env))['data']['rows']
    assert [row['name'] for row in rows] == ['PP', 'SUMAR', 'FA']
    assert rows[0] == {'id': 2, 'name': 'PP', 'fullname': 'Partido Popular', 'parent_id': None, 'color': '#1d84ce',
                       'block': 'Derecha', 'regional': False}
    assert rows[2] == {'id': 528, 'name': 'FA', 'fullname': None, 'parent_id': 5, 'color': None, 'block': None,
                       'regional': None}
    assert all(type(row['id']) is int for row in rows) and type(rows[2]['parent_id']) is int


def test_publish_parties_writes_the_global_catalogue_without_run(tmp_path):
    writer = make_writer(tmp_path)
    frame = pd.DataFrame({'id': [2, 5], 'name': ['PP', 'SUMAR'], 'fullname': ['Partido Popular', 'Sumar'],
                          'parent_id': [None, None], 'color': ['#1d84ce', '#ef4b91'], 'block': ['Derecha', 'Izquierda'],
                          'regional': [False, False]})
    assert publish.publish_parties(writer, parties=lambda: frame) == {'n_parties': 2}
    assert (tmp_path / 'site' / 'v1' / 'parties.json').exists()
    env = writer.read_json(bundle.path_parties())
    assert env['schema'] == 'parties@1' and env['scope'] is None and env['run_id'] is None and env['mode'] is None
    assert [row['name'] for row in env['data']['rows']] == ['PP', 'SUMAR']


SEAT_ODDS_COLUMNS = ['region_id', 'region', 'name', 'seats', 'k', 'sims', 'p']


def central(sim, madrid, barcelona):
    """Fija el reparto central de la caché del simulador sintético."""
    total = [a + b for a, b in zip(madrid, barcelona)]
    sim.central_table = pd.DataFrame([total, madrid, barcelona], columns=NAMES,
                                     index=pd.Index(['es', 'Madrid', 'Barcelona'], name='region'))


def test_export_seat_odds_counts_by_district_and_party():
    sim = synthetic_simulator(n_sim=50)
    central(sim, [3, 2, 1], [2, 2, 0])
    data, frame = publish.export_seat_odds(sim)
    data = valid('seat-odds', data)
    assert data['n_sim'] == 50 and data['parties'] == NAMES
    assert data['regions'] == [{'id': 28, 'name': 'Madrid', 'seats': 6}, {'id': 8, 'name': 'Barcelona', 'seats': 4}]
    assert [(r['name'], r['seats']) for r in data['rows'] if r['region_id'] == 28] == [('PP', 3), ('PSOE', 2), ('VOX', 1)]
    for row in data['rows']:
        assert set(row) == {'region_id', 'name', 'seats', 'reach'} and isinstance(row['seats'], int)
        assert row['reach'] == sim.seat_reach(row['region_id'])[row['name']]
    assert sum(sum(r['reach']) for r in data['rows'] if r['region_id'] == 28) == 50 * 6
    assert list(frame.columns) == SEAT_ODDS_COLUMNS and len(frame) == sum(len(r['reach']) for r in data['rows'])
    first = frame.iloc[0]
    assert (first['region'], first['name'], first['k']) == ('Madrid', 'PP', 1) and first['p'] == round(first['sims'] / 50, 4)


def test_export_seat_odds_keeps_a_central_seat_no_simulation_gives_and_drops_the_seatless():
    sim = synthetic_simulator(n_sim=50)
    sim.results[:, 2, 2] = 0  # VOX never wins a seat in Barcelona
    central(sim, [3, 2, 1], [2, 2, 0])
    assert (8, 'VOX') not in {(r['region_id'], r['name']) for r in publish.export_seat_odds(sim)[0]['rows']}
    central(sim, [3, 2, 1], [2, 1, 1])
    rows = {(r['region_id'], r['name']): r for r in valid('seat-odds', publish.export_seat_odds(sim)[0])['rows']}
    assert rows[(8, 'VOX')] == {'region_id': 8, 'name': 'VOX', 'seats': 1, 'reach': []}


def test_export_seat_odds_is_empty_without_a_central_allocation():
    sim = synthetic_simulator(n_sim=20)
    sim.params['split'] = False  # the regression mode: `central_result()` is None
    data, frame = publish.export_seat_odds(sim)
    assert valid('seat-odds', data) == {'n_sim': 20, 'parties': NAMES, 'regions': [], 'rows': []}
    assert frame.empty and list(frame.columns) == SEAT_ODDS_COLUMNS


def test_seat_odds_is_a_mode_part_written_with_the_others():
    assert bundle.MODE_PARTS[-3:] == ('scenario', 'seat-odds', 'projection')
    assert [name for name, _ in publish.forecast.MODE_EXPORTERS] == list(bundle.MODE_PARTS)


def test_fitted_simulator_and_run_mode_are_the_recipe_of_publish_forecast():
    """`fitted_simulator` y `run_mode` son la receta de `publish_forecast`: construye en nowcast, ajusta y corre."""
    factory, steps = FakeSimulator(), []
    sim = publish.fitted_simulator('es', '2026-11-29', drange=6, alpha=0.05, seed=42, max_fc=10,
                                   correctors=dict(publish.DEFAULT_CORRECTORS), today='2026-11-23',
                                   simulator=factory, step=steps.append)
    publish.run_mode(sim, 'forecast', 50)
    assert steps == ['init', 'fit'] and [call[0] for call in factory.calls] == ['init', 'fit_forecast', 'run']
    init = factory.calls[0][3]
    assert init['today'] == '2026-11-23' and init['mode'] == 'nowcast' and init['house_effects'] is True
    assert 'limit_date' not in init and factory.calls[1][1] == {'names': NAMES, 'max_fc': 10, 'fillna': True}
    assert factory.calls[2][1:] == ('forecast', {'split': True, 'random': True, 'n_sim': 50, 'horizon': 'deadline'})


def test_export_backtest_table_rounds_the_seat_probabilities_as_probabilities():
    """`p_seats` y `p_first` (y sus `_h`) son probabilidades: nunca pasan a entero aunque todas valgan 0 ó 1."""
    frame = pd.DataFrame({'party': ['PP', 'PSOE'], 'p_seats': [1.0, 1.0], 'p_first': [0.123456, 0.876544],
                          'p_majority_h': [0.0, 0.0], 'p_seats_h': [1.0, 0.0]})
    data, table = publish.export_backtest_table(frame)
    assert table['p_seats'].dtype == float and table['p_seats_h'].dtype == float
    assert table['p_first'].tolist() == [round(0.123456, publish.PROB_DECIMALS), round(0.876544, publish.PROB_DECIMALS)]
