"""Tests del paquete `mtpy/lib/webapi/` sin servidor ni base de datos: validadores, cachés y lector del paquete."""
import json
import os
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest

from mtpy.core.api import HttpError
from mtpy.core.app import App
from mtpy.core.io import FileSystem
from mtpy.lib import bundle, publish, webapi
from tests.fakes import CountingFileSystem

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIXTURES = os.path.join(ROOT, 'tests', 'fixtures', 'bundle')
RUN = '20261008-120000'


def fixture_data(name):
    with open(os.path.join(FIXTURES, name + '.json'), encoding='utf-8') as fh:
        return json.load(fh)['data']


def write_bundle(fs, scope='es', run_id=RUN, manifest=True):
    """Paquete mínimo a partir de los fixtures: un run completo, su history y el manifest."""
    writer = bundle.BundleWriter(fs)
    for part in bundle.RUN_PARTS:
        writer.write_json(bundle.path_part(scope, run_id, part), part, fixture_data(part), scope, run_id=run_id)
    for mode in bundle.MODES:
        for part in bundle.MODE_PARTS:
            writer.write_json(bundle.path_part(scope, run_id, part, mode), part, fixture_data(part), scope,
                              run_id=run_id, mode=mode)
    writer.write_csv(bundle.path_csv(scope, run_id, 'series'), pd.DataFrame({'date': ['2026-10-05'], 'name': ['PP']}))
    writer.write_csv(bundle.path_csv(scope, run_id, 'vote', 'forecast'), pd.DataFrame({'name': ['PP'], 'pct': [40.0]}))
    publish.rebuild_history(writer, scope)
    if manifest:
        publish.update_manifest(writer, {scope: publish.latest_entry(fixture_data('headline') | {'run_id': run_id})})
    return writer


def write_analysis(fs, scope='es'):
    """Análisis publicado de un ámbito a partir de los fixtures: las seis partes y sus gemelos CSV."""
    writer = bundle.BundleWriter(fs)
    tables = {
        'house-effects': pd.DataFrame({'pollster': ['CIS'], 'name': ['PP'], 'cycle': [-3.02]}),
        'herding': pd.DataFrame({'pollster': ['GAD3'], 'herding': [0.742]}),
        'herding-events': pd.DataFrame({'event_date': ['2023-07-23'], 'pollster': ['GAD3'], 'ratio': [0.781]}),
        'poll-errors': pd.DataFrame({'event_date': ['2023-07-23'], 'pollster': ['GAD3'], 'Derecha': [2.81]}),
        'error-data': pd.DataFrame({'date': ['2023-07-16'], 'pollster': ['GAD3'], 'error': [1.67]}),
        'rating-check': pd.DataFrame({'event_scope': ['es'], 'event_date': ['2023-07-23'], 'pollster': ['GAD3'],
                                      'rating': [72.5], 'd_obs': [-0.41]}),
        'rating-check-elections': pd.DataFrame({'event_scope': ['es'], 'event_date': ['2023-07-23'],
                                                'mae_flat': [1.234], 'mae_rated': [1.118]}),
    }
    for name, frame in tables.items():
        writer.write_csv(bundle.path_analysis_csv(scope, name), frame)
    for part in bundle.ANALYSIS_PARTS[1:] + bundle.ANALYSIS_PARTS[:1]:  # `meta` el último, como `publish`
        schema = bundle.ANALYSIS_SCHEMAS[part]
        writer.write_json(bundle.path_analysis(scope, part), schema, fixture_data(schema), scope)
    return writer


def write_study(fs, study='voto-cera', meta=None, parts=None):
    """Estudio publicado a partir de los fixtures: los gemelos CSV mínimos y las partes de `study` (`meta` la última,
    como `publish`), con `meta` sustituyendo campos del `meta` del fixture y `parts` (`{parte: campos}`) los de las
    demás partes."""
    writer = bundle.BundleWriter(fs)
    for name in bundle.STUDY_CSV[study]:
        writer.write_csv(bundle.path_study_csv(study, name), pd.DataFrame({'name': [name], 'value': [1.5]}))
    parts_of = bundle.STUDY_PARTS[study]
    for part in parts_of[1:] + parts_of[:1]:
        schema = bundle.STUDY_SCHEMAS[study][part]
        data = fixture_data(schema) | (parts or {}).get(part, {})
        if part == 'meta':
            data = data | (meta or {})
        writer.write_json(bundle.path_study(study, part), schema, data, None)
    return writer



def write_event(fs, scope='es', date='2023-07-23', model=True, series=None, featured=True):
    """Elección pasada publicada a partir de los fixtures: todas las partes (con `scope` y `event_date`
    sustituidos) y sus CSV mínimos; sin `model`, el modelo va vacío, `has_model` falso y sin `model-districts` ni
    gemelos `model-*`. La
    serie del promedio (`series`, con su CSV) se escribe cuando `series` es verdadero (por defecto, igual que
    `model`: una elección publicada con backtest la tiene). `featured` es el de la meta: falso en una elección
    publicada que no está analizada."""
    series = model if series is None else series
    writer = bundle.BundleWriter(fs)
    tables = {
        'pollsters': pd.DataFrame({'pollster': ['GAD3'], 'error_avg': [0.99]}),
        'polls': pd.DataFrame({'event_date': [date], 'pollster': ['GAD3']}),
        'cycle': pd.DataFrame({'date': ['2023-07-16'], 'pollster': ['GAD3']}),
        'results': pd.DataFrame({'party': ['PP'], 'pct': [33.06]}),
        'districts': pd.DataFrame({'region_id': [28], 'name': ['PP'], 'seats': [17]}),
    }
    if model:
        tables |= {f'model-{name}': pd.DataFrame({'event_date': [date], 'horizon': [6]})
                   for name in ('shares', 'seats', 'blocks', 'districts')}
    if series:
        tables['series'] = pd.DataFrame({'date': ['2023-07-17'], 'name': ['PP'], 'mean': [32.41]})
    for name, frame in tables.items():
        writer.write_csv(bundle.path_event_csv(scope, date, name), frame)
    for part in bundle.EVENT_PARTS[1:] + bundle.EVENT_PARTS[:1]:  # `meta` el último, como `publish`
        if (part == 'series' and not series) or (part == 'model-districts' and not model):
            continue
        schema = bundle.EVENT_SCHEMAS[part]
        data = fixture_data(schema)
        if part == 'meta':
            data = data | {'scope': scope, 'event_date': date, 'has_model': model, 'featured': featured}
        elif part == 'model' and not model:
            data = {key: [] for key in data}
        writer.write_json(bundle.path_event(scope, date, part), schema, data, scope)
    return writer


def write_backtest(fs, scope='es', meta=None):
    """Backtest publicado de un ámbito a partir de los fixtures: las seis partes y sus cinco CSV; `meta` sustituye
    campos de `meta.data`."""
    writer = bundle.BundleWriter(fs)
    for name in bundle.BACKTEST_CSV:
        writer.write_csv(bundle.path_backtest_csv(scope, name), pd.DataFrame({'event_date': ['2023-07-23'], 'horizon': [6]}))
    for part in bundle.BACKTEST_PARTS[1:] + bundle.BACKTEST_PARTS[:1]:  # `meta` el último, como `publish`
        schema = bundle.BACKTEST_SCHEMAS[part]
        data = fixture_data(schema)
        if part == 'meta':
            data = data | {'scope': scope} | (meta or {})
        writer.write_json(bundle.path_backtest(scope, part), schema, data, scope)
    return writer


PARTIES = pd.DataFrame({
    'id': [2, 3, 4, 6, 12], 'name': ['PP', 'PSOE', 'VOX', 'Cs', 'CUP'],
    'fullname': ['Partido Popular', 'Partido Socialista Obrero Español', 'Vox', 'Ciudadanos', "Candidatura d'Unitat Popular"],
    'parent_id': [None] * 5, 'color': ['#1d84ce', '#ef1c27', '#63be21', '#eb6109', '#ffed00'],
    'block': ['Derecha', 'Izquierda', 'Derecha', 'Derecha', 'Separatista'], 'regional': [False] * 5,
})


def write_parties(fs, frame=None):
    """Catálogo de partidos publicado (`parties.json`, junto al manifest) a partir de `PARTIES` o de `frame`."""
    writer = bundle.BundleWriter(fs)
    publish.publish_parties(writer, parties=lambda: PARTIES if frame is None else frame)
    return writer


@pytest.fixture(autouse=True)
def clear_queries():
    """Las cachés de consultas a base y de los parámetros de las elecciones son del módulo: se vacían antes de cada
    test."""
    webapi.queries._QUERIES.clear()
    webapi.checks._PARAMS.clear()
    yield
    webapi.queries._QUERIES.clear()
    webapi.checks._PARAMS.clear()


def use_database(app, host='db.test'):
    """Base simulada en `app`: un `db` cualquiera y `config.db.params.host`; devuelve el `db`."""
    from mtpy.core.app import Config
    app.db = db = object()
    if app.config is None:
        app.set('config', Config({}))
    app.config.offset_set('db', {'params': {'host': host}})
    return db


@pytest.fixture
def site_app(fresh_app, tmp_path):
    """`App` con `fs` local, el catálogo de `data/` y un paquete mínimo publicado para `es`."""
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    write_bundle(fresh_app.fs)
    return fresh_app


def test_validators_accept_the_catalogue_and_reject_the_rest(site_app):
    assert webapi.check_scope('es') == 'es' and webapi.check_scope('es-md') == 'es-md'
    for bad in ("es'", 'es;', 'es-xx', 'ES', 'es/..', ''):
        with pytest.raises(HttpError) as err:
            webapi.check_scope(bad)
        assert err.value.status == 400
    assert webapi.check_run(None) is None and webapi.check_run('') is None
    assert webapi.check_run(RUN) == RUN
    for bad in ('2026-10-08', RUN + '\n', RUN + '/..', 'latest'):
        with pytest.raises(HttpError) as err:
            webapi.check_run(bad)
        assert err.value.status == 400
    assert webapi.check_mode('nowcast') == 'nowcast'
    with pytest.raises(HttpError) as err:
        webapi.check_mode('tomorrow')
    assert err.value.status == 400
    assert webapi.check_part('series', webapi.RUN_PARTS) == 'series'
    with pytest.raises(HttpError) as err:
        webapi.check_part('nope', webapi.RUN_PARTS)
    assert err.value.status == 404
    assert webapi.check_format(None) == 'json' and webapi.check_format('csv') == 'csv'
    with pytest.raises(HttpError) as err:
        webapi.check_format('xml')
    assert err.value.status == 400


def test_ttl_cache_with_an_injected_clock():
    now = [0.0]
    calls = []
    cache = webapi.TTLCache(ttl=60, clock=lambda: now[0])

    def loader():
        calls.append(1)
        return len(calls)
    assert cache.get('k', loader) == 1 and cache.get('k', loader) == 1
    now[0] = 59.9
    assert cache.get('k', loader) == 1
    now[0] = 60.0
    assert cache.get('k', loader) == 2

    def boom():
        raise FileNotFoundError('x')
    with pytest.raises(FileNotFoundError):
        cache.get('other', boom)
    assert cache.get('other', lambda: 'ok') == 'ok'


def test_lru_cache_evicts_the_oldest():
    cache = webapi.LRUCache(maxsize=2)
    assert cache.get('a', lambda: 1) == 1 and cache.get('b', lambda: 2) == 2
    assert cache.get('a', lambda: 99) == 1          # acierto: `a` pasa a ser el más reciente
    assert cache.get('c', lambda: 3) == 3           # expulsa `b`
    assert cache.get('b', lambda: 20) == 20 and len(cache) == 2


def test_settings_defaults_without_config(fresh_app):
    assert webapi.settings() == {'prefix': 'site/v1', 'cache_ttl': 60.0, 'site_url': 'https://demoscopio.es', 'gtm_id': ''}
    from mtpy.core.app import Config
    fresh_app.set('config', Config({'web': {'prefix': 'site-dry/v1', 'cache_ttl': '5', 'site_url': 'https://demoscopio.dev/'}}))
    assert webapi.settings() == {'prefix': 'site-dry/v1', 'cache_ttl': 5.0, 'site_url': 'https://demoscopio.dev', 'gtm_id': ''}
    fresh_app.set('config', Config({'web': {'prefix': '', 'cache_ttl': '', 'site_url': ''}}))
    assert webapi.settings() == {'prefix': 'site/v1', 'cache_ttl': 60.0, 'site_url': 'https://demoscopio.es', 'gtm_id': ''}


def test_site_reads_the_bundle_and_resolves_latest(site_app):
    site = webapi.site()
    assert site is webapi.site()
    manifest = bundle.loads(site.manifest())
    assert manifest['schema'] == 'manifest@1' and site.latest_run('es') == RUN
    assert bundle.loads(site.history('es'))['data']['runs'][0]['run_id'] == RUN
    assert bundle.loads(site.run_file('es', RUN, 'meta'))['schema'] == 'meta@1'
    assert bundle.loads(site.run_file('es', RUN, 'vote', 'forecast'))['mode'] == 'forecast'
    assert site.run_csv('es', RUN, 'series') == b'date,name\n2026-10-05,PP\n'
    assert site.run_csv('es', RUN, 'vote', 'forecast').startswith(b'name,pct\n')
    assert site.freeze() == {'active': False, 'message': None, 'since': None}
    for call, status in (
        (lambda: site.latest_run('es-md'), 404), (lambda: site.history('es-md'), 404),
        (lambda: site.run_file('es', '20200101-000000', 'meta'), 404), (lambda: site.run_csv('es', RUN, 'meta'), 404),
    ):
        with pytest.raises(HttpError) as err:
            call()
        assert err.value.status == status


def test_site_scopes_crosses_the_catalogue_with_the_manifest(site_app):
    data = webapi.site().scopes()
    codes = [row['code'] for row in data['scopes']]
    assert codes[:2] == ['es', 'es-an'] and len(codes) == 18 and data['contract'] == 1
    es = data['scopes'][0]
    assert es['simulable'] is True and es['latest'] == RUN and es['seats'] == 350 and es['parent'] is None
    md = [row for row in data['scopes'] if row['code'] == 'es-md'][0]
    assert md['simulable'] is False and md['latest'] is None and md['parent'] == 'es' and md['name'] == 'Madrid'


def test_site_without_manifest_is_a_503_and_caches_nothing(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    with pytest.raises(HttpError) as err:
        webapi.site().manifest()
    assert err.value.status == 503
    write_bundle(fresh_app.fs)
    assert bundle.loads(webapi.site().manifest())['data']['scopes']['es']['latest'] == RUN


def test_site_pointers_expire_with_the_ttl(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    writer = write_bundle(fresh_app.fs)
    now = [0.0]
    site = webapi.Site(bundle.BundleReader(fresh_app.fs), ttl=60, clock=lambda: now[0])
    assert site.latest_run('es') == RUN
    publish.update_manifest(writer, {'es': {'latest': '20261009-120000'}})
    assert site.latest_run('es') == RUN
    now[0] = 61.0
    assert site.latest_run('es') == '20261009-120000'


def test_site_events_expire_with_the_ttl(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    write_event(fresh_app.fs)
    now = [0.0]
    site = webapi.Site(bundle.BundleReader(fresh_app.fs), ttl=60, clock=lambda: now[0])
    assert site.events('es') == ['2023-07-23']
    write_event(fresh_app.fs, date='2019-11-10', model=False)
    assert site.events('es') == ['2023-07-23']
    now[0] = 61.0
    assert site.events('es') == ['2019-11-10', '2023-07-23']


def counting_site(tmp_path, delay=0.0, workers=16):
    """Site con reloj inyectado sobre un `CountingFileSystem`: `(site, fs, now)`."""
    fs = CountingFileSystem(str(tmp_path), delay=delay)
    now = [0.0]
    return webapi.Site(bundle.BundleReader(fs), ttl=60, clock=lambda: now[0], workers=workers), fs, now


def test_ttl_cache_fresh_tells_an_unexpired_entry():
    now = [0.0]
    cache = webapi.TTLCache(ttl=60, clock=lambda: now[0])
    assert not cache.fresh('k')
    cache.get('k', lambda: None)
    assert cache.fresh('k')
    now[0] = 60.0
    assert not cache.fresh('k')


def test_site_events_read_the_metas_in_parallel_and_never_ask_exists(tmp_path):
    site, fs, now = counting_site(tmp_path, delay=0.02)
    for date in ('2011-11-20', '2015-12-20', '2019-11-10', '2023-07-23'):
        write_event(fs, date=date, model=False)
    fs.reset()
    assert site.events('es') == ['2011-11-20', '2015-12-20', '2019-11-10', '2023-07-23'] == site.reader.list_events('es')
    assert fs.peak >= 2
    fs.reset()
    assert site.events('es-cb') == [] and site.events('es') == site.events('es')
    metas = site.event_metas('es')
    assert list(metas) == site.events('es') and metas['2023-07-23'] == site.event('es', '2023-07-23', 'meta')
    assert fs.calls['exists'] == 0 and fs.calls['read_bytes'] == 0 and fs.calls['listdir'] == 1  # only `es-cb`


def test_site_events_skip_a_date_folder_without_meta(tmp_path):
    site, fs, now = counting_site(tmp_path)
    write_event(fs)
    writer = bundle.BundleWriter(fs)
    writer.write_json(bundle.path_event('es', '2019-11-10', 'results'), 'event-results', fixture_data('event-results'), 'es')
    assert site.events('es') == ['2023-07-23'] == site.reader.list_events('es')
    fs.reset()
    assert site.events('es') == ['2023-07-23'] and list(site.event_metas('es')) == ['2023-07-23']
    assert sum(fs.calls.values()) == 0  # the folder without meta is not asked again within the TTL


def test_site_events_propagate_an_error_that_is_not_a_404_and_cache_nothing(tmp_path, monkeypatch):
    site, fs, now = counting_site(tmp_path)
    write_event(fs)
    write_event(fs, date='2019-11-10', model=False)
    inner = fs.read_bytes
    broken = [True]

    def read(name):
        if broken[0] and name.endswith('2019-11-10/meta.json'):
            raise OSError('S3 down')
        return inner(name)
    monkeypatch.setattr(fs, 'read_bytes', read)
    with pytest.raises(OSError):
        site.events('es')
    broken[0] = False
    assert site.events('es') == ['2019-11-10', '2023-07-23']


def test_site_event_metas_reread_in_parallel_what_expired(tmp_path):
    site, fs, now = counting_site(tmp_path, delay=0.02)
    dates = ['2011-11-20', '2015-12-20', '2019-11-10', '2023-07-23']
    for date in dates:
        write_event(fs, date=date, model=False)
    for date in dates:
        site.event('es', date, 'meta')  # the metas enter the cache at t=0
    now[0] = 30.0
    assert site.events('es') == dates  # the list enters at t=30 and outlives the metas
    now[0] = 61.0
    fs.reset()
    assert list(site.event_metas('es')) == dates
    assert fs.calls == Counter(read_bytes=4) and fs.peak >= 2


def test_site_warm_events_loads_every_scope_in_two_waves_without_deadlock(tmp_path):
    site, fs, now = counting_site(tmp_path, delay=0.02, workers=2)
    scopes = ['es', 'es-md', 'es-an', 'es-ct', 'es-pv', 'es-cb']  # the last one has no elections
    for scope in scopes[:5]:
        write_event(fs, scope=scope, date='2019-11-10', model=False)
        write_event(fs, scope=scope, date='2023-07-23', model=False)
    fs.reset()
    site.warm_events(scopes)
    assert fs.calls == Counter(listdir=6, read_bytes=10) and fs.peak == 2
    fs.reset()
    site.warm_events(scopes)
    assert [site.events(scope) for scope in scopes] == [['2019-11-10', '2023-07-23']] * 5 + [[]]
    assert sum(fs.calls.values()) == 0


def test_site_warm_analysis_ignores_the_unpublished_parts(tmp_path):
    site, fs, now = counting_site(tmp_path)
    write_analysis(fs)
    fs.reset()
    site.warm_analysis(['es', 'es-md'], ('meta', 'poll-errors'))  # nothing of `es-md` is published
    assert fs.calls == Counter(read_bytes=4)
    fs.reset()
    assert site.analysis('es', 'meta') and sum(fs.calls.values()) == 0


def test_site_studies_reads_the_metas_once_and_in_parallel(tmp_path):
    site, fs, now = counting_site(tmp_path, delay=0.02)
    write_study(fs)
    write_study(fs, study='sesgo-cis')
    fs.reset()
    assert site.studies() == ['voto-cera', 'sesgo-cis']
    assert fs.calls == Counter(read_bytes=len(bundle.STUDIES)) and fs.peak >= 2


def test_site_requires_a_file_system(fresh_app):
    with pytest.raises(HttpError) as err:
        webapi.site()
    assert err.value.status == 503


def test_webapi_import_stays_light():
    """Los workers de la web no deben cargar el modelo ni las librerías de ajuste.

    `webapi` y `pages` sólo importan `bundle`; `helpers` carga sklearn y statsmodels dentro de sus funciones.
    scipy queda fuera de la comprobación si otro módulo de `mtpy.core` lo arrastra al importar.
    """
    import subprocess
    import sys
    code = ("import sys, mtpy.lib.webapi, mtpy.lib.pages; "
            "print(sorted(m for m in ('mtpy.lib.data', 'mtpy.lib.publish', 'mtpy.lib.simulator', "
            "'sklearn', 'statsmodels') if m in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == '[]'


def test_settings_fall_back_to_the_default_ttl_on_garbage(monkeypatch):
    fake = SimpleNamespace(config=SimpleNamespace(web=SimpleNamespace(prefix='', cache_ttl='abc')))
    monkeypatch.setattr(App, 'get_', staticmethod(lambda: fake))
    with pytest.warns(UserWarning):
        assert webapi.settings() == {'prefix': bundle.PREFIX, 'cache_ttl': 60.0, 'site_url': webapi.DEFAULT_SITE_URL,
                                     'gtm_id': ''}


def test_check_region_accepts_integers_only():
    assert webapi.check_region(None) is None and webapi.check_region('') is None
    assert webapi.check_region('28') == 28
    for bad in ('abc', '-1', '28.0', '1' * 7, '28;'):
        with pytest.raises(HttpError) as err:
            webapi.check_region(bad)
        assert err.value.status == 400 and err.value.message == 'invalid region'


def test_check_date_accepts_real_iso_dates_only():
    assert webapi.check_date('2026-11-29') == '2026-11-29'
    for bad in ('2026-13-01', '29/11/2026', '', None, '20261129', '2026-02-30', "2026-11-29'"):
        with pytest.raises(HttpError) as err:
            webapi.check_date(bad)
        assert err.value.status == 400 and err.value.message == 'invalid date'


def test_check_pollster_accepts_positive_integers_only():
    assert webapi.check_pollster('12') == 12
    for bad in ('abc', '-1', '', None, '1' * 7, '3;'):
        with pytest.raises(HttpError) as err:
            webapi.check_pollster(bad)
        assert err.value.status == 400 and err.value.message == 'invalid pollster'


def test_check_limit_defaults_and_bounds():
    assert webapi.check_limit(None) == 1000 and webapi.check_limit('') == 1000
    assert webapi.check_limit('50') == 50 and webapi.check_limit('5000') == 5000
    assert webapi.check_limit(None, default=10) == 10
    for bad in ('0', '9999', 'x', '-5', '5.0'):
        with pytest.raises(HttpError) as err:
            webapi.check_limit(bad)
        assert err.value.status == 400 and err.value.message == 'invalid limit'


def test_database_without_db_is_a_503(fresh_app):
    with pytest.raises(HttpError) as err:
        webapi.database()
    assert err.value.status == 503 and err.value.message == 'no database configured'
    sentinel = use_database(fresh_app)
    assert webapi.database() is sentinel


@pytest.mark.parametrize('host', ['', None])
def test_database_without_host_is_a_503_before_reading(fresh_app, monkeypatch, host):
    """`mtpy.run()` siempre crea el adaptador: con `DB_HOST` vacío no hay base, aunque `app.db` exista."""
    calls = []
    monkeypatch.setattr(webapi.queries, 'get_drift', lambda scope: calls.append(scope) or pd.DataFrame())
    use_database(fresh_app, host=host)
    with pytest.raises(HttpError) as err:
        webapi.query_drift('es')
    assert err.value.status == 503 and err.value.message == 'no database configured' and calls == []
    fresh_app.config.offset_unset('db')  # sin sección `db` tampoco hay base
    with pytest.raises(HttpError) as err:
        webapi.database()
    assert err.value.message == 'no database configured'
    use_database(fresh_app, host='db.test')
    assert webapi.query_drift('es').empty and calls == ['es']


def ratings_frame():
    """Ratings de dos eventos (el último es el próximo) y dos casas, como los devuelve `get_ratings`."""
    return pd.DataFrame({
        'event_date': pd.to_datetime(['2023-07-23', '2023-07-23', '2026-11-29', '2026-11-29']),
        'pollster_id': [2, 3, 2, 3],
        'pollster': ['GAD3', 'CIS', 'GAD3', 'CIS'],
        'event_scope': ['es'] * 4,
        'rating': [1.4, 0.6, 1.5, float('nan')],
    })


def test_query_ratings_returns_the_next_event_and_caches(fresh_app, monkeypatch):
    calls = []

    def fake(scope):
        calls.append(scope)
        return ratings_frame()
    monkeypatch.setattr(webapi.queries, 'get_ratings', fake)
    with pytest.raises(HttpError) as err:
        webapi.query_ratings('es')
    assert err.value.status == 503 and calls == []  # sin base no se llega al lector
    use_database(fresh_app)
    frame = webapi.query_ratings('es')
    assert frame['event_date'].dt.strftime('%Y-%m-%d').unique().tolist() == ['2026-11-29']
    assert frame['pollster'].tolist() == ['GAD3', 'CIS'] and calls == ['es']
    webapi.query_ratings('es')
    assert calls == ['es']  # segunda llamada desde la caché
    past = webapi.query_ratings('es', '2023-07-23')
    assert past['rating'].tolist() == [1.4, 0.6] and calls == ['es']  # el evento se filtra fuera de la caché


def test_query_errors_become_503_and_are_logged(fresh_app, monkeypatch):
    errors = []
    use_database(fresh_app)
    fresh_app.set('logger', SimpleNamespace(error=errors.append))

    def boom(scope):
        raise RuntimeError('connection refused')
    monkeypatch.setattr(webapi.queries, 'get_ratings', boom)
    with pytest.raises(HttpError) as err:
        webapi.query_ratings('es')
    assert err.value.status == 503 and err.value.message == 'database unavailable'
    assert len(errors) == 1 and 'connection refused' in errors[0] and 'Traceback' in errors[0]
    calls = []
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: calls.append(scope) or ratings_frame())
    # el fallo no se cacheó: la llamada siguiente vuelve al lector
    assert webapi.query_ratings('es')['pollster'].tolist() == ['GAD3', 'CIS'] and calls == ['es']


def test_query_pollster_profile_and_unknown_pollster(fresh_app, monkeypatch):
    use_database(fresh_app)
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: pd.DataFrame({
        'id': [2, 3], 'name': ['GAD3', 'CIS'], 'mtype': ['private', 'public'], 'quality': [1.0, 0.8],
    }))
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_house_effects', lambda scope: pd.DataFrame({
        'event_date': pd.to_datetime(['2023-07-23']), 'pollster_id': [3], 'party': ['PP'], 'dev_result_c': [-1.2],
    }))
    monkeypatch.setattr(webapi.queries, 'get_herding', lambda scope: pd.DataFrame({
        'event_date': pd.to_datetime(['2023-07-23']), 'pollster_id': [2], 'ratio': [0.78],
    }))
    monkeypatch.setattr(webapi.queries, 'get_pollsters_quality', lambda: pd.DataFrame({
            'pollster_id': [3], 'fieldwork': [2], 'fieldwork_source': ['web'], 'transparency': [2],
            'transparency_source': ['web'], 'independence': [1], 'independence_source': ['web'], 'identity': [1],
            'identity_source': ['web'], 'standards': [1], 'standards_source': ['web'], 'notes': ['ok'],
            'status': ['revisada'], 'checked_at': pd.to_datetime(['2026-10-16']), 'points': [7], 'quality': [56.0],
        }))
    profile = webapi.query_pollster(3, 'es')
    assert list(profile) == ['pollster', 'ratings', 'house_effects', 'herding', 'quality']
    assert profile['quality']['implantation'] == 2 and profile['quality']['national'] is True
    assert profile['quality']['points'] == 7 and profile['quality']['checked_at'] == '2026-10-16'
    assert profile['pollster'] == {'id': 3, 'name': 'CIS', 'mtype': 'public', 'quality': 0.8}
    assert [row['event_date'] for row in profile['ratings']] == ['2023-07-23', '2026-11-29']
    assert profile['ratings'][1]['rating'] is None
    assert profile['house_effects'][0]['dev_result_c'] == -1.2 and profile['herding'] == []
    with pytest.raises(HttpError) as err:
        webapi.query_pollster(999, 'es')
    assert err.value.status == 404 and err.value.message == 'pollster not found'


def quality_frame():
    """Evaluation of the CIS with the columns the split of points needs."""
    return pd.DataFrame({'pollster_id': [3], 'fieldwork': [2], 'transparency': [2], 'independence': [1],
                         'identity': [1], 'points': [7]})


def test_query_pollster_reuses_the_cached_scope_tables(fresh_app, monkeypatch):
    use_database(fresh_app)
    calls = []

    def counted(name, frame):
        return lambda *args: calls.append(name) or frame
    pollsters = pd.DataFrame({'id': [2, 3], 'name': ['GAD3', 'CIS']})
    monkeypatch.setattr(webapi.queries, 'get_pollsters', counted('pollsters', pollsters))
    monkeypatch.setattr(webapi.queries, 'get_ratings', counted('ratings', ratings_frame()))
    monkeypatch.setattr(webapi.queries, 'get_house_effects', counted('house_effects', pd.DataFrame({'pollster_id': [3]})))
    monkeypatch.setattr(webapi.queries, 'get_herding', counted('herding', pd.DataFrame({'pollster_id': [2]})))
    monkeypatch.setattr(webapi.queries, 'get_pollsters_quality',
                        counted('quality', quality_frame()))
    webapi.query_ratings('es')
    webapi.query_house_effects('es')
    webapi.query_herding('es')
    webapi.query_pollsters()
    webapi.query_pollsters_quality()
    assert sorted(calls) == ['herding', 'house_effects', 'pollsters', 'quality', 'ratings']
    assert webapi.query_pollster(3, 'es')['house_effects'] == [{'pollster_id': 3}]
    assert webapi.query_pollster(2, 'es')['herding'] == [{'pollster_id': 2}]
    assert len(calls) == 5  # ninguna lectura más


def test_query_pollster_without_quality_rows_gives_none(fresh_app, monkeypatch):
    """Antes de replicar el CSV la tabla está vacía (o no existe): el perfil lleva `quality` a None."""
    use_database(fresh_app)
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: pd.DataFrame({'id': [3], 'name': ['CIS']}))
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_house_effects', lambda scope: pd.DataFrame({'pollster_id': []}))
    monkeypatch.setattr(webapi.queries, 'get_herding', lambda scope: pd.DataFrame({'pollster_id': []}))
    monkeypatch.setattr(webapi.queries, 'get_pollsters_quality', lambda: pd.DataFrame(columns=['pollster_id', 'quality']))
    assert webapi.query_pollster(3, 'es')['quality'] is None


def test_query_pollster_of_every_scope_reads_the_tables_without_scope(fresh_app, monkeypatch):
    """`every_scope`: los efectos y el herding se leen con `scope=None` (todos los ámbitos) y se cachean aparte;
    los ratings siguen siendo los del ámbito."""
    use_database(fresh_app)
    scopes = []
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: pd.DataFrame({'id': [2, 3], 'name': ['GAD3', 'CIS']}))
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: scopes.append(('ratings', scope)) or ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_house_effects',
                        lambda scope: scopes.append(('house_effects', scope)) or pd.DataFrame({'pollster_id': [3], 'event_scope': ['es-md']}))
    monkeypatch.setattr(webapi.queries, 'get_herding', lambda scope: scopes.append(('herding', scope)) or pd.DataFrame({'pollster_id': [3]}))
    monkeypatch.setattr(webapi.queries, 'get_pollsters_quality', lambda: quality_frame())
    profile = webapi.query_pollster(3, 'es', every_scope=True)
    assert profile['house_effects'] == [{'pollster_id': 3, 'event_scope': 'es-md'}] and profile['herding'] == [{'pollster_id': 3}]
    assert sorted(scopes) == [('herding', None), ('house_effects', None), ('ratings', 'es')]
    webapi.query_pollster(3, 'es', every_scope=True)
    assert len(scopes) == 3  # cacheado


def test_query_polls_defaults_to_the_next_event_and_truncates(fresh_app, monkeypatch):
    use_database(fresh_app)
    seen = []

    def fake_series(scope, event_dates, drop_mtypes=None, drop_contexts=None):
        seen.append((scope, event_dates))
        return pd.DataFrame({
            'event_date': pd.to_datetime(['2026-11-29'] * 3),
            'date': pd.to_datetime(['2026-09-01', '2026-10-01', '2026-09-15']),
            'pollster_id': [2, 3, 2], 'PP': [33.0, 34.0, 35.0],
        })
    monkeypatch.setattr(webapi.queries, 'get_next_event_date', lambda scope: '2026-11-29')
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_poll_series', fake_series)
    frame = webapi.query_polls('es', limit=2)
    assert seen == [('es', '2026-11-29')]
    assert frame['date'].dt.strftime('%Y-%m-%d').tolist() == ['2026-10-01', '2026-09-15']
    frame = webapi.query_polls('es', event='2026-11-29', pollster=2, limit=50)
    assert seen == [('es', '2026-11-29')] and frame['pollster_id'].tolist() == [2, 2]  # misma entrada de caché
    webapi.query_polls('es', event='2023-07-23')
    assert seen[-1] == ('es', '2023-07-23')
    with pytest.raises(HttpError) as err:
        webapi.query_polls('es', event='2020-01-01')
    assert err.value.status == 404 and err.value.message == 'event not found' and len(seen) == 2
    with pytest.raises(HttpError) as err:
        webapi.query_ratings('es', '2020-01-01')
    assert err.value.message == 'event not found'


def test_query_results_reads_each_election_once_for_every_region(fresh_app, monkeypatch):
    use_database(fresh_app)
    seen = []

    def fake_results(scope, date, region):
        seen.append(('results', scope, date, region))
        return pd.DataFrame({'date': pd.to_datetime([date] * 3), 'region_id': [0, 13, 28],
                             'party': ['PP'] * 3, 'pct': [33.1, 35.0, 40.2]})
    monkeypatch.setattr(webapi.queries, 'get_event_results', fake_results)
    monkeypatch.setattr(webapi.queries, 'get_event_dates', lambda scope: seen.append(('events', scope)) or ['2023-07-23'])
    assert webapi.query_results('es', '2023-07-23')['pct'].tolist() == [33.1]
    frame = webapi.query_results('es', '2023-07-23', 28)
    assert frame['pct'].tolist() == [40.2] and frame.index.tolist() == [0]
    assert webapi.query_results('es', '2023-07-23', 99).empty
    assert seen == [('events', 'es'), ('results', 'es', '2023-07-23', None)]
    with pytest.raises(HttpError) as err:
        webapi.query_results('es', '2020-01-01')
    assert err.value.status == 404 and err.value.message == 'event not found'
    assert len(seen) == 2  # una fecha desconocida no lee resultados
    assert sorted(webapi.queries._QUERIES._items) == [('events', 'es'), ('results', 'es', '2023-07-23')]


def test_resolved_events_of_ratings_and_polls(fresh_app, monkeypatch):
    use_database(fresh_app)
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_next_event_date', lambda scope: '2026-11-29')
    assert webapi.ratings_event('es') == '2026-11-29' and webapi.ratings_event('es', '2023-07-23') == '2023-07-23'
    assert webapi.polls_event('es') == '2026-11-29' and webapi.polls_event('es', '2023-07-23') == '2023-07-23'
    with pytest.raises(HttpError) as err:
        webapi.ratings_event('es', '2020-01-01')
    assert err.value.message == 'event not found'
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame().iloc[0:0])
    monkeypatch.setattr(webapi.queries, 'get_next_event_date', lambda scope: None)
    webapi.queries._QUERIES.clear()
    assert webapi.ratings_event('es') is None and webapi.polls_event('es') is None


def test_query_cache_keys_are_bounded_per_scope(fresh_app, monkeypatch):
    use_database(fresh_app)
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings_frame())
    monkeypatch.setattr(webapi.queries, 'get_next_event_date', lambda scope: '2026-11-29')
    monkeypatch.setattr(webapi.queries, 'get_poll_series', lambda scope, event, drop_mtypes=None, drop_contexts=None: pd.DataFrame({'date': [], 'pollster_id': []}))
    webapi.query_ratings('es', '2023-07-23')
    webapi.query_polls('es', pollster=2, limit=5)
    webapi.query_polls('es', limit=50)
    with pytest.raises(HttpError):
        webapi.query_polls('es', event='1999-01-01')
    assert sorted(webapi.queries._QUERIES._items) == [('next_event', 'es'), ('polls', 'es', '2026-11-29'), ('ratings', 'es')]


def test_query_cache_evicts_beyond_its_cap():
    cache = webapi.queries._QUERIES
    assert cache.maxsize == webapi.QUERY_CACHE_SIZE == 128
    for i in range(webapi.QUERY_CACHE_SIZE + 1):
        cache.get(('k', i), lambda i=i: i)
    assert len(cache) == webapi.QUERY_CACHE_SIZE
    assert cache.get(('k', 0), lambda: 'reloaded') == 'reloaded'  # la primera entrada fue expulsada
    assert cache.get(('k', webapi.QUERY_CACHE_SIZE), lambda: 'miss') == webapi.QUERY_CACHE_SIZE


def test_ttl_cache_cap_keeps_the_recently_used():
    cache = webapi.TTLCache(ttl=60, maxsize=2)
    cache.get('a', lambda: 1)
    cache.get('b', lambda: 2)
    assert cache.get('a', lambda: 99) == 1  # acierto: `a` pasa a ser el más reciente
    cache.get('c', lambda: 3)               # expulsa `b`
    assert cache.get('b', lambda: 20) == 20 and cache.get('a', lambda: 99) == 99 and len(cache) == 2


def test_frame_to_records_and_csv():
    frame = pd.DataFrame({
        'event_date': pd.to_datetime(['2026-11-29', '2023-07-23']),
        'name': ['PP', 'PSOE'],
        'pct': [33.5, float('nan')],
    }).set_index('name')
    records = webapi.frame_to_records(frame)
    assert records == [
        {'name': 'PP', 'event_date': '2026-11-29', 'pct': 33.5},
        {'name': 'PSOE', 'event_date': '2023-07-23', 'pct': None},
    ]
    assert webapi.frame_to_records(frame.reset_index())[0] == records[0]  # índice por defecto: se descarta
    assert webapi.frame_to_csv(frame.reset_index()) == b'name,event_date,pct\nPP,2026-11-29,33.5\nPSOE,2023-07-23,\n'


def test_site_analysis_reads_the_published_files(site_app):
    site = webapi.site()
    with pytest.raises(HttpError) as err:
        site.analysis('es', 'herding')
    assert err.value.status == 404 and err.value.message == 'analysis not published'
    with pytest.raises(HttpError) as err:
        site.analysis_csv('es', 'herding')
    assert err.value.status == 404 and err.value.message == 'analysis not published'
    write_analysis(site_app.fs)
    assert bundle.loads(site.analysis('es', 'herding'))['schema'] == 'analysis-herding@1'
    assert site.analysis_csv('es', 'herding-events').startswith(b'event_date,pollster,ratio\n')


def test_site_parties_reads_the_published_catalogue(site_app):
    site = webapi.site()
    with pytest.raises(HttpError) as err:
        site.parties()
    assert err.value.status == 404 and err.value.message == 'parties not published'
    write_parties(site_app.fs)
    env = bundle.loads(site.parties())
    assert env['schema'] == 'parties@1' and env['scope'] is None
    assert [row['name'] for row in env['data']['rows']] == ['PP', 'PSOE', 'VOX', 'Cs', 'CUP']


def test_webapi_package_layout():
    """Un submódulo por papel y ninguno tapado por un nombre exportado por el paquete (D1)."""
    import inspect
    import pkgutil
    names = sorted(m.name for m in pkgutil.iter_modules(webapi.__path__))
    assert names == ['caches', 'checks', 'published', 'queries']
    for name in names:
        assert inspect.ismodule(getattr(webapi, name)), name
    assert webapi.TTLCache.__module__ == 'mtpy.lib.webapi.caches'
    assert webapi.check_scope.__module__ == 'mtpy.lib.webapi.checks'
    assert webapi.Site.__module__ == 'mtpy.lib.webapi.published'
    assert webapi.query_ratings.__module__ == 'mtpy.lib.webapi.queries'
    assert webapi.ROUTES[0][0] == '/api/v1/health'


def test_site_events_and_backtest_read_the_published_files(site_app):
    fs = site_app.fs
    write_event(fs)
    write_event(fs, date='2019-11-10', model=False)
    write_backtest(fs)
    s = webapi.site()
    assert s.events('es') == ['2019-11-10', '2023-07-23'] and s.events('es-cb') == []
    assert json.loads(s.event('es', '2023-07-23', 'pollsters'))['schema'] == 'event-pollsters@1'
    assert s.event_csv('es', '2023-07-23', 'model-seats').startswith(b'event_date')
    assert json.loads(s.event('es', '2023-07-23', 'series'))['data']['horizon'] == 6
    assert s.event_csv('es', '2023-07-23', 'series').startswith(b'date')
    with pytest.raises(HttpError) as missing:
        s.event('es', '2019-11-10', 'series')
    assert missing.value.status == 404 and missing.value.message == 'event not published'
    assert json.loads(s.backtest('es', 'by-horizon'))['data']['rows'][0]['horizon'] == 6
    for call, message in ((lambda: s.event('es', '2020-01-01', 'meta'), 'event not published'),
                          (lambda: s.backtest('es-cb', 'metrics'), 'backtest not published')):
        with pytest.raises(HttpError) as err:
            call()
        assert err.value.status == 404 and err.value.message == message


def test_manifest_is_parsed_once_per_ttl(site_app, monkeypatch):
    """Dos `manifest_data()` y un `manifest()` seguidos parsean el manifiesto una sola vez."""
    calls = []
    real = bundle.loads
    monkeypatch.setattr(webapi.published.bundle, 'loads', lambda raw: calls.append(1) or real(raw))
    s = webapi.site()
    s.manifest_cache_clear()
    s.manifest_data()
    s.manifest_data()
    s.manifest()
    assert len(calls) == 1 and s.manifest_data()['scopes'] and isinstance(s.manifest(), bytes)


def test_query_pollster_path_reads_both_tables_once_per_pollster(fresh_app, monkeypatch):
    """El camino al rating de una casa: sus ratings en todos los ámbitos y las elecciones que sondeó, cada tabla leída
    una vez por casa."""
    use_database(fresh_app)
    calls = []
    monkeypatch.setattr(webapi.queries, 'get_pollster_ratings', lambda pollster_id: calls.append(('ratings', pollster_id)) or pd.DataFrame({
        'event_scope': ['es'], 'event_date': pd.to_datetime(['2023-07-23']), 'pollster_id': [pollster_id], 'rating': [80.0]}))
    monkeypatch.setattr(webapi.queries, 'get_pollster_events', lambda pollster_id: calls.append(('events', pollster_id)) or pd.DataFrame({
        'event_scope': ['es'], 'event_date': pd.to_datetime(['2023-07-23']), 'n_polls': [14]}))
    path = webapi.query_pollster_path(2)
    assert path == {'ratings': [{'event_scope': 'es', 'event_date': '2023-07-23', 'pollster_id': 2, 'rating': 80.0}],
                    'events': [{'event_scope': 'es', 'event_date': '2023-07-23', 'n_polls': 14}]}
    assert webapi.query_pollster_path(2) == path and webapi.query_pollster_path(3)['ratings'][0]['pollster_id'] == 3
    assert calls == [('ratings', 2), ('events', 2), ('ratings', 3), ('events', 3)]


def test_csv_labels_cover_every_csv_of_andorra():
    """Cada CSV del estudio `andorra` tiene su etiqueta pública, y sólo esos."""
    from mtpy.lib import pages
    assert set(pages.analisis.CSV_LABELS['andorra']) == set(bundle.STUDY_CSV['andorra'])
