"""Tests de las páginas servidas por los controladores (`Page`, `Index`, `Promedios`, `Redirect`, `Casas`...) con el
arnés ASGI."""
import copy
import hashlib
import json
import os
import re
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from mtpy import mtpy
from mtpy.core.api import HttpError
from mtpy.core.io import FileSystem
from mtpy.lib import bundle, pages, publish, webapi
from tests.fakes import CountingFileSystem
from tests.test_api_asgi import call
from tests.test_webapi_unit import (  # noqa: F401
    PARTIES, ROOT, RUN, clear_queries, fixture_data, use_database, write_analysis, write_backtest, write_bundle, write_event,
    write_parties, write_study
)


def data_href(body, key):
    """`href` del evento `key` (`ámbito:fecha`) en el JSON inicial del histórico."""
    return {event['key']: event['href'] for event in initial(body)['events']}[key]


def site_api(app):
    """API completa (páginas + /api/v1 + not_found) registrada en `app`."""
    return mtpy.api(routes=pages.ROUTES + webapi.ROUTES, not_found=pages.NOT_FOUND)


@pytest.fixture
def api(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    write_bundle(fresh_app.fs)
    return site_api(fresh_app)


FIXTURE_POLLS = 1  # polls of the `polls` part of tests/fixtures/bundle


def html(body):
    return body.decode('utf-8')


FAR_EVENT = '2027-08-22'  # fin de legislatura: a más de 60 días de cualquier run del fixture


def write_far_bundle(fs, scope='es', run_id=RUN, event_date=FAR_EVENT, headline=None):
    """El paquete del fixture con la elección lejana: `meta`, `headline` y el manifest llevan `event_date`, así que el
    run queda a más de 60 días de la votación y las páginas abren en Hoy (ver `pages.run_horizon`)."""
    writer = write_bundle(fs, scope=scope, run_id=run_id, manifest=False)
    headline = (headline or fixture_data('headline')) | {'event_date': event_date}
    meta = fixture_data('meta') | {'event_date': event_date}
    writer.write_json(bundle.path_part(scope, run_id, 'meta'), 'meta', meta, scope, run_id=run_id)
    writer.write_json(bundle.path_part(scope, run_id, 'headline'), 'headline', headline, scope, run_id=run_id)
    publish.rebuild_history(writer, scope)
    publish.update_manifest(writer, {scope: publish.latest_entry(headline | {'run_id': run_id})})
    return writer

def header_tooltips(table):
    """{etiqueta: tooltip} de las cabeceras de una tabla, con los espacios normalizados (la etiqueta sin su segunda
    línea, `th-sub`)."""
    import html as html_mod
    return {label: re.sub(r'\s+', ' ', html_mod.unescape(title)).strip()
            for title, label in re.findall(r'<th scope="col"[^>]*title="([^"]*)"[^>]*>([^<]*)(?:<span class="th-sub">[^<]*</span>)?</th>',
                                           table)}


def glossary_entries(glossary):
    """{término: definición} de un glosario `<dl>`, con los espacios normalizados."""
    import html as html_mod
    return {dt: re.sub(r'\s+', ' ', html_mod.unescape(re.sub(r'<[^>]+>', '', dd))).strip()
            for dt, dd in re.findall(r'<dt>([^<]*)</dt>\s*<dd>(.*?)</dd>', glossary, re.S)}



def initial(body):
    match = re.search(r'<script type="application/json" id="initial-data">(.*?)</script>', html(body), re.S)
    assert match, 'sin bloque initial-data'
    return json.loads(match.group(1))


def test_promedios_is_rendered_html_with_cache_headers(api):
    status, headers, body = call(api, '/es', query='mode=forecast')
    page = html(body)
    assert status == 200 and headers['content-type'] == 'text/html; charset=utf-8'
    assert headers['cache-control'] == 'public, max-age=60' and headers['etag'].startswith('"')
    assert '<title>Encuestas elecciones generales 2026: promedio y escaños · Demoscopio</title>' in page
    assert 'pronóstico para el' in page and '<a href="#promedio">Promedio</a>' in page
    # `?mode=` switches the page, but no control is rendered: only the district form keeps it hidden
    assert page.count('name="mode"') == 1 and '<input type="hidden" name="mode" value="forecast">' in page
    assert 'id="parties-table"' in page and '<th scope="col">Partido</th>' in page
    assert fixture_data('headline')['forecast']['parties'][0]['name'] in page
    assert '/dist/css/site.css' in page and '/dist/vendor/echarts-5.6.0.min.js' in page and '/dist/js/pages/promedios.js' in page
    assert 'onclick=' not in page and '<script>' not in page
    assert page.count('<script') == 3  # ECharts (defer), el módulo de la página y el bloque JSON


def test_promedios_initial_data_has_the_page_parts_with_one_run(api):
    data = initial(call(api, '/es')[2])
    assert set(data) == {'state', 'meta', 'headline', 'series', 'polls', 'projection', 'vote', 'summary', 'dist_href', 'fan',
                         'districts', 'scenario', 'runs', 'key_dates', 'cards', 'inks', 'deltas', 'catalog'}
    assert data['catalog'] == {'parties': [dict(pages.catalog(data['meta'])['PP'], name='PP')], 'bmaps': data['meta']['bmaps']}
    assert data['state'] == {'scope': 'es', 'mode': 'forecast', 'run': RUN, 'pinned': False}  # a 52 días: Elección
    assert list(data['state']) == ['scope', 'mode', 'run', 'pinned']
    assert data['meta']['run_id'] == RUN and data['headline']['run_id'] == RUN
    assert data['runs']['runs'][0]['run_id'] == RUN


def test_nowcast_and_pinned_run_are_reflected(api):
    status, headers, body = call(api, '/es', query='mode=nowcast&run=' + RUN)
    page = html(body)
    assert status == 200 and 'estimación a' in page
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert 'name="mode"' not in bar and '<span class="pill event-run">Run del 8 oct 2026</span>' in page
    assert initial(body)['state'] == {'scope': 'es', 'mode': 'nowcast', 'run': RUN, 'pinned': True}
    # the mode and the run travel in the links and the form of the districts; the index only has anchors
    assert 'href="/es?mode=nowcast&amp;run={}&amp;region=28&amp;seccion=escanos#districts"'.format(RUN) in page
    assert '<a href="#resultados">Resultados</a>' in bar and '<a href="#escanos">Escaños</a>' in bar


def test_frozen_pages_draw_no_banner_and_keep_the_attribution(api, fresh_app):
    # the freeze shows in the titles («pronóstico definitivo»), not in a bar across the top of the page (Luis,
    # 2026-11-26): the message stays in the manifest, for whoever reads it
    publish.update_manifest(bundle.BundleWriter(fresh_app.fs), freeze={'active': True, 'message': 'Veda electoral'})
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es')[2])
    assert 'freeze-banner' not in page and 'Veda electoral' not in page
    assert 'pronóstico definitivo para el' in page
    assert 'Sondeos: Wikipedia' in page and 'href="/api/v1/manifest"' in page


def test_frozen_manifest_written_before_phase_6_still_renders(api, fresh_app, tmp_path):
    """Un manifest congelado por un job anterior a la fase 6 (`freeze` sin `since`) no rompe las páginas: 200, el
    pronóstico definitivo y sin "congelado desde"."""
    publish.update_manifest(bundle.BundleWriter(fresh_app.fs), freeze={'active': True, 'message': 'Veda'})
    path = tmp_path / bundle.PREFIX / bundle.path_manifest()
    envelope = json.loads(path.read_text())
    envelope['data']['freeze'] = {'active': True, 'message': 'Veda'}
    path.write_text(json.dumps(envelope))
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/es')
    page = html(body)
    assert status == 200 and 'pronóstico definitivo para el' in page and 'freeze-banner' not in page
    assert 'congelado desde' not in page


@pytest.mark.parametrize('path, query, status, text', [
    ('/', 'scope=es-md', 404, 'no tiene actualizaciones del modelo'),
    ('/', 'scope=es-xx', 400, 'Ámbito no válido'),
    ('/es', 'run=2026-10-08', 400, 'Run no válido'),
    ('/es', 'run=20200101-000000', 404, 'Ese run no existe'),
    ('/es', 'mode=tomorrow', 400, 'Modo no válido'),
    ('/elecciones', 'scope=es-xx', 400, 'Ámbito no válido'),
    ('/nope', '', 404, 'Ámbito desconocido'),  # un segmento suelto casa con `/{scope}`
    ('/nope/deeper', '', 404, 'Página no encontrada'),
    ('/promedio', 'scope=es-md', 404, 'no tiene actualizaciones del modelo'),
    ('/escanos', 'scope=es-md', 404, 'no tiene actualizaciones del modelo'),
    ('/casas', 'scope=es-md', 404, 'no tiene actualizaciones del modelo'),
])
def test_page_errors_are_html_and_not_cached(api, fresh_app, monkeypatch, path, query, status, text):
    use_database(fresh_app)
    fake_houses(monkeypatch)
    got, headers, body = call(api, path, query=query)
    assert got == status and headers['content-type'] == 'text/html; charset=utf-8'
    assert headers['cache-control'] == 'no-store' and 'etag' not in headers
    assert text in html(body) and 'alt="Demoscopio"' in html(body)


def test_api_not_found_stays_json(api):
    status, headers, body = call(api, '/api/v1/nope')
    assert status == 404 and json.loads(body) == {'status': 'error', 'message': '404 Not Found'}


def test_without_bundle_the_home_is_a_503_page(fresh_app, tmp_path):
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    status, headers, body = call(site_api(fresh_app), '/')
    assert status == 503 and 'Todavía no hay ninguna actualización del modelo' in html(body)
    assert headers['cache-control'] == 'no-store'


def test_default_scope_is_the_first_published(api, fresh_app):
    """Con `es` publicado, `?scope=` ausente lleva a `es`; un ámbito publicado adicional se lista en el filtro."""
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/metodo/backtest')[2])
    assert '<option value="es" selected>' in page and '<option value="es-md">Madrid</option>' in page


def test_event_pages_live_under_the_scope_and_default_to_the_forecast_near_the_election(api):
    """El run del fixture está a 52 días de la elección (`as_of` 2026-10-08, 29-N): convocada, la pregunta es el
    día de la votación, y el modo por defecto es Elección (2026-10-25)."""
    status, headers, body = call(api, '/es')
    page = html(body)
    assert status == 200 and headers['cache-control'] == 'public, max-age=60'
    assert '<title>Encuestas elecciones generales 2026: promedio y escaños · Demoscopio</title>' in page
    assert 'pronóstico para el 29 nov 2026' in page and 'id="event-bar"' in page and 'Elecciones generales' in page
    assert 'estimación a' not in page and '<input type="hidden" name="mode" value="forecast">' in page
    assert 'href="/es?mode=forecast&amp;region=28&amp;seccion=escanos#districts"' in page and 'id="controls"' not in page
    assert initial(body)['state'] == {'scope': 'es', 'mode': 'forecast', 'run': RUN, 'pinned': False}
    status, _, body = call(api, '/es', query='mode=nowcast&run=' + RUN)
    assert status == 200 and 'estimación a' in html(body) and 'Run del 8 oct 2026' in html(body)


def test_event_pages_default_to_the_nowcast_when_the_election_is_far(api, fresh_app):
    """Con la elección a más de 60 días del run (fin de legislatura, sin convocar), la primera pregunta sigue siendo
    qué pasaría hoy."""
    write_far_bundle(fresh_app.fs)
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/es')
    page = html(body)
    assert status == 200 and 'estimación a' in page and 'pronóstico para el' not in page
    assert 'class="on" href="/es?mode=nowcast" aria-current="page"' in page  # «Encuestas» of the bottom bar
    assert initial(body)['state'] == {'scope': 'es', 'mode': 'nowcast', 'run': RUN, 'pinned': False}


def test_frozen_site_defaults_to_the_forecast_and_an_older_pinned_run_is_not_definitive(api, fresh_app):
    writer = bundle.BundleWriter(fresh_app.fs)
    write_bundle(fresh_app.fs, run_id='20261001-120000', manifest=False)
    publish.update_manifest(writer, {'es': publish.latest_entry(fixture_data('headline') | {'run_id': RUN})},
                            freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    assert 'pronóstico definitivo para el' in html(call(api, '/es')[2])
    page = html(call(api, '/es', query='run=20261001-120000&mode=forecast')[2])
    assert 'pronóstico actualizado el' in page and 'definitivo' not in page


@pytest.mark.parametrize('path, query, location', [
    ('/', 'scope=es&mode=nowcast', '/es?mode=nowcast'),
    ('/promedio', 'scope=es&mode=forecast&run=' + RUN, '/es?mode=forecast&run=' + RUN),
    ('/promedio', '', '/es'),
    # the old seats pages go straight to the section of the event page: the query stays, ``seccion`` says where to
    # scroll and the ``Location`` has no fragment, so the browser keeps the one of the link (``#coalition=...``)
    # (the results with the hemicycle, ``resultados``; the detail of a district, ``escanos``)
    ('/escanos', 'scope=es&region=28', '/es?region=28&seccion=escanos'),
    ('/es/escanos', 'mode=forecast', '/es?mode=forecast&seccion=resultados'),
    ('/es/escanos', '', '/es?seccion=resultados'),
    ('/es/escanos', 'seccion=tabla', '/es?seccion=resultados'),  # an old ``seccion`` gives way to the seats one
    ('/escanos', '', '/es?seccion=resultados'),  # without scope: the first published one
    ('/es/escanos', 'mode=nowcast&run=' + RUN + '&region=8', '/es?mode=nowcast&run=' + RUN + '&region=8&seccion=escanos'),
    ('/modelo', 'scope=es', '/metodo/backtest?scope=es'),
    ('/modelo', '', '/metodo/backtest'),
])
def test_old_urls_redirect_permanently(api, path, query, location):
    status, headers, body = call(api, path, query=query)
    assert status == 301 and headers['location'] == location and headers['cache-control'] == 'no-store'
    assert body == b'' and '#' not in headers['location']


@pytest.mark.parametrize('path', ['/es-zz', '/ES', '/es/', '/es//escanos', '/es-zz/escanos', '/healthz', '/metodo/nope'])
def test_unknown_scopes_and_sections_are_html_404s(api, path):
    status, headers, body = call(api, path)
    assert status == 404 and headers['content-type'].startswith('text/html')


def test_unpublished_catalogue_scope_is_a_404(api):
    for path in ('/es-md', '/es-md/escanos'):
        status, headers, body = call(api, path)
        assert status == 404 and 'no tiene actualizaciones del modelo' in html(body), path
        assert headers['content-type'].startswith('text/html') and 'location' not in headers, path


def test_global_pages_carry_the_scope_filter_and_no_event_bar(api):
    assert 'id="scope-filter"' not in html(call(api, '/elecciones')[2])  # el histórico lleva su propio filtro de ámbito
    for path in ('/metodo/backtest',):
        page = html(call(api, path)[2])
        assert 'id="scope-filter"' in page and 'id="event-bar"' not in page and 'name="mode"' not in page, path
    landing = html(call(api, '/metodo')[2])
    assert 'id="scope-filter"' not in landing and 'id="event-bar"' not in landing
    assert '<option value="es" selected>' in html(call(api, '/metodo/backtest', query='scope=es')[2])


def test_menu_has_the_four_global_entries(api):
    page = html(call(api, '/es')[2])
    for label in ('Inicio', 'Histórico Errores', 'Ranking Encuestadoras', 'Método'):
        assert '>' + label + '</a>' in page
    # ninguna entrada del menú es la actual: la entrada activa de la barra inferior sí lleva `aria-current`
    menu = page[page.index('<nav aria-label="Secciones">'):]
    menu = menu[:menu.index('</nav>')]
    assert 'Portada' not in page and 'aria-current="page"' not in menu


def test_event_bar_days_text():
    from datetime import date
    assert pages.days_left('2026-11-29', today=date(2026, 10, 13)) == 47
    meta = {'event_date': '2026-11-29', 'as_of': '2026-10-13', 'run_id': RUN, 'run_at': '2026-10-13T12:00:00Z'}
    state = {'scope': 'es', 'mode': 'nowcast', 'run': RUN, 'pinned': False}
    scopes = [{'code': 'es', 'name': 'España'}, {'code': 'es-md', 'name': 'Madrid'}]
    info = pages.event_info('es', meta, state, today=date(2026, 10, 13), scopes=scopes)
    assert info['title'] == 'Elecciones generales' and info['days_text'] == 'Faltan 47 días'
    assert info['year'] == '2026'
    assert info['sections'] == [{'id': 'promedio', 'label': 'Promedio', 'href': '#promedio'},
                                {'id': 'resultados', 'label': 'Resultados', 'href': '#resultados'},
                                {'id': 'escanos', 'label': 'Escaños', 'href': '#escanos'},
                                {'id': 'evolucion', 'label': 'Evolución', 'href': '#evolucion'},
                                {'id': 'tabla', 'label': 'Tabla', 'href': '#tabla'}]
    assert pages.event_info('es', meta, state, today=date(2026, 11, 29), scopes=scopes)['days_text'] == 'Jornada electoral'
    assert pages.event_info('es', meta, state, today=date(2026, 12, 2), scopes=scopes)['days_text'] == 'Celebradas hace 3 días'
    assert pages.event_title('es-md', scopes) == 'Elecciones autonómicas · Madrid'


def test_event_info_counts_one_day_and_unknown_dates_and_lists_the_sections():
    from datetime import date
    state = {'scope': 'es', 'mode': 'forecast', 'run': RUN, 'pinned': True}
    scopes = [{'code': 'es', 'name': 'España'}]
    info = pages.event_info('es', {'event_date': '2026-11-29'}, state, today=date(2026, 11, 28), scopes=scopes)
    assert info['days_text'] == 'Falta 1 día' and 'form_action' not in info and info['href'] == '/es'
    # the index of sections links anchors of the same page: the mode and the run stay in the URL as they are
    assert [entry['href'] for entry in info['sections']] == ['#promedio', '#resultados', '#escanos', '#evolucion', '#tabla']
    assert 'tabs' not in info
    unknown = pages.event_info('es', {}, state, today=date(2026, 11, 28), scopes=scopes)
    assert unknown['days_left'] is None and unknown['days_text'] is None and unknown['year'] is None
    assert pages.event_query({'mode': 'nowcast', 'run': RUN, 'pinned': False}) == '?mode=nowcast'
    assert pages.scope_query('es-md') == '?scope=es-md'
    assert pages.default_mode(None) == 'nowcast' and pages.default_mode(6) == 'forecast'


def test_default_mode_is_the_forecast_within_sixty_days_of_the_election():
    """Convocada la elección, la pregunta es el día de la votación, no hoy: a 60 días o menos del evento, contados
    desde el ancla del run (`as_of` → `event_date`, el `horizon_max` del Simulator), el modo por defecto es Elección
    (2026-10-25). El horizonte es la única condición: la veda congela la web a 6 días, ya dentro del plazo, y la
    congelación sólo decide la palabra «definitivo» y las fechas de los títulos. Sin horizonte (un run sin fechas), Hoy."""
    assert pages.FORECAST_HORIZON == 60
    assert pages.default_mode(61) == 'nowcast' and pages.default_mode(60) == 'forecast'
    assert pages.default_mode(34) == 'forecast' and pages.default_mode(-2) == 'forecast'
    assert pages.default_mode(None) == 'nowcast'
    assert pages.run_horizon({'event_date': '2026-11-29', 'as_of': '2026-10-26'}) == 34
    assert pages.run_horizon({'event_date': '2027-05-23', 'as_of': '2026-06-22'}) == 335
    assert pages.run_horizon({'event_date': '2026-11-29'}) is None and pages.run_horizon({}) is None
    assert pages.run_horizon({'as_of': '2026-10-26'}) is None


def test_parse_state_takes_the_scope_of_the_route_and_leaves_the_mode_unresolved(api):
    assert pages.parse_state({}) == {'scope': None, 'mode': None, 'run': None}
    route = pages.parse_state({'scope': 'es-xx', 'mode': 'forecast'}, 'es')
    assert route == {'scope': 'es', 'mode': 'forecast', 'run': None}
    with pytest.raises(HttpError) as invalid:
        pages.parse_state({'scope': 'es-xx'})
    assert invalid.value.status == 400


def test_title_of_rules():
    meta = {'as_of': '2026-10-13', 'event_date': '2026-11-29', 'run_at': '2026-10-13T12:00:00Z'}
    from datetime import date
    assert pages.title_of('nowcast', meta, True, True, True, today=date(2026, 10, 20)) == 'Estimación del 13 oct 2026'
    assert pages.title_of('nowcast', meta, False, False, True, today=date(2026, 10, 20)) == 'Estimación a 20 oct 2026'
    assert pages.title_of('forecast', meta, True, False, True) == 'Pronóstico definitivo para el 29 nov 2026'
    assert pages.title_of('forecast', meta, True, True, False) == 'Pronóstico actualizado el 13 oct 2026'
    assert pages.title_of('forecast', meta, False, True, False) == 'Pronóstico actualizado el 13 oct 2026'
    assert pages.title_of('forecast', meta, False, False, True) == 'Pronóstico para el 29 nov 2026'

def test_footer_names_the_publication_and_the_last_poll(api):
    page = html(call(api, '/es')[2])
    footer = page[page.index('<footer'):page.index('</footer>')]
    assert 'Actualizado: {} ('.format(RUN) in footer and '· Último sondeo: ' in footer
    assert 'commit' not in footer and 'promedio leído' not in footer and '(sucio)' not in footer


def test_event_bar_and_promedios_have_no_mode_sentence_nor_headline(api):
    page = html(call(api, '/es')[2])
    assert 'mode-text' not in page and 'Si las elecciones fueran hoy' not in page
    assert 'class="headline"' not in page and 'Si hoy hubiera elecciones, ' not in page  # nor in its seats (2026-10-14)


def test_method_subpages_and_links():
    assert list(pages.METODO_SECTIONS) == ['promedio', 'escanos', 'rating', 'backtest']
    subpages = pages.subpages('backtest')
    assert [page['id'] for page in subpages] == ['promedio', 'escanos', 'rating', 'backtest']
    assert subpages[3] == {'id': 'backtest', 'title': '¿Cuánto acierta el modelo?', 'href': '/metodo/backtest',
                           'active': True, 'available': True}
    assert not subpages[0]['active'] and all(page['available'] for page in subpages)
    assert pages.method_href('backtest') == '/metodo/backtest' and pages.method_href('rating') == '/metodo/rating'
    assert pages.method_href('nope') == '/metodo'
    assert pages.method_href('promedio') == '/metodo/promedio' and pages.method_href('escanos') == '/metodo/escanos'


def test_header_shows_the_wordmark_the_tagline_and_the_icons(api):
    """La cabecera lleva el logotipo (SVG con el nombre como alt), la línea bajo el nombre, los iconos y las
    metaetiquetas Open Graph con el mismo título y descripción que la página."""
    status, headers, body = call(api, '/es', query='mode=forecast')
    page = html(body)
    assert status == 200
    assert ('<p class="wordmark"><a href="/"><img src="/dist/img/logo.svg" alt="Demoscopio" width="574" '
            'height="100"></a></p>') in page
    assert 'brand-tagline' not in page  # the tagline only lives in the description since phase 8
    assert '<link rel="icon" href="/dist/img/favicon.svg" type="image/svg+xml">' in page
    assert '<link rel="icon" href="/dist/img/favicon.ico" sizes="16x16 32x32 48x48">' in page
    assert '<link rel="apple-touch-icon" href="/dist/img/apple-touch-icon.png">' in page
    assert '<meta property="og:site_name" content="Demoscopio">' in page
    assert '<meta property="og:title" content="Encuestas elecciones generales 2026: promedio y escaños">' in page
    assert '<link rel="canonical" href="https://demoscopio.es/es">' in page
    assert '<meta property="og:url" content="https://demoscopio.es/es">' in page
    description = re.search(r'<meta name="description" content="([^"]+)">', page).group(1)
    assert description and description == re.search(r'<meta property="og:description" content="([^"]+)">', page).group(1)
    assert 'Pronóstico electoral' not in page


def test_canonical_is_the_path_without_the_query(api, fresh_app):
    """La canonical es la URL pública de la página sin su consulta: ningún parámetro elige el contenido (`mode`,
    `run`, `region`, `seccion` y `scope` son vistas de la misma página), y el origen sale de `web.site_url`
    (`WEB_SITE_URL`)."""
    status, headers, body = call(api, '/es', query='mode=nowcast&run=' + RUN)
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/es">' in html(body)
    # ``region`` (the district of the detail table) and ``seccion`` (the 301 of the old seats page, the district
    # form without JS) are views of the same page: one canonical per scope, not one per district (Luis, 2026-11-05)
    status, headers, body = call(api, '/es', query='region=28&mode=forecast')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/es">' in html(body)
    status, headers, body = call(api, '/es', query='mode=forecast&region=28&seccion=escanos')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/es">' in html(body)
    assert '<meta property="og:url" content="https://demoscopio.es/es">' in html(body)
    status, headers, body = call(api, '/es', query='seccion=resultados')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/es">' in html(body)
    # the scope of a global page only sets its filter and its links: one canonical, the one of the sitemap
    status, headers, body = call(api, '/metodo', query='scope=es')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/metodo">' in html(body)
    assert '<meta property="og:url" content="https://demoscopio.es/metodo">' in html(body)
    status, headers, body = call(api, '/')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.es/">' in html(body)
    from mtpy.core.app import Config
    fresh_app.set('config', Config({'web': {'site_url': 'https://demoscopio.dev/'}}))
    status, headers, body = call(api, '/es')
    assert status == 200 and '<link rel="canonical" href="https://demoscopio.dev/es">' in html(body)
    assert '<meta property="og:url" content="https://demoscopio.dev/es">' in html(body)


def test_pages_carry_the_share_image_and_the_large_card(api, fresh_app):
    """Toda página declara la imagen de marca de los enlaces compartidos (`og:image` absoluta según `web.site_url`,
    con la versión del fichero, su tamaño y su texto alternativo) y la tarjeta grande de X; la de error, no."""
    status, headers, body = call(api, '/es')
    page = html(body)
    image = re.search(r'<meta property="og:image" content="([^"]+)">', page).group(1)
    with open(os.path.join(ROOT, 'web', 'dist', 'img', 'og-image.png'), 'rb') as file:
        version = hashlib.md5(file.read()).hexdigest()[:8]
    assert status == 200 and image == 'https://demoscopio.es/dist/img/og-image.png?v=' + version
    assert '<meta property="og:image:type" content="image/png">' in page
    assert '<meta property="og:image:width" content="1200">' in page
    assert '<meta property="og:image:height" content="675">' in page
    assert ('<meta property="og:image:alt" content="Demoscopio: promedio de encuestas, previsión de escaños y ranking '
            'de encuestadoras">') in page
    assert '<meta name="twitter:card" content="summary_large_image">' in page and 'content="summary"' not in page
    assert '<meta name="twitter:creator" content="@luis_sancho">' in page  # the account that signs the footer
    for path, query in (('/', ''), ('/metodo', 'scope=es')):
        assert '<meta property="og:image" content="{}">'.format(image) in html(call(api, path, query=query)[2])
    assert 'og:image' not in html(call(api, '/nope')[2])
    from mtpy.core.app import Config
    fresh_app.set('config', Config({'web': {'site_url': 'https://demoscopio.dev/'}}))
    assert ('<meta property="og:image" content="https://demoscopio.dev/dist/img/og-image.png?v={}">'.format(version)
            in html(call(api, '/es')[2]))


def test_share_image_url_without_the_file_has_no_version(api, monkeypatch, tmp_path):
    """Sin el fichero de la imagen (un despliegue incompleto) las páginas no fallan: la URL sale sin versión."""
    monkeypatch.setattr(pages.common, 'OG_IMAGE_PATH', str(tmp_path / 'missing.png'))
    pages.og_image_version.cache_clear()
    try:
        assert pages.og_image_url() == 'https://demoscopio.es/dist/img/og-image.png'
        assert call(api, '/es')[0] == 200
    finally:
        pages.og_image_version.cache_clear()


def test_error_page_carries_the_brand_and_the_default_description(api):
    """El error 404 HTML lleva la misma cabecera e iconos, y describe el sitio con el nombre y la línea bajo él (la
    descripción por defecto de `base.html`, que todas las páginas sobrescriben)."""
    status, headers, body = call(api, '/nope')
    page = html(body)
    assert status == 404 and '<title>Error 404 · Demoscopio</title>' in page
    assert ('<meta name="description" content="Demoscopio: promedio de encuestas, previsión de escaños y ranking de '
            'encuestadoras en España.">') in page
    assert '<img src="/dist/img/logo.svg" alt="Demoscopio" width="574" height="100">' in page
    assert '<link rel="icon" href="/dist/img/favicon.svg" type="image/svg+xml">' in page
    assert 'brand-tagline' not in page  # the tagline only lives in the description since phase 8


def test_templates_compile_with_strict_undefined():
    env = pages.environment()
    names = sorted(f for f in os.listdir(pages.TEMPLATES_DIR) if f.endswith('.html'))
    assert {'base.html', '_header.html', '_brand.html', '_icons.html', '_footer.html', '_event_bar.html',
            '_scope_filter.html', 'error.html', 'promedios.html', 'casas.html', 'casa.html',
            'metodo_backtest.html'} <= set(names)
    assert 'escanos.html' not in names  # the seats page is a section of promedios.html since 2026-11-04
    for name in names:
        env.get_template(name)


def test_prob_filter_writes_whole_percentages():
    """El filtro `prob` de las plantillas escribe las probabilidades de las simulaciones sin decimal (Luis,
    2026-11-26) y sólo con decimales si la plantilla los pide."""
    prob = pages.environment().filters['prob']
    assert prob(0.879) == '88%' and prob(0.719) == '72%' and prob(0.996) == '> 99%' and prob(0.004) == '< 1%'
    assert prob(0.879, 1) == '87,9%' and prob(None) == '–'


def test_filters_follow_the_js_rules():
    assert pages.fmt_pct(32.66) == '32,7%' and pages.fmt_pct(None) == '–' and pages.fmt_pct(40, 0) == '40%'
    assert pages.fmt_num(1234567) == '1.234.567' and pages.fmt_num(3.14159, 1) == '3,1'
    assert pages.fmt_num(-1234.5, 1) == '-1.234,5' and pages.fmt_num(-1.25, 1) == '-1,3'
    # Las probabilidades van sin decimal (Luis, 2026-11-26): con 10.000 simulaciones el decimal es ruido del sorteo
    assert pages.fmt_prob(0.968) == '97%' and pages.fmt_prob(0.879) == '88%' and pages.fmt_prob(None) == '–'
    assert pages.fmt_prob(0) == '0%' and pages.fmt_prob(1) == '100%'
    assert pages.fmt_prob(0.995) == '> 99%' and pages.fmt_prob(0.9949) == '99%'
    assert pages.fmt_prob(0.003) == '< 1%' and pages.fmt_prob(0.005) == '< 1%' and pages.fmt_prob(0.0051) == '1%'
    assert pages.fmt_prob(0.968, 0) == '97%' and pages.fmt_prob(0.995, 0) == '> 99%'
    assert pages.fmt_prob(0.003, 0) == '< 1%'
    # Con un decimal, pedido a propósito (el p-valor de un contraste): el tope y el suelo se mueven un orden de
    # magnitud
    assert pages.fmt_prob(0.968, 1) == '96,8%' and pages.fmt_prob(0.995, 1) == '99,5%'
    assert pages.fmt_prob(0.9995, 1) == '> 99,9%'
    assert pages.fmt_prob(0.003, 1) == '0,3%' and pages.fmt_prob(0.0004, 1) == '< 0,1%'
    assert pages.fmt_prob(0, 1) == '0,0%' and pages.fmt_prob(1, 1) == '100,0%'
    assert pages.fmt_range(27.31, 38.02) == '27,3–38,0' and pages.fmt_range(118.0, 159.5, 0) == '118–160'
    assert pages.fmt_date('2026-10-13') == '13 oct 2026' and pages.fmt_date('2026-09-05') == '5 sept 2026'
    assert pages.fmt_date('garbage') == '–' and pages.fmt_date(None) == '–'
    assert pages.fmt_datetime('2026-10-08T18:11:02Z') == '8 oct 2026, 20:11'
    assert pages.api_url('es', 'polls', run=RUN, fmt='csv') == '/api/v1/forecast/es/polls?run={}&format=csv'.format(RUN)
    assert pages.api_url('es', 'vote', mode='forecast') == '/api/v1/forecast/es/forecast/vote'


def test_promedios_has_the_series_chart_the_polls_table_and_csv_link(api):
    body = call(api, '/es', query='mode=forecast')[2]
    page = html(body)
    assert 'id="series-chart"' in page and 'Todas las encuestas' in page
    assert 'href="/api/v1/forecast/es/polls?run={}&amp;format=csv"'.format(RUN) in page
    assert ('<th scope="col" data-key="date" aria-sort="descending" title="Días del trabajo de campo del sondeo">'
            '<button type="button" class="sort">Fecha</button></th>') in page
    data = initial(body)
    assert data['projection']['dates'] and data['vote']['when']


def test_unexpected_error_is_a_generic_500_page_and_is_logged(api, fresh_app, monkeypatch):
    """Una excepción inesperada da un 500 HTML genérico, sin traza ni detalle, y se registra una vez."""
    def boom(state, **kwargs):
        raise RuntimeError('boom')

    errors = []
    monkeypatch.setattr(pages, 'promedios_context', boom)
    fresh_app.logger = SimpleNamespace(error=errors.append)
    status, headers, body = call(api, '/es')
    page = html(body)
    assert status == 500 and headers['content-type'] == 'text/html; charset=utf-8'
    assert headers['cache-control'] == 'no-store' and 'etag' not in headers
    assert 'Error interno' in page and 'Traceback' not in page and 'boom' not in page
    assert len(errors) == 1 and 'boom' in errors[0] and 'Traceback' in errors[0]


HOSTILE = '</script><script>alert(1)</script>"\'<b>&'


def test_bundle_strings_are_escaped_and_the_json_island_stays_safe(api, fresh_app, monkeypatch):
    """Textos hostiles del paquete y de la base se escapan en el HTML y en el bloque JSON; un color no válido cae al gris."""
    use_database(fresh_app)
    fake_houses(monkeypatch, name=HOSTILE)
    writer = bundle.BundleWriter(fresh_app.fs)
    meta = fixture_data('meta')
    meta['parties'][0].update(fullname=HOSTILE, color='red;background:url(http://x)')
    writer.write_json(bundle.path_part('es', RUN, 'meta'), 'meta', meta, 'es', run_id=RUN)
    polls = fixture_data('polls')
    polls['polls'][0]['pollster'] = '<b>Hostil</b>'
    writer.write_json(bundle.path_part('es', RUN, 'polls'), 'polls', polls, 'es', run_id=RUN)
    publish.update_manifest(writer, freeze={'active': True, 'message': HOSTILE})
    webapi.site().manifest_cache_clear()
    block = re.compile(r'<script type="application/json" id="initial-data">.*?</script>', re.S)
    for path in ('/es', '/casas', pages.pollster_href(HOSTILE, 1)):
        path, _, query = path.partition('?')
        body = call(api, path, query=query)[2]
        page = html(body)
        rest = block.sub('', page)
        assert '<script>alert' not in page and '&lt;script&gt;alert' in rest
        assert '<b>Hostil' not in page and 'url(' not in rest
        data = initial(body)
        assert data['meta']['parties'][0]['fullname'] == HOSTILE
    assert HOSTILE in [row['pollster'] for row in pages.casas_context(pages.parse_state({'scope': 'es'}))['ranking']]
    home = html(call(api, '/es')[2])
    assert 'background-color: {}'.format(pages.OTHERS_COLOR) in home
    assert '&lt;b&gt;Hostil&lt;/b&gt;' in home


def test_promedios_pinned_run_keeps_the_run_in_the_csv_link(api):
    page = html(call(api, '/es', query='run=' + RUN)[2])
    assert 'run={}&amp;format=csv'.format(RUN) in page
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert '<form' not in bar and 'Run del 8 oct 2026' in bar  # the bar shows the run, without a form
    assert page.count('name="run"') == 1  # only the district form keeps it, hidden


def test_promedios_initial_polls_carry_the_chart_and_table_columns(api):
    data = initial(call(api, '/es')[2])
    parties = set(data['polls']['parties'])
    assert set(data['polls']) == {'parties', 'polls'}
    for poll in data['polls']['polls']:
        assert {'date', 'pollster_id', 'pollster', 'name', 'sample_size', 'href', 'detail_href'} | parties <= set(poll)
        extra = {'sponsor', 'start_date', 'end_date', 'seats', 'rating'}
        assert set(poll) <= {'date', 'pollster_id', 'pollster', 'name', 'sample_size', 'href', 'detail_href'} | extra | parties
        assert poll['href'] == pages.pollster_href(poll['pollster'], poll['pollster_id'])
        assert poll['detail_href'] == pages.poll_detail_href('es', poll)


def test_without_a_published_catalogue_scope_the_home_is_a_503_page(fresh_app, tmp_path):
    """Un manifest cuyo único ámbito no está en el catálogo no se puede pedir por URL: 503, no un `<select>` vacío."""
    fresh_app.set('fs', FileSystem(str(tmp_path)))
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    write_bundle(fresh_app.fs, scope='zz')
    status, headers, body = call(site_api(fresh_app), '/')
    assert status == 503 and 'Todavía no hay ninguna actualización del modelo' in html(body)


def test_polls_table_marks_the_leader_formats_the_values_and_averages_all_the_polls():
    polls = [
        {'date': '2026-10-01', 'pollster': 'GAD3', 'sponsor': 'ABC', 'sample_size': 1010,
         'start_date': '2026-09-28', 'end_date': '2026-09-30', 'PP': 31.1, 'PSOE': 26.1},
        {'date': '2026-09-04', 'pollster': 'CIS', 'sponsor': None, 'sample_size': None, 'PP': 25.5, 'PSOE': 31.0},
        {'date': '2026-09-02', 'pollster': '40dB', 'sponsor': 'Prisa', 'sample_size': 2000, 'PP': None, 'PSOE': None},
    ]
    colors = {'PP': '#1d84ce', 'PSOE': '#ef1c27'}
    table = pages.polls_table(polls, ['PP', 'PSOE'], colors, n=2)
    assert table['total'] == 3 and [r['pollster'] for r in table['rows']] == ['GAD3', 'CIS']
    first = table['rows'][0]
    assert first['date'] == '28–30 Sep' and first['sponsor'] == 'ABC' and first['sample'] == '1.010'
    assert first['fieldwork'] == 'Trabajo de campo: 28 sept 2026 – 30 sept 2026'
    assert first['cells'] == [{'value': '31,1', 'leader': True, 'color': '#1d84ce'},
                              {'value': '26,1', 'leader': False, 'color': '#ef1c27'}]
    second = table['rows'][1]
    assert second['sample'] == '–' and second['fieldwork'] is None and second['cells'][1]['leader']
    # the mean covers every poll, not only the rows rendered
    assert table['mean'] == {'n': 3, 'cells': [{'value': '28,3', 'leader': False, 'color': '#1d84ce'},
                                               {'value': '28,6', 'leader': True, 'color': '#ef1c27'}]}
    empty = pages.polls_table(polls[2:], ['PP', 'PSOE'], {'PP': '#1', 'PSOE': '#2'})
    assert empty['rows'][0]['cells'][0] == {'value': '–', 'leader': False, 'color': '#1'}
    assert empty['mean']['cells'][0]['value'] == '–'
    assert pages.poll_months(polls) == [{'value': '2026-09', 'label': 'Sep 2026'},
                                        {'value': '2026-10', 'label': 'Oct 2026'}]


def test_fmt_num_rounds_ties_on_the_decimal_the_browser_sees():
    import decimal
    import numpy as np
    assert pages.fmt_num(1.595, 2) == '1,60' and pages.fmt_num(73.05, 1) == '73,1' and pages.fmt_num(1.005, 2) == '1,01'
    assert pages.fmt_num(-1.595, 2) == '−1,60'.replace('−', '-') and pages.fmt_num(2.5, 0) == '3'
    assert pages.fmt_num(np.float64(1.595), 2) == '1,60' and pages.fmt_num(decimal.Decimal('1.595'), 2) == '1,60'
    assert pages.fmt_num(1234567, 0) == '1.234.567' and pages.fmt_num(np.int64(12), 1) == '12,0'
    assert pages.fmt_num(float('inf'), 1) == '–' and pages.fmt_num(True, 1) == '–'


def test_fieldwork_label_writes_the_days_of_the_fieldwork_without_the_year():
    assert pages.fieldwork_label('2026-10-29', '2026-10-30') == '29–30 Oct'
    assert pages.fieldwork_label('2026-09-01', '2026-11-01') == '1 Sep–1 Nov'
    assert pages.fieldwork_label('2026-10-30', '2026-10-30') == '30 Oct'
    assert pages.fieldwork_label('2026-12-28', '2027-01-03') == '28 Dic–3 Ene'
    assert pages.fieldwork_label(None, '2026-10-30') == '30 Oct' and pages.fieldwork_label('2026-10-28', None) == '28 Oct'
    assert pages.fieldwork_label(None, None, '2026-10-30') == '30 Oct'
    assert pages.fieldwork_label(None, None, '2026-10-30T00:00:00') == '30 Oct'
    assert pages.fieldwork_label('nope', None, None) == '–' and pages.fieldwork_label(None, None, None) == '–'


def test_polls_table_orders_by_date_keeps_ties_and_tolerates_a_poll_without_date_or_house():
    polls = [
        {'date': '2026-09-05', 'pollster': 'CIS', 'PP': 41.0},
        {'date': '2026-10-01', 'pollster': 'GAD3', 'PP': 30.5},
        {'date': '2026-10-01', 'pollster': 'CIS', 'PP': 40.5, 'PSOE': 40.5},
        {'pollster': None, 'PP': 29.0},
    ]
    table = pages.polls_table(polls, ['PP', 'PSOE'], {})
    assert [(r['pollster'], r['date']) for r in table['rows']] == [
        ('CIS', '1 Oct'), ('GAD3', '1 Oct'), ('CIS', '5 Sep'), ('–', '–')]
    assert table['rows'][0]['cells'][0]['leader'] and table['rows'][0]['cells'][1]['leader']  # tie: both marked
    assert table['rows'][3]['sponsor'] is None and table['rows'][3]['cells'][1]['color'] == pages.OTHERS_COLOR
    assert len(pages.polls_table(polls * 20, ['PP'], {}, n=None)['rows']) == 80
    assert [m['value'] for m in pages.poll_months(polls)] == ['2026-09', '2026-10']
    assert pages.poll_months([{'pollster': 'CIS'}]) == []
    assert pages.polls_table(polls[:1], ['PP'], {})['mean']['n'] == 1


def test_promedios_title_mentions_the_projection_only_in_forecast(api):
    assert 'Promedio de sondeos y proyección' in html(call(api, '/es', query='mode=forecast')[2])
    page = html(call(api, '/es', query='mode=nowcast')[2])
    assert 'Promedio de sondeos' in page and 'y proyección' not in page
    assert 'y la proyección' not in page  # aria-label de los gráficos
    assert 'aria-label="Promedio de sondeos y la proyección"' in html(call(api, '/es', query='mode=forecast')[2])


def test_series_cards_explain_the_election_bar_and_not_a_band(events_site):
    """Luis, 2026-10-26: la banda del promedio ya no se dibuja; en Elección, la barra del final es el rango del 29-N.
    Los textos de Promedios, del detalle de una elección y de las dos páginas del método dejan de hablar de ella."""
    page = html(call(events_site, '/es')[2])
    text = re.sub(r'\s+', ' ', page)
    # the fan of the vote by horizon keeps its own band (it came from Escaños): the average has none
    assert 'banda' not in (text[:text.index('id="fan"')] + text[text.index('id="downloads"'):]).lower()
    assert 'la barra del final es el rango del 95% de cada partido ese día: pasa por el punto para ver las cifras' in text
    assert 'La línea dice dónde está el consenso de las encuestadoras; la barra del final, dónde puede estar el voto el día de la elección.' in text
    assert 'la línea es el promedio de todas' in text
    assert_public_wording(page, '/es')
    detail = re.sub(r'\s+', ' ', html(call(events_site, '/elecciones/es/generales/2023-07')[2]))
    assert 'con su banda' not in detail and 'la banda, su intervalo' not in detail  # the seats range cell keeps its own «banda»
    assert 'La línea dice dónde estaba el consenso de las encuestadoras, no la incertidumbre del resultado' in detail
    method = re.sub(r'\s+', ' ', html(call(events_site, '/metodo/promedio')[2]))
    assert 'Qué significa la precisión del promedio' in method and 'href="#banda">La precisión del promedio</a>' in method
    assert 'ya no la dibujan como una banda' in method and 'Qué significa la banda del promedio' not in method
    seats = re.sub(r'\s+', ' ', html(call(events_site, '/metodo/escanos')[2]))
    assert 'el de su banda' not in seats and 'es la precisión del promedio' in seats and 'la banda del promedio' not in seats


def polls_tbody(page):
    start = page.index('<tbody>', page.index('id="polls-table"'))
    return page[start:page.index('</tbody>', start)]


def test_promedios_polls_table_is_server_rendered_with_fifteen_rows_and_hidden_controls(api):
    body = call(api, '/es')[2]
    page = html(body).replace('\n', ' ')
    assert 'Todas las encuestas' in page and 'id="cycle"' not in page and 'id="polls-more"' not in page
    assert re.search(r'<div class="ctrl-bar" id="polls-controls" hidden>', page)
    assert 'id="polls-from"' in page and 'id="polls-to"' in page
    assert 'Seleccionar todos' in page and 'Seleccionar todas' in page
    assert polls_tbody(page).count('<tr>') == min(15, FIXTURE_POLLS)
    assert 'Media simple' in page and 'class="p mx"' in page
    assert 'Descargar CSV' in page and 'Desliza para ver más' in page
    data = initial(body)
    assert 'table' not in data and {'date', 'pollster'} <= set(data['polls']['polls'][0])  # no sponsor in the fixture


def test_promedios_polls_table_carries_all_parties_counters_and_hides_the_pagination_up_to_fifteen(api):
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    assert '<summary>Partidos (<span data-count>1</span>/1)</summary>' in page
    assert '<summary>Encuestadoras (<span data-count>1</span>/1)</summary>' in page
    assert re.search(r'<input type="checkbox" name="party" value="PP" checked>', page)
    assert re.search(r'<input type="checkbox" name="pollster" value="Sigma Dos" checked>', page)
    assert '<option value="2026-10" selected>Oct 2026</option>' in page and 'id="polls-count">1 sondeo<' in page
    assert re.search(r'<div class="pag" id="polls-pag" hidden>', page)
    assert 'data-key="PP"' in page and 'title="Partido Popular"' in page
    assert ('<th scope="col" data-key="date" aria-sort="descending" title="Días del trabajo de campo del sondeo">'
            '<button type="button" class="sort">Fecha</button></th>') in page
    assert ('<th scope="col" class="f l" data-key="pollster"><button type="button" class="sort">Encuestadora</button></th>'
            in page)
    assert 'th data-key' not in page and 'data-key="sample_size"' in page and '<th scope="col" data-key="sample_size"' in page
    assert '<b>Media simple</b><small>1 sondeo</small>' in page
    assert 'Cada fila es un sondeo' in page and 'no es el promedio del modelo' in page


def test_promedios_polls_table_renders_fifteen_of_many_polls_and_the_island_carries_them_all(api, fresh_app):
    polls = fixture_data('polls')
    base = polls['polls'][0]
    polls['polls'] = [base | {'date': '2026-08-{:02d}'.format(i % 28 + 1), 'sponsor': 'M{}'.format(i),
                              'start_date': '2026-08-01', 'end_date': '2026-08-02'} for i in range(20)]
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.write_json(bundle.path_part('es', RUN, 'polls'), 'polls', polls, 'es', run_id=RUN)
    webapi.site().files.clear()
    body = call(api, '/es')[2]
    page = html(body).replace('\n', ' ')
    tbody = polls_tbody(page)
    assert tbody.count('<tr>') == 15 and '<small>M' in tbody
    assert 'title="Trabajo de campo: 1 ago 2026 – 2 ago 2026"' in tbody
    assert 'id="polls-count">20 sondeos<' in page and '<small>20 sondeos</small>' in page  # the mean covers all
    assert re.search(r'<div class="pag" id="polls-pag" hidden>', page)  # the JS shows it: there are more pages
    data = initial(body)['polls']['polls']
    assert len(data) == 20 and {'sponsor', 'start_date', 'end_date'} <= set(data[0])


def test_promedios_polls_table_links_each_poll_to_its_page(api, fresh_app, events_site):
    polls = fixture_data('polls')
    base = polls['polls'][0]
    polls['polls'] = [base | {'date': '2026-08-02', 'sponsor': 'M1', 'start_date': '2026-08-01', 'end_date': '2026-08-02'}]
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.write_json(bundle.path_part('es', RUN, 'polls'), 'polls', polls, 'es', run_id=RUN)
    webapi.site().files.clear()
    tbody = polls_tbody(html(call(api, '/es')[2]).replace('\n', ' '))
    assert ('<td title="Trabajo de campo: 1 ago 2026 – 2 ago 2026"><a href="/es/sondeos/2026-08-02/sigma-dos/m1">1–2 Ago</a></td>'
            in tbody)
    # the polls of a past election have no page: their date cell is plain text
    past = polls_tbody(html(call(events_site, '/elecciones/es/generales/2023-07')[2]).replace('\n', ' '))
    assert '/sondeos/' not in past and '<td>' in past


def test_event_page_seats_table_histograms_blocks_and_pills(api):
    page = html(call(api, '/es')[2])
    assert '<th scope="col" class="l">Rango 95%</th>' in page and 'Mín–máx' not in page and '<th scope="col">Media</th>' not in page
    # Una sola tarjeta de resultados: la tabla de la vista del hemiciclo (Partidos/Bloques) y un solo gráfico de crestas
    assert 'id="ridge-chart"' in page and 'data-party=' not in page and 'id="histograms"' not in page
    assert re.search(r'cada una con su\s+propio eje', page) and 'grid-small' not in page
    assert 'id="vs-table"' not in page and 'id="blocks-table"' in page
    assert '<div id="seats-blocks" hidden>' in page and '<div id="seats-parties">' in page
    assert 'id="blocks-chart"' not in page and 'id="blocks"' not in page and 'id="seats"' in page
    assert '<fieldset class="pills" id="coalition-parties">' in page
    assert 'class="pill"' in page and 'name="coalition"' in page
    # the caption names the parties of each block of the map (Luis, 2026-11-09), not the old generic sentence
    assert '<caption class="bm-caption">' in page and '<strong>Derecha:</strong> PP</span>' in page
    assert 'Bloques ideológicos' not in page


def test_event_page_seats_tables_links_and_initial(api):
    status, headers, body = call(api, '/es', query='mode=forecast')
    page = html(body)
    assert status == 200 and headers['content-type'] == 'text/html; charset=utf-8'
    assert 'id="parties-table"' in page and '<th scope="col">P(mayoría)</th>' in page
    assert 'id="blocks-table"' in page and 'id="vs-table"' not in page
    assert 'name="coalition" value="PP" checked' in page and 'id="coalition-result"' in page
    assert 'id="fan-chart"' in page and 'id="evolution-chart"' in page
    assert 'href="/api/v1/forecast/es/forecast/summary?run={}&amp;format=csv"'.format(RUN) in page
    assert 'href="/api/v1/forecast/es/fan?run={}&amp;format=csv"'.format(RUN) in page
    downloads = page[page.index('<section class="card" id="downloads"'):]
    assert downloads[:downloads.index('</section>')].count('format=csv') == 5 and 'id="districts"' in page
    data = initial(body)
    assert data['state'] == {'scope': 'es', 'mode': 'forecast', 'run': RUN, 'pinned': False}
    assert data['summary']['majority'] == 176 and data['dist_href'].startswith('/api/v1/forecast/es/forecast/dist?')


def test_event_page_explains_the_fan_and_the_evolution_and_closes_with_the_method(api):
    page = html(call(api, '/es')[2])
    assert 'bloque con más probabilidad de mayoría absoluta' not in page  # sin titular desde 2026-10-14
    fan = page[page.index('id="fan"'):page.index('id="downloads"')]
    assert 'deriva' in fan and 'horizonte 0' in fan and 'no es una predicción de trayectoria' in fan
    evolution = page[page.index('id="evolution"'):page.index('id="pollster"')]
    assert 'run' in evolution and 'hueco' in evolution and 'id="evolution-changes"' in evolution and 'no es una serie de sondeos' in evolution
    assert '¿Cómo simulamos los escaños?' in page and 'href="/elecciones?scope=es"' in page
    assert 'href="/casas?scope=es"' in page
    coalition = re.sub(r'\s+', ' ', page[page.index('id="coalition-result"'):page.index('id="districts"')])
    assert 'suben y bajan a la vez' not in coalition  # los partidos se sortean por separado
    assert ('La suma se hace en cada simulación: en cada una los escaños suman el total de la cámara, así que lo '
            'que gana un partido lo pierde otro') in coalition


def test_event_page_hides_the_seat_distributions_behind_a_button_and_puts_the_evolution_after_the_calculator(api):
    """Luis, 2026-10-30: las curvas del reparto se abren con un botón (la tarjeta de resultados queda en la tabla) y
    «Evolución de las actualizaciones» va debajo de «Calculadora de mayorías» (desde el 2026-11-13, con «Resultados
    por territorio» en medio)."""
    page = html(call(api, '/es')[2])
    card = page[page.index('<section class="card" id="seats"'):page.index('<section class="card" id="coalition"')]
    toggle = re.search(r'<button[^>]*id="ridge-toggle"[^>]*>([^<]*)</button>', card)
    assert toggle and 'hidden' in toggle.group(0) and 'aria-expanded="false"' in toggle.group(0)
    assert 'aria-controls="ridge-chart"' in toggle.group(0) and toggle.group(1) == 'Ver las distribuciones'
    assert re.search(r'<div class="chart" id="ridge-chart"[^>]*\bhidden\b', card)
    assert card.index('id="ridge-toggle"') < card.index('id="ridge-chart"')
    assert 'Ver las distribuciones' in re.sub(r'\s+', ' ', card[card.index('class="how"'):])  # the text names the button
    order = [page.index('<section class="card" id="%s"' % name) for name in ('seats', 'coalition', 'districts', 'evolution', 'fan', 'downloads')]
    assert order == sorted(order)


def test_event_page_region_lives_in_the_district_form_not_in_the_event_bar(api, fresh_app):
    write_districts(fresh_app.fs)
    page = html(call(api, '/es', query='mode=forecast&region=8')[2])
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert 'name="region"' not in bar and '<option value="8" selected>' in page
    form = page[page.index('id="district-form"'):]
    form = form[:form.index('</form>')]
    assert '<input type="hidden" name="mode" value="forecast">' in form
    # the largest district is the default selection
    assert '<option value="28" selected>' in html(call(api, '/es', query='mode=forecast')[2])


def test_event_page_seats_nowcast_and_pinned_run(api):
    page = html(call(api, '/es', query='mode=nowcast&run=' + RUN)[2])
    assert '<span class="pill">estimación a ' in page and 'type="hidden" name="run" value="{}"'.format(RUN) in page
    downloads = page[page.index('<section class="card" id="downloads"'):]
    assert downloads[:downloads.index('</section>')].count('run={}&amp;format=csv'.format(RUN)) == 5


def test_default_coalition_is_the_first_vs_block_present_in_dist():
    meta = {'bmaps': {'vs': {'Derecha': ['PP', 'VOX', 'SALF'], 'Izquierda': ['PSOE']}}}
    summary = {'vs': [{'name': 'Derecha'}, {'name': 'Izquierda'}], 'blocks': []}
    assert pages.default_coalition(meta, summary, ['PSOE', 'VOX', 'PP']) == ['VOX', 'PP']
    assert pages.default_coalition({'bmaps': {}}, {'vs': [], 'blocks': []}, ['PP']) == []


def test_csv_links_cover_the_six_parts_in_order():
    links = pages.csv_links('es', 'nowcast', RUN)
    assert [l['label'] for l in links] == ['Resumen por partido y bloque', 'Escaños por simulación', 'Circunscripciones', 'Reparto central', 'Escaños uno a uno por circunscripción', 'Abanico por horizonte']
    assert links[0]['href'] == '/api/v1/forecast/es/nowcast/summary?run={}&format=csv'.format(RUN)
    assert links[4]['href'] == '/api/v1/forecast/es/nowcast/seat-odds?run={}&format=csv'.format(RUN)
    assert links[5]['href'] == '/api/v1/forecast/es/fan?run={}&format=csv'.format(RUN)
    five = pages.csv_links('es', 'nowcast', RUN, skip=('seat-odds',))
    assert [l['label'] for l in five] == [l['label'] for l in links if 'uno a uno' not in l['label']] and len(five) == 5


DISTRICTS = {
    'parties': ['PP', 'PSOE'],
    'regions': [{'id': 8, 'name': 'Barcelona', 'seats': 32}, {'id': 28, 'name': 'Madrid', 'seats': 37}],
    'rows': [
        {'region_id': 8, 'region': 'Barcelona', 'name': 'PP', 'pct': 20.0, 'pct_lo': 17.0, 'pct_hi': 23.0, 'seats': 7.0, 'seats_mean': 7.1, 'seats_lo': 6.0, 'seats_hi': 8.0, 'p_seats': 1.0},
        {'region_id': 8, 'region': 'Barcelona', 'name': 'PSOE', 'pct': 25.0, 'pct_lo': 22.0, 'pct_hi': 28.0, 'seats': 9.0, 'seats_mean': 9.2, 'seats_lo': 8.0, 'seats_hi': 10.0, 'p_seats': 1.0},
        {'region_id': 28, 'region': 'Madrid', 'name': 'PP', 'pct': 39.0, 'pct_lo': 34.0, 'pct_hi': 44.0, 'seats': 16.0, 'seats_mean': 15.8, 'seats_lo': 14.0, 'seats_hi': 18.0, 'p_seats': 1.0},
        {'region_id': 28, 'region': 'Madrid', 'name': 'PSOE', 'pct': 24.0, 'pct_lo': 20.0, 'pct_hi': 28.0, 'seats': 9.0, 'seats_mean': 9.1, 'seats_lo': 8.0, 'seats_hi': 11.0, 'p_seats': 1.0},
    ],
}
SCENARIO = {'simulation': 3, 'parties': ['PP', 'PSOE'], 'rows': [
    {'region_id': 0, 'region': 'es', 'seats': [140, 106]},
    {'region_id': 8, 'region': 'Barcelona', 'seats': [7, 9]},
    {'region_id': 28, 'region': 'Madrid', 'seats': [16, 9]},
]}


def write_districts(fs, districts=DISTRICTS, scenario=SCENARIO, scope='es', run_id=RUN):
    writer = bundle.BundleWriter(fs)
    for mode in bundle.MODES:
        writer.write_json(bundle.path_part(scope, run_id, 'districts', mode), 'districts', districts, scope, run_id=run_id, mode=mode)
        writer.write_json(bundle.path_part(scope, run_id, 'scenario', mode), 'scenario', scenario, scope, run_id=run_id, mode=mode)


def test_event_page_districts_default_to_the_largest_and_link_the_rows(api, fresh_app):
    write_districts(fresh_app.fs)
    page = html(call(api, '/es', query='mode=forecast')[2])
    assert 'id="districts"' in page and '<option value="28" selected>Madrid</option>' in page
    assert 'Madrid · 37 escaños' in page  # caption del detalle
    assert 'href="/es?mode=forecast&amp;region=8&amp;seccion=escanos#districts"' in page
    assert '<td title="6–8">7</td>' in page and '<td title="14–18">16</td>' in page
    assert '<td>TOTAL</td>' in page and '140' in page and '<th scope="col" data-key="total">Total</th>' in page
    page = html(call(api, '/es', query='mode=forecast&region=8')[2])
    assert '<option value="8" selected>Barcelona</option>' in page and 'Barcelona · 32 escaños' in page
    assert '<form id="district-form" method="get" action="/es#districts">' in page
    assert 'name="scope"' not in page  # el ámbito va en la ruta


def test_event_page_territory_table_has_hidden_controls_and_the_island_carries_the_districts(api, fresh_app):
    write_districts(fresh_app.fs)
    body = call(api, '/es', query='mode=forecast')[2]
    page = html(body).replace('\n', ' ')
    assert 'Resultados por territorio' in page and 'Circunscripciones</h2>' not in page
    assert re.search(r'<div class="series-controls" id="territory-controls" hidden>', page)
    assert 'name="tmode" value="esc" checked' in page and 'name="level"' not in page  # el fixture no trae comunidades
    assert '<table id="district-table" class="geo">' in page and 'data-key="total"' in page and 'TOTAL' in page
    assert 'Desliza para ver más' in page and 'id="district-form"' in page and 'id="region-table"' in page
    assert 'la media ponderada por los votos de la elección anterior' in re.sub(r'\s+', ' ', page)
    data = initial(body)
    assert {'districts', 'scenario'} <= set(data) and data['districts']['regions'][0]['id'] == 8
    with_communities = {**DISTRICTS, 'regions': [dict(r, community={'code': 13 if r['id'] == 28 else 9, 'name': 'X'}, votes=100) for r in DISTRICTS['regions']]}
    write_districts(fresh_app.fs, districts=with_communities)
    webapi.site().files.clear()
    page = html(call(api, '/es', query='mode=forecast')[2]).replace('\n', ' ')
    assert 'name="level" value="ccaa" checked' in page and 'name="level" value="prov"' in page


def test_event_page_region_detail_skips_parties_that_do_not_stand(api, fresh_app):
    absent = {'region_id': 28, 'region': 'Madrid', 'name': 'VOX', 'pct': None, 'pct_lo': None, 'pct_hi': None,
              'seats': 0.0, 'seats_mean': 0.0, 'seats_lo': 0.0, 'seats_hi': 0.0, 'p_seats': 0.0}
    write_districts(fresh_app.fs, districts=DISTRICTS | {'rows': DISTRICTS['rows'] + [absent]})
    page = html(call(api, '/es', query='mode=forecast&region=28')[2])
    detail = page[page.index('id="region-table"'):]
    detail = detail[:detail.index('</table>')]
    assert '– %' not in detail and detail.count('<tr>') == 3  # cabecera, PP y PSOE
    assert '34,0–44,0%' in detail


def test_event_page_vote_and_seats_switches_and_headers_share_their_labels(api, fresh_app):
    """Luis, 2026-11-05: todos los selectores de la página del evento dicen «% Voto» y «Escaños» (Evolución decía
    «Voto» y la tabla de sondeos «% de voto»); la tabla del territorio titula «% Voto», como las demás tablas."""
    write_districts(fresh_app.fs)
    page = html(call(api, '/es', query='mode=forecast&region=28')[2])
    radios = re.findall(r'<input type="radio" name="(\w+)" value="(pct|esc|seats)"( checked)?> ([^<]+)</label>', page)
    assert {name for name, *_ in radios} == {'evmetric', 'tmode'}
    assert [label for _, value, _, label in radios if value == 'pct'] == ['% Voto'] * 2
    assert [label for _, value, _, label in radios if value != 'pct'] == ['Escaños'] * 2
    assert '<th scope="col">Voto</th>' not in page and '<th scope="col">% Voto</th>' in page[page.index('id="region-table"'):]
    assert 'con «% Voto», el voto de cada partido; con «Escaños», sus escaños' in re.sub(r'\s+', ' ', page)


def test_event_page_district_form_keeps_the_pinned_run(api, fresh_app):
    write_districts(fresh_app.fs)
    page = html(call(api, '/es', query='mode=forecast&run=' + RUN)[2])
    assert page.count('type="hidden" name="run" value="{}"'.format(RUN)) == 1  # sólo el formulario de circunscripción
    assert 'href="/es?mode=forecast&amp;run={}&amp;region=8&amp;seccion=escanos#districts"'.format(RUN) in page


# Página del evento unida (2026-11-04): Promedios y Escaños en `/{scope}`, una sola página por secciones con ancla
# (Promedio · Resultados · Escaños · Evolución · Tabla desde el 2026-11-13) y sin duplicados.

EVENT_SECTION_CARDS = (
    ('promedio', ('series',)),
    ('resultados', ('hemicycle-card', 'seats', 'coalition')),
    ('escanos', ('districts',)),
    ('evolucion', ('evolution', 'pollster')),
    ('tabla', ('polls', 'fan', 'downloads')),
)


def event_sections(page):
    """{id: html} de las secciones de la página del evento: cada una va de su apertura a la de la siguiente, y la
    última hasta el cierre."""
    marks = [(name, page.index('<section class="event-section" id="%s">' % name)) for name, _ in EVENT_SECTION_CARDS
             if '<section class="event-section" id="%s">' % name in page]
    ends = [start for _, start in marks[1:]] + [page.index('id="closing"')]
    return {name: page[start:end] for (name, start), end in zip(marks, ends)}


def test_event_page_merges_promedios_and_escanos_in_order(api):
    page = html(call(api, '/es', query='mode=forecast')[2])
    order = [page.index('id="%s"' % name) for name, _ in EVENT_SECTION_CARDS]
    assert order == sorted(order)
    assert page.index('id="kpis"') < page.index('id="pcards"') < order[0]  # KPIs y carrusel, fuera de las secciones
    sections = event_sections(page)
    for name, cards in EVENT_SECTION_CARDS:
        inside = [sections[name].index('<section class="card%s" id="%s"' % (' hemi-card' if card == 'hemicycle-card' else '', card))
                  for card in cards]
        assert inside == sorted(inside), name
    assert page.index('id="tabla"') < page.index('id="closing"') and page.count('class="card card-closing"') == 1
    for gone in ('id="seats-bar"', 'id="seats-download"', 'id="blocks-result-table"', 'id="parties-card"',
                 'id="blocks-card"', 'id="evolution-card"', 'pestaña'):
        assert gone not in page, gone
    # el único selector Partidos / Bloques es el del hemiciclo; la tabla de bloques espera oculta
    assert 'name="rview" value="partidos" checked' in page and 'name="sview"' not in page
    seats = sections['resultados']
    assert '<div id="seats-parties">' in seats and '<div id="seats-blocks" hidden>' in seats
    assert 'id="ridge-toggle"' in seats and 'id="ridge-chart"' in seats and 'id="coalition-result"' in seats
    assert re.search(r'<h2>Resultados <span class="pill">', seats)
    assert 'Voto y escaños previstos de cada partido o bloque, con su rango del 95% y sus probabilidades.' in seats
    assert page.count('<script type="module"') == 1 and '/dist/js/pages/promedios.js' in page
    assert '/dist/js/pages/escanos.js' not in page


def test_event_page_title_and_index(api):
    page = html(call(api, '/es', query='mode=forecast')[2])
    assert '<title>Encuestas elecciones generales 2026: promedio y escaños · Demoscopio</title>' in page
    assert re.search(r'<meta name="description" content="Elecciones generales 2026: promedio de las encuestas, [^"]*">',
                     page)
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    index = re.search(r'<nav class="seg lg event-index" aria-label="Secciones de la página">(.*?)</nav>', bar, re.S).group(1)
    assert re.findall(r'<a href="#(\w+)">([^<]+)</a>', index) == [
        ('promedio', 'Promedio'), ('resultados', 'Resultados'), ('escanos', 'Escaños'), ('evolucion', 'Evolución'),
        ('tabla', 'Tabla')]
    assert 'aria-current' not in index and 'href="/es/escanos' not in bar
    info = pages.event_info('es', {'event_date': '2026-11-29'}, {'scope': 'es', 'mode': 'forecast', 'run': RUN,
                                                                 'pinned': False}, scopes=[{'code': 'es', 'name': 'España'}])
    assert 'tabs' not in info and info['sections'][0] == {'id': 'promedio', 'label': 'Promedio', 'href': '#promedio'}
    assert [entry['id'] for entry in info['sections']] == [name for name, _ in pages.EVENT_SECTIONS]


def test_the_event_page_index_says_results_and_seats_and_no_anchor_of_before_is_left(events_site):
    status, _, body = call(events_site, '/es', query='mode=forecast')
    page = re.sub(r'\s+', ' ', html(body))
    index = page[page.index('class="seg lg event-index"'):]
    assert re.findall(r'<a href="#([a-z]+)"[^>]*>([^<]+)</a>', index[:index.index('</nav>')]) == [
        ('promedio', 'Promedio'), ('resultados', 'Resultados'), ('escanos', 'Escaños'), ('evolucion', 'Evolución'),
        ('tabla', 'Tabla')]
    assert re.findall(r'<section class="event-section" id="([a-z]+)"', page) == [
        'promedio', 'resultados', 'escanos', 'evolucion', 'tabla']
    results = page[page.index('id="resultados"'):page.index('<section class="event-section" id="escanos"')]
    assert all('id="{}"'.format(card) in results for card in ('hemicycle-card', 'seats', 'coalition'))
    seats = page[page.index('<section class="event-section" id="escanos"'):page.index('id="evolucion"')]
    assert 'id="districts"' in seats and 'seccion=escanos#districts' in seats and 'action="/es#districts"' in seats
    assert not [old for old in ('#territorio', 'id="territorio"', 'seccion=territorio') if old in page]


def test_event_page_results_table_columns(events_site, api):
    page = html(call(events_site, '/es', query='mode=forecast')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', parties) == [
        'Partido', '% Voto', 'vs 2023', 'Escaños', 'vs 2023', 'Rango 95%', 'P(escaño)', 'P(primero)', 'P(mayoría)']
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', blocks) == [
        'Bloque', '% Voto', 'vs 2023', 'Escaños', 'vs 2023', 'Rango 95%', 'P(mayoría)']
    row = re.findall(r'<tr>(.*?)</tr>', parties, re.S)[1]
    assert row.count('<td') == 9 and re.findall(r'<td>([^<]*)</td>', row)[-3:] == ['50%', '62%', '0%']
    assert re.findall(r'<td>([^<]*)</td>', re.findall(r'<tr>(.*?)</tr>', blocks, re.S)[1])[-1] == '0%'


def test_event_page_results_table_without_a_published_election(api):
    page = html(call(api, '/es', query='mode=forecast')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', parties) == [
        'Partido', '% Voto', 'Escaños', 'Rango 95%', 'P(escaño)', 'P(primero)', 'P(mayoría)']
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', blocks) == ['Bloque', '% Voto', 'Escaños', 'Rango 95%', 'P(mayoría)']


def test_event_page_result_rows_carry_the_probabilities():
    summary = three_block_summary()
    meta = fixture_data('meta')
    rows = pages.result_rows(summary)
    assert {key: rows[0][key] for key in ('p_seats', 'p_first', 'p_majority')} == {'p_seats': 0.5, 'p_first': 0.62, 'p_majority': 0.0}
    blocks = pages.block_result_rows(dict(summary, blocks=[dict(row, p_majority=0.2) for row in summary['blocks']]),
                                     meta, pages.Catalog(meta))
    assert {row['name']: row['p_majority'] for row in blocks} == {'Izquierda': 0.2, 'Derecha': 0.2, 'Otros': None}


CALL_29N = [{'date': '2026-10-05', 'label': 'Convocatoria', 'kind': 'call'},
            {'date': '2026-11-13', 'label': 'Campaña', 'kind': 'campaign'}]
KEY_DATES_SENTENCE = ('Las líneas verticales discontinuas marcan las fechas clave de la elección, como la convocatoria '
                      'y el inicio de la campaña.')
# The charts of the average take the key dates off on a phone with a long window (`seriesOption`): their notes say it
NARROW_KEY_DATES_SENTENCE = 'En el móvil sólo se dibujan con la ventana de 6 meses o menos.'


def call_and_campaign(key_dates: list) -> list:
    """
    The call and the campaign among the key dates of a page.

    The page tests read the real ``data/params.json``, where an election may get other key dates by hand at any
    time: they compare these two, not the whole list.

    Parameters
    ----------
    key_dates : list
        The ``key_dates`` of the initial data of a page.

    Returns
    -------
    list
        The entries whose ``kind`` is not ``key``, in their order.
    """
    return [entry for entry in key_dates if entry['kind'] != 'key']


def test_event_page_passes_the_key_dates_of_its_election(api):
    """El ámbito lleva la convocatoria y el inicio de la campaña del 29-N, y la tarjeta de la evolución."""
    body = call(api, '/es', query='mode=forecast')[2]
    assert call_and_campaign(initial(body)['key_dates']) == CALL_29N
    page = ' '.join(html(body).split())
    assert 'id="evolution-chart"' in page and 'frente al día anterior, al inicio de la campaña' in page
    # the three charts with marks say what the dashed lines are: the average, the evolution and the house
    assert page.count(KEY_DATES_SENTENCE) == 3
    for start, end in (('id="series-chart"', 'id="resultados"'), ('id="evolution-chart"', 'id="pollster"'),
                       ('id="pollster-chart"', 'id="tabla"')):
        assert KEY_DATES_SENTENCE in page[page.index(start):page.index(end)]
    # the two charts of the average take them off on a phone with a long window; the evolution always draws them
    assert page.count(NARROW_KEY_DATES_SENTENCE) == 2
    both = KEY_DATES_SENTENCE + ' ' + NARROW_KEY_DATES_SENTENCE
    for start, end, said in (('id="series-chart"', 'id="resultados"', True),
                             ('id="evolution-chart"', 'id="pollster"', False),
                             ('id="pollster-chart"', 'id="tabla"', True)):
        assert (both in page[page.index(start):page.index(end)]) is said
    assert_public_wording(html(body), '/es')


def test_event_page_without_a_call_has_no_evolution_card(api, fresh_app):
    """Sin convocatoria en params.json no hay tarjeta de la evolución; la sección sigue con la de la encuestadora."""
    write_far_bundle(fresh_app.fs)
    body = call(api, '/es')[2]
    page = html(body)
    assert initial(body)['key_dates'] == [] and 'id="evolution-chart"' not in page and 'id="evolution"' not in page
    assert 'id="pollster-chart"' in page and '<section class="event-section" id="evolucion">' in page
    assert 'href="#evolucion"' in page and 'fechas clave' not in page


def without_polls(monkeypatch):
    """La página del ámbito sin la parte `polls`: sin la tabla de sondeos ni la tarjeta de la encuestadora."""
    from mtpy.lib.pages import promedios
    real = promedios.bundle_part
    monkeypatch.setattr(promedios, 'bundle_part',
                        lambda read, scope, run, name: None if name == 'polls' else real(read, scope, run, name))


def test_event_page_with_a_call_and_no_polls_keeps_the_evolution_section(api, monkeypatch):
    """Convocada y sin sondeos: la tarjeta de la evolución sostiene la sección sin la de la encuestadora."""
    without_polls(monkeypatch)
    page = html(call(api, '/es')[2])
    assert 'id="evolucion"' in page and 'href="#evolucion"' in page and 'id="evolution-chart"' in page
    assert 'id="pollster-chart"' not in page


def test_event_page_without_a_call_nor_polls_has_no_evolution_section(api, fresh_app, monkeypatch):
    """Sin convocatoria ni sondeos, la sección de la evolución se queda vacía: ni se pinta ni sale en el índice."""
    without_polls(monkeypatch)
    write_far_bundle(fresh_app.fs)
    page = html(call(api, '/es')[2])
    assert 'id="evolucion"' not in page and 'href="#evolucion"' not in page and 'id="evolution-chart"' not in page
    assert 'id="pollster-chart"' not in page and 'href="#tabla"' in page and 'href="#promedio"' in page


def test_past_election_passes_its_key_dates(events_site):
    """El detalle de una elección pasada lleva sus fechas clave, y su gráfico dice qué son las líneas."""
    body = call(events_site, '/elecciones/es/generales/2023-07')[2]
    data = initial(body)
    assert [(entry['kind'], entry['date']) for entry in call_and_campaign(data['key_dates'])] == [
        ('call', '2023-05-29'), ('campaign', '2023-07-07')]
    assert ' '.join(html(body).split()).count(KEY_DATES_SENTENCE + ' ' + NARROW_KEY_DATES_SENTENCE) == 1


def test_past_election_without_dates_has_no_key_dates(events_site, monkeypatch):
    """Una elección sin `dates` (las anteriores a 1994) se pinta sin marcas."""
    from mtpy.lib.pages import elecciones
    monkeypatch.setattr(elecciones, 'event_params', lambda scope, date: {})
    body = call(events_site, '/elecciones/es/generales/2023-07')[2]
    assert initial(body)['key_dates'] == [] and 'fechas clave' not in html(body)


def test_past_election_without_the_series_does_not_explain_the_marks(events_site):
    """Sin la serie publicada no hay gráfico: las fechas viajan, pero el texto no habla de líneas que no se ven."""
    body = call(events_site, '/elecciones/es/generales/2019-11')[2]
    assert [entry['kind'] for entry in initial(body)['key_dates']] == ['call', 'campaign']
    assert 'id="series-chart"' not in html(body) and 'fechas clave' not in html(body)


def test_event_page_initial_keys(api):
    body = call(api, '/es', query='mode=forecast')[2]
    data = initial(body)
    assert list(data) == ['state', 'meta', 'headline', 'series', 'polls', 'projection', 'vote', 'summary', 'dist_href',
                          'fan', 'districts', 'scenario', 'runs', 'key_dates', 'cards', 'deltas', 'catalog', 'inks']
    assert 'dist' not in data and data['dist_href'] == '/api/v1/forecast/es/forecast/dist?run=' + RUN
    assert data['districts']['regions'][0]['id'] == 28 and data['fan'] == fixture_data('fan')
    assert 'PP' in data['inks'] and 'Derecha' in data['inks']
    # the calculator pills still come from the server, read from the simulations of the run
    assert 'name="coalition" value="PP" checked' in html(body)
    nowcast = initial(call(api, '/es', query='mode=nowcast&run=' + RUN)[2])
    assert nowcast['dist_href'] == '/api/v1/forecast/es/nowcast/dist?run=' + RUN


def test_event_page_reads_the_last_results_once(api, monkeypatch):
    """La página del evento lee el resultado de la última elección una sola vez (las diferencias de las tarjetas y de
    las tablas); la parte de escaños ya no lo lee para un `inherited` que nadie usaba."""
    from mtpy.lib.pages import elecciones, escanos
    calls = []
    real = elecciones.last_results
    counted = lambda *args, **kwargs: calls.append(args) or real(*args, **kwargs)  # noqa: E731
    monkeypatch.setattr(elecciones, 'last_results', counted)
    monkeypatch.setattr(escanos, 'last_results', counted, raising=False)  # a name bound at import, if any
    assert call(api, '/es')[0] == 200
    assert len(calls) == 1


def test_event_page_dist_href_resolves_through_the_app(api):
    """El `dist_href` de la página lo sirve la propia app: 200 con las simulaciones (`parties` y `seats`)."""
    from urllib.parse import urlsplit
    href = urlsplit(initial(call(api, '/es')[2])['dist_href'])
    status, headers, body = call(api, href.path, query=href.query)
    data = json.loads(body)['data']
    assert status == 200 and headers['content-type'].startswith('application/json')
    assert data['parties'] == fixture_data('dist')['parties'] and isinstance(data['seats'], list) and data['seats']


def test_event_page_index_skips_missing_sections(api, fresh_app):
    write_districts(fresh_app.fs, districts={'parties': ['PP'], 'regions': [], 'rows': []},
                    scenario={'simulation': 0, 'parties': ['PP'], 'rows': [{'region_id': 0, 'region': 'es-md', 'seats': [70]}]})
    page = html(call(api, '/es')[2])
    assert 'id="escanos"' not in page and 'href="#escanos"' not in page and 'id="districts"' not in page
    assert 'href="#tabla"' in page and 'href="#resultados"' in page
    assert call(api, '/es', query='region=28')[0] == 404


def test_event_page_index_keeps_the_table_without_polls(api, fresh_app, monkeypatch):
    # the table section also holds the fan and the downloads: it stays in the index without polls
    from mtpy.lib.pages import promedios
    real = promedios.bundle_part
    monkeypatch.setattr(promedios, 'bundle_part', lambda read, scope, run, name: None if name == 'polls' else real(read, scope, run, name))
    page = html(call(api, '/es')[2])
    assert 'href="#tabla"' in page and 'id="tabla"' in page and 'id="polls"' not in page and 'href="#promedio"' in page
    assert 'Los sondeos se descargan en CSV' not in page


def test_event_page_region(api, fresh_app):
    write_districts(fresh_app.fs)
    page = html(call(api, '/es', query='mode=forecast&region=8')[2])
    assert '<option value="8" selected>Barcelona</option>' in page and 'Barcelona · 32 escaños' in page
    form = page[page.index('<form id="district-form"'):]
    form = form[:form.index('</form>')]
    assert form.startswith('<form id="district-form" method="get" action="/es#districts">')
    assert '<input type="hidden" name="mode" value="forecast">' in form
    assert '<input type="hidden" name="seccion" value="escanos">' in form and 'name="run"' not in form
    assert 'href="/es?mode=forecast&amp;region=28&amp;seccion=escanos#districts"' in page
    page = html(call(api, '/es', query='mode=nowcast&run=' + RUN)[2])
    form = page[page.index('<form id="district-form"'):]
    form = form[:form.index('</form>')]
    assert '<input type="hidden" name="run" value="{}">'.format(RUN) in form and 'value="nowcast"' in form
    assert 'href="/es?mode=nowcast&amp;run={}&amp;region=8&amp;seccion=escanos#districts"'.format(RUN) in page
    assert '<option value="28" selected>' in page  # the largest district by default


@pytest.mark.parametrize('query, status, text', [
    ('region=abc', 400, 'Circunscripción no válida'),
    ('region=999', 404, 'Circunscripción no encontrada'),
])
def test_event_page_region_errors(api, fresh_app, query, status, text):
    write_districts(fresh_app.fs)
    got, headers, body = call(api, '/es', query=query)
    assert got == status and headers['cache-control'] == 'no-store' and text in html(body)


def test_event_page_texts(api):
    page = html(call(api, '/es', query='mode=forecast')[2])
    closing = re.sub(r'\s+', ' ', page[page.index('id="closing"'):])
    assert '¿Cómo promediamos las encuestas y simulamos los escaños?' in closing
    assert 'href="{}">¿Cómo simulamos los escaños?</a>'.format(pages.method_href('escanos')) in closing
    assert 'href="{}"'.format(pages.method_href('promedio')) in closing
    assert 'href="/elecciones?scope=es"' in closing and 'href="/casas?scope=es"' in closing
    sections = event_sections(page)
    evolution = re.sub(r'\s+', ' ', sections['evolucion'])
    metric = re.search(r'<fieldset id="evolution-metric" class="seg" hidden>(.*?)</fieldset>', evolution).group(1)
    assert re.findall(r'<input type="radio" name="evmetric" value="(\w+)"( checked)?> ([^<]+)</label>', metric) == [
        ('pct', ' checked', '% Voto'), ('seats', '', 'Escaños')]
    assert evolution.index('id="evolution-metric"') < evolution.index('id="evolution-view"')
    assert 'hueco' in evolution and 'no es una serie de sondeos' in evolution.lower()
    assert 'Voto' in evolution and 'escaños' in evolution
    seats = re.sub(r'\s+', ' ', sections['resultados'])
    assert 'P(escaño)' in seats and 'P(primero)' in seats and 'Ver las distribuciones' in seats
    # below 1100 px the results table goes under the hemicycle: its «Cómo leerlo» names it, not its place
    assert 'la tabla de resultados da el rango de cada partido' in seats and 'de al lado' not in seats
    downloads = re.sub(r'\s+', ' ', sections['tabla'])
    assert 'Los sondeos se descargan en CSV desde la tabla «Todas las encuestas».' in downloads
    links = downloads[downloads.index('id="downloads"'):]
    assert links.count('<span class="muted">CSV</span>') == 5  # las cinco partes del run; los sondeos, en su tabla
    assert_public_wording(page, '/es')
    for word in ('pestaña', 'empresa', 'publicaciones del modelo'):
        assert word not in visible_text(page).lower(), word


def test_regional_scope_renders_every_page(api, fresh_app):
    """Ámbito autonómico sintético: `bmaps` sin `max`, sin circunscripciones."""
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    meta = fixture_data('meta') | {'scope': 'es-md', 'n_seats': 135, 'majority': 68}
    meta['bmaps'] = {k: v for k, v in meta['bmaps'].items() if k != 'max'}
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_part('es-md', '20261009-120000', 'meta'), 'meta', meta, 'es-md', run_id='20261009-120000')
    write_districts(fresh_app.fs, districts={'parties': ['PP'], 'regions': [], 'rows': []},
                    scenario={'simulation': 0, 'parties': ['PP'], 'rows': [{'region_id': 0, 'region': 'es-md', 'seats': [70]}]},
                    scope='es-md', run_id='20261009-120000')
    webapi.site().manifest_cache_clear()
    status, headers, body = call(api, '/es-md')
    assert status == 200 and 'Elecciones autonómicas · Madrid' in html(body)
    assert 'name="coalition" value="PP" checked' in html(body) and 'id="districts"' not in html(body)
    status, headers, body = call(api, '/es-md/escanos')
    assert status == 301 and headers['location'] == '/es-md?seccion=resultados'


def test_district_table_and_region_rows():
    table = pages.district_table(DISTRICTS, SCENARIO)
    assert table['parties'] == ['PP', 'PSOE'] and [r['name'] for r in table['rows']] == ['Barcelona', 'Madrid']
    assert table['rows'][1]['cells'] == [{'seats': 16, 'range': '14–18'}, {'seats': 9, 'range': '8–11'}]
    assert table['total'] == {'seats': 246, 'cells': [{'seats': 140, 'range': '–'}, {'seats': 106, 'range': '–'}]}
    assert pages.district_table({'parties': [], 'regions': [], 'rows': []}, SCENARIO) is None
    # un partido en liza ausente del reparto central es columna sin escaños, no queda fuera (2026-10-30)
    three = pages.district_table(DISTRICTS | {'parties': ['VOX', 'PP', 'PSOE']}, SCENARIO)
    assert three['parties'] == ['PP', 'PSOE', 'VOX'] and three['rows'][1]['cells'][2] == {'seats': None, 'range': '–'}
    assert [r['name'] for r in pages.region_rows(DISTRICTS, 28)] == ['PP', 'PSOE']
    absent = DISTRICTS['rows'][2] | {'name': 'VOX', 'pct': None, 'pct_lo': None, 'pct_hi': None, 'seats': 0.0}
    assert [r['name'] for r in pages.region_rows(DISTRICTS | {'rows': DISTRICTS['rows'] + [absent]}, 28)] == ['PP', 'PSOE']
    assert pages.resolve_region(None, DISTRICTS['regions'])['id'] == 28


def test_district_table_rows_are_alphabetical_with_the_accents_folded():
    regions = [{'id': i, 'name': name, 'seats': 1} for i, name in enumerate(['Zamora', 'Álava', 'Ávila', 'A Coruña'], 1)]
    table = pages.district_table({'parties': ['PP'], 'regions': regions, 'rows': []}, {'parties': ['PP'], 'rows': []})
    assert [r['name'] for r in table['rows']] == ['A Coruña', 'Álava', 'Ávila', 'Zamora']


def test_district_table_keeps_every_party_ordered_by_total_and_has_communities_needs_votes():
    districts = DISTRICTS | {'parties': ['PP', 'PSOE', 'VOX']}
    scenario = {'parties': ['PP', 'PSOE', 'VOX'], 'rows': [
        {'region_id': 0, 'region': 'es', 'seats': [10, 30, 0]},
        {'region_id': 8, 'region': 'Barcelona', 'seats': [10, 0, 0]}, {'region_id': 28, 'region': 'Madrid', 'seats': [0, 30, 0]}]}
    table = pages.district_table(districts, scenario)
    # VOX sin escaños también es columna (Luis, 2026-10-30), al final; PSOE antes que PP por su total
    assert table['parties'] == ['PSOE', 'PP', 'VOX']
    assert [c['seats'] for c in table['rows'][0]['cells']] == [0, 10, 0] and table['total']['cells'][2] == {'seats': 0, 'range': '–'}
    # entre los que no sacan escaño, el voto del resumen desempata (y sin resumen, el orden del run)
    districts = DISTRICTS | {'parties': ['PP', 'PSOE', 'VOX', 'UPN']}
    scenario = {'parties': ['PP', 'PSOE', 'VOX', 'UPN'], 'rows': [dict(r, seats=r['seats'] + [0]) for r in scenario['rows']]}
    assert pages.district_table(districts, scenario)['parties'] == ['PSOE', 'PP', 'VOX', 'UPN']
    summary = {'parties': [{'name': 'UPN', 'pct': 1.2}, {'name': 'VOX', 'pct': 0.9}, {'name': 'PP', 'pct': 30.0}]}
    assert pages.district_table(districts, scenario, summary)['parties'] == ['PSOE', 'PP', 'UPN', 'VOX']
    regions = [dict(r, community={'code': r['id'], 'name': 'X'}, votes=10) for r in DISTRICTS['regions']]
    assert pages.has_communities(regions) is True
    assert pages.has_communities([dict(regions[0], votes=None), regions[1]]) is False
    assert pages.has_communities([{k: v for k, v in r.items() if k != 'votes'} for r in regions]) is False
    assert pages.has_communities([dict(r, community={'code': 1, 'name': 'X'}) for r in regions]) is False
    assert pages.has_communities([]) is False


def test_evolution_cards_share_the_markup_and_explain_the_revision(api):
    for path, pill in (('/es', 'voto o escaños de cada actualización'),):
        for query in ('', 'mode=forecast'):
            page = html(call(api, path, query=query)[2])
            # from the card's section: the download button repeats the title in its data attributes before the h2
            card = page[page.index('<section class="card" id="evolution'):page.index('id="evolution-chart"')]
            assert '<span class="pill">%s</span>' % pill in card
            assert 'de cada actualización' not in card.replace(pill, '')  # no mode in the subtitle: both modes publish the same figures
            assert 'Evolución de las actualizaciones' in card and 'publicaci' not in card  # Luis, 2026-10-30: «actualizaciones», no «publicaciones»
            assert 'id="evolution-download"' in card and 'id="evolution-view"' in card and 'name="evview"' in card
            assert 'id="evolution-legend"' in card and '<div class="chart chart-tall" id="evolution-chart"' in page
            text = re.sub(r'\s+', ' ', page[page.index('id="evolution-chart"'):])
            text = text[:text.index('</section>')]
            assert 'retrospectiva' not in text and 'cambió' in text and 'su fecha' in text
            assert ('frente al día anterior, al inicio de la campaña (cuando ya ha empezado) y a la convocatoria, cada '
                    'columna con su fecha') in text
            assert 'hace una semana' not in text and 'primer día de la serie' not in text
            assert 'todos los partidos' in text and 'marcados en la leyenda' in text and 'Sólo muestra' not in text
            # Luis, 2026-11-04: the table only on demand, behind a «Ver los datos» button the JS shows
            assert ('<button type="button" class="more" id="evolution-changes-toggle" aria-controls="evolution-changes" '
                    'aria-expanded="false" hidden>Ver los datos</button>') in page
            assert '<div class="table-wrap" id="evolution-changes" hidden></div>' in page and '«Ver los datos»' in text
            assert 'listado' not in text
            assert 'revisa el pasado' in text and 'no se revisan' in text and 'id="evolution-changes"' in text
            assert 'Si un día hubo varias actualizaciones, se muestra la última' in text
            assert_public_wording(page, path)
    # one card for both metrics: Otros completes 100 in the vote and the chamber in the seats
    text = re.sub(r'\s+', ' ', html(call(api, '/es')[2]))
    assert 'hasta 100 en el voto, o hasta completar la cámara en los escaños' in text


def test_result_rows_and_block_result_rows_carry_the_summary_fields_and_the_block_order():
    summary = {'parties': [{'name': 'PP', 'pct': 32.66, 'seats': 139, 'p_first': 0.95, 'p_majority': 0.0}],
               'blocks': [{'name': 'Izquierda', 'pct': 35.4, 'seats': 117, 'p_majority': 0.0},
                          {'name': 'Derecha', 'pct': 52.5, 'seats': 203, 'p_majority': 0.995},
                          {'name': 'Separatista', 'pct': None, 'seats': None, 'p_majority': None}]}
    assert pages.result_rows(summary) == [{'name': 'PP', 'pct': 32.66, 'seats': 139, 'seats_lo': None, 'seats_hi': None,
                                           'p_seats': None, 'p_first': 0.95, 'p_majority': 0.0, 'prev_pct': None, 'prev_seats': None, 'delta_pct': None, 'delta_seats': None, 'prev_from': []}]
    rows = pages.block_result_rows(summary, fixture_data('meta'), pages.Catalog(fixture_data('meta')))
    assert [r['name'] for r in rows] == ['Derecha', 'Izquierda'] and rows[0]['p_majority'] == 0.995 and rows[1]['color'].startswith('#')
    assert pages.result_rows({}) == [] and pages.block_result_rows({}, fixture_data('meta'), pages.Catalog(fixture_data('meta'))) == []


def test_result_rows_order_the_parties_by_seats_and_then_by_vote():
    """Luis, 2026-11-05: la tabla «Resultados» de la página del evento va por escaños y el voto para los empates,
    como las tarjetas, el listado de territorios y las curvas de las distribuciones, no en el orden del resumen."""
    summary = {'parties': [{'name': 'PP', 'seats': 135, 'pct': 33.1}, {'name': 'CC', 'seats': 1, 'pct': 0.4},
                           {'name': 'UPN', 'seats': None, 'pct': 0.5}, {'name': 'BNG', 'seats': 1, 'pct': 0.9},
                           {'name': 'PSOE', 'seats': 110, 'pct': 26.4}, {'name': 'PACMA', 'seats': 0, 'pct': 0.7}]}
    assert [row['name'] for row in pages.result_rows(summary)] == ['PP', 'PSOE', 'BNG', 'CC', 'PACMA', 'UPN']


def test_event_page_results_card_says_its_order_like_the_territory_card(events_site):
    page = html(call(events_site, '/es')[2])
    card = page[page.index('id="parties-table"'):page.index('id="coalition-parties"')]
    assert 'Los partidos, y en la vista Bloques los bloques, van por escaños y, a igual número, por voto' in card


def test_the_rest_block_name_of_the_pages_is_the_one_of_the_model():
    from mtpy.lib.utils import REST_BLOCK
    from mtpy.lib.pages.common import REST_BLOCK as PAGES_REST_BLOCK
    assert PAGES_REST_BLOCK == REST_BLOCK == 'Otros'


def test_block_color_paints_otros_grey_even_when_the_map_lists_parties():
    meta = {'bmaps': {'vs': {'Izquierda': ['PSOE'], 'Derecha': ['PP']},
                      'blocks': {'Izquierda': ['PSOE'], 'Derecha': ['PP'], 'Otros': ['PNV']}}}
    catalog = pages.Catalog({name: {'fullname': name, 'color': color} for name, color in
                             [('PP', '#1d84ce'), ('PSOE', '#ef1c27'), ('PNV', '#123456')]})
    assert pages.block_color('Otros', meta, catalog) == pages.OTHERS_COLOR
    assert pages.block_color('Izquierda', meta, catalog) == '#ef1c27'


def test_block_result_rows_go_by_seats_and_vote_and_dash_the_majority_of_otros():
    """Luis, 2026-11-09: la tabla «Resultados» en la vista Bloques va por el mismo criterio que la de partidos."""
    summary = {'blocks': [{'name': 'Otros', 'pct': 10, 'seats': 30, 'p_majority': None},
                          {'name': 'Derecha', 'pct': 50, 'seats': 180, 'p_majority': 0.9},
                          {'name': 'Izquierda', 'pct': 40, 'seats': 140, 'p_majority': 0.1}]}
    meta = fixture_data('meta')
    rows = pages.block_result_rows(summary, meta, pages.Catalog(meta))
    assert [r['name'] for r in rows] == ['Derecha', 'Izquierda', 'Otros']
    assert rows[2]['color'] == pages.OTHERS_COLOR and rows[2]['p_majority'] is None
    # a tie in seats goes by vote
    tied = [dict(row, seats=150) if row['name'] != 'Otros' else row for row in summary['blocks']]
    assert [r['name'] for r in pages.block_result_rows({'blocks': tied}, meta, pages.Catalog(meta))] == ['Derecha', 'Izquierda', 'Otros']


def test_block_result_rows_of_an_old_run_order_its_four_blocks_by_seats():
    meta = fixture_data('meta')
    summary = {'blocks': [{'name': n, 'pct': pct, 'seats': seats}
                          for n, pct, seats in (('Derecha', 40, 150), ('Separatista', 8, 20), ('Izquierda', 42, 160),
                                                ('Regionalista', 3, 5))]}
    names = [r['name'] for r in pages.block_result_rows(summary, meta, pages.Catalog(meta))]
    assert names == ['Izquierda', 'Derecha', 'Separatista', 'Regionalista']


def test_promedios_central_block_is_the_hemicycle_and_one_results_card_with_ranges(api):
    page = html(call(api, '/es')[2])
    order = [page.index(m) for m in ('id="series"', 'id="hemicycle-card"', 'id="seats"', 'id="seats-parties"',
                                     'id="seats-blocks"', 'id="coalition"', 'id="evolution"')]
    assert order == sorted(order)
    heads = re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', page[page.index('id="parties-table"'):page.index('id="blocks-table"')])
    # one results table since 2026-11-04: the probabilities are back (they were in Escaños from 2026-10-17)
    assert heads == ['Partido', '% Voto', 'Escaños', 'Rango 95%', 'P(escaño)', 'P(primero)', 'P(mayoría)']
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', page[page.index('id="blocks-table"'):page.index('id="coalition"')]) == ['Bloque', '% Voto', 'Escaños', 'Rango 95%', 'P(mayoría)']
    for gone in ('id="vote-chart"', 'id="seats-chart"', 'id="majority"', 'id="headline-table"'):
        assert gone not in page


def test_promedios_orders_the_story_and_carries_the_controls(api):
    page = html(call(api, '/es')[2])
    order = [page.index(marker) for marker in ('id="series"', 'id="hemicycle-card"', 'id="seats"', 'id="coalition"',
                                              'id="districts"', 'id="evolution"', 'id="pollster"', 'id="polls"', 'id="fan"',
                                              'id="downloads"', 'id="closing"')]
    assert order == sorted(order)
    assert 'name="window" value="all" checked' in page.replace('\n', ' ') and 'value="3m"' in page and 'value="1a"' in page
    assert 'name="view" value="partidos"' in page and 'name="view" value="bloques"' in page
    assert 'id="pollster-select"' in page and 'href="/metodo' in page
    assert re.search(r'<div class="series-controls" id="pollster-controls" hidden>.*?<label>Encuestadora', page, re.S)
    data = initial(call(api, '/es')[2])
    assert set(data) == {'state', 'meta', 'headline', 'series', 'polls', 'projection', 'vote', 'summary', 'dist_href', 'fan',
                         'districts', 'scenario', 'runs', 'key_dates', 'cards', 'inks', 'deltas', 'catalog'}
    assert all(abs(v * 10 - round(v * 10)) < 1e-9 for v in data['series']['mean']['PP'] if v is not None)
    assert 'pollster_id' in data['polls']['polls'][0]


def test_promedios_controls_are_hidden_without_js(api):
    """Sin JS los controles no hacen nada y no se muestran."""
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    for control in ('series-window', 'series-view', 'series-layers'):
        assert re.search(r'<fieldset id="{}" class="[^"]*" hidden>'.format(control), page), control
    # «Mostrar»: sólo los sondeos, sólo el promedio o ambos, marcado «Ambos» por defecto (Luis, 2026-10-23)
    layers = page[page.index('id="series-layers"'):]
    layers = layers[:layers.index('</fieldset>')]
    assert '<legend>Mostrar</legend>' in layers
    assert re.findall(r'<label><input type="radio" name="layers" value="(\w+)"( checked)?> (\w+)</label>', layers) == [
        ('sondeos', '', 'Sondeos'), ('promedio', '', 'Promedio'), ('ambos', ' checked', 'Ambos')]
    assert '«Sin sondeos»' not in page and 'Sondeos / Promedio / Ambos' in page
    before = page[:page.index('id="polls"')]
    assert 'data-all' not in before and 'data-none' not in before
    assert '<option value="Sigma Dos" selected>Sigma Dos (1)</option>' in page
    assert 'href="/elecciones?scope=es"' in page and 'href="/casas?scope=es"' in page
    assert '¿Cómo promediamos las encuestas y simulamos los escaños?' in page and '/dist/js/pages/promedios.js' in page


def test_promedios_hides_the_blocks_view_without_blocks(api, fresh_app):
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    meta = fixture_data('meta') | {'scope': 'es-md'}
    meta['bmaps'] = {k: v for k, v in meta['bmaps'].items() if k not in ('max', 'blocks')}
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_part('es-md', '20261009-120000', 'meta'), 'meta', meta,
                                                 'es-md', run_id='20261009-120000')
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es-md')[2])
    assert 'name="view"' not in page and 'name="pview"' not in page and 'id="series-window"' in page


def test_round_series_rounds_the_fitted_blocks_and_keeps_the_entries():
    series = {'dates': ['d'], 'parties': ['PP'], 'mean': {'PP': [30.123]}, 'lo': {}, 'hi': {},
              'blocks': {'parties': ['Derecha'], 'mean': {'Derecha': [45.678]}, 'lo': {'Derecha': [None]},
                         'hi': {'Derecha': [46.111]}},
              'first_polls': {'SALF': '2024-06-06'}}
    out = pages.promedios.round_series(series)
    assert out['blocks']['mean']['Derecha'] == [45.68] and out['blocks']['lo']['Derecha'] == [None]
    assert out['blocks']['parties'] == ['Derecha'] and out['blocks']['hi']['Derecha'] == [46.11]
    assert out['first_polls'] == {'SALF': '2024-06-06'} and series['blocks']['mean']['Derecha'] == [45.678]
    assert 'blocks' not in pages.promedios.round_series({'dates': [], 'parties': [], 'mean': {}, 'lo': {}, 'hi': {}})


def test_blocks_paragraph_of_a_run_without_fitted_blocks_keeps_the_sum(api):
    """Un run sin bloques ajustados (anterior al 2026-11-09) se sigue describiendo como se dibuja: la suma."""
    page = re.sub(r'\s+', ' ', html(call(api, '/es')[2]))
    assert page.count('cada bloque suma sus partidos') == 2 and 'no la suma de sus promedios' not in page


def test_blocks_paragraph_follows_the_published_series(api, fresh_app):
    """Luis, 2026-11-09: el párrafo de la vista Bloques dice cómo se dibuja la línea del run que se ve: ajustada sobre
    la suma por sondeo cuando la serie trae los bloques, la suma de los partidos cuando no (runs anteriores). La
    tarjeta de la Evolución sigue sumando los partidos de cada run y conserva su frase. Las partes de un run se
    guardan en caché al leerlas: la serie se reescribe antes de la primera visita."""
    series = fixture_data('series')
    series['blocks'] = {'parties': ['Derecha'], 'mean': {'Derecha': [40.]}, 'lo': {'Derecha': [39.]},
                        'hi': {'Derecha': [41.]}}
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_part('es', RUN, 'series'), 'series', series, 'es',
                                                 run_id=RUN)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es')[2])
    text = re.sub(r'\s+', ' ', page)
    assert 'no la suma de sus promedios' in text and 'una línea discontinua lo marca' in text
    assert text.count('cada bloque suma sus partidos') == 1          # la de la Evolución sigue
    assert_public_wording(page, '/es')


def test_event_blocks_paragraph_without_fitted_blocks_keeps_the_sum(events_site):
    text = re.sub(r'\s+', ' ', html(call(events_site, '/elecciones/es/generales/2023-07')[2]))
    assert 'cada bloque suma sus partidos' in text and 'no la suma de sus promedios' not in text


def test_event_blocks_paragraph_follows_the_published_series(events_site, fresh_app):
    """El mismo párrafo en el promedio del detalle de una elección, cuando su serie trae los bloques."""
    path = '/elecciones/es/generales/2023-07'
    writer = bundle.BundleWriter(fresh_app.fs)
    part = writer.read_json(bundle.path_event('es', '2023-07-23', 'series'))['data']
    part['blocks'] = {'parties': ['Derecha'], 'mean': {'Derecha': [40.] * len(part['dates'])},
                      'lo': {'Derecha': [None] * len(part['dates'])}, 'hi': {'Derecha': [None] * len(part['dates'])}}
    writer.write_json(bundle.path_event('es', '2023-07-23', 'series'), 'event-series', part, 'es')
    page = html(call(events_site, path)[2])
    text = re.sub(r'\s+', ' ', page)
    assert 'no la suma de sus promedios' in text and 'cada bloque suma sus partidos' not in text
    assert_public_wording(page, path)


def test_pollster_options_and_round_series():
    polls = [{'pollster': 'GAD3'}, {'pollster': 'CIS'}, {'pollster': 'GAD3'}, {'pollster': 'Sigma Dos'},
             {'pollster': 'CIS'}, {'pollster': 'Arce'}, {'pollster': None}]
    assert pages.pollster_options(polls) == [{'name': 'CIS', 'n': 2}, {'name': 'GAD3', 'n': 2},
                                             {'name': 'Arce', 'n': 1}, {'name': 'Sigma Dos', 'n': 1}]
    assert pages.pollster_options([]) == []
    series = {'dates': ['2026-01-01', '2026-01-02'], 'parties': ['PP'], 'mean': {'PP': [33.149, None]},
              'lo': {'PP': [31.04, None]}, 'hi': {'PP': [35.26, 36.0]}}
    out = pages.round_series(series)
    # dos decimales: con uno, el eje estrecho del gráfico dibujaba la media en escalones (2026-10-19)
    assert out == {'dates': series['dates'], 'parties': ['PP'], 'mean': {'PP': [33.15, None]},
                   'lo': {'PP': [31.04, None]}, 'hi': {'PP': [35.26, 36.0]}}
    assert pages.round_series(series, 1)['mean'] == {'PP': [33.1, None]}
    assert series['mean']['PP'][0] == 33.149  # no muta la parte


# Casas: cuatro casas con ratings en `es` (CIS id 1, GAD3 id 2, una tercera con `rating` nulo y una quinta, Cero,
# con rating pero sin sondeos: ninguna de las dos entra en el ranking) en dos elecciones pasadas y la próxima,
# más una cuarta casa del catálogo (Nueva) sin ratings en el ámbito y un agregador evaluado (Agregador) sin
# ratings. GAD3 tiene el rating más alto en la próxima
# elección (2026-11-29); su primer rating es de 2023.
HOUSE_EVENTS = ['2019-11-10', '2023-07-23', '2026-11-29']


def fake_houses(monkeypatch, name='CIS'):
    """Lectores de casas parcheados en `webapi`; `name` es el nombre de la casa 1 (CIS por defecto)."""
    pollsters = pd.DataFrame({
        'id': [1, 2, 3, 4, 5, 6, 7, 8],
        'name': [name, 'GAD3', 'Hamalgama', 'Nueva', 'Cero', 'Agregador', 'Autonomica', 'Anonima'],
        'mtype': ['state', None, None, None, 'online', 'aggr', None, None],  # los valores de la base de datos; sin tipo, una casa privada
        'quality': [56.0, 80.0, 40.0, 5.0, 5.0, 16.0, 32.0, 24.0], 'rating': [55, 70, None, None, 50, None, None, None],  # rating nacional truncado: distinto del camino del ámbito
    })
    ratings = pd.DataFrame({
        'event_date': pd.to_datetime(['2019-11-10', '2023-07-23', '2023-07-23', '2026-11-29', '2026-11-29', '2026-11-29',
                                      '2026-11-29']),
        'pollster_id': [1, 1, 2, 1, 2, 3, 5], 'pollster': [name, name, 'GAD3', name, 'GAD3', 'Hamalgama', 'Cero'],
        'quality': [60.0, 60.0, 80.0, 60.0, 80.0, 40.0, 50.0], 'num_events': [1, 2, 1, 3, 2, 0, 0],
        'num_national_events': [1, 1, 1, 2, 3, 0, 0],
        'num_polls': [10, 12, 14, 15, 17, 2, 0], 'num_polls_w': [8.1, 9.5, 11.2, 12.0, 13.3, 1.1, 0.0],
        'error_avg': [1.9, 1.8, 1.32, 1.85, 1.3, None, None], 'error_blocks': [4.2, 4.0, 3.05, 4.1, -3.0, None, None],
        'bias_blocks': [2.5, 2.4, 1.52, 2.45, 1.5, None, None], 'rating_adj': [50.0, 52.0, 80.0, 53.0, 83.1, None, None],
        'bias_dev_adj': [0.5, 0.3, -0.9, 0.2, -1.0, None, None],
        'rating': [51.0, 53.0, 80.0, 55.0, 82.37, float('nan'), 50.0],
    })
    # los lectores de efectos y herding devuelven las filas de todos los ámbitos (`scope=None`, perfil global):
    # GAD3 tiene además una elección de Madrid, con un partido fuera del catálogo del run (MM)
    house_effects = pd.DataFrame({
        'event_date': pd.to_datetime(['2023-07-23', '2023-07-23', '2023-07-23', '2026-11-29', '2021-05-04']),
        'event_scope': ['es', 'es', 'es', 'es', 'es-md'],
        'pollster_id': [2, 2, 1, 2, 2], 'pollster': ['GAD3', 'GAD3', name, 'GAD3', 'GAD3'], 'party': ['PP', 'PSOE', 'PP', 'PP', 'MM'],
        'dev_result_c': [0.9, -0.4, -2.1, float('nan'), -0.9], 'dev_cycle': [0.6, -0.2, -2.8, 0.7, -0.5],
    })
    herding = pd.DataFrame({
        'event_date': pd.to_datetime(['2023-07-23', '2026-11-29', '2021-05-04']), 'event_scope': ['es', 'es', 'es-md'],
        'pollster_id': [2, 2, 2], 'pollster': ['GAD3', 'GAD3', 'GAD3'],
        'n': [14, 17, 9], 'ratio': [0.781, 0.705, 0.912], 'p_value': [0.034, 0.012, 0.21],
    })
    # el camino al rating: los ratings de la casa en todos los ámbitos (las próximas elecciones incluidas) y las
    # elecciones que sondeó; GAD3 sondeó Madrid 2021, Madrid y Aragón el 28-M de 2023 y las generales de 2023
    path_ratings = pd.DataFrame({
        'event_scope': ['es', 'es', 'es-md', 'es-md', 'es-ar', 'es-md', 'es', 'es'],
        'event_date': pd.to_datetime(['2023-07-23', '2026-11-29', '2021-05-04', '2023-05-28', '2023-05-28', '2027-05-23',
                                      '2019-11-10', '2023-07-23']),
        'pollster_id': [2, 2, 2, 2, 2, 2, 1, 1],
        'rating': [80.0, 82.37, 71.0, 78.5, 78.5, 82.37, 51.0, 53.0],
        'rating_adj': [80.0, 83.1, 72.3, 77.9, 77.9, 83.1, 50.0, 52.0],
    })
    path_events = pd.DataFrame({
        'event_scope': ['es', 'es-md', 'es-md', 'es-ar', 'es', 'es'],
        'event_date': pd.to_datetime(['2023-07-23', '2021-05-04', '2023-05-28', '2023-05-28', '2019-11-10', '2023-07-23']),
        'pollster_id': [2, 2, 2, 2, 1, 1],
        'n_polls': [14, 7, 3, 2, 10, 12],
        'error_avg': [1.3, 2.1, 1.8, 2.8, 1.9, 1.8], 'error_blocks': [1.5, -0.8, 0.6, -0.4, 2.5, 2.4],
        'bias_dev_adj': [-0.2, -1.5, -2.0, 0.5, 2.5, 3.6],
    })
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: pollsters)
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: ratings)
    monkeypatch.setattr(webapi.queries, 'get_pollster_ratings',
                        lambda pollster_id: path_ratings[path_ratings.pollster_id == pollster_id].reset_index(drop=True))
    monkeypatch.setattr(webapi.queries, 'get_pollster_events',
                        lambda pollster_id: path_events[path_events.pollster_id == pollster_id].reset_index(drop=True))
    monkeypatch.setattr(webapi.queries, 'get_house_effects', lambda scope: house_effects)
    monkeypatch.setattr(webapi.queries, 'get_herding', lambda scope: herding)
    quality = pd.DataFrame({
        'pollster_id': [1, 3, 6, 7, 8], 'pollster': [name, 'Hamalgama', 'Agregador', 'Autonomica', 'Anonima'],
        'fieldwork': [3, 2, 0, 2, 2],
        'fieldwork_source': ['https://www.cis.es/es/metodologia',
                             'https://hamalgama.example/ficha (ficha de 2026-10-01); https://hamalgama.example/metodologia', '',
                             'web', 'web'],
        'transparency': [3, 1, 1, 1, 1],
        'transparency_source': ['https://www.cis.es/es/microdatos', 'Ficha técnica del sondeo de 2026-10-01',
                                'https://agregador.example/metodo', 'web', 'web'],
        'independence': [0, 1, 0, 1, 1],
        'independence_source': ['', 'base de datos del proyecto, consulta de patrocinadores a 2026-10-16', '', 'web', 'web'],
        'identity': [1, 1, 1, 1, 0],
        'identity_source': ['https://www.cis.es', 'https://hamalgama.example', 'https://agregador.example', 'web', ''],
        'standards': [0, 0, 0, 0, 0], 'standards_source': ['', '', '', '', ''],
        'notes': ['Organismo público adscrito al Ministerio de la Presidencia', '', '', '', ''],
        'status': ['revisada', 'borrador', 'revisada', 'revisada', 'revisada'],
        'checked_at': pd.to_datetime(['2026-10-16', '2026-10-16', '2026-10-01', '2026-10-16', '2026-10-16']),
        'points': [7, 5, 2, 4, 3], 'quality': [56.0, 40.0, 16.0, 32.0, 24.0],
    })
    monkeypatch.setattr(webapi.queries, 'get_pollsters_quality', lambda: quality)
    monkeypatch.setattr(webapi.queries, 'get_next_event_date', lambda scope: HOUSE_EVENTS[-1])


@pytest.fixture
def houses_without_analysis(api, fresh_app, monkeypatch):
    """Páginas con base simulada y los lectores de casas parcheados, sin análisis publicado."""
    use_database(fresh_app)
    fake_houses(monkeypatch)
    return api


@pytest.fixture
def houses(houses_without_analysis, fresh_app):
    """Como `houses_without_analysis`, con el análisis de casas de `es` y su elección de 2023 publicados
    (fixtures): la diana del perfil sólo cuenta las elecciones publicadas, como el histórico."""
    write_analysis(fresh_app.fs)
    write_event(fresh_app.fs)
    return houses_without_analysis


def test_casas_lists_the_ranking_effects_and_herding(houses):
    status, _, body = call(houses, '/casas', query='scope=es')
    page = html(body)
    assert status == 200 and 'aria-current="page"' in page and 'id="ranking-table"' in page
    assert page.index('GAD3') < page.index('CIS')  # orden por rating desc en el fixture
    assert 'href="/casas/gad3"' in page and 'id="scope-filter"' in page
    # el selector de ámbito vive en la tarjeta de efectos (el ranking es global), no sobre las tarjetas
    assert page.index('id="ranking"') < page.index('id="house-effects"') < page.index('id="scope-filter"') < page.index('id="herding"')
    assert 'id="effects-heatmap"' in page and 'id="herding-table"' in page
    # la tabla, al estilo de "Todas las encuestas", sin las barras del rating (redundantes desde el 2026-10-15)
    ranking = page[page.index('id="ranking"'):page.index('id="house-effects"')]
    assert '<table class="et et-rank" id="ranking-table">' in ranking and 'id="rating-chart"' not in page
    assert 'Cada fila es una encuestadora con rating para la próxima elección' in page
    # tope de la calidad previa (2026-11-07): la intro del ranking y el tooltip de «Confianza»
    assert 'y que, sin ninguna, no cuenta por encima de la mediana de los ratings' in page
    assert 'sondeado pocas elecciones; sin ninguna, no cuenta por encima de la mediana de los ratings' in page
    assert 'class="headline"' not in page  # sin titular desde 2026-10-15
    assert not re.search(r'\ba el\b', page) and 'más margen a Derecha del que hubo' in page
    assert 'href="/api/v1/analysis/es/herding?format=csv"' in page and 'href="/api/v1/ratings?scope=es&amp;format=csv"' in page
    data = initial(body)
    assert list(data) == ['state', 'meta', 'grid']  # sin `ranking`: la tabla va pintada y ya no hay barras


def test_casas_ranking_drops_pollsters_without_polls_and_pages_by_fifty(houses, monkeypatch):
    """Cero tiene rating pero cero sondeos: no sale en el ranking; con más de 50 encuestadoras, la tabla esconde las
    que sobran tras "Cargar más" (el servidor las pinta ocultas)."""
    page = html(call(houses, '/casas')[2])
    ranking = re.search(r'<table[^>]*id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert 'Cero' not in ranking and ranking.count('<tr') == 3 and 'id="ranking-more"' not in page
    assert '2 encuestadoras con rating y algún sondeo' in ranking and 'id="rating-chart"' not in page  # sin barras
    assert 'La tabla enseña las 50 primeras' in page
    many = pd.DataFrame({
        'event_date': pd.to_datetime(['2026-11-29'] * 60), 'pollster_id': list(range(1, 61)),
        'pollster': [f'P{i:02d}' for i in range(1, 61)], 'quality': [50.0] * 60, 'num_events': [1] * 60,
        'num_polls': [1] * 60, 'error_avg': [1.0] * 60, 'error_blocks': [0.5] * 60, 'bias_blocks': [0.5] * 60,
        'rating': [90.0 - i for i in range(60)],
    })
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: many)
    webapi.queries._QUERIES.clear()
    page = html(call(houses, '/casas')[2])
    ranking = re.search(r'<table[^>]*id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert ranking.count('<tr') == 61 and ranking.count(' hidden>') == 10  # cabecera + 50 visibles, 10 ocultas
    assert ranking.index('P50') < ranking.index(' hidden>') < ranking.index('P51')
    assert '<button type="button" class="more" id="ranking-more" data-batch="50" hidden>Cargar más</button>' in page
    context = pages.casas_context(pages.parse_state({'scope': 'es'}))
    assert context['ranking_shown'] == 50 and context['ranking_hidden'] == 10 and pages.RANKING_SHOWN == 50
    assert [row['pollster'] for row in context['ranking']][:2] == ['P01', 'P02'] and 'ranking' not in context['initial']


def test_casas_ranking_is_the_national_one_whatever_the_scope(houses, fresh_app):
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    write_analysis(fresh_app.fs, scope='es-md')
    webapi.site().manifest_cache_clear()
    national = html(call(houses, '/casas', query='scope=es')[2])
    madrid = html(call(houses, '/casas', query='scope=es-md')[2])
    table = lambda page: re.search(r'<table[^>]*id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert table(national) == table(madrid) and '82,4' in table(madrid)  # la columna Herding también es la nacional
    # la píldora del ranking lleva la fecha de la última actualización (la del run, como el pie), no la de la próxima
    # elección general ni la de hoy (Luis, 2026-10-15)
    assert 'no depende de ningún ámbito' in madrid and 'elección general del' not in madrid
    pill = re.search(r'<span class="pill">actualizado el (\d{1,2} [a-z]+ \d{4})</span>', madrid)
    assert pill and 'Actualizado: {} ({})'.format(RUN, pill.group(1)) in madrid  # la misma fecha que el pie
    assert 'href="/api/v1/ratings?scope=es&amp;format=csv"' in madrid and 'Ratings de la próxima elección general' in madrid
    ranking = table(madrid)
    assert 'href="/casas/gad3"' in ranking and 'scope=es-md&amp;id=' not in madrid  # el perfil es global: sin ámbito
    effects = madrid[madrid.index('id="house-effects"'):madrid.index('id="herding"')]
    assert 'href="/casas/' in effects and '<option value="es-md" selected>' in effects  # los efectos, del ámbito elegido


def test_casas_explains_the_relative_bias(houses):
    page = html(call(houses, '/casas', query='scope=es')[2]).replace('\n', ' ')
    page = re.sub(r'\s+', ' ', page)
    assert 'comparado con el de las demás encuestadoras' in page and 'no penaliza a una encuestadora' in page


def test_casas_without_analysis_keeps_the_ranking(houses_without_analysis):
    page = html(call(houses_without_analysis, '/casas')[2])
    assert 'id="ranking-table"' in page and 'Análisis no publicado todavía' in page
    assert 'id="effects-heatmap"' not in page and 'id="herding-table"' not in page


def test_casas_with_analysis_without_house_effects_shows_the_notice(houses, fresh_app):
    """Un ámbito con análisis (`meta`, rebaño) pero sin `house-effects` (ciclo sin sondeos) da 200 y el aviso de la
    tarjeta de efectos, sin mapa de calor ni enlace al CSV (que daría 404)."""
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.remove(bundle.path_analysis('es', 'house-effects'))
    writer.remove(bundle.path_analysis_csv('es', 'house-effects'))
    status, _, body = call(houses, '/casas', query='scope=es')
    page = html(body)
    assert status == 200 and 'Análisis no publicado todavía' in page
    assert 'id="effects-heatmap"' not in page and 'id="herding-table"' in page
    assert initial(body)['grid'] is None
    assert 'Efectos de casa por partido y bloque' not in page and 'Rebaño por encuestadora' in page


def test_casas_without_database_is_a_503_page(api):
    status, headers, body = call(api, '/casas')
    assert status == 503 and 'La base de datos no está disponible' in html(body) and headers['cache-control'] == 'no-store'


def test_casa_profile_shows_the_path_bullseye_and_tables(houses):
    page = html(call(houses, '/casas/gad3', query='scope=es')[2])
    assert '<h2>GAD3' in page and 'id="rating-path"' in page and 'class="chart big" id="bullseye-chart"' in page
    assert 'class="headline"' not in page  # sin titular desde 2026-10-15
    assert 'id="profile-effects"' in page and 'id="profile-herding"' in page and 'Todas las encuestadoras' in page
    data = initial(call(houses, '/casas/gad3', query='scope=es')[2])
    assert list(data) == ['state', 'meta', 'path', 'today', 'bullseye', 'blocks', 'left', 'right', 'scopes'] and data['path'][0]['event_date'] == '2021-05-04'


@pytest.mark.parametrize('query, status, text', [('id=abc', 400, 'Encuestadora no válida'),
                                                  ('id=999', 404, 'Encuestadora no encontrada')])
def test_casa_profile_errors(houses, query, status, text):
    got, headers, body = call(houses, '/casas', query=query)
    assert got == status and text in html(body) and headers['cache-control'] == 'no-store'


def test_casas_ranking_excludes_null_ratings_and_links_every_house(houses):
    page = html(call(houses, '/casas')[2])
    ranking = page[page.index('id="ranking-table"'):]
    ranking = ranking[:ranking.index('</table>')]
    assert 'Hamalgama' not in ranking and ranking.count('<tr') == 3  # cabecera, GAD3 y CIS
    assert '82,4' in ranking and '0,74' in ranking  # rating (escala 0-100) y herding (análisis) de GAD3
    # los formatos (2026-10-17): barra verde del rating de 0 a 100, barra divergente del sesgo de bloques en ±8 en el color
    # del bloque al que favorece (la fixture sólo trae el primero: el segundo, gris), rojos del error medio de 0 a 8 y
    # del rebaño (más rojo cuanto más por debajo de 1)
    from mtpy.lib.pages.filters import bar_sides, shade
    assert '<td class="f l"><a href="/casas/gad3"><b>GAD3</b></a></td>' in ranking
    assert '<td class="cell-bar"><i class="fill pos" style="left: 0; width: 82.4%"></i><span>82,4</span></td>' in ranking
    bias = bar_sides(-3.0, 8)
    assert '<td class="cell-bar cell-diverging"><i class="fill block" style="left: {}%; width: {}%; background: #9e9e9e"></i><span>-3,0</span></td>'.format(bias['left'], bias['width']) in ranking
    assert 'style="background-color: {}">1,9</td>'.format(shade(1.85, 0, 8, '#d62728')) in ranking  # CIS, error medio 1,85 de 8
    assert 'style="background-color: {}">1,3</td>'.format(shade(1.3, 0, 8, '#d62728')) in ranking  # GAD3
    assert 'style="background-color: rgba(214, 39, 40, 0.142)">0,74</td>' in ranking  # rebaño de GAD3
    assert 'style="background-color: transparent">–</td>' in ranking  # CIS no tiene rebaño en el análisis
    assert 'id="rating-chart"' not in page and 'id="effects-table"' in page
    assert 'href="/api/v1/analysis/es/herding?format=csv&amp;table=events"' in page
    assert 'href="/api/v1/analysis/es/house-effects?format=csv"' in page and 'href="/api/v1/analysis/es/poll-errors?format=csv"' in page
    data = initial(call(houses, '/casas')[2])
    assert [row['pollster_id'] for row in pages.casas_context(pages.parse_state({'scope': 'es'}))['ranking']] == [2, 1]
    assert data['grid']['columns'] == ['PP', 'PSOE', 'VOX', 'Derecha', 'Izquierda']
    assert [row['pollster'] for row in data['grid']['rows']] == ['CIS']  # GAD3 no tiene `cycle`


def test_casas_without_analysis_has_no_analysis_downloads(houses_without_analysis):
    page = html(call(houses_without_analysis, '/casas')[2])
    assert '/api/v1/analysis/' not in page and 'href="/api/v1/ratings?scope=es&amp;format=csv"' in page
    assert initial(call(houses_without_analysis, '/casas')[2])['grid'] is None


def test_casa_profile_tables_and_bullseye(houses):
    status, _, body = call(houses, '/casas/gad3', query='mode=nowcast')
    page = html(body)
    assert status == 200 and 'href="/casas">← Todas las encuestadoras' in page
    assert 'id="scope-filter"' not in page  # el perfil es global
    assert 'id="path-table"' in page
    bullseye = re.search(r'<table id="bullseye-table">(.*?)</table>', page, re.S).group(1)
    assert 'Generales 2023' in bullseye and '2023-23J' not in bullseye  # la elección, por su nombre
    # desde 2026-11-06, tras la diana y en su propia tarjeta (Luis: así no pierden identidad), la casa frente a la
    # media de las demás (la pregunta 2 del estudio del CIS); la diana vuelve a su tarjeta de siempre
    assert 'grid2' not in page[page.index('id="bullseye"'):page.index('id="consensus"')]
    assert page.index('id="bullseye"') < page.index('id="bullseye-table"') < page.index('id="consensus"') < page.index('id="last"')
    card = page[page.index('id="consensus"'):page.index('id="last"')]
    assert '<h2>Frente a las demás encuestadoras' in card and 'class="chart big" id="consensus-chart"' in card and 'data-house="GAD3"' in card
    assert 'frente a la media de los últimos sondeos de las demás encuestadoras en esa misma elección' in card
    assert 'Cuentan las mismas elecciones que la diana' in card and 'hueco' not in page
    # desde 2026-11-06 (Luis), el error en la ventaja de la izquierda sobre la derecha y no en la izquierda sola
    assert 'Error en la ventaja de Izquierda sobre Derecha (Izquierda − Derecha)' in card
    assert 'El error en la ventaja es el error en la izquierda menos el error en la derecha' in card
    assert_public_wording(page, 'perfil')
    effects = page[page.index('id="profile-effects"'):]
    effects = effects[:effects.index('</table>')]
    # la próxima elección no tiene resultado; Madrid 2021 no está publicada y va con fecha y ámbito
    assert effects.count('<tr>') == 3 and effects.index('Generales 2023') < effects.index('4 may 2021 · Madrid')  # de nueva a antigua
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', effects) == ['Elección', 'PP', 'PSOE', 'MM']  # el catálogo primero
    herding = page[page.index('id="profile-herding"'):]
    assert herding[:herding.index('</table>')].count('<tr>') == 4 and '29 nov 2026 · España' in herding
    data = initial(body)
    assert [row['event_date'] for row in data['path']] == ['2021-05-04', '2023-05-28', '2023-07-23']  # el gráfico, en orden
    assert list(data['path'][0]) == ['event_date', 'scopes', 'label', 'kind', 'n_polls', 'error_avg', 'error_blocks',
                                     'bias_dev_adj', 'rating', 'change']
    assert data['bullseye'] == [{'event': '2023-23J', 'event_date': '2023-07-23', 'year': 2023, 'days': 7, 'scope': 'es',
                                 'name': 'Generales 2023', 'Derecha': 2.81, 'Izquierda': -0.24, 'gap': -3.05,
                                 'others': -4.11, 'n_others': 1}]  # Sigma Dos, la otra casa: -0,51 - 3,6
    assert data['right'] == 'Derecha'
    assert data['left'] == 'Izquierda'
    assert data['blocks'] == ['Derecha', 'Izquierda'] and data['scopes'] == [{'code': 'es', 'name': 'España'}]
    # los filtros de la diana: ámbito (sólo los que tienen sondeos suyos) y años, ocultos hasta que el JS los cablea
    form = re.search(r'<form id="bullseye-filter"[^>]*hidden>(.*?)</form>', page, re.S).group(1)
    years = [str(year) for year in range(2023, date.today().year + 1)]  # todos los años desde el primer evento hasta hoy (2026-10-17)
    assert re.findall(r'<option value="([^"]*)"', form) == ['', 'es'] + years + years and 'id="bullseye-count"' in form
    assert page.index('id="bullseye-filter"') < page.index('id="bullseye-chart"') < page.index('id="bullseye-table"')
    # «frente a las demás encuestadoras» con los mismos filtros, en su propio formulario
    form = re.search(r'<form id="consensus-filter"[^>]*hidden>(.*?)</form>', page, re.S).group(1)
    assert re.findall(r'<option value="([^"]*)"', form) == ['', 'es'] + years + years and 'id="consensus-count"' in form
    assert page.index('id="consensus"') < page.index('id="consensus-filter"') < page.index('id="consensus-chart"')


def test_casas_ranking_and_profile_header_are_national_whatever_the_panel_scope(houses, fresh_app, monkeypatch):
    """Con el ámbito de los paneles en Madrid, el ranking (y su columna Herding) y el rating de la cabecera del
    perfil siguen siendo los nacionales; los efectos, el herding y el camino son los del ámbito."""
    write_bundle(fresh_app.fs, scope='es-md')
    write_analysis(fresh_app.fs, scope='es-md')
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    real_part = pages.casas.analysis_part

    def part(scope, name):
        data = real_part(scope, name)
        if scope == 'es-md' and name == 'herding' and data is not None:
            data = {**data, 'rows': [dict(row, herding=0.5) for row in data['rows']]}
        return data

    monkeypatch.setattr(pages.casas, 'analysis_part', part)
    page = html(call(houses, '/casas', query='scope=es-md')[2])
    ranking = re.search(r'<table[^>]*id="ranking-table">(.*?)</table>', page, re.S).group(1)
    herding = re.search(r'<table id="herding-table">(.*?)</table>', page, re.S).group(1)
    national = real_part('es', 'herding')['rows'][0]['herding']
    assert '0,50' not in ranking and pages.fmt_num(national, 2) in ranking and '0,50' in herding
    assert '<option value="es-md" selected>' in page and 'href="/casas/gad3"' in page
    page = html(call(houses, '/casas/gad3', query='scope=es-md')[2])
    assert '<div class="v">82,4<small></small></div>' in page.replace('\n', '') and 'id="scope-filter"' not in page and 'Generales 2023' in page  # perfil global


def test_casa_profile_of_a_house_without_ratings(houses):
    """Una casa del catálogo sin ratings en el ámbito: perfil con tablas vacías, sin camino ni diana."""
    status, _, body = call(houses, '/casas/nueva')
    page = html(body)
    assert status == 200 and '<h2>Nueva' in page and page.replace('\n', '').count('<div class="v">–<small></small></div>') == 1  # sólo el rating sin valor
    assert '<div class="v">5,0<small></small></div>' in page.replace('\n', '') and 'sin evaluar' in page
    assert 'class="headline"' not in page  # el perfil no lleva titular (2026-10-15)
    assert 'id="rating-path"' not in page and 'id="bullseye-chart"' not in page and 'id="bullseye-filter"' not in page
    assert 'consensus-chart' not in page
    assert 'id="path-table"' in page and 'id="profile-effects"' in page and 'id="profile-herding"' in page
    data = initial(body)
    assert data['path'] == [] and data['today'] is None and data['bullseye'] == []


def test_block_gap_is_the_left_error_minus_the_right_one():
    """`block_gap`: el error en la ventaja entre los dos bloques, el `error_blocks` con signo; sin uno de los dos
    bloques, sin un número en uno de ellos (o un NaN, o un booleano) no hay ventaja."""
    from mtpy.lib.pages.casas import block_gap
    row = {'Izquierda': -0.24, 'Derecha': 2.81, 'Otros': 1.0}
    assert block_gap(row, 'Izquierda', 'Derecha') == -3.05
    assert block_gap(row, 'Derecha', 'Izquierda') == 3.05
    assert block_gap(row, 'Izquierda', None) is None and block_gap(row, None, None) is None
    assert block_gap({'Izquierda': 1.0, 'Derecha': None}, 'Izquierda', 'Derecha') is None
    assert block_gap({'Izquierda': float('nan'), 'Derecha': 1.0}, 'Izquierda', 'Derecha') is None
    assert block_gap({'Izquierda': True, 'Derecha': 1.0}, 'Izquierda', 'Derecha') is None


def test_casa_profile_bullseye_keeps_only_the_final_stretch(houses, fresh_app):
    """La diana cuenta sólo las elecciones con un sondeo entre 6 y 42 días antes (`bundle.POLL_ERRORS_WINDOW`), como
    la parte publicada; una fila tardía de la casa queda fuera, y una de otra casa no entra en la media de las demás
    (`others`). Luis probó sin tope el 2026-11-06 y lo revirtió el mismo día."""
    errors = fixture_data('poll-errors')
    errors['rows'][1]['days'] = 50          # Sigma Dos, tardío: no entra en la media de las demás
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es')
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    [row] = initial(call(houses, '/casas/gad3')[2])['bullseye']
    assert row['days'] == 7 and row['others'] is None and row['n_others'] == 0 and 'late' not in row
    errors['rows'][0]['days'] = 60          # GAD3, tardío: fuera de la diana
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es')
    webapi.site().manifest_cache_clear()  # the analysis parts live in the TTL cache
    webapi.site().files.clear()
    body = call(houses, '/casas/gad3')[2]
    assert initial(body)['bullseye'] == [] and 'Esta encuestadora no tiene sondeos en las elecciones analizadas' in html(body)


def test_casa_profile_bullseye_counts_only_the_featured_elections(houses, fresh_app):
    """Luis, 2026-11-06: la diana (y el gráfico de puntos y las tablas del perfil, que salen de sus filas) sólo con las
    elecciones que alimentan el rating, las destacadas, para que cuadre con la columna «Elecciones» del ranking. Una
    elección publicada sin analizar (`featured` falso en su meta) queda fuera aunque la casa la sondeara."""
    write_event(fresh_app.fs, date='2019-11-10', model=False, featured=False)
    errors = fixture_data('poll-errors')
    errors['rows'].append(dict(errors['rows'][0], event_date='2019-11-10', event='2019-10N', days=8))
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es')
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    assert [(e['date'], e['featured']) for e in pages.published_events('es')] == [('2023-07-23', True), ('2019-11-10', False)]
    status, _, body = call(houses, '/casas/gad3')
    page = html(body)
    assert status == 200 and [row['event_date'] for row in initial(body)['bullseye']] == ['2023-07-23']
    assert initial(body)['bullseye'][0]['others'] == -4.11  # la media de las demás no cambia
    assert 'Sólo cuentan las elecciones que alimentan el rating' in page
    # el histórico de errores sí lista la elección publicada sin analizar
    assert '2019-11-10' in {row['event_date'] for row in initial(call(houses, '/elecciones')[2])['errors']}


def test_casa_profile_without_analysis_has_no_bullseye(houses_without_analysis):
    page = html(call(houses_without_analysis, '/casas/gad3')[2])
    assert 'id="rating-path"' in page and 'id="bullseye-chart"' not in page and 'Análisis no publicado todavía' in page
    assert initial(call(houses_without_analysis, '/casas/gad3')[2])['blocks'] == []


def test_ranking_rows_and_herding_rows():
    frame = pd.DataFrame({'pollster_id': [1, 2, 3], 'pollster': ['CIS', 'GAD3', 'X'], 'rating': [55.0, 82.37, float('nan')],
                          'quality': [60.0, 80.0, 40.0], 'num_polls': [15, 17, 2], 'extra': [1, 2, 3]})
    rows = pages.ranking_rows(frame, {'rows': [{'pollster': 'GAD3', 'herding': 0.742}]})
    assert [row['pollster'] for row in rows] == ['GAD3', 'CIS'] and rows[0]['herding'] == 0.742 and rows[1]['herding'] is None
    assert list(rows[0]) == ['pollster_id', 'pollster', 'rating', 'quality', 'num_polls', 'num_events', 'num_national_events',
                             'error_avg', 'error_blocks', 'bias_blocks', 'bias_dev_adj', 'herding']
    assert rows[0]['num_events'] is None and rows[0]['num_national_events'] is None and pages.ranking_rows(pd.DataFrame(), None) == []
    part = {'rows': [{'pollster': 'A', 'herding': 0.9}, {'pollster': 'B', 'herding': None}, {'pollster': 'C', 'herding': 0.7}]}
    assert [row['pollster'] for row in pages.herding_rows(part)] == ['C', 'A', 'B']


def test_house_effects_grid_orders_by_the_first_block_with_nulls_last():
    def row(pollster, name, cycle):
        return {'pollster': pollster, 'name': name, 'n_events': 1, 'hist': 0.5, 'trend': None, 'cycle': cycle, 'n_cycle': 3}
    part = {'parties': ['PP'], 'blocks': ['Derecha'], 'rows': [
        row('A', 'PP', 1.0), row('A', 'Derecha', None), row('B', 'PP', None), row('B', 'Derecha', 2.0),
        row('C', 'PP', None), row('D', 'Derecha', -1.0),
    ]}
    grid = pages.house_effects_grid(part)
    assert grid['columns'] == ['PP', 'Derecha'] and [r['pollster'] for r in grid['rows']] == ['B', 'D', 'A']
    assert grid['rows'][1]['cells'] == [{'cycle': None, 'hist': None, 'trend': None}, {'cycle': -1.0, 'hist': 0.5, 'trend': None}]


def test_api_url_covers_analysis_and_data_tables():
    assert pages.api_url('es', 'herding', kind='analysis', fmt='csv') == '/api/v1/analysis/es/herding?format=csv'
    assert pages.api_url('es', 'herding', kind='analysis', fmt='csv', table='events') == '/api/v1/analysis/es/herding?format=csv&table=events'
    assert pages.api_url('es', 'ratings', kind='data', fmt='csv') == '/api/v1/ratings?scope=es&format=csv'
    assert pages.api_url('es', 'fan', run=RUN, fmt='csv') == '/api/v1/forecast/es/fan?run={}&format=csv'.format(RUN)


def test_analysis_part_is_none_when_not_published(api, fresh_app):
    assert pages.analysis_part('es', 'herding') is None
    write_analysis(fresh_app.fs)
    webapi.site().manifest_cache_clear()
    assert pages.analysis_part('es', 'herding')['rows'][0]['pollster'] == 'GAD3'


def test_casa_profile_header_uses_the_scope_rating(houses):
    """La cabecera toma rating y calidad de la última fila del camino del ámbito, no del catálogo (nacional, truncado)."""
    page = html(call(houses, '/casas/gad3')[2])
    flat = page.replace('\n', '')
    assert '<div class="v">82,4<small></small></div>' in flat and '<div class="v">80,0<small></small></div>' in flat
    assert '<div class="l">Tipo</div><div class="v">Privada<small></small></div>' in flat and '>70,' not in flat  # sin tipo: «Privada» (2026-10-17)
    assert '<div class="v">Pública<small></small></div>' in html(call(houses, '/casas/cis')[2]).replace('\n', '')  # `mtype` con su etiqueta en castellano


def test_casa_profile_quality_card_lists_the_rubric_with_sources(houses):
    page = html(call(houses, '/casas/cis')[2])
    kpis = page[page.index('id="profile"'):page.index('id="quality"')]
    assert '<div class="v">56,0<small></small></div>' in kpis.replace('\n', '') and '7 de 10 puntos' in kpis
    card = page[page.index('id="quality"'):page.index('id="path"')]
    rows = re.findall(r'<tr>\s*<th scope="row">([^<]+)</th>\s*<td>(\d) / (\d)</td>', card)
    assert [r[0] for r in rows] == ['Trabajo de campo', 'Transparencia', 'Independencia', 'Implantación']
    assert [(r[1], r[2]) for r in rows] == [('3', '3'), ('3', '3'), ('0', '2'), ('1', '2')]
    assert '<td>–</td>' in card  # Independencia, sin fuente
    assert 'Entrevistas propias con marco probabilístico' in card and 'href="https://www.cis.es/es/microdatos"' in card
    assert 'Comprobado el 16 oct 2026.' in card and 'Organismo público' in card and 'provisional' not in card
    assert 'cada punto vale 8' in card and 'mínimo de 5' in card  # el «Cómo leerlo» lee la escala del catálogo
    how = card[card.index('<details class="how"'):]
    assert '<a href="/metodo/rating#calidad-previa">La rúbrica</a> puntúa' in how  # enlace al método también si está evaluada
    assert '<dt>Confianza</dt>' not in page  # el glosario del perfil es el del camino al rating (2026-10-17)


def test_table_columns_describe_the_two_tables_with_the_scale_and_the_blocks():
    """Las columnas del ranking y del camino al rating, con su etiqueta y su descripción: la regla de puntos de
    «Confianza» sale de la escala del catálogo y se omite sin ella; el signo de «Sesgo bloques» nombra los bloques."""
    plain = {column['key']: column['text'] for column in pages.table_columns('ranking')}
    assert 'rúbrica pública de cuatro criterios' in plain['quality']
    assert 'Cada punto vale' not in plain['quality'] and 'al primer bloque del que hubo; negativo, más margen al segundo' in plain['error_blocks']
    scaled = {column['key']: column['text']
              for column in pages.table_columns('ranking', ['Derecha', 'Izquierda'], {'per_point': 9, 'floor': 4})}
    assert scaled['quality'].endswith('Cada punto vale 9 de confianza, con un mínimo de 4.')
    assert 'más margen a Derecha del que hubo; negativo, más margen a Izquierda.' in scaled['error_blocks']
    assert [column['label'] for column in pages.table_columns('ranking')] == [
        'Encuestadora', 'Rating', 'Confianza', 'Elecciones', 'Sondeos', 'Diferencial', 'Error medio', 'Sesgo bloques', 'Rebaño']
    assert [column.get('sub') for column in pages.table_columns('ranking')][3] == '(generales)'
    assert [column['label'] for column in pages.table_columns('path')] == [
        'Evento', 'Sondeos', 'Diferencial', 'Error medio', 'Sesgo bloques', 'Rating', 'Cambio']
    path = {column['key']: column['text'] for column in pages.table_columns('path', ['Derecha', 'Izquierda'])}
    assert 'de esa elección' in path['bias_dev_adj'] and 'de esa elección' in path['error_avg'] and 'quedó tras evaluar esa elección' in path['rating']


def test_casa_profile_quality_card_marks_drafts_and_plain_sources(houses):
    card = html(call(houses, '/casas/hamalgama')[2])
    card = card[card.index('id="quality"'):card.index('id="path"')]
    assert 'Evaluación provisional, pendiente de revisión' in card
    assert 'Ficha técnica del sondeo de 2026-10-01' in card and 'href="Ficha' not in card
    assert 'consulta de patrocinadores a 2026-10-16' in card


def test_source_parts_trims_the_punctuation_after_each_url():
    """Las URL de una fuente pierden el `)`, `;`, `,`, `.` o `:` que cierra la frase (vuelve al texto siguiente)."""
    from mtpy.lib.pages.casas import source_parts
    assert source_parts('') == [] and source_parts('base de datos') == [{'text': 'base de datos', 'url': None}]
    assert source_parts('(PDF https://x.es/a.pdf): CATI; https://y.es/b/.') == [
        {'text': '(PDF ', 'url': None}, {'text': 'https://x.es/a.pdf', 'url': 'https://x.es/a.pdf'},
        {'text': '): CATI; ', 'url': None}, {'text': 'https://y.es/b/', 'url': 'https://y.es/b/'}, {'text': '.', 'url': None}]
    assert source_parts('https://w.org/A_(b)') == [{'text': 'https://w.org/A_(b)', 'url': 'https://w.org/A_(b)'}]


def test_casa_profile_quality_card_splits_compound_sources_into_links(houses):
    """Una fuente con varias URL y texto entre ellas: cada URL es un enlace limpio y el texto queda como texto."""
    card = html(call(houses, '/casas/hamalgama')[2])
    card = card[card.index('id="quality"'):card.index('id="path"')]
    assert ('<a href="https://hamalgama.example/ficha" rel="noopener">https://hamalgama.example/ficha</a>'
            ' (ficha de 2026-10-01); '
            '<a href="https://hamalgama.example/metodologia" rel="noopener">https://hamalgama.example/metodologia</a>') in card
    assert 'href="https://hamalgama.example/ficha (' not in card


def test_casa_profile_quality_card_of_an_unrated_house(houses):
    page = html(call(houses, '/casas/nueva')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    assert 'Sin evaluar' in card and 'confianza mínima, 5' in card and 'href="/metodo/rating#calidad-previa"' in card
    assert '<th scope="row">' not in card and 'sin evaluar' in page[page.index('id="profile"'):page.index('id="quality"')]


def test_casa_profile_quality_card_of_an_unrated_house_with_national_events(houses, monkeypatch):
    """Sin evaluar pero con sondeos de generales: el punto de Implantación calculado da 8, no el mínimo 5, y el texto
    de la tarjeta y el KPI cuentan lo mismo."""
    pollsters = webapi.queries.get_pollsters().copy()
    pollsters.loc[pollsters['name'] == 'Nueva', 'quality'] = 8.0
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: pollsters)
    webapi.queries._QUERIES.clear()
    page = html(call(houses, '/casas/nueva')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    assert 'Sin evaluar' in card and 'alguna elección general' in card and 'confianza 8' in card
    assert 'confianza mínima' not in card and '<th scope="row">' not in card
    kpis = page[page.index('id="profile"'):page.index('id="quality"')]
    assert '>8,0<' in kpis and 'sin evaluar' in kpis


def test_casa_profile_quality_card_of_an_informative_house(houses):
    page = html(call(houses, '/casas/cero')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    assert 'no entran en el promedio' in card and 'Sin evaluar' in card


def test_casa_profile_quality_card_of_an_evaluated_informative_house(houses):
    """Un agregador evaluado: la tabla de la rúbrica y la frase de que su calidad es informativa, juntas."""
    page = html(call(houses, '/casas/agregador')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    rows = re.findall(r'<tr>\s*<th scope="row">([^<]+)</th>\s*<td>(\d) / (\d)</td>', card)
    assert [(r[0], r[1]) for r in rows] == [('Trabajo de campo', '0'), ('Transparencia', '1'), ('Independencia', '0'),
                                            ('Implantación', '1')]
    assert 'href="https://agregador.example/metodo"' in card and '2 de 10 puntos' in card
    assert 'la confianza es informativa' in card and 'Sin evaluar' not in card
    assert '(agregadores y paneles en línea quedan fuera)' in card  # los dos tipos excluidos
    assert 'llamadas automáticas' not in card


def test_casa_profile_quality_card_of_a_house_of_automated_calls(houses, monkeypatch):
    """Una casa de llamadas automáticas no es informativa (2026-11-30): tiene rating y entra en el promedio. Desde el
    2026-12-01 ningún tipo lleva descuento y su tarjeta de calidad no dice nada de su peso; si el modelo vuelve a
    descontar un tipo (`MTYPE_WEIGHTS`), la tarjeta lo dice con su factor."""
    from mtpy.lib.mtypes import MTYPE_WEIGHTS
    from mtpy.lib.pages.casas import quality_card
    from mtpy.lib.quality import load_criteria
    card = quality_card(None, {'mtype': 'ivr', 'quality': 16.0}, load_criteria())
    assert MTYPE_WEIGHTS == {} and card['informative'] is False and card['discount'] is None
    pollsters = webapi.queries.get_pollsters()
    typed = pollsters.assign(mtype=pollsters['mtype'].where(pollsters['name'] != 'GAD3', 'ivr'))
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: typed)
    page = html(call(houses, '/casas/gad3')[2])
    card = ' '.join(page[page.index('id="quality"'):page.index('id="path"')].split())
    assert 'Hace sus sondeos con llamadas automáticas' not in card and 'con el peso multiplicado por' not in card
    assert 'no entran en el promedio' not in card
    # the sentence of the discount is still there for a type with a factor
    monkeypatch.setitem(MTYPE_WEIGHTS, 'ivr', 0.5)
    card = quality_card(None, {'mtype': 'ivr', 'quality': 16.0}, load_criteria())
    assert card['informative'] is False and card['discount'] == '0,50' == pages.fmt_num(MTYPE_WEIGHTS['ivr'], 2)
    for mtype in (None, 'state', 'online', 'aggr'):
        assert quality_card(None, {'mtype': mtype, 'quality': 16.0}, load_criteria())['discount'] is None
    page = html(call(houses, '/casas/gad3')[2])
    card = ' '.join(page[page.index('id="quality"'):page.index('id="path"')].split())
    assert ('Hace sus sondeos con llamadas automáticas: entran en el promedio, pero con el peso multiplicado por 0,50.'
            in card)
    assert 'no entran en el promedio' not in card
    page = html(call(houses, '/casas/cis')[2])
    assert 'llamadas automáticas' not in page[page.index('id="quality"'):page.index('id="path"')]


def test_profile_confidence_card_shows_implantation_with_its_two_parts(houses):
    """Implantación: las generales se calculan de los sondeos (sin fuente) y los estándares llevan la suya."""
    from mtpy.lib.pages.casas import quality_card
    from mtpy.lib.quality import load_criteria
    page = html(call(houses, '/casas/cis')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    assert 'calculado a partir de los sondeos publicados' in card and 'Ha sondeado al menos una elección general.' in card
    criteria = load_criteria()
    record = {'fieldwork': 2, 'fieldwork_source': 'a', 'transparency': 2, 'transparency_source': 'b', 'independence': 1,
              'independence_source': 'c', 'identity': 1, 'identity_source': 'd', 'standards': 1,
              'standards_source': 'https://iaespana.example/socios', 'points': 7, 'quality': 56.0, 'status': 'revisada'}
    full = quality_card(record, {'mtype': 'private'}, criteria)
    row = full['rows'][-1]
    assert [r['name'] for r in full['rows']][-1] == 'Implantación' and (row['points'], row['max']) == (2, 2)
    assert row['national'] is True and row['standards'] is True and row['parts'][0]['url'] == 'https://iaespana.example/socios'
    none = quality_card(dict(record, points=5, standards_source=''), {'mtype': 'private'}, criteria)
    row = none['rows'][-1]
    assert (row['points'], row['national']) == (0, False) and row['level'] == criteria['criteria']['implantation']['levels']['0']
    assert none['support'] == '5 de 10 puntos'


def test_profile_page_card_shows_implantation_0_without_national_events(houses):
    """Una encuestadora evaluada sin generales: Implantación 0 de 2, con el nivel 0 y sin generales sondeadas."""
    page = html(call(houses, '/casas/autonomica')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    rows = re.findall(r'<tr>\s*<th scope="row">([^<]+)</th>\s*<td>(\d) / (\d)</td>', card)
    assert rows[-1] == ('Implantación', '0', '2') and 'Sólo ha sondeado elecciones autonómicas o locales.' in card
    assert 'ninguna elección general sondeada.' in card and 'calculado a partir de los sondeos publicados' not in card


def test_profile_page_card_voids_transparency_without_identity(houses):
    """Con identity = 0 y transparencia puntuada, la fila cuenta 0 de 3 y explica la condición."""
    page = html(call(houses, '/casas/anonima')[2])
    card = page[page.index('id="quality"'):page.index('id="path"')]
    rows = re.findall(r'<tr>\s*<th scope="row">([^<]+)</th>\s*<td>(\d) / (\d)</td>', card)
    assert ('Transparencia', '0', '3') in rows and 'Sin una entidad identificable detrás' in card


def test_profile_confidence_card_voids_transparency_without_identity(houses):
    """Sin entidad identificable la transparencia cuenta 0 y la fila explica la condición."""
    from mtpy.lib.pages.casas import quality_card
    from mtpy.lib.quality import load_criteria
    record = {'fieldwork': 2, 'fieldwork_source': 'a', 'transparency': 1, 'transparency_source': 'b', 'independence': 1,
              'independence_source': 'c', 'identity': 0, 'identity_source': '', 'standards': 0, 'standards_source': '',
              'points': 3, 'quality': 24.0, 'status': 'revisada'}
    rows = {r['key']: r for r in quality_card(record, {'mtype': 'private'}, load_criteria())['rows']}
    assert (rows['transparency']['points'], rows['transparency']['max'], rows['transparency']['void']) == (0, 3, True)
    assert rows['transparency']['level'].startswith('Sin una entidad identificable detrás')
    assert rows['fieldwork']['void'] is False


def test_metodo_rubric_lists_four_criteria_and_their_notes(api, fresh_app):
    """/metodo/rating lista los cuatro criterios del JSON con sus notas, sin «Identidad» ni «Estándares»."""
    from mtpy.lib.pages.metodo import quality_rubric
    rubric = quality_rubric()
    assert [r['name'] for r in rubric['rows']] == ['Trabajo de campo', 'Transparencia', 'Independencia', 'Implantación']
    notes = [r['note'] for r in rubric['rows']]
    assert notes[0] is None and notes[1].startswith('Sin una entidad identificable') and notes[3].startswith('Las elecciones generales')
    page = html(call(api, '/metodo/rating')[2])
    rubric_html = page[page.index('<th scope="col">Criterio</th>'):]
    assert 'Sin una entidad identificable detrás' in rubric_html and 'Las elecciones generales se cuentan con los sondeos' in rubric_html
    names = re.findall(r'<tr>\s*<th scope="row">([^<]+)</th>\s*<td>0-\d</td>', rubric_html)
    assert names == ['Trabajo de campo', 'Transparencia', 'Independencia', 'Implantación']
    assert 'Identidad' not in names and 'Estándares' not in names


def test_pages_package_layout():
    """Un módulo por página, `common` y `filters`; ninguno tapado por un nombre exportado (D1)."""
    import inspect
    import pkgutil
    names = sorted(m.name for m in pkgutil.iter_modules(pages.__path__))
    assert names == ['analisis', 'backtest', 'ban', 'casas', 'cera', 'common',
                     'crawlers', 'elecciones', 'escanos', 'filters',
                     'herd', 'images', 'inicio', 'lean', 'metodo', 'previews', 'privacidad', 'profile', 'promedios',
                     'seat_charts',
                     'seat_odds',
                     'shy', 'slugs', 'sondeos', 'structured']
    for name in names:
        assert inspect.ismodule(getattr(pages, name)), name
    assert pages.fmt_pct.__module__ == 'mtpy.lib.pages.filters'
    assert pages.common_context.__module__ == 'mtpy.lib.pages.common'
    assert pages.casas_context.__module__ == 'mtpy.lib.pages.casas'
    assert pages.cera_context.__module__ == 'mtpy.lib.pages.analisis'
    assert pages.TEMPLATES_DIR.endswith(os.path.join('web', 'templates')) and os.path.isdir(pages.TEMPLATES_DIR)


def test_api_url_covers_events_and_backtest():
    assert pages.api_url('es', 'pollsters', kind='event', date='2023-07-23', fmt='csv') == '/api/v1/events/es/2023-07-23/pollsters?format=csv'
    assert pages.api_url('es', 'model', kind='event', date='2023-07-23', fmt='csv', table='seats') == '/api/v1/events/es/2023-07-23/model?format=csv&table=seats'
    assert pages.api_url('es', 'metrics', kind='backtest', fmt='csv') == '/api/v1/backtest/es/metrics?format=csv'
    assert pages.api_url('es', 'events', kind='events') == '/api/v1/events/es'


@pytest.fixture
def events_site(api, fresh_app):
    """Páginas con dos elecciones publicadas: 2023 con backtest y 2019 sin él."""
    write_event(fresh_app.fs)
    write_event(fresh_app.fs, date='2019-11-10', model=False)
    return api


def test_elecciones_lists_the_published_events_newest_first(events_site):
    status, _, body = call(events_site, '/elecciones', query='scope=es')
    page = html(body)
    assert status == 200 and page.index('generales/2023-07') < page.index('generales/2019-11')
    assert 'href="/elecciones/es/generales/2023-07"' in page and data_href(body, 'es:2023-07-23') == '/elecciones/es/generales/2023-07'
    data = initial(body)
    assert 'sector' not in data and 'blocks' not in data
    assert [row['date'] for row in data['events']] == ['2023-07-23', '2019-11-10']
    assert 'id="sector-chart"' not in page and 'id="sector"' not in page
    table = re.search(r'<table id="events-table">(.*?)</table>', page, re.S).group(1)
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col">(.*?)</th>', table)] == [
        'Elección', 'Sondeos', 'Encuestadoras', 'Error medio', 'Sesgo bloques']  # sin «Error de bloques» ni «Modelo» (2026-10-17)


@pytest.fixture
def history_site(events_site, fresh_app):
    write_analysis(fresh_app.fs)
    return events_site


def test_elecciones_only_counts_the_published_elections(history_site, fresh_app):
    errors = fixture_data('poll-errors')
    errors['rows'].append(dict(errors['rows'][0], event_date='2011-11-20', event='2011-20N'))
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es')
    data = initial(call(history_site, '/elecciones')[2])
    assert {row['event_date'] for row in data['errors']} <= {'2023-07-23', '2019-11-10'}
    assert [e['date'] for e in data['events']] == ['2023-07-23', '2019-11-10'] and data['error_blocks'] == ['Derecha', 'Izquierda']
    page = html(call(history_site, '/elecciones')[2])
    assert 'elecciones analizadas' not in page and 'id="errors-filter"' in page and 'id="errors-histogram"' in page
    assert 'id="errors-bullseye"' in page and 'id="weeks-table"' in page and 'Sesgo de bloques' not in page and 'Desviación hacia' not in page
    assert 'id="glosario"' in page and '¿Cómo calculamos el rating de las encuestadoras?' in page


def test_elecciones_history_keeps_only_the_final_stretch(history_site, fresh_app):
    """La parte `poll-errors` trae desde 2026-11-06 el último sondeo de cada casa aunque tenga más de 42 días; el
    histórico (filtros, histograma, diana y semanas) sigue hablando de la recta final (`bundle.POLL_ERRORS_WINDOW`)."""
    errors = fixture_data('poll-errors')
    errors['rows'].append(dict(errors['rows'][0], pollster='SW Demoscopia', days=387))
    errors['rows'].append(dict(errors['rows'][0], pollster='Sin días', days=None))
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es')
    data = initial(call(history_site, '/elecciones')[2])
    assert [row['pollster'] for row in data['errors']] == ['GAD3', 'Sigma Dos']
    assert pages.elecciones.final_stretch_rows([{'days': 5}, {'days': 6}, {'days': 42}, {'days': 43}, {'days': None}, {}]) == [{'days': 6}, {'days': 42}]


def test_elecciones_without_analysis_keeps_the_list(events_site):
    page = html(call(events_site, '/elecciones')[2])
    assert 'Análisis no publicado todavía' in page and 'id="events-table"' in page and 'class="headline"' not in page


def test_eleccion_detail_has_the_error_histogram_and_the_glossary(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert 'id="poll-histogram"' in page and 'id="glosario"' in page and 'Sesgo de bloques' not in page
    assert initial(body)['poll_errors'][0].keys() >= {'error_avg', 'error_blocks_abs'}


def test_eleccion_detail_downloads_the_hemicycle_and_the_error_charts(events_site, monkeypatch):
    """El hemiciclo (con la tabla de resultados al lado, como en Promedios), los cuatro gráficos de errores del último
    sondeo y el histograma del error de cada sondeo llevan el botón «Descargar» de las demás tarjetas (Luis,
    2026-12-03): la elección como título, la gráfica como subtítulo y un fichero con su nombre, el ámbito y la fecha
    (el navegador añade la medida del histograma). Sin sondeos en la recta final, no hay botones de los errores."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    buttons = dict(re.findall(r'<button type="button" class="tool-btn" id="([a-z-]+)" hidden [^>]*data-file="([^"]+)"', page))
    assert {name: buttons.get(name) for name in ('hemicycle-download', 'avg-download', 'error-download', 'split-download',
                                                 'bullseye-download', 'histogram-download')} == {
        'hemicycle-download': 'demoscopio-hemiciclo-es-2023-07-23.png',
        'avg-download': 'demoscopio-error-medio-es-2023-07-23.png',
        'error-download': 'demoscopio-error-bloques-es-2023-07-23.png',
        'split-download': 'demoscopio-error-por-bloque-es-2023-07-23.png',
        'bullseye-download': 'demoscopio-diana-es-2023-07-23.png',
        'histogram-download': 'demoscopio-error-sondeos-es-2023-07-23.png'}
    # «La predicción del modelo» (Luis, 2026-12-03): la imagen de la tarjeta entera, con la elección en la firma
    model = page[page.index('<section class="card" id="model">'):page.index('</header>', page.index('id="model"'))]
    assert '<h2>La predicción del modelo</h2>' in model
    assert 'Lo que decía nuestro modelo sobre el porcentaje de voto y escaños de cada partido y bloque, frente al resultado final.' in model
    assert re.search(r'id="model-download" hidden [^>]*data-sign="[^"]+ · 23 jul 2023 · [^"]+" '
                     r'data-file="demoscopio-modelo-es-2023-07-23.png"', model)
    # sin el selector de horizontes (Luis): la línea de cada tabla ya dice el horizonte
    css = open(os.path.join(ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    assert re.search(r'\.shot-image #model-horizon\s*\{\s*display:\s*none', css)
    hemicycle = page[page.index('id="hemicycle-card"'):page.index('id="hemicycle"')]
    assert 'data-subtitle="Hemiciclo · Resultado oficial"' in hemicycle and 'data-title="' in hemicycle
    for card, button in (('last-avg', 'avg-download'), ('last-errors', 'error-download'), ('last-split', 'split-download'),
                         ('bullseye', 'bullseye-download'), ('poll-histogram', 'histogram-download')):
        head = page[page.index('id="{}"'.format(card)):]
        assert head.index('id="{}"'.format(button)) < head.index('</header>')
    real = pages.elecciones.event_part
    monkeypatch.setattr(pages.elecciones, 'event_part',
                        lambda scope, date, name: {'rows': []} if name == 'polls' else real(scope, date, name))
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    assert 'id="hemicycle-download"' in page
    assert not any('id="{}"'.format(name) in page for name in ('avg-download', 'error-download', 'split-download', 'bullseye-download',
                                                               'histogram-download'))


def test_elecciones_history_context_filters(history_site):
    context = pages.elecciones_context(pages.parse_state({'scope': 'es'}), today=date(2026, 10, 15))
    assert not context['analysis_missing'] and len(context['errors']) == 2
    assert context['filter_events'] == [
        {'key': 'es:2023-07-23', 'date': '2023-07-23', 'name': 'Generales 2023', 'scope': 'es', 'scope_name': 'España',
         'href': '/elecciones/es/generales/2023-07'},
        {'key': 'es:2019-11-10', 'date': '2019-11-10', 'name': 'Generales 2023', 'scope': 'es', 'scope_name': 'España',
         'href': '/elecciones/es/generales/2019-11'}]
    assert context['years'] == [2023, 2024, 2025, 2026] and context['selected_scope'] == 'es'  # every year up to today
    assert context['filter_pollsters'] == ['GAD3', 'Sigma Dos']
    assert 'headline_text' not in context  # sin titular desde 2026-10-15
    assert all(row['error_blocks_abs'] == abs(row['error_blocks']) for row in context['errors'])
    assert set(context['initial']) == {'state', 'scopes', 'events', 'errors', 'error_blocks', 'years', 'selected_scope'}
    assert pages.error_rows('es', ['2019-11-10']) == [] and pages.error_rows('es-md', ['2023-07-23']) is None
    page = html(call(history_site, '/elecciones')[2])
    assert page.index('id="filters"') < page.index('id="figures"') < page.index('id="trend"') < page.index('id="histogram"') \
        < page.index('id="bullseye"') < page.index('id="weeks"') < page.index('id="events"') < page.index('id="glosario"') \
        < page.index('id="closing"')
    assert 'id="complements"' in page and 'id="trend-chart"' in page and 'id="sector-chart"' not in page
    assert 'class="headline"' not in page
    assert 'id="weeks-note"' in page and 'Elige un ámbito o unos años para ver las elecciones una a una.' in page
    assert '<option value="es:2019-11-10" data-scope="es">' in page and '<option value="Sigma Dos">' in page
    assert 'positivo, el sondeo daba más margen a Derecha del que hubo' in page
    assert 'Herding' not in page and 'Rebaño' not in page and 'La tabla necesita JavaScript' in page
    assert page.count('Análisis no publicado todavía') == 0


@pytest.fixture
def history_two_scopes(history_site, fresh_app):
    """`history_site` más Madrid: una elección (2021-05-04) con su análisis y un run publicado."""
    write_bundle(fresh_app.fs, scope='es-md', manifest=True)
    write_event(fresh_app.fs, scope='es-md', date='2021-05-04', model=False)
    write_analysis(fresh_app.fs, scope='es-md')
    errors = fixture_data('poll-errors')
    errors['rows'] = [dict(row, event_date='2021-05-04', event='2021-04M') for row in errors['rows']]
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es-md', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es-md')
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    return history_site


def test_elecciones_merges_every_scope_with_analysis(history_two_scopes):
    body = call(history_two_scopes, '/elecciones')[2]
    page = html(body).replace('\n', ' ')
    assert 'id="scope-filter"' not in page and 'Ámbito</th>' not in page  # el nombre de la elección basta
    assert '· Generales 2023</option>' in page and 'Generales 2023 · España' not in page and 'Madrid</option>' in page
    assert re.search(r'<select name="ambito">\s*<option value="" selected>Todos</option>', page)
    for name in ('eleccion', 'casa', 'desde', 'hasta'):
        assert 'name="{}"'.format(name) in page
    assert 'id="errors-measure"' in page and page.index('id="errors-measure"') < page.index('id="histogram"')
    assert re.search(r'<tr data-scope="es-md" data-date="2021-05-04" data-year="2021">', page)
    assert '<p class="muted" id="events-count">3 elecciones</p>' in page and 'href="/casas"' in page
    data = initial(body)
    assert [s['code'] for s in data['scopes']] == ['es', 'es-md'] and data['selected_scope'] is None
    assert {row['scope'] for row in data['errors']} == {'es', 'es-md'} and all(isinstance(row['year'], int) for row in data['errors'])
    assert set(data['errors'][0]) == set(pages.HISTORY_COLUMNS) | set(data['error_blocks'])
    assert [e['scope'] for e in data['events']][:3] == ['es', 'es-md', 'es'] and data['years'] == sorted(data['years'])
    assert data['years'] == list(range(2021, date.today().year + 1))  # desde la primera elección hasta hoy


def test_elecciones_links_the_elections_of_scopes_without_a_run(history_two_scopes, fresh_app):
    """Un ámbito con elecciones publicadas pero sin previsión (recién votado, o con pocos sondeos) también enlaza
    el detalle de sus elecciones (2026-10-20)."""
    write_event(fresh_app.fs, scope='es-an', date='2022-06-19', model=False)  # elecciones y análisis, sin run
    write_analysis(fresh_app.fs, scope='es-an')
    errors = fixture_data('poll-errors')
    errors['rows'] = [dict(row, event_date='2022-06-19', event='2022-19J') for row in errors['rows']]
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es-an', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es-an')
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    scopes = pages.history_scopes()
    assert [s['code'] for s in scopes] == ['es', 'es-an', 'es-md'] and all('linkable' not in s for s in scopes)
    hrefs = {(e['scope'], e['date']): e['href'] for e in pages.history_events(scopes)}
    assert hrefs[('es-an', '2022-06-19')] == '/elecciones/es/andalucia/2022-06'
    assert hrefs[('es-md', '2021-05-04')] == '/elecciones/es/madrid/2021-05'
    body = call(history_two_scopes, '/elecciones')[2]
    row = re.search(r'<tr data-scope="es-an"[^>]*>\s*<td>(.*?)</td>', html(body), re.S).group(1)
    assert 'href="/elecciones/es/andalucia/2022-06"' in row


def test_election_detail_of_a_scope_without_a_run_uses_the_national_run(history_two_scopes, fresh_app):
    """El detalle de una elección de un ámbito sin previsión se monta con el run nacional (catálogo, pie y
    menús); los datos y los bloques son los de la elección."""
    write_event(fresh_app.fs, scope='es-an', date='2022-06-19', model=False)
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    status, _, body = call(history_two_scopes, '/elecciones/es/andalucia/2022-06')
    assert status == 200
    page = html(body)
    assert re.search(r'<link rel="canonical" href="[^"]*/elecciones/es/andalucia/2022-06">', page)
    data = initial(body)
    assert data['meta']['scope'] == 'es-an' and data['meta']['event_date'] == '2022-06-19'
    assert data['state']['scope'] == 'es'  # la parte común es la nacional
    # las descargas son las de la elección, y los bloques llevan color aunque el ámbito no tenga run
    assert 'href="/api/v1/events/es-an/2022-06-19/cycle?format=csv"' in page
    assert 'href="/api/v1/events/es/' not in page
    with_run = initial(call(history_two_scopes, '/elecciones/es/madrid/2021-05')[2])
    assert data['block_colors'] == with_run['block_colors'] and data['block_colors']['Derecha'] != pages.OTHERS_COLOR
    # una fecha que el ámbito no tiene publicada sigue siendo 404
    assert call(history_two_scopes, '/elecciones/es/andalucia/2018-12')[0] == 404


def test_error_blocks_come_from_the_first_scope_with_two_and_parts_are_read_once(history_two_scopes, fresh_app):
    errors = fixture_data('poll-errors')
    errors['blocks'] = []
    errors['rows'] = [dict(row, event_date='2021-05-04', event='2021-04M') for row in errors['rows']]
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es-md', 'poll-errors'),
                                                 bundle.ANALYSIS_SCHEMAS['poll-errors'], errors, 'es-md')
    webapi.site().files.clear()
    assert initial(call(history_two_scopes, '/elecciones')[2])['error_blocks'] == ['Derecha', 'Izquierda']
    scopes = pages.history_scopes()
    assert pages.error_blocks(scopes, pages.poll_error_parts(scopes)) == ['Derecha', 'Izquierda']
    assert pages.error_blocks(scopes, {}) == []


def test_elecciones_scope_query_preselects_the_scope_or_falls_back(history_two_scopes, fresh_app):
    page = html(call(history_two_scopes, '/elecciones', query='scope=es-md')[2]).replace('\n', ' ')
    assert re.search(r'<option value="es-md" selected>Madrid</option>', page)
    assert initial(call(history_two_scopes, '/elecciones', query='scope=es-md')[2])['selected_scope'] == 'es-md'
    assert call(history_two_scopes, '/elecciones', query='scope=es-an')[0] == 404  # sin run publicado
    write_bundle(fresh_app.fs, scope='es-ar', manifest=True)  # con run y elecciones, pero sin análisis
    write_event(fresh_app.fs, scope='es-ar', date='2019-04-28', model=False)
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    body = call(history_two_scopes, '/elecciones', query='scope=es-ar')[2]
    assert initial(body)['selected_scope'] is None
    assert re.search(r'<option value="" selected>Todos</option>', html(body).replace('\n', ' '))


def test_history_helpers_skip_scopes_without_events_or_analysis(history_two_scopes, fresh_app):
    write_analysis(fresh_app.fs, scope='es-cb')  # análisis sin elecciones
    write_event(fresh_app.fs, scope='es-ar', date='2019-04-28', model=False)  # elecciones sin análisis
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    scopes = pages.history_scopes()
    assert [(s['code'], s['analysis']) for s in scopes] == [('es', True), ('es-ar', False), ('es-md', True)]
    events = pages.history_events(scopes)
    assert [e['scope'] for e in events] == ['es', 'es-md', 'es', 'es-ar']
    rows = pages.history_rows(scopes, events)
    assert {row['scope'] for row in rows} == {'es', 'es-md'}


def test_elecciones_without_events_shows_a_notice(api):
    status, _, body = call(api, '/elecciones', query='scope=es')
    assert status == 200 and 'Todavía no hay elecciones publicadas' in html(body) and 'initial-data' not in html(body)
    assert '/dist/js/pages/elecciones.js' in html(body)  # el módulo se carga y debe tolerar la falta del bloque


def test_eleccion_detail_renders_results_last_polls_bullseye_and_model(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and 'Generales 2023' in page
    # las descargas (la serie, los distritos y el modelo por provincia incluidos) y el CSV de la tabla (control y noscript)
    assert page.count('/api/v1/events/es/2023-07-23/') == 10 + 2
    table = re.search(r'<table id="last-table">(.*?)</table>', page, re.S).group(1)
    assert table.index('GAD3') < table.index('40dB') < table.index('CIS')  # de menor a mayor error de bloques
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col">(.*?)</th>', table)] == [
        'Encuestadora', 'Muestra', 'Días antes', 'Error medio', 'Sesgo bloques', 'Izquierda', 'Derecha']  # Izquierda a la izquierda (2026-10-17)
    assert 'href="/casas/gad3"' in table and 'href="/elecciones?scope=es"' in page
    assert 'id="pollsters-table"' not in page  # ya no hay tabla de medias por casa
    assert 'Cs' in page and pages.OTHERS_COLOR in page  # partido fuera del catálogo del run
    # la tabla enseña los partidos de `parties.event` de data/params.json (PP, PSOE, VOX); Cs queda tras "Ver más"
    results = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    assert results.count('<tr>') == 4 and results.count('<tr hidden>') == 1 and results.index('VOX') < results.index('<tr hidden>') < results.index('Cs')
    assert '<button type="button" class="more" id="results-more" hidden>Ver el partido restante</button>' in page
    # el selector Partidos/Bloques del hemiciclo y la tabla por bloques (oculta): Derecha = PP + VOX + Cs según los
    # parámetros, Izquierda = PSOE
    assert '<fieldset id="results-view" class="seg" hidden>' in page and 'name="rview"' in page
    blocks = re.search(r'<section class="card" id="results-blocks" hidden>(.*?)</section>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>(.*?)</th>', blocks) == ['Bloque', 'Votos', '% Voto', 'vs 2019', 'Escaños', 'vs 2019']
    # escaños y voto, como Promedios; los votos de Otros son el resto de las candidaturas (aquí, las cuatro del fixture)
    assert re.findall(r'</span>(\w+)</span></td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*(?:<td>.*?</td>\s*)?<td><strong>(\d+)</strong>', blocks) == [
        ('Derecha', '11.212.635', '45,5%', '200'), ('Izquierda', '7.760.970', '31,4%', '150'), ('Otros', '0', '23,1%', '0')]
    data = initial(body)
    assert set(data) == {'state', 'meta', 'results', 'last', 'blocks', 'split', 'block_colors', 'poll_errors', 'catalog', 'polls',
                         'series', 'result', 'model_last', 'inks', 'model_point', 'key_dates', 'territory'}
    assert [row['pollster'] for row in data['last']] == ['GAD3', '40dB', 'CIS']
    assert data['last'][0] == {'pollster': 'GAD3', 'pollster_id': 2, 'days': 7, 'sample_size': 3000, 'error_avg': 0.99,
                               'error_blocks': 1.36, 'error_blocks_abs': 1.36, 'Derecha': 0.68, 'Izquierda': -0.68}
    # el hemiciclo del resultado oficial y el reparto del error por bloque (Izquierda a la izquierda)
    rows = data['results'].pop('rows')
    # los bloques, en el orden de la tabla (escaños y voto); el hemiciclo los ordena él mismo (`orderBlocks`)
    assert data['results'] == {'n_seats': 350, 'majority': 176, 'blocks': [{'name': 'Derecha', 'seats': 200}, {'name': 'Izquierda', 'seats': 150}, {'name': 'Otros', 'seats': 0}]}
    assert rows[0] == {'name': 'PP', 'seats': 160, 'pct': 33.06} and all('pct' in row for row in rows)
    assert [(row['name'], row['seats']) for row in rows] == [('PP', 160), ('PSOE', 150), ('VOX', 40), ('Cs', 0)]
    assert data['split'] == {'left': 'Izquierda', 'right': 'Derecha'}
    assert data['block_colors'] == {'Derecha': fixture_data('meta')['parties'][0]['color'], 'Izquierda': pages.OTHERS_COLOR,
                                      'Otros': pages.OTHERS_COLOR}
    # primera fila como en Promedios: hemiciclo y tabla de resultados (% Voto y Escaños, sin P(primero): esa
    # columna está sólo en «Lo que dijo el modelo»)
    results = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    # sin la barra del voto; las dos columnas «vs 2019» llevan `title` (Luis, 2026-12-02)
    assert re.findall(r'<th scope="col">(.*?)</th>', results) == ['Partido', '% Voto', 'Escaños']
    assert '<td>33,1%</td>' in results and '<td><strong>160</strong></td>' in results and 'P(primero)' not in results
    assert 'id="hemicycle"' in page and 'de los 350 de la cámara' in page
    assert 'id="error-chart"' in page and 'id="split-chart"' in page and 'class="chart big" id="bullseye-chart"' in page
    assert 'con cada uno de los dos grandes bloques (Izquierda - Derecha), en puntos porcentuales.' in page
    # el error medio del último sondeo de cada casa, en su propia tarjeta (Luis, 2026-12-01)
    assert 'id="avg-chart"' in page and '>Error medio de los sondeos por partido<' in page and '>Error de los sondeos en el margen entre bloques<' in page
    # dos parejas: error medio y de bloques; error por bloque y la diana (Luis, 2026-12-01)
    pairs = [re.findall(r'<section class="card[^"]*" id="([\w-]+)"', chunk)
             for chunk in re.findall(r'<div class="split">(.*?)</div>\s*(?=<div class="split">|<section)', ' '.join(page.split()))]
    assert pairs[:2] == [['last-avg', 'last-errors'], ['last-split', 'bullseye']]
    # el error medio: los partidos principales de la elección, pesados por su voto
    assert re.search(r'cada partido principal \(PP, PSOE[^)]* y \w+\) y su resultado', ' '.join(page.split()))
    # arriba, como en Promedios (Luis, 2026-12-02): la barra con el índice de las secciones, las cajas de los sondeos y
    # las tarjetas de los partidos; después, cada sección con sus tarjetas
    assert page.index('id="event-bar"') < page.index('class="seg lg event-index"') < page.index('id="kpis"') \
        < page.index('id="pcards"') < page.index('id="resultados"') < page.index('class="hemi-grid"') \
        < page.index('id="hemicycle-card"') < page.index('id="results"') < page.index('id="promedio"') \
        < page.index('id="kpis-polls"') < page.index('id="series"') \
        < page.index('id="modelo"') < page.index('id="model"') < page.index('id="encuestadoras"') < page.index('class="split"') \
        < page.index('id="last-avg"') < page.index('id="last-errors"') < page.index('id="last-split"') < page.index('id="bullseye"') \
        < page.index('id="last"') < page.index('id="glosario"') < page.index('id="poll-histogram"') < page.index('id="tabla"') \
        < page.index('id="polls"') < page.index('id="downloads"')
    assert 'id="event"' not in page


def test_catalog_adds_the_published_parties_behind_the_run():
    """El catálogo del run manda y conserva su orden; detrás van los partidos publicados que falten, con el gris de
    «otros» para un color malformado; un nombre ausente de ambos sigue cayendo en `__missing__`."""
    meta = {'parties': [{'name': 'PP', 'fullname': 'Partido Popular', 'color': '#1d84ce', 'block': 'Derecha'}]}
    rows = [{'id': 2, 'name': 'PP', 'fullname': 'PP (tabla)', 'color': '#000000', 'block': 'Otros'},
            {'id': 12, 'name': 'CUP', 'fullname': "Candidatura d'Unitat Popular", 'color': '#ffed00', 'block': 'Separatista'},
            {'id': 99, 'name': 'XX', 'fullname': None, 'color': 'amarillo', 'block': None}]
    catalog = pages.catalog(meta, rows)
    assert list(catalog) == ['PP', 'CUP', 'XX']
    assert catalog['PP'] == {'fullname': 'Partido Popular', 'color': '#1d84ce', 'block': 'Derecha'}
    assert catalog['CUP'] == {'fullname': "Candidatura d'Unitat Popular", 'color': '#ffed00', 'block': 'Separatista'}
    assert catalog['XX'] == {'fullname': 'XX', 'color': pages.OTHERS_COLOR, 'block': None}
    assert catalog['ZZ'] == {'fullname': 'ZZ', 'color': pages.OTHERS_COLOR, 'block': None} and 'ZZ' not in catalog
    assert pages.catalog(meta) == pages.catalog(meta, None) == pages.catalog(meta, []) == {'PP': catalog['PP']}


def test_eleccion_detail_colours_the_parties_outside_the_run_from_the_published_catalogue(events_site, fresh_app):
    """Con `parties.json` publicado, los partidos de la elección que el run no simula (PSOE, VOX, Cs) salen con su
    color, su nombre completo y su bloque, en la página y en el catálogo del navegador; el run sigue primero."""
    write_parties(fresh_app.fs)
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and 'Ciudadanos' in page and '#eb6109' in page and 'Partido Socialista Obrero Español' in page
    data = initial(body)
    assert [party['name'] for party in data['catalog']['parties']] == ['PP', 'PSOE', 'VOX', 'Cs']
    assert data['catalog']['parties'][0]['color'] == fixture_data('meta')['parties'][0]['color']
    assert data['catalog']['parties'][1] == {'name': 'PSOE', 'fullname': 'Partido Socialista Obrero Español', 'color': '#ef1c27', 'block': 'Izquierda'}
    assert data['catalog']['parties'][3] == {'name': 'Cs', 'fullname': 'Ciudadanos', 'color': '#eb6109', 'block': 'Derecha'}
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert [row['color'] for row in context['results_rows']] == [fixture_data('meta')['parties'][0]['color'], '#ef1c27', '#63be21', '#eb6109']
    assert 'CUP' in context['catalog'] and 'CUP' not in [party['name'] for party in data['catalog']['parties']]


def test_promedios_browser_catalogue_covers_the_table_and_the_last_results(events_site, fresh_app):
    """El catálogo que Promedios manda al navegador lleva los partidos del run, los de la tabla de sondeos y los del
    último resultado, con el color del catálogo publicado para los que el run no simula, y los `bmaps` del run."""
    write_parties(fresh_app.fs)
    data = initial(call(events_site, '/es')[2])
    assert [party['name'] for party in data['catalog']['parties']] == ['PP', 'PSOE', 'VOX', 'Cs']
    assert data['catalog']['parties'][3] == {'name': 'Cs', 'fullname': 'Ciudadanos', 'color': '#eb6109', 'block': 'Derecha'}
    assert data['catalog']['bmaps'] == fixture_data('meta')['bmaps']
    assert [card['color'] for card in data['cards']] == [fixture_data('meta')['parties'][0]['color']]


def test_eleccion_detail_has_the_polls_table_of_the_cycle(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body).replace('\n', ' ')
    assert status == 200 and 'Todas las encuestas' in page and 'id="polls-controls" hidden' in page
    assert 'id="polls-mode"' in page and 'Escaños</label>' in page  # el fixture trae escaños
    assert polls_tbody(page).count('<tr>') == 3 and '12–15 Jul' in page and 'El País' in page
    assert '<span id="polls-count">3 sondeos</span>' in page and 'href="/api/v1/events/es/2023-07-23/cycle?format=csv"' in page
    assert 'Sondeos del ciclo, tal como se publicaron' in page and 'no están publicados todavía' not in page
    data = initial(body)
    assert data['polls']['parties'] == ['PP', 'PSOE', 'VOX'] and data['polls']['polls'][2]['seats'] == {'PP': [135, 140], 'PSOE': [120, 120]}
    # el catálogo del navegador: el del run primero (PP), luego los de la tabla y los de los resultados (Cs)
    assert [party['name'] for party in data['catalog']['parties']] == ['PP', 'PSOE', 'VOX', 'Cs']
    assert data['catalog']['parties'][0]['color'] != pages.OTHERS_COLOR and data['catalog']['parties'][2]['color'] == pages.OTHERS_COLOR
    assert data['catalog']['parties'][0]['block'] == 'Derecha' and data['catalog']['parties'][3]['block'] is None
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert context['has_cycle'] and context['table_total'] == 3 and context['has_seats'] and context['months'][0]['value'] == '2023-07'


def test_eleccion_detail_draws_the_average_with_the_result_and_what_the_model_said(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body).replace('\n', ' ')
    assert status == 200 and 'congelado a 6 días de la elección' in page
    assert 'id="series-chart"' in page and 'id="series-window"' in page and 'id="series-legend"' in page and 'name="view"' in page
    # «Sondeos / Promedio / Ambos», como en Promedios (2026-10-23): oculto sin JS, «Ambos» marcado
    layers = page[page.index('id="series-layers"'):]
    layers = layers[:layers.index('</fieldset>')]
    assert re.search(r'<fieldset id="series-layers" class="seg" hidden>', page)
    assert re.findall(r'name="layers" value="(\w+)"( checked)?>', layers) == [('sondeos', ''), ('promedio', ''), ('ambos', ' checked')]
    assert '«Sin sondeos»' not in page and 'Sondeos / Promedio / Ambos' in page
    assert 'href="/api/v1/events/es/2023-07-23/series?format=csv"' in page and 'Promedio de sondeos del modelo a 6 días' in page
    assert 'no está publicado todavía: hace falta' not in page
    # la tarjeta del modelo: selector de horizonte (6 marcado), una tabla por horizonte (la de 30 oculta) y la de bloques
    assert '<fieldset id="model-horizon" class="seg" hidden>' in page and '<input type="radio" name="horizon" value="6" checked>' in page
    assert 'data-horizon="6">' in page and 'data-horizon="30" hidden>' in page
    table = re.search(r'<table id="model-table-6">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>(.*?)</th>', table) == [
        'Partido', 'Resultado (%)', 'Promedio (%)', 'Error', 'Escaños reales', 'Escaños modelo', 'Rango modelo 95%',
        'P(primero)', 'P(mayoría)']  # Luis, 2026-12-02: sin P(escaño)
    assert table.index('<td>PP</td>') < table.index('<td>32,4</td>') < table.index('<td><strong>140</strong></td>')
    # la horquilla del 95 % como en Promedios: banda sobre los 350, marca en los escaños del modelo, línea en la mayoría
    pp = table[table.index('<td>PP</td>'):table.index('</tr>', table.index('<td>PP</td>'))]
    assert '<span class="rng"><i style="left: 37.2%; width: 5.4%;' in pp and '<b style="left: calc(40.0% - 1px);' in pp
    assert '<u style="left: 50.3%"></u></span> <span class="mut">130–149</span>' in pp
    blocks = re.search(r'<table id="model-blocks-6">(.*?)</table>', page, re.S).group(1)
    assert '<span class="mut">160–182</span>' in blocks and blocks.count('<span class="rng">') == 2
    assert 'class="cell-shade"' in table and '0,64</td>' in table  # el error, 32,41 − 33,05, en su celda sombreada, con dos decimales
    assert 'id="model-blocks-6"' in page and 'id="model-shares-6"' not in page and 'La predicción del modelo' in page
    # las dos filas fijas del pie, tras la media simple
    foot = page[page.index('<tfoot>'):page.index('</tfoot>')]
    assert foot.index('Media simple') < foot.index('<b>Promedio de sondeos</b><small>modelo · a 6 días</small>') < foot.index('<b>Resultado</b><small>23 jul 2023</small>')
    assert foot.count('<tr class="fixed"') == 2 and 'Congelado el 17 jul 2023' in foot and '>32,4</td>' in foot  # el líder, sombreado
    data = initial(body)
    assert data['series']['horizon'] == 6 and data['series']['dates'][-1] == '2023-07-17' and data['series']['mean']['PP'][-1] == 32.41  # dos decimales
    assert data['result']['date'] == '2023-07-23' and data['result']['values']['PP'] == 33.06
    assert data['model_last'] == {'horizon': 6, 'date': '2023-07-17', 'pct': {'PP': 32.41, 'PSOE': 30.99, 'VOX': 13.01},
                                  'seats': {'PP': 140, 'PSOE': 118, 'VOX': 30}, 'seats_valid': True}
    assert data['catalog']['bmaps'] == {'main': ['PP', 'PSOE', 'VOX'], 'blocks': {'Izquierda': ['PSOE'], 'Derecha': ['PP', 'VOX', 'Cs'], 'Otros': []}}  # Otros vacío: el navegador lo calcula como el resto
    assert set(data['inks']) >= {'PP', 'PSOE', 'VOX', 'Derecha', 'Izquierda'}


def test_eleccion_detail_with_model_but_without_series_shows_a_notice(events_site, monkeypatch):
    real = pages.elecciones.event_part
    monkeypatch.setattr(pages.elecciones, 'event_part', lambda scope, date, name: None if name == 'series' else real(scope, date, name))
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and 'El promedio de este ciclo no está publicado todavía' in page
    assert 'id="series"' in page and 'id="series-chart"' not in page and page.count('/api/v1/events/es/2023-07-23/') == 9 + 2
    assert 'series-download' not in page  # nothing to download without the series
    data = initial(body)
    assert 'series' not in data and data['model_last']['horizon'] == 6 and 'tr class="fixed"' in page


def test_promedios_polls_table_has_no_fixed_rows(api):
    page = html(call(api, '/es')[2])
    assert 'Media simple' in page and 'tr class="fixed"' not in page


def test_eleccion_detail_without_cycle_part_shows_a_notice(events_site, monkeypatch):
    real = pages.elecciones.event_part
    monkeypatch.setattr(pages.elecciones, 'event_part', lambda scope, date, name: None if name == 'cycle' else real(scope, date, name))
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and 'Los sondeos de este ciclo no están publicados todavía' in page
    assert 'id="polls-table"' not in page and 'id="polls-controls"' not in page
    data = initial(body)
    assert 'polls' not in data and [party['name'] for party in data['catalog']['parties']] == ['PP', 'PSOE', 'VOX', 'Cs']


def test_eleccion_detail_hides_the_results_beyond_fifteen_without_params(events_site, monkeypatch):
    """Sin lista de partidos en los parámetros (o sin ninguno de sus partidos en ella) y sin partidos con escaño,
    la tabla enseña los 15 primeros; sin bloques en ninguna fuente, ni selector ni tabla por bloques."""
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'results':
            rows = [dict(data['rows'][0], party=f'P{i:02d}', seats=0) for i in range(23)]
            data = {**data, 'rows': rows}
        if name == 'meta':
            data = {**data, 'blocks': {}}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    for params in ({}, {'parties': {'event': ['PP', 'PSOE']}}):  # sin lista, o una lista sin ninguno de los partidos
        monkeypatch.setattr(pages.elecciones, 'event_params', lambda scope, date, params=params: params)
        status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
        page = html(body)
        table = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
        assert status == 200 and table.count('<tr>') == 16 and table.count('<tr hidden>') == 8  # cabecera + 15 visibles
        assert table.index('P14') < table.index('<tr hidden>') < table.index('P15')
        assert '<button type="button" class="more" id="results-more" hidden>Ver los 8 partidos restantes</button>' in page
        assert 'id="results-view"' not in page and 'id="results-blocks"' not in page
        assert initial(body)['results']['blocks'] == []
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert context['results_hidden'] == 8 and context['block_result_rows'] == [] and pages.RESULTS_SHOWN == 15


def test_eleccion_detail_helpers_of_the_shown_parties_and_the_blocks():
    assert pages.shown_parties({'parties': {'event': ['PP', 'PSOE'], 'polls': ['PP']}}) == ['PP', 'PSOE']
    assert pages.shown_parties({}) is None and pages.shown_parties({'parties': {}}) is None and pages.shown_parties(None) is None
    rows = [{'party': 'PP', 'pct': 33.06, 'seats': 160}, {'party': 'PSOE', 'pct': 31.44, 'seats': 150},
            {'party': 'Cs', 'pct': 0.13, 'seats': 0}, {'party': 'ERC', 'pct': 1.9, 'seats': 7}]
    assert [row['shown'] for row in pages.mark_shown(rows, ['PSOE', 'ERC', 'UP'])] == [True, True, False, True]  # PP por sus escaños
    assert [row['shown'] for row in pages.mark_shown(rows, None, limit=2)] == [True, True, False, False]
    assert [row['shown'] for row in pages.mark_shown(rows, ['UP'], limit=3)] == [True, True, False, True]  # ninguno en la lista: los que tienen escaño
    assert [row['shown'] for row in pages.mark_shown([{'party': 'A', 'seats': 0}, {'party': 'B'}], ['UP'], limit=1)] == [True, False]
    assert pages.mark_shown([], ['PP']) == []
    # a party with seats is shown even when the model never listed it (a result is a result)
    seated = [{'party': 'PP', 'seats': 137}, {'party': 'TE', 'seats': 1}, {'party': 'PACMA', 'seats': 0}, {'party': 'X'}]
    assert [row['shown'] for row in pages.mark_shown(seated, ['PP'])] == [True, True, False, False]
    assert [row['shown'] for row in pages.mark_shown(seated, None, limit=1)] == [True, False, False, False]
    params = {'bmaps': {'vs': {'Derecha': ['PP', 'Cs'], 'Izquierda': ['PSOE']}, 'blocks': {'Regionalista': ['PNV']}}}
    meta_blocks = {'Derecha': ['PP'], 'Izquierda': ['PSOE', 'UP']}
    names = ['PP', 'PSOE', 'Cs', 'ERC', 'UP', 'MM']
    # el vs de los parámetros cuando tiene los dos bloques, si no el del meta de la elección; el resto, Otros
    assert pages.party_blocks(names, params, meta_blocks) == {
        'PP': 'Derecha', 'PSOE': 'Izquierda', 'Cs': 'Derecha', 'ERC': 'Otros', 'UP': 'Otros', 'MM': 'Otros'}
    assert pages.party_blocks(names, {}, meta_blocks) == {
        'PP': 'Derecha', 'PSOE': 'Izquierda', 'Cs': 'Otros', 'ERC': 'Otros', 'UP': 'Izquierda', 'MM': 'Otros'}
    assert pages.party_blocks(names, {'bmaps': {'vs': {'Derecha': ['PP']}}}, meta_blocks)['UP'] == 'Izquierda'
    assert pages.party_blocks(names, {}, None) == dict.fromkeys(names, 'Otros')
    blocks = pages.party_blocks(names, params, meta_blocks)
    assert pages.event_block_rows(rows, blocks, lambda block: block[0]) == [
        {'name': 'Derecha', 'votes': None, 'pct': 33.19, 'seats': 160, 'color': 'D'},
        {'name': 'Izquierda', 'votes': None, 'pct': 31.44, 'seats': 150, 'color': 'I'},
        {'name': 'Otros', 'votes': None, 'pct': 35.37, 'seats': 7, 'color': 'O'}]
    # sin un lado, Otros no tiene valor
    assert pages.event_block_rows([{'party': 'X', 'pct': None, 'seats': None}, {'party': 'Y', 'pct': 5.0, 'seats': 3}],
                                  {'X': 'Izquierda', 'Y': 'Otros'}, str) == [
        {'name': 'Izquierda', 'votes': None, 'pct': None, 'seats': None, 'color': 'Izquierda'},
        {'name': 'Derecha', 'votes': None, 'pct': None, 'seats': None, 'color': 'Derecha'},
        {'name': 'Otros', 'votes': None, 'pct': None, 'seats': None, 'color': 'Otros'}]
    assert pages.event_block_rows(rows, {}, str) == []


def test_event_params_reads_the_data_file_through_a_cache(fresh_app, tmp_path):
    fresh_app.set('data', FileSystem(os.path.join(ROOT, 'data')))
    webapi.checks._PARAMS.clear()
    params = webapi.event_params('es', '2023-07-23')
    assert params['parties']['event'][:3] == ['PP', 'PSOE', 'VOX'] and 'Cs' in params['bmaps']['blocks']['Derecha']
    assert webapi.event_params('es', '1900-01-01') == {} and webapi.event_params('xx', '2023-07-23') == {}
    # sin fichero, o sin directorio de datos, no hay parámetros
    fresh_app.set('data', FileSystem(str(tmp_path)))
    webapi.checks._PARAMS.clear()
    assert webapi.event_params('es', '2023-07-23') == {}
    fresh_app.set('data', None)
    assert webapi.event_params('es', '2023-07-23') == {}


def test_last_poll_rows_keep_the_closest_poll_of_each_house():
    rows = pages.with_abs([
        {'pollster': 'A', 'days': 3, 'error_blocks': -2.0}, {'pollster': 'B', 'days': 5, 'error_blocks': None},
        {'pollster': 'A', 'days': 9, 'error_blocks': 0.5}, {'pollster': None, 'days': 1, 'error_blocks': 0.1},
        {'pollster': 'C', 'days': 4, 'error_blocks': 1.0}, {'pollster': 'C', 'days': 4, 'error_blocks': 0.2},
    ])
    last = pages.last_poll_rows(rows)
    assert [(row['pollster'], row['days'], row['error_blocks_abs']) for row in last] == [('C', 4, 1.0), ('A', 3, 2.0), ('B', 5, None)]
    assert pages.last_poll_rows([]) == []


def test_ranked_results_go_by_seats_then_vote_with_the_rest_last():
    """Los resultados de una elección pasada van como en Promedios: escaños y luego voto, de mayor a menor (lo que
    falta cuenta como 0); la fila del resto (`REST_PARTY`) va siempre la última."""
    rows = [{'party': 'PP', 'pct': 33.0, 'seats': 137}, {'party': 'PSOE', 'pct': 31.7, 'seats': 121},
            {'party': 'SALF', 'pct': 1.6, 'seats': 0}, {'party': pages.REST_PARTY, 'pct': 2.0, 'seats': 0},
            {'party': 'EHB', 'pct': 1.4, 'seats': 7}, {'party': 'X', 'pct': None, 'seats': None},
            {'party': 'ERC', 'pct': 1.9, 'seats': 7}]
    assert [row['party'] for row in pages.elecciones.ranked_results(rows)] == [
        'PP', 'PSOE', 'ERC', 'EHB', 'SALF', 'X', pages.REST_PARTY]
    assert pages.elecciones.ranked_results([]) == []


def test_cycle_parties_follow_the_results_and_drop_the_parties_no_poll_gives():
    """Las columnas de «Todas las encuestas» de una elección pasada van en el orden de sus resultados (escaños y
    luego voto); detrás, los partidos sin resultado, por su media en los sondeos que los traen, y los que sólo traen
    escaños. Un partido que ningún sondeo trae, ni voto ni escaños, no tiene columna, aunque tenga resultado."""
    results = [{'party': 'PP'}, {'party': 'PSOE'}, {'party': 'VOX'}, {'party': 'FA'}, {'party': 'PACMA'},
               {'party': pages.REST_PARTY}]
    polls = [{'PSOE': 30.0, 'PP': 33.0, 'SUMAR': 1.0, 'UPN': None, 'FA': 9.0, 'VOX': 17.0, 'TE': None, 'AC': 2.0},
             {'PSOE': 29.0, 'PP': 34.0, 'SUMAR': 2.0, 'FA': 8.0, 'VOX': 18.0, 'AC': None, 'seats': {'BNG': [1, 2]}}]
    parties = ['PSOE', 'PP', 'VOX', 'SUMAR', 'UPN', 'TE', 'BNG', 'PACMA', 'AC', 'FA']
    assert pages.elecciones.cycle_parties(parties, results, polls) == ['PP', 'PSOE', 'VOX', 'FA', 'AC', 'SUMAR', 'BNG']
    assert pages.elecciones.cycle_parties([], results, polls) == []
    assert pages.elecciones.cycle_parties(parties, results, []) == []


def test_eleccion_detail_orders_the_polls_table_as_the_results(events_site, monkeypatch):
    """La tabla del ciclo, su desplegable y los datos del navegador siguen el orden de los resultados, no el de la
    parte (el del catálogo: PSOE antes que el PP aunque el PP ganara)."""
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'cycle':
            data = {**data, 'parties': ['VOX', 'PSOE', 'PP']}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    order = [row['party'] for row in context['results_rows'] if row['party'] in ('PP', 'PSOE', 'VOX')]
    assert context['table_parties'] == order and context['initial']['polls']['parties'] == order
    assert order != ['VOX', 'PSOE', 'PP']


def test_eleccion_detail_ranks_parties_and_blocks_as_promedios(events_site, monkeypatch):
    """En «Resultados por partido» y en su vista Bloques, el orden de Promedios: escaños y luego voto."""
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'results':
            # by votes, as `publish` writes them, VOX ahead of a party with more seats
            data = {**data, 'rows': [{'party_id': 1, 'party': 'PP', 'votes': 9, 'pct': 30.0, 'seats': 120},
                                     {'party_id': 3, 'party': 'VOX', 'votes': 8, 'pct': 29.0, 'seats': 100},
                                     {'party_id': 2, 'party': 'PSOE', 'votes': 7, 'pct': 28.0, 'seats': 130}]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert [row['party'] for row in context['results_rows']] == ['PSOE', 'PP', 'VOX']
    assert [row['name'] for row in context['block_result_rows']] == ['Derecha', 'Izquierda', 'Otros']


def test_eleccion_detail_measures_the_last_poll_of_each_house_in_the_final_stretch(events_site, monkeypatch):
    """Las barras, la diana, la tabla del último sondeo y el histograma cuentan sólo los sondeos de entre 6 y 42 días
    antes de votar (`POLL_ERRORS_WINDOW`), como /elecciones y el perfil: el último de cada casa es el último de esa
    ventana, y una casa sin sondeos en ella no sale."""
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls':
            gad3, db40, cis = data['rows']
            data = {**data, 'rows': [dict(gad3, days=3, error_blocks=9.0), dict(gad3, days=20, error_blocks=0.5),
                                     dict(db40, days=43), dict(cis, days=42)]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert [(row['pollster'], row['days']) for row in context['last_rows']] == [('GAD3', 20), ('CIS', 42)]
    assert [row['days'] for row in context['poll_rows']] == [20, 42]
    assert [row['pollster'] for row in context['initial']['last']] == ['GAD3', 'CIS']
    assert len(context['initial']['poll_errors']) == 2
    assert 'Modelo (promedio)' in [row['pollster'] for row in context['last_table_rows']]


def test_eleccion_detail_without_polls_in_the_final_stretch_says_so(events_site, monkeypatch):
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls':
            data = {**data, 'rows': [dict(row, days=60) for row in data['rows']]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body).replace('\n', ' ')
    assert status == 200 and 'id="error-chart"' not in page and 'id="bullseye-chart"' not in page
    assert 'id="poll-histogram-chart"' not in page and 'id="avg-chart"' not in page
    assert page.count('Ninguna encuestadora publicó entre 6 y 42 días antes de votar.') == 5


NOT_ANALYSED = ('Esta elección tuvo menos de 10 sondeos útiles, así que no la usamos para el rating de las '
                'encuestadoras ni para el backtest.')


def test_eleccion_not_analysed_says_it_does_not_count_for_the_rating(api, fresh_app):
    write_event(fresh_app.fs, date='2019-11-10', model=False, featured=False)
    status, _, body = call(api, '/elecciones/es/generales/2019-11')
    page = html(body)
    assert status == 200 and NOT_ANALYSED in page and 'id="model"' not in page and 'La predicción del modelo' not in page


def test_eleccion_meta_without_featured_counts_as_analysed(api, fresh_app, tmp_path):
    """Una elección publicada antes de que la meta llevara `featured` se lee como analizada."""
    write_event(fresh_app.fs, date='2019-11-10', model=False)
    path = tmp_path / bundle.PREFIX / bundle.path_event('es', '2019-11-10', 'meta')
    meta = json.loads(path.read_text())
    del meta['data']['featured']
    path.write_text(json.dumps(meta))
    status, _, body = call(api, '/elecciones/es/generales/2019-11')
    page = html(body)
    assert status == 200 and 'id="model"' not in page and NOT_ANALYSED not in page


def test_eleccion_without_model_shows_a_notice(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2019-11')
    page = html(body)
    assert status == 200 and 'id="model"' not in page and 'Sin backtest' not in page  # sin backtest no hay tarjeta (Luis, 2026-10-24)
    assert page.count('/api/v1/events/es/2019-11-10/') == 5 + 2  # con los distritos, sin el modelo por provincia
    assert 'id="series"' not in page and 'id="model-horizon"' not in page and 'tr class="fixed"' not in page


@pytest.mark.parametrize('query, status, text', [('scope=es&date=2023-13-01', 400, 'Fecha no válida.'),
                                                 ('scope=es&date=2020-01-01', 404, 'Elección no publicada.')])
def test_eleccion_errors(events_site, query, status, text):
    st, headers, body = call(events_site, '/elecciones', query=query)
    assert st == status and text in html(body) and headers['cache-control'] == 'no-store'


def test_published_events_and_horizon_tables(events_site):
    events = pages.published_events('es')
    assert [event['date'] for event in events] == ['2023-07-23', '2019-11-10']
    assert events[0]['name'] == 'Generales 2023' and events[0]['has_model'] and not events[1]['has_model']
    assert set(events[0]) == {'date', 'name', 'n_polls', 'n_pollsters', 'error_avg', 'error_blocks', 'error_blocks_abs',
                              'bias_blocks', 'bias', 'has_model', 'featured'}
    assert events[0]['featured'] is True and events[1]['featured'] is True
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    tables = context['horizon_tables']
    assert [table['horizon'] for table in tables] == [6, 30]
    pp = tables[0]['rows'][0]
    assert pp == {'name': 'PP', 'official': 33.05, 'model': 32.41, 'error': round(32.41 - 33.05, 2), 'official_seats': 137, 'model_seats': 140,
                  'seats_lo': 130.07, 'seats_hi': 149.07, 'p_seats': None, 'p_first': None, 'p_majority': None}
    assert set(tables[0]['blocks'][0]) == {'block', 'official', 'model', 'error', 'official_seats', 'model_seats',
                                           'p_majority', 'majority', 'seats_lo', 'seats_hi'}
    assert (tables[0]['blocks'][0]['seats_lo'], tables[0]['blocks'][0]['seats_hi']) == (160, 182)
    # las medidas del modelo, con el margen de la elección (Derecha − Izquierda): PP+VOX frente a PSOE
    assert set(tables[0]) >= {'error_avg', 'error_blocks'} and tables[0]['error_avg'] is not None
    assert pages.event_part('es', '2020-01-01', 'meta') is None
    with pytest.raises(HttpError) as missing:
        pages.resolve_event('es', '2020-01-01')
    assert missing.value.status == 404 and str(missing.value.message) == 'event not published'
    with pytest.raises(HttpError) as invalid:
        pages.resolve_event('es', '2023-13-01')
    assert invalid.value.status == 400 and str(invalid.value.message) == 'invalid date'


def test_horizon_tables_flag_the_horizons_whose_seats_are_not_valid():
    model = {'horizons': [6, 30],
             'shares': [{'horizon': h, 'party': 'PP', 'main': True, 'official': 33.0, 'model': 32.0} for h in (6, 30)],
             'seats': [{'horizon': h, 'party': 'PP', 'main': True, 'official': 137, 'model': 140, 'seats_valid': h == 6}
                       for h in (6, 30)],
             'blocks': [{'horizon': h, 'block': 'Derecha', 'official_seats': 169, 'model_seats': 171,
                         'p_majority': 0.4, 'majority': False, 'seats_valid': h == 6} for h in (6, 30)]}
    tables = pages.horizon_tables(model)
    assert [(table['horizon'], table['seats_valid']) for table in tables] == [(6, True), (30, False)]
    assert tables[1]['rows'][0]['error'] == -1.0  # el voto sigue ahí aunque los escaños no valgan


def test_model_last_takes_the_shortest_horizon_and_the_horizon_run_seats():
    model = {'horizons': [30, 6],
             'shares': [{'horizon': h, 'party': p, 'main': p != 'Cs', 'official': 33.0, 'model': m}
                        for h in (6, 30) for p, m in (('PP', 32.4 if h == 6 else 31.0), ('Cs', 1.2))],
             'seats': [{'horizon': h, 'party': 'PP', 'main': True, 'official': 137, 'model': 140, 'model_h': 142 if h == 6 else None,
                        'seats_valid': True} for h in (6, 30)],
             'blocks': []}
    assert pages.model_last(model, '2023-07-23') == {'horizon': 6, 'date': '2023-07-17', 'pct': {'PP': 32.4, 'Cs': 1.2},
                                                     'seats': {'PP': 142}, 'seats_valid': True}
    nowcast = {**model, 'horizons': [30]}
    assert pages.model_last(nowcast, '2023-07-23')['seats'] == {'PP': 140} and pages.model_last(nowcast, '2023-07-23')['horizon'] == 30
    assert pages.model_last({'horizons': [], 'shares': [], 'seats': [], 'blocks': []}, '2023-07-23') is None


def test_fixed_rows_of_the_polls_table_footer():
    last = {'horizon': 6, 'date': '2023-07-17', 'pct': {'PP': 32.4, 'PSOE': 31.0}, 'seats': {'PP': 140}, 'seats_valid': True}
    results = [{'party': 'PP', 'pct': 33.06, 'seats': 160}, {'party': 'PSOE', 'pct': 31.44, 'seats': 150}]
    colors = {'PP': '#1d84ce', 'PSOE': '#e4001c'}
    rows = pages.fixed_rows(last, results, ['PP', 'PSOE', 'VOX'], colors, '2023-07-23')
    assert [(row['label'], row['small']) for row in rows] == [('Promedio de sondeos', 'modelo · a 6 días'), ('Resultado', '23 jul 2023')]
    assert rows[0]['title'] == 'Congelado el 17 jul 2023: sólo los sondeos publicados hasta entonces' and rows[1]['title'] is None
    assert [cell['value'] for cell in rows[0]['cells']] == ['32,4', '31,0', '–'] and [cell['leader'] for cell in rows[0]['cells']] == [True, False, False]
    assert [cell['value'] for cell in rows[1]['cells']] == ['33,1', '31,4', '–'] and rows[1]['cells'][2]['color'] == pages.OTHERS_COLOR
    assert pages.fixed_rows(None, results, ['PP'], colors, '2023-07-23') == []


def test_party_blocks_use_the_vs_of_the_election_and_send_the_rest_to_otros():
    params = {'bmaps': {'vs': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE', 'SUMAR']}}}
    assert pages.party_blocks(['PP', 'PSOE', 'PNV', 'UPN'], params, None) == {
        'PP': 'Derecha', 'PSOE': 'Izquierda', 'PNV': 'Otros', 'UPN': 'Otros'}
    assert pages.party_blocks(['PP', 'ERC'], {}, {'Derecha': ['PP'], 'Izquierda': ['PSOE']}) == {'PP': 'Derecha', 'ERC': 'Otros'}


def test_event_block_rows_make_otros_the_rest_of_the_vote_and_the_chamber():
    rows = [{'party': 'PP', 'votes': 330, 'pct': 33.0, 'seats': 137}, {'party': 'PSOE', 'votes': 317, 'pct': 31.7, 'seats': 121},
            {'party': 'VOX', 'votes': 124, 'pct': 12.4, 'seats': 33}, {'party': 'PNV', 'votes': 11, 'pct': 1.1, 'seats': 5},
            {'party': 'X', 'votes': 3, 'pct': 0.3, 'seats': None}]
    blocks = {'PP': 'Derecha', 'VOX': 'Derecha', 'PSOE': 'Izquierda', 'PNV': 'Otros', 'X': 'Otros'}
    out = pages.event_block_rows(rows, blocks, lambda b: '#000')
    assert [r['name'] for r in out] == ['Derecha', 'Izquierda', 'Otros']  # como Promedios: escaños y luego voto
    assert out[1]['seats'] == 121 and out[0]['seats'] == 170
    assert out[2]['pct'] == round(100 - 31.7 - 45.4, 2) and out[2]['seats'] == 296 - 121 - 170
    # los votos, como los escaños: los bloques suman los de sus partidos y Otros es el resto de las candidaturas
    assert [r['votes'] for r in out] == [454, 317, 14]


def test_curve_block_colors_follow_the_page_then_the_first_party():
    """Los bloques de la curva van del color que ya usa la página para el bloque (hemiciclo, resultados por bloque) y,
    si la página no lo tiene, del color de su primer partido: así las tres vistas Bloques cuadran."""
    catalog = pages.Catalog({'PP': {'fullname': 'PP', 'color': '#1d84ce', 'block': 'Derecha'},
                             'ERC': {'fullname': 'ERC', 'color': '#ffb232', 'block': 'Separatista'}})
    blocks_map = {'Derecha': ['PP', 'VOX'], 'Separatista': ['ERC']}
    colors = pages.curve_block_colors(blocks_map, {'Derecha': '#000080', 'Izquierda': '#e4001c'}, catalog)
    assert colors == {'Derecha': '#000080', 'Separatista': '#ffb232'}
    assert pages.curve_block_colors({}, {'Derecha': '#000080'}, catalog) == {}
    # an empty Otros (the browser computes it) has no first party to ask: grey
    assert pages.curve_block_colors({'Derecha': ['PP'], 'Otros': []}, {}, catalog) == {
        'Derecha': '#1d84ce', 'Otros': pages.OTHERS_COLOR}


def test_horizon_tables_merge_vote_and_seats_and_prefer_the_horizon_run():
    model = {'horizons': [6],
             'shares': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 33.05, 'model': 32.41},
                        {'horizon': 6, 'party': 'Cs', 'main': False, 'official': 1.0, 'model': 1.5}],
             'seats': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 137, 'model': 140, 'model_h': 142, 'seats_valid': True}],
             'blocks': [{'horizon': 6, 'block': 'Derecha', 'official_seats': 169, 'model_seats': 171, 'model_seats_h': 173,
                         'p_majority': 0.4, 'p_majority_h': 0.45, 'majority': False, 'seats_valid': True}]}
    [table] = pages.horizon_tables(model)
    assert table['rows'] == [{'name': 'PP', 'official': 33.05, 'model': 32.41, 'error': round(32.41 - 33.05, 2), 'official_seats': 137, 'model_seats': 142,
                              'seats_lo': None, 'seats_hi': None, 'p_seats': None, 'p_first': None, 'p_majority': None}]
    assert table['blocks'] == [{'block': 'Derecha', 'official': None, 'model': None, 'error': None, 'official_seats': 169,
                                'model_seats': 173, 'p_majority': 0.45, 'majority': False, 'seats_lo': None, 'seats_hi': None}]  # sin `parties`, sin voto
    model['seats'][0]['model_h'] = None
    del model['blocks'][0]['model_seats_h'], model['blocks'][0]['p_majority_h']
    [table] = pages.horizon_tables(model)
    assert table['rows'][0]['model_seats'] == 140 and table['blocks'][0]['model_seats'] == 171 and table['blocks'][0]['p_majority'] == 0.4


def test_horizon_tables_carry_the_95_range_of_the_seats_and_prefer_the_horizon_run():
    """La horquilla de escaños (`seats_lo`, `seats_hi`) de partidos y bloques es la del 95 % de la ejecución a
    horizonte (`lo95_h`/`hi95_h`) si la fila la trae; si no, la del nowcast; y nula en una parte publicada sin ella
    (los bloques de un backtest anterior al 2026-10-24)."""
    model = {'horizons': [6],
             'shares': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 33.05, 'model': 32.41}],
             'seats': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 137, 'model': 140, 'lo95': 130.07, 'hi95': 149.07,
                        'model_h': 142, 'lo95_h': 128.5, 'hi95_h': 155.0, 'seats_valid': True}],
             'blocks': [{'horizon': 6, 'block': 'Derecha', 'parties': 'PP', 'official_seats': 169, 'model_seats': 171,
                         'lo95': 160, 'hi95': 182, 'model_seats_h': 173, 'lo95_h': 158, 'hi95_h': 186,
                         'p_majority': 0.4, 'majority': False, 'seats_valid': True}]}
    [table] = pages.horizon_tables(model)
    assert (table['rows'][0]['seats_lo'], table['rows'][0]['seats_hi']) == (128.5, 155.0)
    assert (table['blocks'][0]['seats_lo'], table['blocks'][0]['seats_hi']) == (158, 186)
    for row in (model['seats'][0], model['blocks'][0]):
        del row['lo95_h'], row['hi95_h']
    [table] = pages.horizon_tables(model)
    assert (table['rows'][0]['seats_lo'], table['rows'][0]['seats_hi']) == (130.07, 149.07)
    assert (table['blocks'][0]['seats_lo'], table['blocks'][0]['seats_hi']) == (160, 182)
    del model['blocks'][0]['lo95'], model['blocks'][0]['hi95']
    [table] = pages.horizon_tables(model)
    assert (table['blocks'][0]['seats_lo'], table['blocks'][0]['seats_hi']) == (None, None)


def test_horizon_tables_sum_the_vote_of_each_block_and_score_the_model():
    """El voto de cada bloque es la suma de sus partidos con cifra (`parties` del backtest), como sus escaños: un
    nombre sin fila (fundido en otra candidatura, o que no se presentó) no cuenta. La tabla lleva las medidas de las
    encuestadoras para el modelo: error medio (partidos principales, sin signo, cada uno pesado por su voto en el
    resultado, como `Computer` mide a las encuestadoras; Luis, 2026-12-01) y sesgo bloques (margen del primer bloque
    menos el del segundo, modelo menos resultado)."""
    shares = [('PP', True, 33.0, 32.0), ('VOX', True, 12.0, 13.0), ('PSOE', True, 31.0, 29.0), ('Cs', False, 1.0, 1.5)]
    model = {'horizons': [6],
             'shares': [{'horizon': 6, 'party': p, 'main': m, 'official': o, 'model': v} for p, m, o, v in shares],
             'seats': [],
             'blocks': [{'horizon': 6, 'block': 'Derecha', 'parties': 'PP+VOX', 'official_seats': 169, 'model_seats': 171,
                         'p_majority': 0.4, 'majority': False, 'seats_valid': True},
                        {'horizon': 6, 'block': 'Izquierda', 'parties': 'PSOE+UP', 'official_seats': 121, 'model_seats': 118,
                         'p_majority': 0.0, 'majority': False, 'seats_valid': True}]}
    [table] = pages.horizon_tables(model, ['Derecha', 'Izquierda'])
    derecha, izquierda = table['blocks']
    assert (derecha['official'], derecha['model'], derecha['error']) == (45.0, 45.0, 0.0)
    assert (izquierda['official'], izquierda['model'], izquierda['error']) == (31.0, 29.0, -2.0)  # UP no tiene fila: suma el PSOE
    assert table['error_avg'] == round((1 * 33 + 1 * 12 + 2 * 31) / (33 + 12 + 31), 2) == 1.41  # no la media simple, 1,33
    # un partido sin resultado o sin cifra del modelo no cuenta, ni en la distancia ni en el peso
    model['shares'][1]['model'] = None
    assert pages.horizon_tables(model)[0]['error_avg'] == round((1 * 33 + 2 * 31) / (33 + 31), 2)
    model['shares'][1]['model'] = 13.0
    assert table['error_blocks'] == round((45.0 - 29.0) - (45.0 - 31.0), 2)  # +2: el modelo dio 2 puntos más de margen a la derecha
    model['blocks'][1]['parties'] = 'PSOE'
    assert pages.horizon_tables(model, ['Derecha', 'Izquierda'])[0]['error_blocks'] == 2.0  # igual sin el nombre de más
    [table] = pages.horizon_tables(model, ['Izquierda', 'Derecha'])
    assert table['error_blocks'] == -2.0  # el signo sigue el orden del margen de la elección
    assert pages.horizon_tables(model)[0]['error_blocks'] is None  # sin margen, sin sesgo


def test_horizon_tables_block_vote_counts_the_parties_with_a_figure_on_each_side():
    """El voto de un bloque suma, en cada lado, los partidos que tienen cifra: el resultado, los del escrutinio; el
    modelo, los que simuló (uno sin sondeos a ese horizonte no tiene `model` y no suma, como en los escaños del
    bloque). El lado en el que ningún partido tiene cifra queda vacío, y sin los dos lados no hay error ni sesgo."""
    shares = [('PP', 33.0, 32.0), ('VOX', 12.0, None), ('PSOE', 31.0, 29.0), ('FA', 7.0, 6.5), ('SALF', 2.0, None)]
    blocks = [('Derecha', 'PP+VOX+Cs'), ('Izquierda', 'PSOE+SUMAR+FA+FV'), ('Nueva', 'SALF'), ('Ausente', 'IU+MP'),
              ('Vacío', None)]
    model = {'horizons': [60],
             'shares': [{'horizon': 60, 'party': p, 'main': True, 'official': o, 'model': v} for p, o, v in shares],
             'seats': [],
             'blocks': [{'horizon': 60, 'block': block, 'parties': parties, 'official_seats': 0, 'model_seats': 0,
                         'p_majority': 0.0, 'majority': False, 'seats_valid': True} for block, parties in blocks]}
    [table] = pages.horizon_tables(model, ['Derecha', 'Izquierda'])
    rows = {row['block']: (row['official'], row['model'], row['error']) for row in table['blocks']}
    assert rows['Derecha'] == (45.0, 32.0, -13.0)  # VOX tiene resultado y el modelo no lo vio: no suma en su lado
    assert rows['Izquierda'] == (38.0, 35.5, -2.5)  # SUMAR y FV van dentro de FA: sin fila
    assert rows['Nueva'] == (2.0, None, None)  # el modelo no tenía a ninguno de sus partidos
    assert rows['Ausente'] == (None, None, None) and rows['Vacío'] == (None, None, None)
    assert table['error_blocks'] == round(-13.0 - -2.5, 2)
    [table] = pages.horizon_tables(model, ['Nueva', 'Izquierda'])
    assert table['error_blocks'] is None  # un bloque sin error deja el sesgo vacío


def test_eleccion_detail_scores_the_model_like_the_pollsters(events_site):
    """«Lo que dijo el modelo»: su error medio y su sesgo bloques en cada horizonte, la tabla de bloques con los
    campos de la de partidos más la probabilidad de mayoría, y una fila «Modelo (promedio)» en la tabla de las
    encuestadoras, con el horizonte más corto (2026-10-21)."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    model = page[page.index('id="model"'):page.index('id="last-errors"')]
    assert re.search(r'<p class="muted model-score">Error medio: [0-9,]+ · Sesgo bloques: -?[0-9,]+</p>', model)
    blocks = re.search(r'<table id="model-blocks-6">(.*?)</table>', model, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', blocks) == ['Bloque', 'Resultado (%)', 'Promedio (%)', 'Error',
                                                                  'Escaños reales', 'Escaños modelo', 'Rango modelo 95%', 'P(mayoría)']
    table = re.search(r'<table id="last-table">(.*?)</table>', page, re.S).group(1)
    row = re.search(r'<tr class="model-row">(.*?)</tr>', table, re.S).group(1)
    assert '<a href="/metodo/promedio">Modelo (promedio)</a>' in row and '<td>6</td>' in row and '<td class="na">—</td>' in row
    assert table.count('<tr class="model-row">') == 1
    # y en la diana, resaltado: el punto del modelo va aparte de los de las encuestadoras
    data = initial(call(events_site, '/elecciones/es/generales/2023-07')[2])
    point = data['model_point']
    assert point['pollster'] == 'Modelo (promedio)' and point['days'] == 6 and set(data['blocks']) <= set(point)
    assert all(row['pollster'] != 'Modelo (promedio)' for row in data['last'])
    assert 'El punto naranja, por encima de los demás, es el modelo' in page


def test_eleccion_detail_replaces_the_seats_of_an_invalid_horizon_by_a_notice(events_site, monkeypatch):
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'model':
            data = {**data, 'seats': [dict(row, seats_valid=row['horizon'] != 30) for row in data['seats']]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and page.count('Escaños no proyectables en esta elección') == 1
    assert 'id="model-table-30"' in page and 'id="model-table-6"' in page and 'id="model-shares-6"' not in page
    # la tabla de bloques sigue (el voto vale) con los escaños en raya, como la de partidos
    assert 'id="model-blocks-6"' in page and 'id="model-blocks-30"' in page
    thirty = page[page.index('<table id="model-table-30">'):page.index('</table>', page.index('<table id="model-blocks-30">'))]
    # 3 partidos, 2 bloques; la celda del rango de cada fila lleva además la clase `l` de su columna
    assert 'class="rng"' not in thirty and thirty.count('<td class="na">—</td>') == 3 * 4 + 2 * 3  # sin P(escaño)
    assert thirty.count('<td class="na l">—</td>') == 3 + 2


def test_eleccion_detail_shows_a_dash_for_a_block_range_the_part_does_not_carry(events_site, monkeypatch):
    """Una elección publicada con un backtest anterior al 2026-10-24 no trae la horquilla de los bloques: la celda
    va en raya y la de los partidos sigue."""
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'model':
            data = {**data, 'blocks': [{key: value for key, value in row.items() if key not in ('lo95', 'hi95')}
                                       for row in data['blocks']]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    blocks = re.search(r'<table id="model-blocks-6">(.*?)</table>', page, re.S).group(1)
    table = re.search(r'<table id="model-table-6">(.*?)</table>', page, re.S).group(1)
    assert 'class="rng"' not in blocks and blocks.count('<td class="l">–</td>') == 2 and table.count('<span class="rng">') == 3


def test_eleccion_detail_orders_houses_by_the_absolute_block_error_of_their_last_poll(events_site, monkeypatch):
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls':
            rows = [dict(row, error_blocks=error) for row, error in zip(data['rows'], (-3.0, 1.0, 2.0))]
            data = {**data, 'rows': rows}
        if name == 'meta':
            data = {**data, 'summary': {**data['summary'], 'error_blocks': -2.5, 'error_blocks_abs': 3.1}}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    names = [row['pollster'] for row in real('es', '2023-07-23', 'polls')['rows']]
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    table = re.search(r'<table id="last-table">(.*?)</table>', page, re.S).group(1)
    assert status == 200 and '-3,00' in table  # el sesgo bloques de la tabla va con signo (2026-10-17), con dos decimales
    # las cajas de los sondeos, encima del promedio y con dos decimales (Luis, 2026-12-02)
    # el error de bloques es el publicado (la media sin signo), no el valor absoluto del sesgo (Luis, 2026-12-02)
    assert '<div class="l">Error de bloques</div><div class="v">3,10<small></small></div>' in page
    assert '<div class="l">Sesgo bloques</div><div class="v">-2,50<small></small></div>' in page
    shown = [re.sub(r'<.*?>', '', cell) for cell in re.findall(r'<tr>\s*<td>(.*?)</td>', table, re.S)]
    assert shown == [names[1], names[2], names[0]]
    data = initial(body)
    assert [row['error_blocks_abs'] for row in data['last']] == [1.0, 2.0, 3.0]
    assert [row['error_blocks'] for row in data['last']] == [1.0, 2.0, -3.0]


def test_last_rows_without_error_go_last_and_have_no_absolute_value(events_site, monkeypatch):
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls':
            errors = (None, -2.0, 1.0)
            data = {**data, 'rows': [dict(row, error_blocks=error) for row, error in zip(data['rows'], errors)]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    context = pages.eleccion_context(pages.parse_state({'scope': 'es'}), '2023-07-23')
    assert [row['error_blocks_abs'] for row in context['last_rows']] == [1.0, 2.0, None]
    assert all('error_blocks_abs' in row for row in context['poll_rows'])


def test_last_row_without_id_is_plain_text(events_site, monkeypatch):
    real = pages.elecciones.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls':
            data = {**data, 'rows': [dict(row, pollster_id=None) for row in data['rows']]}
        return data

    monkeypatch.setattr(pages.elecciones, 'event_part', part)
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    table = re.search(r'<table id="last-table">(.*?)</table>', html(body), re.S).group(1)
    houses = re.sub(r'<tr class="model-row">.*?</tr>', '', table, flags=re.S)  # la fila del modelo enlaza al método
    assert status == 200 and 'GAD3' in houses and '<a ' not in houses


def test_eleccion_without_meta_is_a_404(events_site, fresh_app, monkeypatch):
    real = pages.elecciones.event_part
    monkeypatch.setattr(pages.elecciones, 'event_part',
                        lambda scope, date, name: None if name == 'meta' and date == '2023-07-23' else real(scope, date, name))
    st, headers, body = call(events_site, '/elecciones/es/generales/2023-07')
    assert st == 404 and 'Elección no publicada.' in html(body) and headers['cache-control'] == 'no-store'


@pytest.fixture
def backtest_site(api, fresh_app):
    """Páginas con el backtest de `es` publicado."""
    write_backtest(fresh_app.fs)
    return api


def test_backtest_renders_the_backtest_tables_and_initial(backtest_site):
    status, _, body = call(backtest_site, '/metodo/backtest', query='scope=es')
    page = html(body)
    # los cinco CSV de siempre y el del PIT, en Descargas y en la tarjeta «Fiabilidad»
    assert status == 200 and '1,69' in page and page.count('/api/v1/backtest/es/') == 7
    assert 'id="mae-chart"' in page and 'id="coverage-chart"' in page and 'aria-label=' in page
    data = initial(body)
    assert data['horizons'] == [6, 30] and data['mae']['model'][0] == 1.69 and data['coverage']['95'][0] == 0.957
    assert data['mae']['last_poll'][0] == 1.74 and '5,77' in page
    assert data['seats'] == {'mae': [4.88, 5.25]}  # una sola serie: el titular es el mismo en los dos modos
    assert 'Error de escaños (modo Elección)' not in page and 'Brier de mayoría (modo Elección)' in page
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    rows = [re.findall(r'<td>(.*?)</td>', row) for row in re.findall(r'<tr>(.*?)</tr>', blocks, re.S) if '<td>' in row]
    invalid = [row for row in rows if row[0].startswith('10 ') and row[1] == '30']  # 2019-11-10 x 30
    assert len(invalid) == 2 and len(rows) == 8
    assert all(row[4:7] == ['—', '—', '—'] and row[7] == 'no' for row in invalid)
    assert all(row[7] == 'sí' for row in rows if row not in invalid)


def test_model_record_compares_the_model_with_the_final_stretch_only(history_site, monkeypatch):
    """«Frente a las encuestadoras» cuenta, como la tabla del último sondeo de cada elección, el último sondeo de cada
    casa entre 6 y 42 días antes de votar: una casa sin sondeos en esa ventana no entra (Luis, 2026-12-01)."""
    real = pages.backtest.event_part

    def part(scope, date, name):
        data = real(scope, date, name)
        if name == 'polls' and data:
            data = {**data, 'rows': [dict(row, days=60) if row['pollster'] == 'CIS' else row for row in data['rows']]}
        return data

    monkeypatch.setattr(pages.backtest, 'event_part', part)
    [row] = pages.model_record()['rows']
    assert row['n_pollsters'] == 2


def test_backtest_model_bullseye_has_no_consensus_chart(history_site):
    """La diana del modelo comparte `_bullseye.html` con el perfil, sin el gráfico «frente a las demás casas»."""
    page = html(call(history_site, '/metodo/backtest', query='scope=es')[2])
    assert 'class="chart big" id="bullseye-chart"' in page and 'consensus-chart' not in page and 'grid2' not in page[page.index('id="bullseye-chart"') - 300:page.index('id="bullseye-chart"')]


def test_model_record_scores_the_model_in_every_election_with_a_backtest(history_site):
    """El modelo como una encuestadora: en cada elección con backtest, su estimación al horizonte más corto, medida
    con las definiciones de las encuestadoras y frente a sus últimos sondeos; la de 2019 no tiene backtest."""
    record = pages.model_record()
    [row] = record['rows']
    assert row['scope'] == 'es' and row['event_date'] == '2023-07-23' and row['days'] == 6 and row['year'] == 2023
    assert row['label'] == 'Generales 2023' and row['name'] == row['label']
    assert row['error_avg'] is not None and set(record['blocks']) <= set(row)
    assert 0.0 <= row['better_than'] <= 1.0 and row['n_pollsters'] == 3
    assert {r['party'] for r in row['parties']} >= {'PP'}
    kpis = {kpi['label']: kpi for kpi in record['kpis']}
    assert list(kpis) == ['Elecciones', 'Error medio', 'Error de bloques', 'Frente a las encuestadoras']
    assert kpis['Elecciones']['value'] == '1' and kpis['Frente a las encuestadoras']['unit'] == '%'


def test_backtest_page_starts_with_the_model_as_a_pollster(history_site):
    """/metodo/backtest abre con el modelo medido como una encuestadora: KPIs, camino (Evento, Error medio, Sesgo
    bloques), diana con filtros y su tabla (Evento y los bloques, la izquierda primero) y su último estimado por
    partido frente al resultado; después, las tarjetas por ámbito de siempre (2026-10-21)."""
    status, _, body = call(history_site, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200
    order = [page.index('id="{}"'.format(card)) for card in ('model-profile', 'model-path', 'bullseye', 'model-last')]
    assert order == sorted(order) and order[-1] < page.index('id="scope-filter"')
    assert re.findall(r'<div class="kpi"><div class="l">([^<]+)</div>', page)[:4] == [
        'Elecciones', 'Error medio', 'Error de bloques', 'Frente a las encuestadoras']
    path = re.search(r'<table id="model-path-table">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', path) == ['Evento', 'Error medio', 'Sesgo bloques']
    assert '<td>Generales 2023</td>' in path
    table = re.search(r'<table id="bullseye-table" data-fixed="1">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col">([^<]*)</th>', table) == ['Evento', 'Izquierda', 'Derecha']
    assert '<form id="bullseye-filter" class="series-controls filters-bar" hidden>' in page
    last = re.search(r'<table id="model-last-table">(.*?)</table>', page, re.S).group(1)
    assert 'PP' in last and '<td>Generales 2023</td>' in last
    data = initial(body)
    assert [row['event_date'] for row in data['bullseye']] == ['2023-07-23'] and data['bullseye_blocks'] == ['Derecha', 'Izquierda']
    assert [s['code'] for s in data['bullseye_scopes']] == ['es']


def test_backtest_page_without_model_elections_has_no_model_cards(api):
    page = html(call(api, '/metodo/backtest', query='scope=es')[2])
    assert 'id="model-profile"' not in page and 'id="bullseye"' not in page


def test_backtest_tolerates_a_backtest_without_run_json(api, fresh_app):
    write_backtest(fresh_app.fs, meta={'params': {}, 'commit': None, 'run_at': None})
    status, _, body = call(api, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200 and 'id="params"' in page and 'Simulaciones</dt><dd>—</dd>' in page
    assert 'Versión</dt><dd>—</dd>' in page and 'Ejecutado</dt><dd>—</dd>' in page


def test_backtest_without_backtest_shows_a_notice(api):
    status, _, body = call(api, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200 and 'Backtest no publicado todavía' in page and 'initial-data' not in page
    assert '/dist/js/pages/metodo.js' in page and '<title>Cuánto acierta el modelo · Demoscopio</title>' in page
    assert 'action="/metodo/backtest"' in page and 'aria-current="page">Método</a>' in page


FIABILIDAD_LEAD = ('Si las bandas dicen la verdad, el resultado cae en cada décima de la banda una de cada '
                   'diez veces; las barras muestran cuántas veces cayó en cada una.')


def test_reliability_context_pools_the_calibration_of_every_scope(api, fresh_app):
    """El PIT de todos los ámbitos con backtest, por población (generales = `es`, autonómicas = el resto,
    provincias = las celdas `prov_*`), en modo Elección salvo las provincias (sólo el nowcast, a 6-14 días), y la
    fiabilidad de las mayorías; un ámbito sin la parte no cuenta."""
    write_backtest(fresh_app.fs)
    write_backtest(fresh_app.fs, scope='es-md')
    reliability = pages.backtest.reliability_context(['es', 'es-md', 'es-an'])
    assert reliability['mode'] == 'h' and list(reliability['pit']) == ['generales', 'autonomicas', 'provincias']
    assert list(reliability['pit']['generales']) == ['6-14', '30-60']
    assert list(reliability['pit']['provincias']) == ['6-14']
    for population, groups in reliability['pit'].items():
        for group, observed in groups.items():
            assert len(observed) == 10 and abs(sum(observed) - 1) < 1e-3, (population, group)  # a 4 decimales
    # 6 días, modo Elección, partidos principales (CUP fuera): PP y PSOE 0,14 y 0,49 en 2019, 0,93 y 0,24 en 2023; VOX
    # 0,85 y 0,38: un tercio de cada elección en las décimas 1, 2, 3, 4, 8 y 9 (cada elección pesa lo mismo)
    sixth = 1 / 6
    expected = [0, sixth, sixth, sixth, sixth, 0, 0, 0, sixth, sixth]
    assert reliability['pit']['generales']['6-14'] == pytest.approx(expected, abs=1e-4)
    # las provincias de los dos ámbitos: cada elección es su ámbito y su fecha
    assert reliability['n_events'] == {'generales': 2, 'autonomicas': 2, 'provincias': 4}
    majority = reliability['majority']
    assert majority and all(set(row) == {'p_mean', 'observed', 'n'} and row['n'] > 0 for row in majority)
    assert sum(row['n'] for row in majority) == 10  # 2 ámbitos x 5 bloques con escaños válidos y probabilidad
    assert pages.backtest.reliability_context(['es-an']) is None


def counted_backtest_parts(monkeypatch):
    """Sustituye `backtest_part` de la página por uno que apunta cada lectura `(ámbito, parte)` de `calibration` y
    `blocks` en la lista que devuelve."""
    reads, real = [], pages.backtest.backtest_part

    def counted(scope, name):
        if name in ('calibration', 'blocks'):
            reads.append((scope, name))
        return real(scope, name)

    monkeypatch.setattr(pages.backtest, 'backtest_part', counted)
    return reads


def test_reliability_context_reads_each_part_once_per_ttl_and_blocks_only_with_calibration(api, fresh_app, monkeypatch):
    """Un ámbito sin `calibration` (un backtest anterior al PIT) se lee una vez: no se le piden los bloques, y en el
    segundo pintado, dentro del TTL, no se vuelve a leer nada (la lectura que falla no la guarda la caché de bytes, sí
    la del resumen)."""
    write_backtest(fresh_app.fs)
    write_backtest(fresh_app.fs, scope='es-md')
    bundle.BundleWriter(fresh_app.fs).remove(bundle.path_backtest('es-md', 'calibration'))
    reads = counted_backtest_parts(monkeypatch)
    first = pages.backtest.reliability_context(['es', 'es-md'])
    assert sorted(reads) == [('es', 'blocks'), ('es', 'calibration'), ('es-md', 'calibration')]
    assert first['scopes'] == ['es']
    reads.clear()
    assert pages.backtest.reliability_context(['es', 'es-md']) is first and reads == []


def test_backtest_page_reads_the_reliability_only_of_scopes_with_a_backtest_and_once_per_ttl(api, fresh_app,
                                                                                             monkeypatch):
    """La tarjeta sólo lee los ámbitos con backtest publicado (no los dieciocho del catálogo) y, dentro del TTL, el
    segundo pintado de la página no vuelve a leer `calibration` ni `blocks`."""
    write_backtest(fresh_app.fs)
    write_backtest(fresh_app.fs, scope='es-md')
    bundle.BundleWriter(fresh_app.fs).remove(bundle.path_backtest('es-md', 'calibration'))
    reads = counted_backtest_parts(monkeypatch)
    assert call(api, '/metodo/backtest', query='scope=es')[0] == 200
    assert {scope for scope, _ in reads} == {'es', 'es-md'} and ('es-md', 'blocks') not in reads
    reads.clear()
    # sólo queda la tabla de bloques del propio ámbito (sus bytes, en la caché del TTL); nada de la tarjeta
    assert call(api, '/metodo/backtest', query='scope=es')[0] == 200 and reads == [('es', 'blocks')]


def test_backtest_page_shows_the_reliability_card_after_the_coverage(backtest_site):
    status, _, body = call(backtest_site, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200 and 'id="fiabilidad"' in page and 'Fiabilidad de las bandas' in page
    assert page.index('id="coverage"') < page.index('id="fiabilidad"') < page.index('id="seats"')
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert FIABILIDAD_LEAD in text
    assert 'id="pit-generales-chart"' in page and 'id="pit-provincias-chart"' in page
    assert 'id="pit-autonomicas-chart"' not in page and 'id="majority-reliability-chart"' in page
    card = text[text.index('Fiabilidad de las bandas'):text.index('Escaños y mayorías')]
    assert 'demasiado estrechas' in card and 'demasiado anchas' in card and 'reparto territorial' in card
    assert 'No mide si el centro acierta, sólo si la anchura de la banda es la que debe' in card
    assert '/api/v1/backtest/es/calibration?format=csv' in page
    data = initial(body)['reliability']
    assert data['mode'] == 'h' and set(data['pit']) == {'generales', 'provincias'} and data['majority']
    assert_public_wording(page, '/metodo/backtest')


def test_backtest_page_without_the_calibration_part_has_no_reliability_card(api, fresh_app):
    """Un paquete anterior al PIT (sin la parte `calibration`) se pinta sin la tarjeta, sin error."""
    write_backtest(fresh_app.fs)
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.remove(bundle.path_backtest('es', 'calibration'))
    writer.remove(bundle.path_backtest_csv('es', 'calibration'))
    status, _, body = call(api, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200 and 'id="fiabilidad"' not in page and 'id="coverage"' in page
    assert 'reliability' not in initial(body) and '/api/v1/backtest/es/calibration' not in page


def test_backtest_rows_are_ordered_and_projected():
    rows = pages.project(fixture_data('backtest-metrics')['rows'], pages.backtest.CASE_COLUMNS)
    ordered = pages.backtest.case_rows(rows)
    assert [(r['event_date'], r['horizon']) for r in ordered] == [
        ('2023-07-23', 6), ('2023-07-23', 30), ('2019-11-10', 6), ('2019-11-10', 30)]
    assert set(ordered[0]) == set(pages.backtest.CASE_COLUMNS)


def test_metodo_renders_the_sections_without_data(api):
    status, _, body = call(api, '/metodo', query='scope=es')
    page = html(body)
    assert status == 200 and 'initial-data' not in page
    assert re.findall(r'<script type="module" src="([^"]+)"', page) == ['/dist/js/pages/metodo.js']
    assert re.findall(r'/dist/js/pages/[a-z]+\.js', page) == ['/dist/js/pages/metodo.js']
    sections = re.findall(r'<section id="([a-z-]+)" class="card">(.*?)</section>', page, re.S)
    assert [section_id for section_id, _ in sections] == ['intro', 'limitaciones']  # «Los datos» y «La publicación» se retiraron el 2026-10-28
    assert all('<p>' in body for _, body in sections)  # ninguna sección sin texto en la plantilla
    for section_id, title in pages.SECTIONS:
        assert 'id="{}"'.format(section_id) in page and title in page
    assert '10.000 elecciones' in page and 'contiene el' not in page  # sin backtest, sin frase de cobertura
    # el resumen antiguo se retiró al escribirse los textos de las cuatro preguntas
    assert 'id="como-funciona"' not in page and 'id="casas"' not in page and 'id="evaluacion"' not in page
    assert 'id="simulacion"' not in page and 'id="escanos"' not in page


def test_metodo_landing_quotes_the_coverage_of_the_general_backtest(api, fresh_app):
    write_backtest(fresh_app.fs)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'contiene el resultado el 96% de las veces a 6 días de la votación y el 100% a 30 días' in page
    assert 'En las generales: 2 elecciones, a 6 y 30 días de la votación.' in page
    # a 30 días el fixture cubre el 100%: sin la coletilla de los intervalos demasiado estrechos
    assert 'demasiado estrechos' not in page


def test_metodo_landing_says_the_intervals_fall_short_only_below_95(api, fresh_app, monkeypatch):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'demasiado estrechos' not in page  # sin backtest, nada que leer en la cobertura
    figures = {'n_sim': 10000, 'events': [], 'horizons': [6, 90],
               'coverage': [{'horizon': 6, 'cov95': 0.97}, {'horizon': 90, 'cov95': 0.88}]}
    monkeypatch.setattr(pages.metodo, 'national_figures', lambda: figures)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'el 97% de las veces a 6 días de la votación y el 88% a 90 días' in page
    assert 'Por debajo del 95%, los intervalos son demasiado estrechos' in page


def test_metodo_landing_names_a_single_backtest_election_in_singular(api, fresh_app):
    write_backtest(fresh_app.fs, meta={'events': ['2023-07-23'], 'horizons': [6]})
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'En las generales: 1 elección, a 6 días de la votación.' in page


def test_metodo_landing_dates_the_freeze_only_while_frozen(api, fresh_app):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'con el pronóstico definitivo. Los sondeos' in page and 'desde el' not in page
    assert 'no entran en el promedio porque su trabajo de campo acaba dentro de esos cinco días' in page
    assert 'el modelo no los usa' not in page
    publish.update_manifest(bundle.BundleWriter(fresh_app.fs), freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo')[2]))
    assert 'con el pronóstico definitivo: desde el 23 nov 2026. Los sondeos' in page


def test_metodo_subpage_404_and_section_context(api, fresh_app):
    with pytest.raises(HttpError) as error:
        pages.metodo_section_context({'scope': None, 'mode': None, 'run': None}, 'nope')
    assert error.value.status == 404 and error.value.message == 'section not found'
    write_backtest(fresh_app.fs)
    context = pages.metodo_section_context({'scope': 'es', 'mode': None, 'run': None}, 'backtest')
    assert context['section'] == 'backtest' and context['published'] and context['subpages'][3]['active']
    assert context['figures']['n_sim'] == 10000 and len(context['thresholds']) == len(webapi.catalogue())


def test_metodo_landing_has_the_index_and_only_links_available_sections(api):
    page = html(call(api, '/metodo')[2])
    assert '¿Cómo promediamos las encuestas?' in page and 'href="/metodo/backtest"' in page
    assert 'href="/metodo/promedio"' in page and 'href="/metodo/escanos"' in page and 'href="/metodo/rating"' in page
    assert 'próximamente' not in page  # las cuatro preguntas tienen ya su texto
    assert 'Las preguntas del método' in page and 'Las cuatro preguntas' not in page
    text = re.sub(r'\s+', ' ', page)
    assert 'viendo sólo los sondeos publicados hasta cada fecha' in text and 'lo que se sabía' not in text
    assert 'id="datos"' not in page and 'id="publicacion"' not in page and 'id="limitaciones"' in page
    assert 'se congela' in page and 'fuera de España' in page
    assert '1.000 simulaciones' not in page and 'id="scope-filter"' not in page


def test_metodo_promedio_text(api):
    status, _, body = call(api, '/metodo/promedio')
    page = html(body)
    assert status == 200 and '<title>¿Cómo promediamos las encuestas? · Demoscopio</title>' in page
    for anchor in ('que-entra', 'peso', 'efectos-de-casa', 'regresion', 'banda', 'voto-estimado'):
        assert 'id="' + anchor + '"' in page, anchor
    assert 'id="metodo-nav"' in page and '<math' in page and 'id="resumen"' in page
    assert page.index('id="rating"') < page.index('id="cuentas"')
    # the formula of the rating factor lives in the note of the weights (rating de 0 a 100)
    notes = page[page.index('id="notas"'):]
    assert re.search(r'<math display="block" aria-label="[^"]*logaritmo de uno más Q sub c entre cien', notes)
    assert 'href="/metodo/promedio"' in html(call(api, '/metodo')[2])
    # the closing link names the event page as it is now called, «Encuestas» (2026-11-04)
    assert '<li><a href="/es">Encuestas de las elecciones generales</a></li>' in page and 'Promedios de las elecciones' not in page


def test_metodo_escanos_text(api):
    """/metodo/escanos in the style of /metodo/promedio (2026-10-27): the title as h1, the cards in order, the
    dated tables of the measurements, the six technical notes linked both ways and the sentences the rest of
    the site relies on."""
    page = html(call(api, '/metodo/escanos')[2])
    cards = ('resumen', 'sorteo', 'hoy-y-eleccion', 'errores', 'circunscripciones', 'dhondt', 'barreras', 'cifras',
             'comprobacion', 'limites', 'notas', 'closing')
    for anchor in cards:
        assert 'id="' + anchor + '"' in page, anchor
    assert [page.index('id="' + anchor + '"') for anchor in cards] == sorted(page.index('id="' + anchor + '"') for anchor in cards)
    assert '<h1 class="headline">¿Cómo simulamos los escaños?</h1>' in page
    for h3 in ('dos-errores', 'historico', 'conjunto', 'ancla', 'deriva', 'jovenes', 'swing', 'herencias',
               'oscilaciones', 'participacion'):
        assert '<h3 id="' + h3 + '">' in page, h3
    assert 'id="thresholds-table"' in page and 'Canarias' in page and 'Comunidad Valenciana' in page
    assert str(fixture_data('meta')['n_sim']) in page.replace('.', '') and '1.000 simulaciones' not in page
    assert page.count('<math display="block"') >= 7 and 'Ejemplo' in page
    text = re.sub(r'\s+', ' ', page)
    for phrase in ('en un mes, uno al 30% puede moverse alrededor de un punto', 'lo que gana un partido lo pierde otro',
                   'el titular de escaños es un reparto, no una media', 'es la precisión del promedio',
                   'la elección simulada se celebra en la fecha de la estimación, el día del cálculo',
                   'Por qué cada partido se sortea por su lado', 'Un paseo al azar proporcional al tamaño',
                   'Las oscilaciones por comunidad y provincia', 'Qué límites tiene la simulación',
                   'El swing logístico', 'la razón entre quienes lo votan y quienes no',
                   'deja un error medio de 1,9 puntos frente al voto real de cada provincia',
                   'en las generales, el 3% de los votos válidos', 'cambiaba 64 de los 10.400 repartos provinciales'):
        assert phrase in text, phrase
    for phrase in ('en unos meses', 'suben y bajan a la vez', 'el de su banda', 'la banda del promedio', 'En resumen',
                   'que se prolonga unos días tras el último sondeo', 'lo que se sabía',
                   'El swing proporcional', 'frente al swing proporcional', 'Es un swing proporcional, no uniforme',
                   'usábamos un swing proporcional', 'Lo cambiamos'):
        assert phrase not in text, phrase
    # the dated tables: the error by size, the drift by horizon and by age, the swing residuals, the joint draw and
    # the backtest of the reference run
    for row in ('<td class="f l">De ámbito estatal</td><td>1,36</td><td>1,49</td><td>1,70</td><td>2,14</td><td>2,57</td><td>3,00</td>',
                '<td class="f l">Parte del voto</td><td>1,7%</td><td>3,4%</td><td>6,0%</td><td>8,4%</td><td>11,6%</td>',
                '<td class="f l">Deriva frente a los asentados</td><td>×3,0</td><td>×4,5</td><td>×3,2</td><td>×1,1</td><td>×0,9</td>',
                '<td class="f l">Desviación, en puntos</td><td>0,8</td><td>1,3</td><td>1,9</td><td>3,4</td>',
                '<td class="f l">Probabilidad de mayoría absoluta de la derecha</td><td>0,984</td><td>0,974</td>',
                '<td class="f l">Error medio de los escaños</td><td>7,1</td><td>9,4</td><td>12,8</td>'):
        assert row in page, row
    assert 'id="seats-backtest-table"' in page and 'ejecución de referencia del 24 de octubre de 2026' in text
    # the six notes, numbered by their order and linked both ways
    keys = ['error', 'conjunto', 'deriva', 'swing', 'oscilaciones', 'reparto']
    assert re.findall(r'<li id="nota-([a-z]+)">', page) == keys
    assert re.findall(r'id="llamada-([a-z]+)"', page) == keys
    assert re.findall(r'id="llamada-[a-z]+"[^>]*>(\d+)<', page) == [str(n) for n in range(1, 7)]
    for target in re.findall(r'href="#(nota-[a-z]+)"', page):
        assert 'id="{}"'.format(target) in page, target
    assert page.index('id="notas"') < page.index('id="closing"')
    assert_public_wording(page, '/metodo/escanos')


def test_metodo_rating_text(api):
    """/metodo/rating in the style of /metodo/promedio (2026-10-27): the title as h1, the cards of the method in
    order, the dated tables of the snapshot of 20 October, the seven technical notes linked both ways and the
    sentences the other pages of the site rely on."""
    page = html(call(api, '/metodo/rating')[2])
    cards = ('resumen', 'que-se-mide', 'diferencial', 'calidad-previa', 'evidencia', 'rating-final', 'ranking-global',
             'herding', 'comprobacion', 'limites', 'notas', 'closing')
    for anchor in cards:
        assert 'id="' + anchor + '"' in page, anchor
    assert [page.index('id="' + anchor + '"') for anchor in cards] == sorted(page.index('id="' + anchor + '"') for anchor in cards)
    assert '<h1 class="headline">¿Cómo calculamos el rating de las encuestadoras?</h1>' in page
    # the sections inside the cards, in order
    for h3 in ('elecciones', 'partes', 'escala', 'generales', 'prior', 'por-elecciones', 'pesos',
               'diferencial-encuestadora', 'nota', 'mezcla', 'cuentas', 'promedio'):
        assert '<h3 id="' + h3 + '">' in page, h3
    assert page.index('id="cuentas"') < page.index('id="promedio"') < page.index('id="ranking-global"')
    assert 'la mitad' in page or '50%' in page  # rating_weight 0,5 leído del catálogo
    assert page.count('<math display="block"') >= 12
    landing = html(call(api, '/metodo')[2])
    assert 'Cómo funciona el modelo' not in landing and 'href="/metodo/rating"' in landing
    text = re.sub(r'\s+', ' ', page)
    # what the method says, in the words the rest of the site quotes
    for phrase in ('el rating no mide cuánto acierta una encuestadora, sino cuánto acierta más o menos que las demás',
                   'la desviación de cada encuestadora apenas cambia', 'un fallo compartido no penaliza a nadie',
                   'el denominador es la calidad previa media de las encuestadoras, no el rating medio',
                   'muestra multiplicada por <var>h</var>′<sup>2</sup>',
                   'viendo sólo los sondeos publicados hasta cada fecha',
                   'Trabajo de campo', 'Implantación', '<table id="rubric-table">',
                   '<strong>Diferencial</strong>', 'Sesgo bloques',
                   'cada punto vale 8 de calidad, con un mínimo de 5', 'nadie pasa de 80 antes de los datos',
                   'los puntos que faltan se ganan acertando', 'de la que apenas se sabe nada',
                   'En las tablas del sitio aparece como «Confianza»', 'es la columna «Confianza»',
                   'cuentan como una elección', 'pesa en torno al 10% de su rating',
                   'la calidad previa pesa dos tercios del rating', 'rúbrica pública',
                   'Un sondeo de tres meses antes cuenta tanto como uno de la última semana',
                   'Las cuentas de cuatro encuestadoras reales', 'El rebaño, aparte', 'Qué límites tiene el rating',
                   # tope de la calidad previa (2026-11-07): en el cuerpo y en la nota de la mezcla
                   'sólo lo da cuando hay elecciones que la respalden', 'la mediana de los ratings de la tabla',
                   '<var>R</var> = min(<var>Q</var>, <var>m</var>)',
                   # revisión 2026-11-07: la media del factor y la convención de la rúbrica hablan del tope
                   'también las que no tienen sondeos y valen min(<var>Q</var>, <var>m</var>)', 'habría valido 100'):
        assert phrase in text, phrase
    for phrase in ('Por su cercanía a la votación', 'multiplica el peso por 0,7', 'puesta a mano', 'Calidad</strong>',
                   'entre 3 y 4', 'no cambia:', 'lo que se sabía', 'En resumen',
                   'tiene como rating su calidad previa.', '<var>R</var> = <var>Q</var>.',
                   'y valen su calidad previa', 'pesaría más que las mejores con historial'):
        assert phrase not in text, phrase
    # the dated snapshot: the ratings of 20 October 2026 and their factors, the herding by cycle, the backtest
    assert 'id="ratings-example-table"' in page and 'Datos del cálculo de los ratings del 20 de octubre de 2026' in text
    for row in ('<td class="f l">GAD3</td><td>51</td><td>14,48</td><td>−0,84</td><td>80,0</td><td>56</td><td>12%</td><td><strong>77,1</strong></td>',
                '<td class="f l">CENTRA</td><td>2</td><td>0,83</td><td>−0,95</td><td>83,1</td><td>48</td><td>70%</td><td><strong>58,4</strong></td>',
                '<td class="f l">CIS</td><td>17,2</td><td>0,65</td>', '<td class="f l">GAD3</td><td>77,1</td><td>2,35</td>'):
        assert row in page, row
    assert 'id="herding-table"' in page and 'análisis del 7 de octubre de 2026' in text
    # the shrink and the scale tables derive from the parameters: 1 election keeps 34%, −τ gives 84
    assert '<td class="f l">Diferencial conservado</td><td>34%</td><td>51%</td><td>72%</td><td>84%</td><td>90%</td>' in page
    assert '<td class="f l">Rating ajustado</td><td>2</td><td>16</td><td>50</td><td>69</td><td>84</td><td>93</td><td>98</td>' in page
    # the seven notes, numbered by their order and linked both ways
    keys = ['error', 'consenso', 'calidad', 'evidencia', 'rating', 'rebano', 'comprobacion']
    assert re.findall(r'<li id="nota-([a-z]+)">', page) == keys
    assert re.findall(r'id="llamada-([a-z]+)"', page) == keys
    assert re.findall(r'id="llamada-[a-z]+"[^>]*>(\d+)<', page) == [str(n) for n in range(1, 8)]
    for target in re.findall(r'href="#(nota-[a-z]+)"', page):
        assert 'id="{}"'.format(target) in page, target
    assert page.index('id="notas"') < page.index('id="closing"')
    assert_public_wording(page, '/metodo/rating')


def test_metodo_rating_check_card_shows_the_live_figures(api, fresh_app):
    """Sin la parte, la tarjeta anuncia la comprobación; con ella, KPIs, nube, cuartos, promedio y los dos CSV."""
    page = html(call(api, '/metodo/rating')[2])
    assert 'id="comprobacion"' in page and 'no pronostica nada' not in page and 'rating-backtest-table' not in page
    write_analysis(fresh_app.fs)            # con la parte rating-check del fixture
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/metodo/rating')[2])
    text = visible_text(page)
    assert 'id="rating-check-chart"' in page and 'id="rating-check-quarters"' in page and 'id="rating-check-average"' in page
    assert 'Correlación de rango' in text and 'Pendiente' in text
    assert '/api/v1/analysis/es/rating-check?format=csv' in page and 'table=elections' in page
    initial = json.loads(re.search(r'id="initial-data">(.*?)</script>', page).group(1))
    assert initial['rating_check']['scatter'][0]['pollster'] and initial['rating_check']['axes']['xMin'] <= 0
    assert_public_wording(page, '/metodo/rating')
    # the figures of the fixture, as the card writes them
    assert '<div class="l">Correlación de rango</div><div class="v">−0,22<small></small></div><div class="s">IC 95%: −0,34 a −0,11</div>' in page
    assert '<div class="l">Acierto relativo</div><div class="v">12,5%' in page and 'Skill del rating' not in page  # 0,1245 × 100: el empate va como en el navegador
    assert '<tr><td class="f l">Todas</td><td>1,34</td><td>103</td><td>–</td><td>–</td></tr>' in page
    assert ('<tr><td class="f l">Todas</td><td>74</td><td>1,60</td><td>1,55</td><td>−0,051 '
            '<span class="muted">(IC 95%: −0,141 a +0,012)</span></td><td>44</td><td>30</td></tr>') in page
    flat = re.sub(r'\s+', ' ', text)
    assert 'la correlación de rango es negativa y su intervalo no llega a 0' in flat
    assert 'el intervalo de la diferencia incluye el 0' in flat and 'con 2.000 réplicas' in flat
    assert 'id="rating-check-download"' in page and initial['rating_check']['fit'] is None
    # the line of the live-model backtest (method 16, test 1a) carries its run date and figures, no marker
    assert '{fecha}' not in page and '{cifras}' not in page
    assert 'pruebas históricas del modelo completo, el 4 de noviembre de 2026,' in flat
    assert 'pasa de 2,37 a 2,39 puntos por partido en las generales (28 casos de cinco elecciones)' in flat
    # the Brier is read with its scale: few elections, an error of 0,02, and the strict reading of the criterion
    assert 'El Brier de la probabilidad de mayoría lo deciden pocas elecciones' in flat
    assert 'quitar el rating no pasaría ese criterio en las autonómicas' in flat and 'cosa de 2023' not in flat


def test_metodo_rating_herding_card_links_to_rebano_only_when_published(api, fresh_app):
    """La tarjeta «El rebaño, aparte» enlaza a /analisis/rebano sólo con el estudio publicado."""
    page = html(call(api, '/metodo/rating')[2])
    assert '/analisis/rebano' not in page
    publish_study(fresh_app.fs, study='rebano')
    page = html(call(api, '/metodo/rating')[2])
    card = page[page.index('id="herding"'):]
    card = card[:card.index('id="comprobacion"')]
    assert '<a href="/analisis/rebano">¿Se comportan las encuestadoras como un rebaño?</a>' in card
    assert 'Si las encuestadoras se acercan en la recta final, elección a elección, está en' in re.sub(r'\s+', ' ', card)
    assert_public_wording(page, '/metodo/rating')


def test_metodo_links_the_andorra_study_only_when_published(events_site, fresh_app):
    """El punto «Veda» de /metodo enlaza a /analisis/andorra sólo con el estudio publicado."""
    assert 'href="/analisis/andorra"' not in html(call(events_site, '/metodo')[2])
    publish_study(fresh_app.fs, study='andorra')
    page = html(call(events_site, '/metodo')[2])
    assert 'href="/analisis/andorra"' in page and 'El mercado de la fruta en Andorra' in page
    assert ('Los sondeos que se hacen durante la veda, se publiquen fuera de España o al cerrar las urnas, se cargan '
            'en la base, pero no entran en el promedio') in flat_text(page)
    assert_public_wording(page, '/metodo')


def write_rating_check(fs, data):
    """La parte `rating-check` de `es` con `data` en lugar de la del fixture (el resto del análisis, el del fixture)."""
    write_analysis(fs)
    bundle.BundleWriter(fs).write_json(bundle.path_analysis('es', 'rating-check'), bundle.ANALYSIS_SCHEMAS['rating-check'],
                                       data, 'es')
    webapi.site().manifest_cache_clear()


def rating_check_fixture():
    """Copia de los datos de la parte `rating-check` del fixture, para modificarla en un test."""
    import copy
    return copy.deepcopy(fixture_data(bundle.ANALYSIS_SCHEMAS['rating-check']))


def test_metodo_rating_check_card_without_intervals_says_nothing_about_the_sign(api, fresh_app):
    """Sin intervalos (pocos pares o un bootstrap fallido), las frases que dependen del signo son neutras; con la
    recta ajustada, la isla la lleva como dos puntos [x, y]."""
    data = rating_check_fixture()
    for population in data['summary'].values():
        population['spearman'].update(lo=None, hi=None)
        population['average'].update(lo=None, hi=None)
    data['fit'] = [[-1.29, -0.53], [1.3, 0.61]]
    write_rating_check(fresh_app.fs, data)
    status, _, body = call(api, '/metodo/rating')
    page = html(body)
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert status == 200 and 'incluye el 0' not in text and 'no llega a 0' not in text
    assert 'La correlación de rango no tiene intervalo con estos datos' in text
    assert 'no tiene intervalo con estos datos, así que no podemos decir cuál de los dos acierta más' in text
    assert '<div class="l">Correlación de rango</div><div class="v">−0,22<small></small></div></div>' in page
    fit = initial(body)['rating_check']['fit']
    assert fit == [[-1.29, -0.53], [1.3, 0.61]]
    assert 'En la nube, la diagonal es la previsión exacta y la recta roja, la que mejor ajusta los puntos.' in text
    assert 'con la diagonal de una previsión exacta y la recta ajustada"' in page
    assert_public_wording(page, '/metodo/rating')


def test_metodo_rating_check_card_without_fit_does_not_mention_the_red_line(api, fresh_app):
    """Sin recta ajustada (`fit` nulo, pocos pares) «Cómo leerlo» y la etiqueta del gráfico hablan sólo de la
    diagonal."""
    data = rating_check_fixture()
    data['fit'] = None
    write_rating_check(fresh_app.fs, data)
    status, _, body = call(api, '/metodo/rating')
    page = html(body)
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert status == 200 and 'En la nube, la diagonal es la previsión exacta.' in text
    assert 'recta roja' not in text and 'y la recta ajustada' not in page
    assert 'con la diagonal de una previsión exacta"' in page


def test_metodo_rating_check_card_with_a_degenerate_part(api, fresh_app):
    """Una parte sin la población `all` se trata como ausente (la página no cae: el párrafo que anuncia la
    comprobación); una nube vacía no deja ni el hueco del gráfico ni el botón de descarga."""
    data = rating_check_fixture()
    del data['summary']['all']
    write_rating_check(fresh_app.fs, data)
    status, _, body = call(api, '/metodo/rating')
    page = html(body)
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert status == 200 and 'se publica cuando recalculamos los ratings, tras cada elección.' in text
    assert 'siguiente actualización' not in text
    assert 'rating-check-chart' not in page and 'id="initial-data"' not in page
    data = rating_check_fixture()
    data['scatter'] = []
    write_rating_check(fresh_app.fs, data)
    page = html(call(api, '/metodo/rating')[2])
    assert 'id="rating-check-quarters"' in page and 'rating-check-chart' not in page
    assert 'rating-check-download' not in page and 'Cada punto de la nube' not in page


def test_rating_check_helpers_write_the_minus_the_percent_and_round_the_axes():
    """Las piezas puras de la tarjeta: el signo menos tipográfico sin «+», los intervalos, los KPI con las cifras reales
    del 2026-11-04 y los ejes simétricos redondeados a múltiplos de 5."""
    from mtpy.lib.pages import metodo
    assert metodo.fmt_without_plus(-0.1848) == '−0,18' and metodo.fmt_without_plus(0.4408) == '0,44'
    assert metodo.fmt_without_plus(None) == '–' and metodo.fmt_without_plus(-3.7, 1) == '−3,7'
    assert metodo.interval_text({'lo': -0.2406, 'hi': -0.0785}) == 'IC 95%: −0,24 a −0,08'
    assert metodo.interval_text({'lo': -0.0197, 'hi': 0.0478}, 3, signed=True) == 'IC 95%: −0,020 a +0,048'
    assert metodo.interval_text({'lo': None, 'hi': 0.1}) == '' and metodo.interval_text(None) == ''
    summary = {
        'all': {'n_pairs': 942, 'n_pollsters': 112, 'spearman': {'value': -0.1848, 'lo': -0.2406, 'hi': -0.0785},
                'slope': {'value': 0.4408, 'lo': -0.0238, 'hi': 0.7204}, 'skill': {'skill_rating': -0.037}},
        'generales': {'n_events': 13}, 'autonomicas': {'n_events': 65},
    }
    kpis = {kpi['label']: kpi for kpi in metodo.rating_check_kpis(summary)}
    assert list(kpis) == ['Pares encuestadora-elección', 'Elecciones', 'Correlación de rango', 'Pendiente de calibración',
                          'Acierto relativo']
    assert kpis['Pares encuestadora-elección']['value'] == '942' and kpis['Elecciones']['value'] == '13 + 65'
    assert kpis['Correlación de rango']['support'] == 'IC 95%: −0,24 a −0,08'
    assert kpis['Pendiente de calibración']['value'] == '0,44' and kpis['Pendiente de calibración']['support'] == 'IC 95%: −0,02 a 0,72'
    assert kpis['Acierto relativo']['value'] == '−3,7%'
    assert kpis['Acierto relativo']['support'] == 'frente a prever una desviación nula'
    summary['all']['skill']['skill_prior'] = -0.1609
    kpis = {kpi['label']: kpi for kpi in metodo.rating_check_kpis(summary)}
    assert kpis['Acierto relativo']['support'] == 'frente a prever una desviación nula; con la calidad previa sola, −16,1%'
    # the elections only when both populations have them
    empty = metodo.rating_check_kpis({'all': {}})
    assert empty[-1]['value'] == '–' and 'Elecciones' not in [kpi['label'] for kpi in empty]
    summary['generales'] = {'n_events': 0}
    assert 'Elecciones' not in [kpi['label'] for kpi in metodo.rating_check_kpis(summary)]
    # small counts in words; the check of the slope on the well-polled elections
    assert metodo.number_word(4) == 'cuatro' and metodo.number_word(12) == '12' and metodo.number_word(None) == '–'
    same = {'slope': {'value': 0.4408, 'n': 832}, 'slope_polled': {'value': 0.4408, 'lo': -0.0474, 'hi': 0.7251, 'n': 832}}
    assert metodo.rating_check_polled(same) == {'same': True, 'value': '0,44', 'interval': 'IC 95%: −0,05 a 0,73'}
    assert metodo.rating_check_polled({'slope': {'n': 3}, 'slope_polled': {'value': None, 'n': 0}})['same'] is False
    # the larger of both differentials, up to the next multiple of 5, on both axes; five ticks per half axis
    assert metodo.rating_check_axes([{'d_prev': 1.3, 'd_obs': -4.8}]) == {
        'xMin': -5, 'xMax': 5, 'yMin': -5, 'yMax': 5, 'interval': 1.0}
    assert metodo.rating_check_axes([{'d_prev': -7.2, 'd_obs': 0.4}]) == {
        'xMin': -10, 'xMax': 10, 'yMin': -10, 'yMax': 10, 'interval': 2.0}
    assert metodo.rating_check_axes([{'d_prev': 0.0, 'd_obs': 5.0}])['xMax'] == 5
    assert metodo.rating_check_axes([])['yMin'] == -5


def test_metodo_rating_check_card_writes_the_sentence_of_each_sign(api, fresh_app, monkeypatch):
    """Las frases que dependen del signo leen el intervalo del 95%: con la correlación negativa (las cifras reales del
    2026-11-04) y con una que cruza el 0, cada frase es la de su caso y no la del otro."""
    import copy
    write_analysis(fresh_app.fs)
    webapi.site().manifest_cache_clear()
    base = pages.metodo.rating_check_summary()
    negative = copy.deepcopy(base)
    every = negative['summary']['all']
    every['spearman'] = {'value': -0.1848, 'lo': -0.2406, 'hi': -0.0785, 'n': 942}
    every['slope'] = {'value': 0.4408, 'lo': -0.0238, 'hi': 0.7204, 'n': 832}
    every['average'] = {'n': 71, 'mae_flat': 1.9292, 'mae_rated': 1.9398, 'diff': 0.0106, 'lo': -0.0197, 'hi': 0.0478,
                        'better': 37, 'worse': 34}
    negative['summary']['generales'].update(n_events=13, spearman={'value': -0.1178, 'lo': -0.2346, 'hi': 0.0189, 'n': 238})
    across = copy.deepcopy(negative)
    every = across['summary']['all']
    every['spearman'] = {'value': -0.03, 'lo': -0.12, 'hi': 0.05, 'n': 942}
    every['slope'] = {'value': 0.6, 'lo': -0.3, 'hi': 1.4, 'n': 832}
    every['average'] = {'n': 71, 'mae_flat': 1.6, 'mae_rated': 1.65, 'diff': 0.05, 'lo': 0.01, 'hi': 0.09,
                        'better': 20, 'worse': 51}
    texts = {}
    for name, context in (('negative', negative), ('across', across)):
        monkeypatch.setattr(pages.metodo, 'rating_check_context', lambda context=context: context)
        page = html(call(api, '/metodo/rating')[2])
        assert_public_wording(page, '/metodo/rating')
        texts[name] = re.sub(r'\s+', ' ', visible_text(page))
    text = texts['negative']
    assert ('se desviaron, en conjunto, menos en ella: la correlación de rango es negativa y su intervalo no llega a 0, '
            'aunque es débil') in text
    assert 'En las generales solas, 13 elecciones, el intervalo de la correlación incluye el 0' in text
    assert ('La pendiente de calibración queda por debajo de 1 con todo su intervalo, que llega a 0: lo previsto '
            'exagera las diferencias') in text
    assert ('acierta lo mismo con el rating que sin él, dentro del margen: el intervalo de la diferencia incluye el 0, '
            'y la diferencia media es de menos del 2% del error') in text
    assert 'no se distingue si las encuestadoras con más rating se desvían menos' not in text
    text = texts['across']
    assert ('Con estas elecciones no se distingue si las encuestadoras con más rating se desvían menos: el intervalo de '
            'la correlación de rango incluye el 0') in text
    assert 'la correlación de rango es negativa' not in text and 'aunque es débil' not in text
    assert 'El intervalo de la pendiente de calibración incluye el 0 y el 1' in text
    assert 'acierta menos con el rating que sin él: la diferencia es positiva y su intervalo no llega a 0.' in text
    assert 'dentro del margen' not in text


def test_metodo_rating_explains_evidence_by_election(api):
    """/metodo/rating counts the evidence in elections, quotes sigma, tau and k as the code sets them (k ~ 2
    elections, not 3 polls) and presents the prior quality as a prior of observable criteria."""
    from inspect import signature

    from mtpy.lib.computer import Computer

    text = re.sub(r'\s+', ' ', html(call(api, '/metodo/rating')[2]))
    params = signature(Computer.__init__).parameters
    sigma, tau = params['bias_dev_sigma'].default, params['bias_dev_tau'].default
    k = (sigma / tau) ** 2
    assert 'por elecciones' in text and '<var>k</var>' in text
    assert '{:.3f}'.format(sigma).replace('.', ',') in text and 'τ es la escala, {}'.format(
        '{:.2f}'.format(tau).replace('.', ',')) in text
    assert '{:.2f}'.format(k).replace('.', ',') in text and '2 elecciones' in text
    assert 'un prior de criterios observables' in text and 'no un predictor validado' in text
    assert 'id="criteria-test-table"' in text and 'id="difficulty-table"' in text and 'Implantación' in text
    assert 'la calidad previa pesa como tres sondeos' not in text and 'tres sondeos' not in text
    # sigma as measured by the rating procedure and with the degrees-of-freedom correction; the 0,006 spread is raw
    assert 'unos 0,014' in text and '0,0135 con el procedimiento de medida' in text
    assert 'corrección por grados de libertad' in text and 'de verdad' not in text
    assert 'menos aún si se descuenta el ruido de cada media' in text
    # Regionals are not easier, so not discounted further; their lower separation is already in their weight
    assert 'no hay motivo para descontarlas más' in text and 'ya lo recoge su peso' in text
    assert 'dos autonómicas cuentan en el rating como unas generales del mismo año' in text
    assert 'su peso <var>k</var> son unas 2 elecciones de evidencia' in text


def test_metodo_rating_reads_the_rubric_from_the_catalogue(api, monkeypatch):
    changed = pages.quality_rubric() | {'per_point': 10, 'floor': 1, 'cap': 100}
    monkeypatch.setattr(pages.metodo, 'quality_rubric', lambda: changed)
    text = re.sub(r'\s+', ' ', html(call(api, '/metodo/rating')[2]))
    assert 'cada punto vale 10 de calidad, con un mínimo de 1' in text and 'nadie pasa de 100 antes de los datos' in text


def test_metodo_rating_reads_the_scope_weights_from_the_catalogue(api, monkeypatch):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/rating')[2]))
    assert 'cada elección autonómica pesa la mitad que unas generales' in page
    assert 'href="/metodo/promedio#peso"' in page and 'href="/casas?scope=es"' in page and 'href="/metodo/backtest"' in page
    assert 'id="metodo-nav"' in page and 'aria-current="page"' in page and 'Qué nos dice el rating de una encuestadora' in page
    changed = webapi.catalogue().copy()
    changed.loc[changed.index != 'es', 'rating_weight'] = 0.25
    monkeypatch.setattr(pages.metodo, 'catalogue', lambda: changed)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/rating')[2]))
    assert 'pesa el 25% de unas generales' in page and 'pesa la mitad que unas generales' not in page
    mixed = changed.copy()
    mixed.loc['es-md', 'rating_weight'] = 0.5
    monkeypatch.setattr(pages.metodo, 'catalogue', lambda: mixed)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/rating')[2]))
    assert 'pesa menos que unas generales' in page and 'pesa la mitad que unas generales' not in page


def test_metodo_escanos_reads_the_barriers_from_the_catalogue(api, monkeypatch):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert 'en las generales, el 3% de los votos válidos' in page
    table = page[page.index('id="thresholds-table"'):]
    table = table[:table.index('</table>')]
    assert '<th scope="row">Canarias</th> <td>15%</td> <td>4%</td>' in table
    assert '<th scope="row">Comunidad Valenciana</th> <td>–</td> <td>5%</td>' in table
    assert 'href="/es#resultados"' in page and 'href="/es#escanos"' not in page and 'href="/es/escanos"' not in page
    assert 'página de escaños' not in page and 'el «Abanico de voto por horizonte» de la página de encuestas' in page
    assert 'id="metodo-nav"' in page and 'aria-current="page"' in page
    changed = webapi.catalogue().copy()
    changed.loc['es', 'threshold'] = 4.5
    monkeypatch.setattr(pages.metodo, 'catalogue', lambda: changed)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert 'en las generales, el 4,5% de los votos válidos' in page and 'el 3% de los votos' not in page
    monkeypatch.setattr(pages.metodo, 'catalogue', lambda: changed.drop(index='es'))
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert 'en las generales, la que fija la ley electoral, de los votos válidos' in page


def test_metodo_escanos_quotes_the_coverage_only_with_a_backtest(api, fresh_app):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert 'contiene el resultado' not in page and 'se comprueba en <a href="/metodo/backtest">' in page
    write_backtest(fresh_app.fs)
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert 'el intervalo del 95% del voto contiene el resultado el 96% de las veces a 6 días' in page


def test_method_seats_explains_the_safe_the_likely_and_the_in_play_seats(api):
    page = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    block = page[page.index('<h3 id="seguros">'):page.index('id="comprobacion"')]
    assert '<h3 id="seguros">Escaños seguros, probables y en juego</h3>' in block
    assert 'probable al que sale entre el 75% y el 99%' in block and 'el que sale entre el 25% y el 75%' in block
    assert 'las opciones suman más que los escaños' in block and 'no es una garantía' in block
    assert not [word for word in ('posible', 'en el aire', 'reparto central', 'descartado') if word in block]
    assert_public_wording(page, 'metodo/escanos')


def test_thresholds_and_figures_come_from_the_catalogue_and_the_bundle(api, fresh_app):
    write_backtest(fresh_app.fs)
    rows = {row['code']: row for row in pages.thresholds_rows()}
    assert rows['es']['threshold'] == 3 and rows['es-cn']['threshold_scope'] == 4 and rows['es-md']['rating_weight'] == 0.5
    figures = pages.national_figures()
    assert figures['n_sim'] == fixture_data('meta')['n_sim'] and figures['coverage'][0]['horizon'] == min(fixture_data('backtest-meta')['horizons'])
    # the comparison of the shortest horizon and the years of the evaluated elections, for the method texts (2026-10-23)
    assert figures['backtest'] == {'horizon': 6, 'n_cases': 2, 'mae': 1.69, 'mae_last_poll': 1.74, 'mae_mean_4w': 1.86, 'cov95': 0.957}
    assert figures['years'] == ['2019', '2023']


def test_backtest_subpage_has_the_seats_chart_and_the_subnav(api, fresh_app):
    write_backtest(fresh_app.fs)
    status, _, body = call(api, '/metodo/backtest', query='scope=es')
    page = html(body)
    assert status == 200 and 'id="seats-chart"' in page and 'id="metodo-nav"' in page and 'id="scope-filter"' in page
    assert initial(body)['seats'].keys() == {'mae'}


def test_metodo_is_in_the_menu_and_the_footer_of_every_page(api):
    page = html(call(api, '/es')[2])
    # menu, footer and the tab bar of the phones (2026-11-05)
    assert page.count('>Método</a>') == 3 and '>Histórico Errores</a>' in page and '>Modelo</a>' not in page


def test_frozen_manifest_marks_every_page(api, fresh_app):
    writer = bundle.BundleWriter(fresh_app.fs)
    # sin fecha (lo normal desde 2026-11-25): el pronóstico definitivo, pero ningún «congelado desde»; la barra de
    # la veda ya no se pinta (2026-11-26)
    publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda electoral'})
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es')[2])
    assert 'freeze-banner' not in page and 'Veda electoral' not in page and 'pronóstico definitivo para el' in page
    assert 'congelado desde' not in page
    limits = re.sub(r'\s+', ' ', html(call(api, '/metodo', query='scope=es')[2]))
    assert 'con el pronóstico definitivo. Los sondeos' in limits and 'definitivo: desde el' not in limits
    # con la fecha pedida, el pie y las limitaciones la dicen
    publish.update_manifest(writer, freeze={'active': True, 'message': 'Veda electoral', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/es')
    page = html(body)
    assert status == 200 and 'pronóstico definitivo para el' in page and 'congelado desde 23 nov 2026' in page
    assert 'freeze-banner' not in page
    status, _, body = call(api, '/es', query='mode=nowcast')
    assert 'estimación del' in html(body) and 'pronóstico definitivo' not in html(body)
    status, _, body = call(api, '/metodo', query='scope=es')
    assert 'freeze-banner' not in html(body)
    assert 'Las actualizaciones se congelan al empezar la veda' in re.sub(r'\s+', ' ', html(body))  # Limitaciones
    publish.update_manifest(writer, freeze={'active': False})
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/es', query='mode=forecast')
    assert 'freeze-banner' not in html(body) and 'pronóstico para el' in html(body) and 'congelado desde' not in html(body)


def test_window_options_run_from_the_whole_cycle_to_three_months(api):
    page = html(call(api, '/es')[2])
    assert page.index('value="all"') < page.index('value="1a"') < page.index('value="6m"') < page.index('value="3m"')
    assert 'value="all" checked' in page.replace('\n', ' ')








def test_every_page_uses_the_card_pattern_and_the_fonts(events_site):
    for path in ('/', '/es', '/elecciones', '/elecciones/es/generales/2023-07', '/metodo'):
        page = html(call(events_site, path.split('?')[0], query=path.partition('?')[2])[2])
        assert 'Qué es esto' not in page and '<meta name="description"' in page, path
        if path not in ('/', '/metodo'):
            assert 'class="how"' in page and 'class="lead"' in page, path


def test_houses_pages_use_the_card_pattern(houses):
    for path in ('/casas', '/casas/gad3'):
        page = html(call(houses, path, query='scope=es')[2])
        assert 'Qué es esto' not in page and '<meta name="description"' in page, path
        assert 'class="how"' in page and 'class="lead"' in page, path


def test_backtest_page_uses_the_card_pattern(api, fresh_app):
    write_backtest(fresh_app.fs)
    page = html(call(api, '/metodo/backtest', query='scope=es')[2])
    assert 'Qué es esto' not in page and '<meta name="description"' in page
    assert 'class="how"' in page and 'class="lead"' in page


def test_every_how_to_read_is_folded(api):
    for path in ('/es',):
        page = html(call(api, path)[2])
        main = page[page.index('<main'):]
        hows = re.findall(r'<details class="how"( open)?>', main)
        assert len(hows) > 1 and set(hows) == {''}, path




def test_fonts_are_vendored_and_declared():
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    assert 'DMSans.woff2' in css and 'Outfit.woff2' in css and 'Source' not in css
    assert 'font-weight: 400 700;' in css and 'font-weight: 700 800;' in css  # fuentes variables: negritas reales
    assert "url('/dist/vendor/fonts/" in css and 'font-display: swap' in css
    assert os.path.isfile(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'vendor', 'fonts', 'LICENSE'))


def test_site_css_has_the_grey_tokens_the_fluid_container_and_the_segments():
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    for token in ('--color-bg: #f4f5f8;', '--color-card: #fff;', '--color-soft: #eceef2;', '--radius: 18px;', '--shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px rgba(16,24,40,.05);', '--color-faint:'):
        assert token in css, token
    assert '--max-width' not in css and 'repeat(auto-fit, minmax(420px, 1fr))' in css
    assert '.seg {' in css and '.seg label.is-on' in css and 'max-width' not in css.split('/* Prose spans')[1][:80] and '.pill {' in css
    assert '.geo th:first-child' in css and '.geo tr.total td:first-child { background: var(--color-soft); }' in css
    hemi = css[css.index('.hemi-grid'):css.index('/* Escaños')]
    assert 'align-items: stretch' in css and '.hemi-card { display: flex; flex-direction: column; }' in css
    assert '.chart.hemi { height: auto; aspect-ratio: 2 / 1.1; max-width: 620px; margin: 0 auto; }' in css and 'grid-row' not in hemi


def test_controls_are_segments_on_every_page(api):
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    assert 'chart-window' not in page and re.search(r'<fieldset id="series-window" class="seg" hidden>', page)
    assert re.search(r'<fieldset id="pollster-window" class="seg">', page)


def test_casas_uses_the_glossary_and_drops_the_block_bias(houses):
    page = html(call(houses, '/casas')[2])
    assert 'class="headline"' not in page and 'id="glosario"' in page and 'Sesgo de bloques' not in page
    assert '¿Cómo calculamos el rating de las encuestadoras?' in page and 'id="scope-filter"' in page
    ranking = page[page.index('id="ranking-table"'):]
    thead = ranking[:ranking.index('</thead>')]
    heads = re.findall(r'<th scope="col"[^>]*>([^<]*)', thead)
    assert heads == ['Encuestadora', 'Rating', 'Confianza', 'Elecciones', 'Sondeos', 'Diferencial', 'Error medio',
                     'Sesgo bloques', 'Rebaño']
    assert 'class="help"' not in thead  # sin interrogante: el glosario explica las columnas (2026-10-16)
    assert 'Calidad' not in thead  # la palabra pública es «Confianza»
    assert 'Herding' not in page  # la palabra pública es «rebaño» (2026-10-15)


def test_casa_profile_shows_the_magnitude_and_the_signed_margin(houses):
    page = html(call(houses, '/casas/cis')[2])
    assert 'Error de bloques' not in page and 'Sesgo de bloques' not in page and 'miden lo mismo' not in page
    assert 'id="glosario"' in page and page.count('<td') == page.count('</td>')
    row = page[page.index('id="path-table"'):]
    row = row[row.index('<tbody>'):]
    assert row[:row.index('</tr>')].count('<td') == 7  # Elección, Sondeos, las tres medidas, Rating y Cambio (2026-10-15)


# Fase 7b, tarea 1: terminología pública, siglas, sin control de modo, fecha de hoy en el título, "Cómo leerlo"
# plegados y etiquetas del menú.
OLDER_RUN = '20261001-120000'


def visible_text(page):
    """Texto visible de una página: sin el bloque JSON, los scripts ni las etiquetas (los atributos fuera)."""
    page = re.sub(r'<script\b.*?</script>', ' ', page, flags=re.S)
    return re.sub(r'<[^>]+>', ' ', page)




def assert_public_wording(page, label):
    """Redacción pública (reglas de Luis): ni "patrocinador/es" en el texto visible (se dice «medio»), ningún "Cómo
    leerlo" abierto y el adverbio «sólo» (solamente) siempre con tilde, su regla de oro. «Casa» está permitida como
    sinónimo secundario de «encuestadora» desde el 2026-10-23 (antes estaba prohibida); el efecto se llama «efecto de
    casa»."""
    text = visible_text(page)
    assert not re.search(r'\b[Pp]atrocinador(es)?\b', text), label
    assert '<details class="how" open' not in page, label
    # the adjective keeps the accent off («un solo sondeo», «por sí solo»); anything else is the adverb
    sólo = re.findall(r'(?<![Uu]n )(?<![Ee]l )(?<![Ss]í )\b[Ss]olo\b.{0,25}', text)
    assert not sólo, (label, sólo[:5])


def test_the_method_pages_do_not_name_the_automated_calls_and_the_studies_leave_them_out(events_site, fresh_app):
    """Las páginas que enumeran los tipos de encuestadora excluidos (`DROP_MTYPES`) nombran los dos, agregadores y
    paneles abiertos. Las llamadas automáticas, fuera del 2026-11-12 al 2026-11-30, entran en el promedio sin
    descuento (decisión de Luis del 2026-12-01: con la cercanía medida sobre los días de campo, el ×0,13 del 30-11
    castigaba dos veces) y, como no tienen regla propia, /metodo/promedio y /metodo/rating no las nombran (Luis,
    2026-12-01: ni un punto aparte ni decir que no se penalizan); los dos estudios, que se registraron sin ellas,
    siguen sin ellas y lo dicen."""
    publish_study(fresh_app.fs, study='rebano')
    publish_study(fresh_app.fs, study='voto-oculto')
    listed = {
        '/metodo/promedio': (
            'Dejamos fuera los paneles online abiertos.',
            'Cuentan todas las entregas de la encuestadora, también las que el promedio descarta porque su trabajo de '
            'campo se solapa con una posterior',
            'sin agregadores ni paneles. El tope'),
        '/metodo/rating': (
            'Dejamos fuera los agregadores y los paneles en línea abiertos.',
            'sus errores se calculan igualmente y se muestran en su perfil, a título informativo. Dejamos fuera los '
            'sondeos de la veda',
            'Los agregadores y los paneles en línea abiertos no reciben',
            'Los agregadores y los paneles en línea abiertos quedan fuera, porque no tienen rating.'),
        '/analisis/rebano': (
            'Quedan fuera el CIS, los agregadores, los paneles abiertos y los sondeos por llamadas automáticas.',
            'sin agregadores, paneles abiertos ni llamadas automáticas'),
        '/analisis/voto-oculto': ('Sin agregadores, paneles abiertos ni llamadas automáticas.',),
    }
    for path, phrases in listed.items():
        status, _, body = call(events_site, path)
        text = re.sub(r'\s+', ' ', visible_text(html(body)))
        assert status == 200, path
        for phrase in phrases:
            assert phrase in text, (path, phrase)
    # no type is discounted
    from mtpy.lib.mtypes import MTYPE_WEIGHTS
    assert MTYPE_WEIGHTS == {}
    # the two method pages say nothing of the automated calls: neither left out, nor discounted, nor «como las demás»
    for path in ('/metodo/promedio', '/metodo/rating'):
        page = html(call(events_site, path)[2])
        text = re.sub(r'\s+', ' ', visible_text(page))
        assert 'llamadas automáticas' not in text.lower(), path
        assert 'SW Demoscopia: responde quien decide no colgar' not in text, path
        for phrase in ('con el peso multiplicado por', 'descuento fijo', 'un factor más, fijo', 'con el peso reducido',
                       'aparece una columna más, Método', 'sin un descuento propio'):
            assert phrase not in text, (path, phrase)
        assert 'llamadas automáticas: 0,13' not in page, path
    promedio = html(call(events_site, '/metodo/promedio')[2])
    assert 'id="weights-method-col" hidden title="El descuento del tipo de sondeo; 1 si no lleva"' in promedio


def test_public_wording_uses_encuestadora_and_medio_and_short_names(events_site, fresh_app):
    # the two studies, published so their pages render (the fixture of the events does not write them)
    publish_study(fresh_app.fs)
    publish_study(fresh_app.fs, study='sesgo-cis')
    publish_study(fresh_app.fs, study='rebano')
    publish_study(fresh_app.fs, study='voto-oculto')
    publish_study(fresh_app.fs, study='andorra')
    publish_study(fresh_app.fs, study='perfil-voto')
    for path, query in (('/', ''), ('/es', ''), ('/elecciones', ''),
                        ('/elecciones', 'scope=es&date=2023-07-23'), ('/metodo', ''), ('/metodo/promedio', ''),
                        ('/metodo/escanos', ''), ('/metodo/rating', ''), ('/metodo/backtest', ''),
                        ('/analisis/voto-cera', ''), ('/analisis/sesgo-cis', ''), ('/analisis/rebano', ''),
                        ('/analisis/voto-oculto', ''), ('/analisis/andorra', ''), ('/analisis/perfil-voto', '')):
        status, _, body = call(events_site, path, query=query)
        assert status == 200 or not path.startswith('/analisis'), path
        assert_public_wording(html(body), path + '?' + query)
    for path in ('/es', '/'):
        page = html(call(events_site, path)[2])
        # the party cards of Promedios show the full name under the initials (phase 8); nothing else does
        without_cards = re.sub(r'<div class="fl"[^>]*>[^<]*</div>', '', page)
        assert 'Partido Popular' not in visible_text(without_cards) and 'title="Partido Popular"' in page, path
    # routes, ids and file names keep their names
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    assert '/casas/gad3' in page
    source = open(os.path.join(pages.TEMPLATES_DIR, 'elecciones.html'), encoding='utf-8').read()
    assert '<select name="casa">' in source and "'/casas'" in source


def test_houses_pages_use_encuestadora(houses):
    for path in ('/casas', '/casas/gad3', '/casas/nueva'):
        page = html(call(houses, path, query='scope=es')[2])
        assert_public_wording(page, path)
        assert '/dist/js/pages/casas.js' in page
    page = html(call(houses, '/casas')[2])
    assert '<title>Ranking de encuestadoras: cuáles aciertan más · Demoscopio</title>' in page
    assert 'aria-current="page">Ranking Encuestadoras</a>' in page
    status, _, body = call(houses, '/casas', query='id=999')
    assert status == 404 and 'Encuestadora no encontrada' in html(body)


def test_menu_labels_and_titles(api):
    page = html(call(api, '/elecciones')[2])
    assert '>Histórico Errores</a>' in page and '>Ranking Encuestadoras</a>' in page
    assert '<title>Errores de las encuestas en las elecciones pasadas · Demoscopio</title>' in page
    assert [entry['label'] for entry in pages.PAGES] == ['Inicio', 'Histórico Errores', 'Ranking Encuestadoras',
                                                          'Análisis', 'Método']


def test_event_bar_has_no_mode_control_and_the_title_shows_today(api, fresh_app):
    from datetime import datetime
    from mtpy.lib.pages.filters import _madrid_tz
    today = pages.fmt_date(datetime.now(_madrid_tz()).date().isoformat())
    for path in ('/es',):
        # the run of the fixture is 52 days from the election, so its default is Elección: Hoy is asked for
        page = html(call(api, path, query='mode=nowcast')[2])
        bar = page[page.index('id="event-bar"'):page.index('<main')]
        # the district form keeps `mode` hidden: no radio and nothing in the bar
        assert 'type="radio" id="mode-' not in page and 'name="mode"' not in bar, path
        assert 'mode-help' not in page and 'id="event-controls"' not in page, path
        assert '¿Qué cambia entre Hoy y Elección?' not in page and 'class="segmented"' not in page, path
        assert 'stimación a ' + today in page, path
        # without JS the bar still has the title, the date and the index of sections
        assert 'Elecciones generales' in bar and '29 nov 2026' in bar and '<a href="#promedio">Promedio</a>' in bar
        # "Estimación a" is only ever followed by today; the footer names the publication date otherwise
        assert set(re.findall(r'[Ee]stimación a (\d+ \w+ \d{4})', page)) == {today}, path
        footer = page[page.index('<footer'):]
        assert 'Actualizado: {} (8 oct 2026)'.format(RUN) in footer and 'Estimación' not in footer, path
    write_bundle(fresh_app.fs, run_id=OLDER_RUN, manifest=False)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es', query='run=' + OLDER_RUN + '&mode=nowcast')[2])
    assert 'estimación del 8 oct 2026' in page and 'Estimación a ' + today not in page  # run_at of the fixture
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert '<span class="pill event-run">Run del 8 oct 2026</span>' in bar and '<form' not in bar
    # without `?mode=` the run opens in Elección (2026-10-25), with the mode kept in the district form and still no
    # control
    page = html(call(api, '/es')[2])
    assert 'pronóstico para el 29 nov 2026' in page and '<input type="hidden" name="mode" value="forecast">' in page
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert 'name="mode"' not in bar and 'Estimación a ' + today not in page


def test_frozen_site_has_no_control_and_shows_the_forecast(api, fresh_app):
    writer = bundle.BundleWriter(fresh_app.fs)
    publish.update_manifest(writer, {'es': publish.latest_entry(fixture_data('headline') | {'run_id': RUN})},
                            freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    for path in ('/es',):
        page = html(call(api, path)[2])
        bar = page[page.index('id="event-bar"'):page.index('<main')]
        assert 'ronóstico definitivo para el 29 nov 2026' in page, path
        assert 'type="radio" id="mode-' not in page and 'name="mode"' not in bar, path
        assert 'id="event-controls"' not in page, path


def test_frozen_nowcast_link_keeps_the_run_date_in_the_title(api, fresh_app):
    from datetime import date
    writer = bundle.BundleWriter(fresh_app.fs)
    publish.update_manifest(writer, {'es': publish.latest_entry(fixture_data('headline') | {'run_id': RUN})},
                            freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es', query='mode=nowcast')[2])
    assert 'estimación del' in page
    assert 'Estimación a {}'.format(pages.fmt_date(date.today().isoformat())) not in page


def test_title_of_shows_today_in_the_nowcast():
    from datetime import date
    meta = {'as_of': '2026-10-08', 'event_date': '2026-11-29', 'run_at': '2026-10-08T12:00:00Z'}
    today = date(2026, 10, 13)
    assert pages.title_of('nowcast', meta, False, False, True, today=today) == 'Estimación a 13 oct 2026'
    assert pages.title_of('nowcast', meta, False, True, True, today=today) == 'Estimación a 13 oct 2026'
    assert pages.title_of('nowcast', meta, False, True, False, today=today) == 'Estimación del 8 oct 2026'
    assert pages.title_of('forecast', meta, False, False, True, today=today) == 'Pronóstico para el 29 nov 2026'


def test_promedios_controls_in_two_rows_and_the_polls_table_by_name(api):
    page = html(call(api, '/es')[2])
    assert page.index('id="series-view"') < page.index('id="series-window"')
    before = page[:page.index('id="polls"')]
    # the only pills before the polls are the parties of the majority calculator
    assert '<label class="pill"' not in page[:page.index('id="coalition"')] and 'data-all' not in before and 'data-none' not in before
    assert '<th scope="col" class="f l" data-key="pollster"><button type="button" class="sort">Encuestadora</button></th>' in page and '<th scope="col">Casa</th>' not in page
    data = initial(call(api, '/es')[2])
    assert data['polls']['polls'][0]['name'] and 'sample_size' in data['polls']['polls'][0]


def test_promedios_legend_is_the_party_selector_and_the_house_chart_has_its_own_controls(api):
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    assert 'id="series-parties"' not in page and 'id="series-blocks"' not in page
    assert 'name="party"' not in page[:page.index('id="polls"')]  # the chips of the polls table are not the legend
    assert re.search(r'<fieldset id="pollster-view" class="[^"]*">', page) and re.search(r'<fieldset id="pollster-window" class="[^"]*">', page)
    assert 'name="pview" value="partidos" checked' in page and 'name="pwindow" value="all" checked' in page and 'name="pwindow" value="3m"' in page
    assert page.index('id="pollster-window"') < page.index('id="pollster-select"')
    assert 'Pulsa un partido de la leyenda' in page and 'Tiene su propia ventana y vista' in page


def test_series_charts_say_the_axis_follows_what_is_shown(events_site):
    """El eje vertical del promedio ya no arranca en cero (Luis, 2026-10-19): lo dicen las tres tarjetas que lo dibujan;
    con marcas de 5 en 5 y la misma escala en las tres capas, y el rating de la casa en cada punto (2026-10-28)."""
    promedios = re.sub(r'\s+', ' ', html(call(events_site, '/es')[2]))
    detail = re.sub(r'\s+', ' ', html(call(events_site, '/elecciones/es/generales/2023-07')[2]))
    assert promedios.count('El eje vertical no empieza en cero') == 1 and 'el eje vertical se ajusta a lo que queda a la vista' in promedios
    assert detail.count('El eje vertical no empieza en cero') == 1
    for page in (promedios, detail):
        assert 'con marcas de 5 en 5 puntos y la misma escala con Sondeos, Promedio o Ambos' in page
        assert 'se ve entero, con la muestra y el rating de la casa' in page


def test_poll_name_follows_the_loader_rule():
    assert pages.poll_name({'pollster': 'GAD3', 'sponsor': 'ABC'}) == 'GAD3 / ABC'
    assert pages.poll_name({'pollster': 'GAD3', 'sponsor': None}) == 'GAD3'
    assert pages.poll_name({'pollster': 'GAD3', 'sponsor': ''}) == 'GAD3'
    assert pages.poll_name({'pollster': 'GAD3'}) == 'GAD3'


def test_ink_color_is_dark_on_light_colours_and_white_on_dark_ones():
    assert pages.ink_color('#adcfef') == '#111' and pages.ink_color('#baf73e') == '#111'
    assert pages.ink_color('#ffffff') == '#111' and pages.ink_color('#fff') == '#111'
    assert pages.ink_color('#1d84ce') == '#fff' and pages.ink_color('#ef1c27') == '#fff'
    assert pages.ink_color(pages.OTHERS_COLOR) == '#fff' and pages.ink_color('#000') == '#fff'
    assert pages.ink_color('#adcfef80') == '#111'  # the alpha is ignored
    assert pages.ink_color('garbage') == '#fff' and pages.ink_color(None) == '#fff'
    assert pages.environment().filters['ink'] is pages.ink_color


def test_event_page_pills_carry_the_ink_of_their_colour(api):
    page = html(call(api, '/es')[2])
    # the pills of the calculator and the chips of the parties of «Todas las encuestas»
    for match in re.finditer(r'<label class="(?:pill|chip)" style="--pill-color: (#[0-9a-fA-F]+); --pill-ink: (#[0-9a-f]+)"',
                             page):
        assert match.group(2) == pages.ink_color(match.group(1))
    coloured = len(re.findall(r'<label class="(?:pill|chip)" style="--pill-color: ', page))
    assert len(re.findall(r'--pill-ink: ', page)) == coloured and page.count('<label class="pill"') > 0


def test_promedios_results_switch_between_parties_and_blocks_from_the_hemicycle_card(api):
    """Un solo par hemiciclo/tabla: la vista Partidos/Bloques vive en la tarjeta del hemiciclo y la tabla de bloques
    de «Resultados» sale oculta del servidor (sin JS se ven los partidos)."""
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    hemi = page[page.index('id="hemicycle-card"'):page.index('<section class="card" id="seats"')]
    assert re.search(r'<fieldset id="results-view" class="seg" hidden>', hemi)
    assert 'name="rview" value="partidos" checked' in hemi and 'name="rview" value="bloques"' in hemi
    assert 'Con la vista Bloques' in hemi and page.count('name="rview" value="bloques"') == 1
    assert '<div id="seats-blocks" hidden>' in page and '<div id="seats-parties">' in page


def test_promedios_hemicycle_card_offers_a_download_button_hidden_without_js(api):
    """El hemiciclo se descarga como PNG firmado: el botón va en la cabecera de la tarjeta, oculto sin JS, y lleva
    en sus atributos el título (la elección y su fecha), el subtítulo (el gráfico y la fecha de la estimación), la
    firma (dominio del sitio y usuario de X del autor) y el nombre del fichero (sitio, gráfico, ámbito y fecha del
    run)."""
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    hemi = page[page.index('id="hemicycle-card"'):page.index('id="hemicycle"')]
    button = re.search(r'<header class="card-head"><div class="card-tools"><button type="button" class="tool-btn" '
                       r'id="hemicycle-download" hidden((?: data-\w+="[^"]*")+)>(.*?)</button></div><h2>Hemiciclo ', hemi)
    assert button, hemi
    attrs = dict(re.findall(r'data-(\w+)="([^"]*)"', button.group(1)))
    assert attrs['title'] == 'Elecciones generales · 29 nov 2026'
    assert attrs['subtitle'] == 'Hemiciclo · Pronóstico para el 29 nov 2026', attrs  # Elección: the run is 52 days away
    assert attrs['sign'] == 'demoscopio.es · @luis_sancho'
    assert attrs['file'] == 'demoscopio-hemiciclo-es-2026-10-08.png'
    assert set(attrs) == {'title', 'subtitle', 'sign', 'file'}
    assert button.group(2) == '<svg aria-hidden="true"><use href="#i-download"/></svg>Descargar'
    assert 'id="i-download"' in page  # the icon is in the sprite
    # the subtitle follows the mode and the file the scope
    nowcast = html(call(api, '/es', query='mode=nowcast')[2]).replace('\n', ' ')
    assert re.search(r'data-subtitle="Hemiciclo · Estimación a \d+ \w+ 2026"', nowcast)
    # the other hemicycles (home, election detail) have no button
    assert 'hemicycle-download' not in html(call(api, '/')[2])


def test_promedios_series_card_offers_a_download_button_hidden_without_js(api):
    """El promedio de sondeos se descarga como PNG firmado (Luis, 2026-10-21), con el mismo botón que el hemiciclo:
    el subtítulo nombra el gráfico (con la proyección en el modo Elección) y el fichero, el promedio."""
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    card = page[page.index('id="series"'):page.index('id="series-chart"')]
    button = re.search(r'<header class="card-head"><div class="card-tools"><button type="button" class="tool-btn" '
                       r'id="series-download" hidden((?: data-\w+="[^"]*")+)>(.*?)</button></div><h2>Promedio de sondeos ', card)
    assert button, card
    attrs = dict(re.findall(r'data-(\w+)="([^"]*)"', button.group(1)))
    assert attrs['title'] == 'Elecciones generales · 29 nov 2026'
    assert attrs['subtitle'] == 'Promedio de sondeos y proyección · Pronóstico para el 29 nov 2026', attrs  # Elección
    assert attrs['sign'] == 'demoscopio.es · @luis_sancho'
    assert attrs['file'] == 'demoscopio-promedio-es-2026-10-08.png'
    assert button.group(2) == '<svg aria-hidden="true"><use href="#i-download"/></svg>Descargar'
    nowcast = html(call(api, '/es', query='mode=nowcast')[2]).replace('\n', ' ')
    assert re.search(r'data-subtitle="Promedio de sondeos · Estimación a \d+ \w+ 2026"', nowcast)


def download_attrs(page, button_id, heading):
    """Atributos `data-*` del botón de descarga `button_id` de una cabecera de tarjeta cuyo título empieza por
    `heading`, o None si no está."""
    button = re.search(r'<header class="card-head"><div class="card-tools"><button type="button" class="tool-btn" '
                       r'id="%s" hidden((?: data-\w+="[^"]*")+)>.*?</button></div><h2>%s' % (button_id, re.escape(heading)), page)
    return dict(re.findall(r'data-(\w+)="([^"]*)"', button.group(1))) if button else None


def test_promedios_pollster_card_offers_a_download_button_named_after_the_house_in_js(events_site):
    """La encuestadora frente al promedio también se descarga (Luis, 2026-10-21): el servidor deja el subtítulo
    sin la casa, que el JS antepone con la elegida, y el JS le añade al fichero su nombre."""
    page = html(call(events_site, '/es')[2]).replace('\n', ' ')
    attrs = download_attrs(page, 'pollster-download', 'Una encuestadora frente al promedio')
    assert attrs, page[page.index('id="pollster"'):page.index('id="pollster"') + 800]
    assert attrs['title'] == 'Elecciones generales · 29 nov 2026'
    assert attrs['subtitle'] == 'frente al promedio · Pronóstico para el 29 nov 2026', attrs  # Elección by default
    assert attrs['file'] == 'demoscopio-encuestadora-es-2026-10-08.png' and attrs['sign'] == 'demoscopio.es · @luis_sancho'


def test_eleccion_series_card_offers_a_download_button(events_site):
    """El promedio del detalle de una elección pasada se descarga con el nombre y la fecha de la elección, el
    horizonte al que se congeló y el resultado (sin serie no hay botón: el test del aviso)."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2]).replace('\n', ' ')
    attrs = download_attrs(page, 'series-download', 'Promedio de sondeos')
    assert attrs == {'title': 'Generales 2023 · 23 jul 2023', 'subtitle': 'Promedio de sondeos a 6 días y resultado oficial',
                     'sign': 'demoscopio.es · @luis_sancho', 'file': 'demoscopio-promedio-es-2023-07-23.png'}


def test_event_page_majority_calculator_offers_a_download_button_named_after_the_parties_in_js(api):
    """La calculadora de mayorías se descarga completa (Luis, 2026-10-26): el chip, la barra y el histograma; el
    servidor deja el subtítulo sin los partidos, que el JS intercala con los marcados, y les añade al fichero su
    nombre. Los selectores de los partidos van sin el borde de la leyenda (la clase `lg`)."""
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    attrs = download_attrs(page, 'coalition-download', 'Calculadora de mayorías')
    assert attrs == {'title': 'Elecciones generales · 29 nov 2026', 'subtitle': 'Calculadora de mayorías · Pronóstico para el 29 nov 2026',
                     'sign': 'demoscopio.es · @luis_sancho', 'file': 'demoscopio-mayorias-es-2026-10-08.png'}
    assert '<fieldset class="pills" id="coalition-parties">' in page and 'pills lg' not in page


def test_casa_profile_bullseye_offers_a_download_button_with_the_filters_in_js(houses):
    """La diana del perfil se descarga como PNG firmado (Luis, 2026-10-26): el título es la encuestadora y el fichero
    lleva su slug; el JS añade al subtítulo y al fichero el ámbito y los años elegidos y el recuento de elecciones.
    Una casa sin diana no tiene botón."""
    page = html(call(houses, '/casas/gad3')[2]).replace('\n', ' ')
    attrs = download_attrs(page, 'bullseye-download', 'Diana de errores')
    assert attrs == {'title': 'GAD3', 'subtitle': 'Diana de errores', 'sign': 'demoscopio.es · @luis_sancho',
                     'file': 'demoscopio-diana-gad3.png'}
    assert download_attrs(page, 'consensus-download', 'Frente a las demás encuestadoras') == {
        'title': 'GAD3', 'subtitle': 'Frente a las demás encuestadoras', 'sign': 'demoscopio.es · @luis_sancho',
        'file': 'demoscopio-consenso-gad3.png'}
    missing = html(call(houses, '/casas/nueva')[2])
    assert 'bullseye-download' not in missing and 'consensus-download' not in missing
    assert pages.environment().filters['slug'] is pages.slugify


def test_casa_profile_without_analysis_has_no_bullseye_download(houses_without_analysis):
    assert 'bullseye-download' not in html(call(houses_without_analysis, '/casas/gad3')[2])


def test_elecciones_bullseye_offers_a_download_button_with_the_filters_in_js(history_site):
    """La diana del histórico de errores se descarga igual (Luis, 2026-10-26): el JS añade al subtítulo y al fichero
    los filtros elegidos (ámbito, elección, encuestadora, años) y el recuento de sondeos y elecciones."""
    page = html(call(history_site, '/elecciones')[2]).replace('\n', ' ')
    attrs = download_attrs(page, 'errors-download', 'Hacia dónde se equivocaron')
    assert attrs == {'title': 'Histórico de errores', 'subtitle': 'Hacia dónde se equivocaron', 'sign': 'demoscopio.es · @luis_sancho',
                     'file': 'demoscopio-diana-errores.png'}


def test_elecciones_without_analysis_has_no_bullseye_download(events_site):
    assert 'errors-download' not in html(call(events_site, '/elecciones')[2])


def test_tables_and_the_home_chip_show_probabilities_without_decimals(api):
    """Las probabilidades son partes de las simulaciones y van redondeadas al punto (Luis, 2026-11-26; hasta
    entonces, con un decimal): con 10.000 simulaciones el decimal es ruido del sorteo. El voto conserva el suyo."""
    page = html(call(api, '/es')[2])
    table = page[page.index('id="parties-table"'):page.index('</table>', page.index('id="parties-table"'))]
    rows = [re.findall(r'<td>([^<]*%)</td>', row) for row in re.findall(r'<tr>(.*?)</tr>', table, re.S)[1:]]
    assert rows and all(len(cells) == 4 for cells in rows), rows
    for vote, *probs in rows:  # % Voto and P(escaño), P(primero), P(mayoría)
        assert re.fullmatch(r'\d+,\d%', vote), vote
        assert all(re.fullmatch(r'(?:[<>] )?\d+%', cell) for cell in probs), probs
    home = html(call(api, '/')[2])
    assert re.search(r'· Derecha (?:[<>] )?\d+%</small>', home)  # the majority chip of the hero


def test_polls_table_offers_the_seats_view_only_when_a_poll_publishes_seats(api, fresh_app):
    page = html(call(api, '/es')[2])
    assert 'id="polls-mode"' not in page and 'name="pmode"' not in page  # el fixture no trae escaños
    polls = fixture_data('polls')
    polls['polls'][0]['seats'] = {'PP': [140, 142]}
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.write_json(bundle.path_part('es', RUN, 'polls'), 'polls', polls, 'es', run_id=RUN)
    webapi.site().files.clear()
    body = call(api, '/es')[2]
    page = html(body).replace('\n', ' ')
    assert re.search(r'<fieldset id="polls-mode" class="seg">', page)
    assert 'name="pmode" value="pct" checked' in page and 'name="pmode" value="esc"' in page
    assert 'value="pct" checked> % Voto</label>' in page and '% de voto' not in page  # Luis, 2026-11-05: como los demás
    assert 'en las encuestadoras que los dan, los escaños' in page and 'En la vista Escaños' in page
    assert initial(body)['polls']['polls'][0]['seats'] == {'PP': [140, 142]}


def test_bar_and_shade_filters_follow_print_ratings():
    assert pages.bar_width(82.37) == 82.4 and pages.bar_width(120) == 100 and pages.bar_width(-3) == 0
    assert pages.bar_width(None) == 0 and pages.bar_width(5, 10, 10) == 0 and pages.bar_width(1.5, 1, 2) == 50
    assert pages.bar_sides(-1.0, 2) == {'left': 25.0, 'width': 25.0, 'side': 'neg'}
    assert pages.bar_sides(0.5, 2) == {'left': 50.0, 'width': 12.5, 'side': 'pos'}
    assert pages.bar_sides(3.0, 2) == {'left': 50.0, 'width': 50.0, 'side': 'pos'}  # saturada en el límite
    assert pages.bar_sides(-9, 2) == {'left': 0.0, 'width': 50.0, 'side': 'neg'}
    for value, limit in ((0, 2), (None, 2), (float('nan'), 2), (1, 0), (True, 2)):
        assert pages.bar_sides(value, limit) == {'left': 50.0, 'width': 0.0, 'side': 'zero'}
    assert pages.shade(2, 0, 4, '#d62728') == 'rgba(214, 39, 40, 0.275)'
    assert pages.shade(9, 0, 4, '#d62728') == 'rgba(214, 39, 40, 0.55)'  # recortado al tope
    assert pages.shade(0.5, 1, 0, '#d62728') == 'rgba(214, 39, 40, 0.275)'  # el rango puede ir hacia abajo
    assert pages.shade(1.5, 1, 2, '#7f7f7f', alpha=0.4) == 'rgba(127, 127, 127, 0.2)'
    assert pages.shade(0, 0, 4, '#d62728') == 'rgba(214, 39, 40, 0.0)'
    for value, start, end, color in ((None, 0, 4, '#d62728'), (1, 2, 2, '#d62728'), (1, 0, 4, 'red'), (True, 0, 4, '#d62728')):
        assert pages.shade(value, start, end, color) == 'transparent'
    env = pages.environment()
    assert env.filters['bar'] is pages.bar_width and env.filters['sides'] is pages.bar_sides and env.filters['shade'] is pages.shade


def test_event_detail_helpers_of_the_hemicycle_and_the_split():
    assert pages.majority_of(350) == 176 and pages.majority_of(135) == 68 and pages.majority_of(0) is None
    assert pages.majority_of(None) is None and pages.majority_of(True) is None and pages.majority_of(350.0) is None
    assert pages.split_sides(['Derecha', 'Izquierda']) == {'left': 'Izquierda', 'right': 'Derecha'}
    assert pages.split_sides(['Izquierda', 'Derecha', 'Otro']) == {'left': 'Izquierda', 'right': 'Derecha'}
    assert pages.split_sides(['A', 'B']) == {'left': 'B', 'right': 'A'}  # como el cuaderno: el primero a la derecha
    assert pages.split_sides(['Derecha']) is None and pages.split_sides([]) is None
    catalog = pages.Catalog({'PSOE': {}, 'PP': {}, 'VOX': {}})
    assert pages.chart_parties(catalog, ['PP', 'VOX', 'ERC'], ['PP', 'PSOE', 'Cs', 'ERC']) == ['PSOE', 'PP', 'VOX', 'ERC', 'Cs']
    assert pages.chart_parties(catalog) == [] and pages.chart_parties(pages.Catalog(), ['Cs']) == ['Cs']


def test_rng_cell_places_the_range_the_median_and_the_majority():
    assert pages.rng_cell(118, 160, 140, 350, 176) == {'left': 33.7, 'width': 12.0, 'mark': 40.0, 'line': 50.3}
    assert pages.rng_cell(0, 4, 0, 350) == {'left': 0.0, 'width': 1.1, 'mark': 0.0, 'line': None}
    assert pages.rng_cell(300, 420, 350, 350, 176)['width'] == 14.3  # recortado a 100
    assert pages.rng_cell(None, 160, 140, 350) is None and pages.rng_cell(118, 160, None, 350) is None
    assert pages.rng_cell(118, 160, 140, 0) is None and pages.rng_cell(160, 118, 140, 350) is None
    assert pages.environment().filters['rng'] is pages.rng_cell


def test_card_subtitle_is_a_pill(api):
    page = html(call(api, '/es')[2])
    assert '<span class="pill">pronóstico para el 29 nov 2026' in page and 'mode-subtitle' not in page


def test_tabbar_links_the_five_sections_and_marks_the_active_one():
    """Promedios and Escaños are one page since 2026-11-04: the bottom bar has one entry, «Encuestas», for it; the
    method is the fifth entry since 2026-11-05 (lit on its pages); the Análisis pages light none."""
    bar = pages.tabbar('es', None, True, '?mode=forecast')
    assert [row['href'] for row in bar] == ['/', '/es?mode=forecast', '/elecciones?scope=es', '/casas', '/metodo']
    assert [row['label'] for row in bar] == ['Inicio', 'Encuestas', 'Histórico', 'Ranking', 'Método']
    assert [row['active'] for row in bar] == [False, True, False, False, False]
    assert [row['icon'] for row in bar] == ['home', 'line', 'target', 'trophy', 'help']
    bar = pages.tabbar('es-md', '/casas', False, '')
    assert bar[1]['href'] == '/es-md' and bar[2]['href'] == '/elecciones?scope=es-md' and bar[3]['active']
    assert [row['active'] for row in pages.tabbar('es', '/metodo', False, '')] == [False, False, False, False, True]
    assert not any(row['active'] for row in pages.tabbar('es', '/analisis', False, ''))
    assert pages.chamber_text('es', {'n_seats': 350}) == 'Congreso, 350 escaños'
    assert pages.chamber_text('es-md', {'n_seats': 135}) == 'Parlamento, 135 escaños'
    assert pages.chamber_text('es', {}) is None


def test_header_is_compact_and_the_pages_carry_the_tabbar_and_the_icons(api):
    page = html(call(api, '/es')[2])
    assert 'brand-tagline' not in page and '<meta name="description"' in page
    assert '<svg hidden aria-hidden="true"' in page and page.index('<symbol id="i-home"') < page.index('<main')
    assert 'ico-btn' not in page  # the method moved from the round button of the header to the tab bar (2026-11-05)
    bar = re.search(r'<nav class="tabbar" aria-label="Secciones">(.*?)</nav>', page, re.S).group(1)
    assert bar.count('<a ') == 5 and '/escanos' not in bar and '<use href="#i-trophy"' in bar
    assert '<a href="/metodo"><svg aria-hidden="true"><use href="#i-help"/></svg>Método</a>' in bar
    assert re.search(r'<a class="on" href="/es\?mode=forecast" aria-current="page"><svg[^>]*><use href="#i-line"/></svg>'
                     r'Encuestas</a>', bar)
    assert page.index('</footer>') < page.index('<nav class="tabbar"')


def test_tabbar_has_five_entries(houses):
    """In the event page the bottom bar has Inicio, Encuestas, Histórico, Ranking and Método, Encuestas lit; in
    /casas, Ranking."""
    def entries(path):
        page = html(call(houses, path)[2])
        bar = re.search(r'<nav class="tabbar" aria-label="Secciones">(.*?)</nav>', page, re.S).group(1)
        return re.findall(r'<a( class="on")? href="[^"]*"( aria-current="page")?><svg[^>]*><use href="#i-\w+"/></svg>'
                          r'([^<]+)</a>', bar)

    assert entries('/es') == [('', '', 'Inicio'), (' class="on"', ' aria-current="page"', 'Encuestas'),
                              ('', '', 'Histórico'), ('', '', 'Ranking'), ('', '', 'Método')]
    assert [label for on, _, label in entries('/casas') if on] == ['Ranking']


def test_event_bar_names_the_chamber_and_the_publication(api):
    page = html(call(api, '/es')[2])
    assert '<h2>Elecciones generales<small>29 nov 2026 · ' in page and 'Congreso, 350 escaños</small></h2>' in page
    assert '<span class="pill brand">Pronóstico para el 29 nov 2026</span>' in page  # Elección: 52 days away
    assert 'Actualizado: 8 oct 2026 · 120 sondeos' in page and 'Publicación del' not in page
    assert 'class="seg lg event-index"' in page and '<a href="#promedio">Promedio</a>' in page


def test_error_page_has_no_tabbar(api):
    status, _, body = call(api, '/nope')
    assert status == 404 and 'class="tabbar"' not in html(body) and '<svg hidden aria-hidden="true"' not in html(body)


def test_party_cards_cover_every_party_of_the_summary_by_seats():
    """Luis, 2026-10-30: las tarjetas son todos los partidos en liza (los del resumen), no sólo los de `bmaps.main`,
    por escaños y el voto para los empates, como el listado de territorios; van en un carrusel."""
    summary = {'parties': [{'name': 'PP', 'seats': 135, 'pct': 33.1}, {'name': 'CC', 'seats': 1, 'pct': 0.4},
                           {'name': 'BNG', 'seats': 1, 'pct': 0.9}, {'name': 'PSOE', 'seats': 110, 'pct': 26.4}]}
    meta = fixture_data('meta') | {'parties': [{'name': n, 'fullname': n, 'color': '#123456', 'block': 'Derecha'} for n in ('PP', 'CC', 'BNG', 'PSOE')],
                                   'bmaps': {'main': ['PP']}}
    cards = pages.party_cards(summary, meta, pages.Catalog(meta), None)
    assert [card['name'] for card in cards] == ['PP', 'PSOE', 'BNG', 'CC'] and [card['rank'] for card in cards] == [1, 2, 3, 4]
    assert cards[3]['seats'] == 1 and cards[3]['pct'] == 0.4 and cards[3]['delta_seats'] is None


def test_promedios_opens_with_the_kpis_and_the_party_cards(events_site):
    page = html(call(events_site, '/es')[2])
    assert page.index('id="kpis"') < page.index('id="pcards"') < page.index('id="series"')
    # the cards slide sideways in a carousel with two arrows, hidden until the script finds an overflow
    carousel = page[page.index('<div class="pcarousel"'):page.index('id="series"')]
    assert carousel.index('class="pc-arrow prev"') < carousel.index('id="pcards"') < carousel.index('class="pc-arrow next"')
    assert re.search(r'<button type="button" class="pc-arrow prev" aria-label="Partidos anteriores"[^>]*\bhidden\b', carousel)
    assert re.search(r'<button type="button" class="pc-arrow next" aria-label="Partidos siguientes"[^>]*\bhidden\b', carousel)
    kpis = re.findall(r'<div class="kpi"><div class="l">([^<]+)</div>', page)
    assert kpis == ['Primer partido', 'Escaños del líder', 'Mayoría absoluta', 'Sondeos del ciclo', 'Último sondeo']
    flat = page.replace('\n', '')
    assert '<div class="v" style="color: #1d84ce">PP<small>33,1% del voto</small></div>' in flat
    assert '135<small>de 350</small>' in flat and 'Rango 95%: 120–150' in page
    assert '<div class="s">PP: 135 escaños</div>' in page and '41%<small>Derecha</small>' in flat
    assert '120<small>de 15 encuestadoras</small>' in flat and '5 oct<small>Sigma Dos</small>' in flat
    card = re.search(r'<article class="pc" style="--c: #1d84ce" data-name="PP">(.*?)</article>', page, re.S).group(1)
    assert '<span class="rk">1.º</span>' in card
    # la flecha junto a cada cifra, en una rejilla que alinea «escaños» y «voto» debajo: 135 − 160 = ▼ 25;
    # 33,1 − 33,06 = +0,04 → sin cambio, un guion (Luis, 2026-10-17)
    assert ('<div class="fig" title="Flechas: frente al resultado del 23 jul 2023"><div class="big"><b>135</b><span class="dlt down">▼ 25</span></div>'
            '<div class="big"><span>33,1%</span><span class="dlt flat">–</span></div><div class="lb">escaños</div><div class="lb">voto</div></div>') in card
    assert 'vs 2023' not in card and 'class="dl"' not in card
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    # la flecha va en su color, sin píldora, en las tablas; en blanco sobre el color del partido en las tarjetas
    assert '.dlt.up { color: #2ca02c; }' in css and '.dlt.down { color: #d62728; }' in css and '.pc .big .dlt {' in css
    assert 'border-radius' not in css[css.index('.dlt {'):css.index('.dlt.flat')]
    assert 'class="spark"' in card and 'Último año' in card
    # sin la banda gris del líder bajo el hemiciclo (Luis, 2026-10-19): las tarjetas y la tabla ya lo dicen
    assert 'class="lead-strip"' not in page


def test_promedios_party_table_draws_the_seat_range_without_a_vote_bar(api):
    page = html(call(api, '/es')[2])
    table = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    # la barra del voto era redundante con la cifra (Luis, 2026-10-19); tampoco en la tabla de bloques
    assert 'class="bar"' not in table and 'Barra del voto' not in page
    assert 'class="rng"' in table and 'left: 34.3%; width: 8.6%' in table and 'calc(38.6% - 1px)' in table and '<u style="left: 50.3%"></u>' in table
    assert '120–150' in table and '<th scope="col" class="l">Rango 95%</th>' in table


def three_block_summary(otros_seats=200):
    """Summary of the fixture with the three blocks of a new run (Izquierda, Derecha, Otros) in the published order;
    the probability of a majority belongs to the two blocks of ``vs`` and Otros has none."""
    summary = fixture_data('summary')
    template = summary['blocks'][0]
    summary['blocks'] = [dict(template, name='Izquierda', pct=30.0, seats=70, seats_lo=60, seats_hi=80, p_majority=0.0),
                         dict(template, name='Derecha', pct=33.1, seats=80, seats_lo=70, seats_hi=90, p_majority=0.41),
                         dict(template, name='Otros', pct=36.9, seats=otros_seats, seats_lo=190, seats_hi=210, p_majority=None)]
    summary['vs'] = summary['blocks'][:2]
    summary['p_majority'] = {'Izquierda': 0.0, 'Derecha': 0.41}
    return summary


def write_summary(fs, summary):
    """Replace the summary of every mode of the fixture run."""
    writer = bundle.BundleWriter(fs)
    for mode in bundle.MODES:
        writer.write_json(bundle.path_part('es', RUN, 'summary', mode), 'summary', summary, 'es', run_id=RUN, mode=mode)
    webapi.site().manifest_cache_clear()


def test_event_page_blocks_table_lists_the_three_blocks_and_dashes_the_majority_of_otros(api, fresh_app):
    write_summary(fresh_app.fs, three_block_summary())
    promedios = html(call(api, '/es')[2])
    table = re.search(r'<table id="blocks-table">(.*?)</table>', promedios, re.S).group(1)
    # by seats, as the parties (Luis, 2026-11-09): Otros 200, Derecha 80, Izquierda 70
    assert re.findall(r'</span>(\w+)</span></td>', table) == ['Otros', 'Derecha', 'Izquierda']
    rows = re.findall(r'<tr>(.*?)</tr>', table, re.S)[1:]
    assert [re.search(r'</span>(\w+)</span>', row).group(1) for row in rows] == ['Otros', 'Derecha', 'Izquierda']
    assert 'background-color: {}'.format(pages.OTHERS_COLOR) in rows[0]
    assert re.findall(r'<td>([^<]*)</td>\s*$', rows[0].strip(), re.S) == ['–']  # P(mayoría) of Otros, on the event page
    assert re.findall(r'<td>([^<]*)</td>\s*$', rows[1].strip(), re.S) == ['41%']


def test_event_page_blocks_table_caption_names_the_parties_of_each_block(api, fresh_app):
    """La cabecera de la tabla de bloques dice qué partidos entran en cada uno, con el punto de su color (Luis,
    2026-11-09: en la tabla de Resultados, no bajo el selector del hemiciclo); Otros no sale, se sobreentiende."""
    write_summary(fresh_app.fs, three_block_summary())
    meta = fixture_data('meta')
    meta['bmaps'] = dict(meta['bmaps'], blocks={'Izquierda': ['PSOE', 'SUMAR'], 'Derecha': ['PP', 'VOX', 'SALF'], 'Otros': ['PNV']})
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_part('es', RUN, 'meta'), 'meta', meta, 'es', run_id=RUN)
    webapi.site().manifest_cache_clear()
    table = re.search(r'<table id="blocks-table">(.*?)</table>', html(call(api, '/es')[2]), re.S).group(1)
    caption = re.search(r'<caption[^>]*>(.*?)</caption>', table, re.S).group(1)
    items = re.findall(r'<strong>([^<]*)</strong>([^<]*)</span>', caption)
    assert items == [('Izquierda:', ' PSOE + SUMAR'), ('Derecha:', ' PP + VOX + SALF')]
    assert caption.count('class="dot"') == 2 and 'Otros' not in caption


def test_block_members_joins_the_parties_with_plus_signs():
    from mtpy.lib.pages.promedios import block_members
    assert block_members({'Izquierda': ['PSOE', 'FA', 'UP'], 'Nadie': [], 'Otros': []}) == {'Izquierda': 'PSOE + FA + UP'}
    assert block_members({'Derecha': ['PP'], 'Otros': ['PNV', 'ERC']}) == {'Derecha': 'PP'}
    assert block_members(None) == {} and block_members([]) == {}


def test_promedios_majority_kpi_keeps_the_vs_block_when_otros_has_the_most_seats(api, fresh_app):
    write_summary(fresh_app.fs, three_block_summary(otros_seats=250))
    page = html(call(api, '/es')[2]).replace('\n', ' ')
    kpi = re.search(r'<div class="l">Mayoría absoluta</div>(.*?)</div>\s*</div>', page, re.S).group(1)
    assert 'Derecha' in kpi and 'Otros' not in kpi and '41%' in kpi


def test_promedios_without_polls_part_and_with_an_unknown_party_still_renders(api, fresh_app, tmp_path):
    summary = fixture_data('summary')
    summary['parties'].append(dict(summary['parties'][0], name='XX', seats=3, pct=1.0, seats_lo=0, seats_hi=5, p_first=0))
    summary['totals']['XX'] = 3
    writer = write_bundle(fresh_app.fs)
    for mode in bundle.MODES:  # the page reads the summary of its default mode (Elección for a run 52 days away)
        writer.write_json(bundle.path_part('es', RUN, 'summary', mode), 'summary', summary, 'es', run_id=RUN, mode=mode)
    os.remove(os.path.join(str(tmp_path), bundle.PREFIX, bundle.path_part('es', RUN, 'polls')))
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/es')
    page = html(body)
    assert status == 200 and '<div class="l">Último sondeo</div>' not in page and 'id="kpis"' in page  # the footer keeps the date
    assert 'style="--c: #9e9e9e" data-name="XX"' in page  # every party has a card since 2026-10-30; the unknown one in grey
    assert 'background: #9e9e9e' in re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)


def test_home_hero_is_the_national_scope_with_its_figures(api):
    page = html(call(api, '/')[2])
    flat = page.replace('\n', '')
    assert '<h1 class="hero-t">' in page and 'un solo <em>promedio</em>.' in page and pages.inicio.INTRO in page
    assert 'Generales · 29 nov 2026 · ' in page and 'id="hero-card"' in page and 'class="flag"' in page
    assert 'Congreso de los Diputados · 350 escaños · 29 nov 2026' in page
    assert '<b style="color: #1d84ce">135</b>' in flat and 'primer partido con el <strong>33,1%</strong>' in page
    bar = re.search(r'<div class="seatbar" id="hero-seatbar">(.*?)<div class="chips">', page, re.S).group(1)
    assert '<i style="width: 38.6%; background: #1d84ce" title="PP 135"></i>' in bar and 'left: 50.3%' in bar
    assert 'Derecha 135' in bar
    # con p < 0,5 el chip va en gris: "Sin mayoría clara · Derecha 41%" (D4); con p >= 0,5, `.chip.ok`
    assert '<span class="chip">Sin mayoría clara <small>· Derecha 41%</small></span>' in flat
    assert 'href="/es">Ver el promedio' in page and 'class="btn" href="/es#resultados">Escaños' in page
    assert 'Actualizado: 8 oct 2026 · 120 sondeos de 15 encuestadoras' in page
    assert 'id="hemicycle-mini"' in page and '/dist/js/pages/inicio.js' in page
    data = initial(call(api, '/')[2])
    assert data == {'hero': {'seats': {'PP': 135}, 'colors': {'PP': '#1d84ce'}, 'fullnames': {'PP': 'Partido Popular'},
                             'order': ['PP'], 'n_seats': 350, 'majority': 176, 'deltas': {}, 'results_year': None}}
    polls = re.search(r'<div class="plist" id="latest-polls">(.*?)</div>\s*</section>', page, re.S).group(1)
    assert polls.count('class="pr"') == FIXTURE_POLLS and '<b>5</b>oct' in polls and 'Sigma Dos' in polls and '33,1%' in polls


def test_home_leads_a_held_election_to_its_results(api, monkeypatch):
    """Celebrada la elección y publicada como elección pasada, la tarjeta de Inicio lleva a sus resultados y deja el
    pronóstico como segundo botón (Luis, 2026-12-02); antes de votar, o sin publicar, sigue en el promedio."""
    site = webapi.site()
    monkeypatch.setattr(type(site), 'events', lambda self, scope: ['2023-07-23', '2026-11-29'] if scope == 'es' else [])
    rows = site.scopes()['scopes']
    card = next(card for card in pages.inicio.event_cards(rows, today=date(2026, 12, 2)) if card['code'] == 'es')
    assert card['results_href'] == '/elecciones/es/generales/2026-11' and card['href'] == '/es'
    before = next(card for card in pages.inicio.event_cards(rows, today=date(2026, 11, 29)) if card['code'] == 'es')
    assert before['results_href'] is None
    page = html(call(api, '/')[2])
    assert 'class="btn pri" href="/elecciones/es/generales/2026-11">Ver los resultados' in page
    assert 'class="btn" href="/es">Pronóstico</a>' in page and 'Ver el promedio' not in page
    monkeypatch.setattr(type(site), 'events', lambda self, scope: ['2023-07-23'])
    assert next(card for card in pages.inicio.event_cards(rows, today=date(2026, 12, 2))
                if card['code'] == 'es')['results_href'] is None


def test_home_shows_the_result_of_a_held_election_against_the_one_before(api, fresh_app):
    """Celebrada y publicada, la tarjeta de Inicio enseña el resultado oficial y no el pronóstico: escaños y voto del
    primer partido, la barra, el chip de la mayoría sin probabilidad y las flechas frente a la elección anterior, nunca
    frente a sí misma (Luis, 2026-12-02)."""
    write_event(fresh_app.fs, date='2023-07-23', model=False)
    write_event(fresh_app.fs, date='2026-11-29', model=False)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    flat = re.sub(r'\s+', ' ', page)
    assert 'Resultado' in flat and 'Pronóstico definitivo' not in flat
    assert '<b style="color: #1d84ce">160</b>' in flat and 'primer partido con el <strong>33,1%</strong>' in flat
    assert '<span class="chip ok">Derecha 200 escaños <small>· mayoría absoluta</small></span>' in flat
    assert 'vs 2023' in flat and 'vs 2026' not in flat
    assert 'Escrutinio' in flat and 'participación del 66,6%' in flat and 'Actualizado: 8 oct' not in flat
    assert 'Resultado de las generales' in flat and 'escaños del resultado por partido' in flat
    data = initial(call(api, '/')[2])
    assert data['hero']['seats'] == {'PSOE': 150, 'PP': 160, 'VOX': 40} and data['hero']['results_year'] == 2023


def test_the_event_page_compares_with_the_election_before_its_own(api, fresh_app):
    """Celebrada y publicada la elección del run, Promedios sigue comparando con la anterior y no consigo misma."""
    write_event(fresh_app.fs, date='2023-07-23', model=False)
    write_event(fresh_app.fs, date='2026-11-29', model=False)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/es')[2])
    assert 'del 23 jul 2023' in page and 'del 29 nov 2026' not in page
    assert pages.elecciones.last_results('es', before='2026-11-29')['date'] == '2023-07-23'
    assert pages.elecciones.last_results('es')['date'] == '2026-11-29'


def test_home_lists_the_regional_scopes_as_rows_and_names_the_unpublished_ones(api, fresh_app):
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    rows = re.search(r'<div class="card rows" id="auto-rows">(.*?)</div>\s*</div>\s*<aside', page, re.S).group(1)
    assert rows.count('class="row"') == 1 and 'href="/es-md"' in rows and '<div class="n">Madrid</div>' in rows
    assert 'PP 33,1% · 135 esc.' in rows and 'Derecha: <b>41%</b> de mayoría' in rows
    assert 'Sin pronóstico todavía: Andalucía, Aragón' in rows and rows.count(',') >= 15 and 'Madrid,' not in rows
    assert 'card-muted' not in page and 'Pronóstico no publicado todavía' not in page
    assert page.index('href="/es"') < page.index('href="/es-md"')


def test_home_tolerates_a_regional_scope_whose_run_has_no_headline(api, fresh_app, tmp_path):
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    os.remove(os.path.join(str(tmp_path), bundle.PREFIX, bundle.path_part('es-md', '20261009-120000', 'headline')))
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/')
    assert status == 200 and '<div class="n">Madrid</div>' in html(body)


def test_home_hero_falls_back_to_the_first_published_scope(api, fresh_app, tmp_path):
    write_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', manifest=True)
    path = tmp_path / bundle.PREFIX / bundle.path_manifest()
    manifest = json.loads(path.read_text())
    del manifest['data']['scopes']['es']
    path.write_text(json.dumps(manifest))
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    assert re.search(r'<span class="eyebrow"[^>]*>Madrid · \d+ \w+ \d{4} · ', page)
    assert 'class="flag"' not in page and 'Parlamento · 350 escaños · ' in page
    assert 'Pronóstico para Madrid' in page  # el run del fixture está a 52 días: Elección
    assert 'id="auto-rows"' not in page  # el único ámbito publicado es el hero
    assert 'class="btn" href="/es-md#resultados">Escaños' in page
    assert 'href="/es-md"' in re.search(r'<nav class="tabbar".*?</nav>', page, re.S).group(0)


def test_home_without_summary_or_polls_keeps_the_hero_without_the_bar(api, fresh_app, tmp_path):
    os.remove(os.path.join(str(tmp_path), bundle.PREFIX, bundle.path_part('es', RUN, 'polls')))
    for mode in bundle.MODES:
        os.remove(os.path.join(str(tmp_path), bundle.PREFIX, bundle.path_part('es', RUN, 'summary', mode)))
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/')
    page = html(body)
    assert status == 200 and 'id="hero-card"' in page and 'id="hero-seatbar"' not in page
    assert 'id="latest-polls"' not in page and 'initial-data' not in page
    assert '<b style="color: #1d84ce">135</b>' in page.replace('\n', '')  # el líder sale del headline
    assert 'Sin mayoría clara <small>· Derecha 41%</small>' in page.replace('\n', '')


def test_home_hero_segments_read_the_chamber_from_the_summary():
    """La barra de escaños sale del resumen (`totals` y `n_seats`), no del `meta`, cuyo esquema exige `n_seats`."""
    catalog = pages.catalog(fixture_data('meta'))
    assert pages.inicio.hero_segments({'totals': {'PP': 135}, 'n_seats': 350}, catalog) == [
        {'name': 'PP', 'color': '#1d84ce', 'seats': 135, 'width': 38.6}]
    assert pages.inicio.hero_segments({'parties': [{'name': 'PP', 'seats': 135}]}, catalog)[0]['width'] == 100.0
    assert pages.inicio.hero_segments(None, catalog) == [] and pages.inicio.hero_segments({'totals': {}}, catalog) == []


def test_home_follows_the_horizon_of_the_run_even_while_frozen(api, fresh_app):
    """El modo del hero lo decide el horizonte del run, congelada la web o no: la congelación es un interruptor único
    para todos los ámbitos, así que durante la veda de las generales una elección lejana sigue en Hoy, con la fecha de
    su publicación y sin «definitivo»; la cercana abre en el pronóstico definitivo."""
    headline = fixture_data('headline') | {'event_date': FAR_EVENT}
    headline['forecast']['parties'] = [dict(party, name='PP', pct=41.5, seats=161) for party in headline['forecast']['parties']]
    writer = write_far_bundle(fresh_app.fs, headline=headline)
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    assert 'Si hoy hubiera elecciones' in page and '33,1' in page and '41,5' not in page
    publish.update_manifest(writer, {'es': publish.latest_entry(headline | {'run_id': RUN})},
                            freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    assert 'Si hoy hubiera elecciones' in page and '33,1' in page and 'definitivo' not in page
    side = page[page.index('id="side-hemicycle"'):page.index('id="side-polls"')]
    assert '<span class="pill">8 oct 2026</span>' in side  # the publication date, never today over a frozen run
    # the same run with its election 52 days away: the definitive forecast
    near = fixture_data('headline')
    near['forecast']['parties'] = headline['forecast']['parties']
    writer.write_json(bundle.path_part('es', RUN, 'meta'), 'meta', fixture_data('meta'), 'es', run_id=RUN)
    writer.write_json(bundle.path_part('es', RUN, 'headline'), 'headline', near, 'es', run_id=RUN)
    publish.update_manifest(writer, {'es': publish.latest_entry(near | {'run_id': RUN})},
                            freeze={'active': True, 'message': 'Veda', 'since': '2026-11-23'})
    webapi.site().manifest_cache_clear()
    page = html(call(api, '/')[2])
    assert 'Pronóstico definitivo' in page and '41,5%' in page and '>161</b>' in page and 'Si hoy hubiera' not in page


def test_home_cards_pick_the_mode_of_each_scope_by_its_horizon(api, fresh_app):
    """Cada tarjeta de Inicio sigue el horizonte de su propio run: las generales a 52 días abren en Elección y una
    autonómica con la legislatura lejana, en Hoy."""
    write_far_bundle(fresh_app.fs, scope='es-md', run_id='20261009-120000', event_date='2027-05-23')
    webapi.site().manifest_cache_clear()
    rows = webapi.site().scopes()['scopes']
    assert {card['code']: card['mode'] for card in pages.inicio.event_cards(rows) if card['published']} == {
        'es': 'forecast', 'es-md': 'nowcast'}
    page = html(call(api, '/')[2])
    assert 'Pronóstico para las generales' in page and 'Si hoy hubiera' not in page


def test_home_closing_sections_link_the_model_pages(events_site):
    page = html(call(events_site, '/')[2])
    more = page[page.index('id="more"'):page.index('id="how"')]
    for href, icon in (('/elecciones', 'i-target'), ('/casas', 'i-trophy'), ('/metodo', 'i-book')):
        assert re.search(r'<a class="card card-link" href="%s">\s*<span class="ic"><svg[^>]*><use href="#%s"' % (href, icon), more), href
    assert page.count('<div class="card step">') == 4 and 'Recoge los sondeos' in page
    assert 'PP −25 escaños <small>vs 2023</small>' in page.replace('\n', '')  # el chip de delta del hero


def test_home_has_no_past_elections_strip(history_two_scopes):
    """Inicio ya no lista las elecciones pasadas (2026-11-11: 188 lecturas a S3 por render para 12 nombres); el
    enlace al histórico es la tarjeta «Histórico Errores»."""
    page = html(call(history_two_scopes, '/')[2])
    assert 'id="past"' not in page and 'Elecciones pasadas' not in page and 'class="past"' not in page
    assert 'href="/elecciones/es/generales/2023-07"' not in page and 'href="/elecciones/es/madrid/2021-05"' not in page
    more = page[page.index('id="more"'):page.index('id="how"')]
    assert '<a class="card card-link" href="/elecciones">' in more  # the link to the history that stays


def counting(fresh_app, delay=0.0):
    """Cambia el `fs` del lector de la web por un `CountingFileSystem` sobre la misma carpeta y vacía los punteros."""
    fs = CountingFileSystem(fresh_app.fs.path, delay=delay)
    webapi.site().reader.fs = fs
    webapi.site().manifest_cache_clear()
    return fs


def test_home_reads_only_the_elections_of_its_scope_and_never_asks_exists(history_two_scopes, fresh_app):
    call(history_two_scopes, '/')  # the run files stay in the LRU
    fs = counting(fresh_app)
    assert call(history_two_scopes, '/')[0] == 200
    events = [name for method, name in fs.names if method == 'read_bytes' and '/events/' in name]
    # the elections of the featured scope, and those of a scope already held (its card leads to its results): the
    # run of es-md of the fixture votes on 2026-11-29 too, so it lists its own, once (2026-12-02)
    assert fs.calls['exists'] == 0 and fs.calls['listdir'] == 2
    assert events and all('/events/es/' in name or '/events/es-md/' in name for name in events)
    assert len(events) == len(set(events))


def test_elecciones_reads_every_scope_once_and_never_asks_exists(history_two_scopes, fresh_app):
    before = html(call(history_two_scopes, '/elecciones')[2])
    fs = counting(fresh_app, delay=0.02)
    status, _, body = call(history_two_scopes, '/elecciones')
    assert status == 200 and html(body) == before
    scopes = webapi.site().scopes()['scopes']
    events = [name for method, name in fs.names if method == 'read_bytes' and '/events/' in name]
    assert fs.calls['exists'] == 0 and fs.calls['listdir'] == len(scopes)
    assert events and len(events) == len(set(events))  # no file of an election is read twice in one render
    # two waves over every scope: all the listings first, then the metas; and the analysis of the scopes side by side
    listings = [index for index, (method, name) in enumerate(fs.names) if method == 'listdir']
    assert max(listings) < fs.names.index(('read_bytes', events[0]))
    assert fs.overlap('/analysis/') >= 2


def test_event_page_table_draws_the_seat_range_and_the_ridge_is_compact(api):
    page = html(call(api, '/es')[2])
    table = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    assert 'class="rng"' in table and '<u style="left: 50.3%"></u>' in table and '120–150' in table
    assert '<fieldset class="pills" id="coalition-parties">' in page
    assert '<p class="chip" id="coalition-result">' in page


def test_event_page_majority_calculator_draws_the_bar_above_the_histogram(api):
    """La calculadora se llama «de mayorías» (Luis, 2026-10-21) y lleva encima del histograma la barra del reparto
    central, con los partidos marcados delante."""
    promedios = re.sub(r'\s+', ' ', html(call(api, '/es')[2]))
    assert '<h2>Calculadora de mayorías ' in promedios and 'calculadora de coaliciones' not in promedios
    card = promedios[promedios.index('id="coalition"'):promedios.index('id="evolution"')]
    assert 'coaliciones' not in card
    assert card.index('id="coalition-result"') < card.index('id="coalition-bar"') < card.index('id="coalition-chart"')
    assert re.search(r'<div class="chart" id="coalition-bar" role="img" aria-label="[^"]+"></div>', card)
    assert 'los partidos marcados delante, en color, y el resto detrás, en gris' in card and 'mediana' not in card.lower()
    assert 'La franja de arriba y la línea del histograma son el reparto central' in card


def test_event_page_texts_call_the_headline_the_central_allocation(api, fresh_app):
    write_districts(fresh_app.fs)
    page = re.sub(r'\s+', ' ', html(call(api, '/es')[2]))
    assert "Reparto central: D'Hondt en cada circunscripción sobre el voto central; cada fila suma sus escaños." in page
    assert 'la línea gruesa el reparto central' in page and 'la línea gruesa la mediana' not in page
    assert 'la simulación más cercana a la mediana' not in page and 'Escenario central' not in page
    assert 'la suma de las circunscripciones es el hemiciclo de la página' in page  # the headline is the hemicycle
    assert 'Reparto central' in page  # etiqueta del CSV
    assert 'escaños del reparto central' in page and 'escenario central' not in page


def test_metodo_escanos_explains_the_central_allocation(api):
    text = re.sub(r'\s+', ' ', html(call(api, '/metodo/escanos')[2]))
    assert '<strong>Los escaños de cada partido</strong> son su reparto central' in text
    assert 'el mismo titular en el nowcast y en el forecast' in text
    assert 'a veces saca escaño y a veces no' in text
    assert 'son su mediana' not in text and 'El escenario central' not in text
    assert 'El titular es un reparto' in text and 'el titular es el reparto del voto central' in text
    assert 'Las cifras publicadas resumen todas las simulaciones' not in text


def test_history_figures_are_a_kpi_row(history_site):
    page = html(call(history_site, '/elecciones')[2])
    kpis = re.search(r'<div class="kpis" id="figures-list" hidden>(.*?)</div>\s*<ul class="complements"', page, re.S).group(1)
    assert kpis.count('<div class="kpi">') == 4
    for id_ in ('figure-polls', 'figure-events', 'figure-mean', 'figure-bias'):
        assert 'class="v" id="%s"' % id_ in kpis, id_
    assert 'id="figure-mean-label"' in kpis and '<dl class="figures"' not in page


def test_profile_opens_with_three_kpis_and_keeps_the_path_table(houses):
    page = html(call(houses, '/casas/gad3', query='scope=es')[2])
    profile = page[page.index('id="profile"'):page.index('id="path"')]
    assert re.findall(r'<div class="kpi"><div class="l">([^<]+)</div>', profile) == ['Rating', 'Confianza', 'Tipo']
    assert '<div class="v">82,4<small></small></div>' in profile.replace('\n', '') and 'entra así en el promedio' in profile
    assert 'Tipo: ' not in profile and 'id="path-table"' in page and 'id="rating-path"' in page


def test_election_detail_and_home_have_no_lead_strip(events_site):
    """Sin la banda gris del líder bajo el hemiciclo, ni en el detalle de una elección ni en Inicio (Luis,
    2026-10-21; en Promedios ya no estaba desde el 2026-10-19)."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    assert 'lead-strip' not in page and 'Líder:' not in page and 'class="chart hemi"' in page
    home = html(call(events_site, '/')[2])
    assert 'lead-strip' not in home and 'Líder:' not in home and 'id="hemicycle-mini"' in home
    table = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    assert 'class="bar"' not in table  # sin la barra del voto (Luis, 2026-12-02)


def test_method_nav_is_a_segmented_control(api):
    page = html(call(api, '/metodo/promedio')[2])
    nav = re.search(r'<nav id="metodo-nav" class="seg metodo-nav"[^>]*>(.*?)</nav>', page, re.S).group(1)
    assert re.search(r'<a class="on" href="/metodo/promedio"[^>]*aria-current="page"', nav)


def test_polls_csv_link_survives_a_single_page_and_the_legend_is_accessible(api):
    """Revisión final de la fase 8: el enlace CSV queda fuera de la paginación (que el navegador esconde con una sola
    página), la leyenda de píldoras lleva su grupo y sus tintas, y el texto apagado pasa AA."""
    page = html(call(api, '/es')[2])
    polls = page[page.index('id="polls"'):page.index('id="closing"')]
    pag = re.search(r'<div class="pag" id="polls-pag" hidden>(.*?)</div>', polls, re.S).group(1)
    assert 'Descargar CSV' not in pag and re.search(r'<p class="csv-link"><a href="/api/v1/forecast/es/polls\?[^"]*format=csv">Descargar CSV</a></p>', polls)
    assert '<div class="legend" id="series-legend" role="group" aria-label="Partidos y bloques del gráfico" hidden>' in page
    data = initial(call(api, '/es')[2])
    assert data['inks'] == {'PP': pages.ink_color('#1d84ce'), 'Derecha': pages.ink_color('#1d84ce')}
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    assert '.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(0, 1fr));' in css
    # the last odd figure spans the row on a phone, without the divider of the odd ones (a background since the final
    # review of 2026-11-09, so that the card image does not copy the phone's dividers)
    assert '.kpi:last-child:nth-child(odd) { grid-column: 1 / -1; background: none; }' in css
    assert '::before' not in css[css.index('.kpi {'):css.index('.kpi .l {')] and '.kpi:nth-child(odd)::after' not in css
    assert '.mut { color: var(--color-muted); font-size: 12px; }' in css and '.evbar .run small { font-size: 11.5px; color: var(--color-muted); }' in css
    for gone in ('.event-title', '.brand-tagline', '.event-run,'):
        assert gone not in css, gone


def test_profile_effects_switch_between_result_and_cycle_deviations(houses):
    """El perfil enseña la desviación frente al resultado (sólo las elecciones con tres sondeos en los 90 días
    previos) y, con el conmutador, la desviación frente al consenso del ciclo (todas); el "Cómo leerlo" lo explica."""
    page = html(call(houses, '/casas/gad3', query='scope=es')[2])
    card = page[page.index('id="effects"'):page.index('id="herding"')]
    assert '<fieldset id="effects-view" class="seg" hidden>' in card
    assert 'name="eview" value="resultado" checked' in card and 'name="eview" value="ciclo"' in card
    result = re.search(r'<table id="profile-effects">(.*?)</table>', card, re.S).group(1)
    cycle = re.search(r'<table id="profile-effects-cycle">(.*?)</table>', card, re.S).group(1)
    assert result.count('<tr>') == 1 + 2 and cycle.count('<tr>') == 1 + 3  # la cabecera y las filas
    assert '0,7' in cycle and '0,7' not in result  # 2026 sólo tiene la desviación frente al consenso
    assert '<div class="table-wrap" id="profile-effects-cycle-wrap" hidden>' in card
    assert 'tres sondeos' in card and '90 días' in card and 'consenso' in card
    records = [{'event_date': '2023-07-23', 'event_scope': 'es', 'party': 'PP', 'dev_result_c': None, 'dev_cycle': 1.5},
               {'event_date': '2019-11-10', 'event_scope': 'es', 'party': 'PP', 'dev_result_c': 0.4, 'dev_cycle': None}]
    assert [row['event_date'] for row in pages.effects_table(records)['rows']] == ['2019-11-10']
    assert [row['event_date'] for row in pages.effects_table(records, key='dev_cycle')['rows']] == ['2023-07-23']


def test_home_wording_of_the_second_walkthrough(api):
    """Apuntes de Luis del 15 de octubre: la fecha de la estimación es la de hoy, "Actualizado:", sin la nota de las
    tres páginas, el subtítulo nuevo, diez encuestas, el pie con el perfil de X y aire bajo la barra de escaños."""
    page = html(call(api, '/')[2])
    side = page[page.index('id="side-hemicycle"'):page.index('id="side-polls"')]
    # the run is 52 days from the election, so the hero is the forecast and its pill is the publication date;
    # a live nowcast (election far away) shows today's date instead
    assert '<span class="pill">8 oct 2026</span>' in side
    assert 'Actualizado: 8 oct 2026 · 120 sondeos de 15 encuestadoras' in page and 'Última publicación' not in page
    assert 'Tres páginas comunes' not in page
    assert 'Un proyecto transparente y divulgativo, con el método y modelo a la vista.' in page and 'Sin cookies' not in page
    assert pages.inicio.LATEST_POLLS == 10
    footer = page[page.index('<footer'):]
    assert 'Actualizado: {} (8 oct 2026)'.format(RUN) in footer and 'Publicación:' not in footer
    assert 'Modelo y curación: Luis Sancho (<a href="https://x.com/luis_sancho" rel="me">@luis_sancho</a>)' in footer
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    assert '.seatbar { position: relative; margin: 6px 0 34px; }' in css


def test_second_walkthrough_layout_rules_and_the_method_index(api):
    """Apuntes de Luis (2026-10-15, segunda tanda): filtros de los gráficos en una fila en escritorio, gráficos de
    series de 600 px, textos a todo el ancho de la tarjeta y las cuatro preguntas del método en una fila."""
    css = open(os.path.join(pages.REPO_ROOT, 'web', 'dist', 'css', 'site.css'), encoding='utf-8').read()
    assert '.series-controls { display: flex; flex-direction: row; flex-wrap: wrap; align-items: center;' in css
    assert '  .series-controls { flex-direction: column; align-items: flex-start; }' in css  # móvil
    # 2026-10-19: la altura sigue al ancho (2 : 1) entre 480 px y un tope que cabe en un portátil; 280 px fijos en móvil
    assert '.chart.chart-tall { height: auto; aspect-ratio: 2 / 1; min-height: 480px; max-height: min(720px, 72vh); }' in css
    assert '  .chart.chart-tall { height: 280px; min-height: 0; max-height: none; aspect-ratio: auto; }' in css
    assert 'max-width: 72ch' not in css and 'max-width: 90ch' not in css
    assert '.grid-four { grid-template-columns: repeat(4, minmax(0, 1fr)); }' in css
    page = html(call(api, '/metodo')[2])
    assert '<div class="grid grid-four">' in page


def test_profile_and_detail_canonicals_are_the_clean_urls(houses, fresh_app):
    page = html(call(houses, '/casas/gad3', query='scope=es')[2])
    assert '<link rel="canonical" href="https://demoscopio.es/casas/gad3">' in page
    assert '<meta property="og:url" content="https://demoscopio.es/casas/gad3">' in page
    ranking = html(call(houses, '/casas', query='scope=es')[2])
    assert '<link rel="canonical" href="https://demoscopio.es/casas">' in ranking
    write_event(fresh_app.fs)
    detail = html(call(houses, '/elecciones/es/generales/2023-07-23', query='scope=es&mode=forecast')[2])
    assert '<link rel="canonical" href="https://demoscopio.es/elecciones/es/generales/2023-07">' in detail
    assert '<title>Generales 2023: resultado y errores de las encuestas · Demoscopio</title>' in detail
    assert 'og:title" content="Generales 2023: resultado y errores de las encuestas"' in detail


# ---------------------------------------------------------------------------------------------------------------------
# URLs limpias: /casas/{encuestadora} y /elecciones/{país}/{ámbito}/{año-mes} (Luis, 2026-10-15)


@pytest.mark.parametrize('text, slug', [
    ('GAD3', 'gad3'), ('Sigma Dos', 'sigma-dos'), ('Simple Lógica', 'simple-logica'), ('40dB', '40db'),
    ('Redondo & Asociados', 'redondo-asociados'), ('A+M', 'a-m'), ('Castilla y León', 'castilla-y-leon'),
    ('Castilla-La Mancha', 'castilla-la-mancha'), ('Tàstic', 'tastic'), ('  Obradoiro de Socioloxía ', 'obradoiro-de-socioloxia'),
    ('???', ''), (None, ''),
])
def test_slugify_lowers_to_ascii_and_joins_with_hyphens(text, slug):
    assert pages.slugify(text) == slug


def test_scope_slug_names_the_general_elections_and_the_regions_by_their_name():
    assert pages.scope_slug('es', 'España') == 'generales'
    assert pages.scope_slug('es-md', 'Madrid') == 'madrid'
    assert pages.scope_slug('es-cl', 'Castilla y León') == 'castilla-y-leon'


def test_event_href_uses_the_month_unless_another_election_of_the_scope_shares_it(history_two_scopes):
    assert pages.event_href('es', '2023-07-23') == '/elecciones/es/generales/2023-07'
    assert pages.event_href('es-md', '2021-05-04') == '/elecciones/es/madrid/2021-05'
    assert pages.event_href('es', '2023-07-23', dates=['2023-07-23', '2023-07-02']) == '/elecciones/es/generales/2023-07-23'


def test_resolve_event_path_finds_the_election_of_a_month_or_of_a_date(history_two_scopes, fresh_app):
    assert pages.resolve_event_path('es', 'generales', '2023-07') == ('es', '2023-07-23')
    assert pages.resolve_event_path('es', 'generales', '2023-07-23') == ('es', '2023-07-23')
    assert pages.resolve_event_path('es', 'madrid', '2021-05') == ('es-md', '2021-05-04')
    write_event(fresh_app.fs, date='2023-07-02', model=False)  # dos elecciones en el mismo mes: el mes ya no basta
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    assert pages.event_href('es', '2023-07-23') == '/elecciones/es/generales/2023-07-23'
    assert pages.resolve_event_path('es', 'generales', '2023-07-02') == ('es', '2023-07-02')
    with pytest.raises(HttpError) as ambiguous:
        pages.resolve_event_path('es', 'generales', '2023-07')
    assert ambiguous.value.status == 404 and str(ambiguous.value.message) == 'event not published'


@pytest.mark.parametrize('segments, status, message', [
    (('fr', 'generales', '2023-07'), 404, 'unknown scope'),
    (('es', 'marte', '2023-07'), 404, 'unknown scope'),
    (('es', 'generales', '2023-13'), 400, 'invalid date'),
    (('es', 'generales', '2023-7'), 400, 'invalid date'),
    (('es', 'generales', '2023-07-32'), 400, 'invalid date'),
    (('es', 'generales', '2020-01'), 404, 'event not published'),
    (('es', 'generales', '2023-07-24'), 404, 'event not published'),
    (('es', 'aragon', '2023-05'), 404, 'scope not published'),  # sin elecciones publicadas
])
def test_resolve_event_path_errors(history_two_scopes, fresh_app, segments, status, message):
    write_event(fresh_app.fs, scope='es-an', date='2022-06-19', model=False)  # elecciones sin run: con detalle
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    with pytest.raises(HttpError) as error:
        pages.resolve_event_path(*segments)
    assert error.value.status == status and str(error.value.message) == message
    assert pages.resolve_event_path('es', 'andalucia', '2022-06') == ('es-an', '2022-06-19')


def test_pollster_href_slugs_the_name_and_falls_back_to_the_id():
    assert pages.pollster_href('GAD3', 2) == '/casas/gad3'
    assert pages.pollster_href('Simple Lógica', 5) == '/casas/simple-logica'
    assert pages.pollster_href('???', 9) == '/casas/9'


def test_resolve_pollster_finds_the_id_by_slug_or_by_number(houses, monkeypatch):
    assert pages.resolve_pollster('gad3') == 2 and pages.resolve_pollster('cis') == 1 and pages.resolve_pollster('3') == 3
    for slug in ('nadie', 'GAD3', '999', ''):
        with pytest.raises(HttpError) as missing:
            pages.resolve_pollster(slug)
        assert missing.value.status == 404 and str(missing.value.message) == 'pollster not found'
    # dos nombres con el mismo slug (ninguno en la base hoy): el slug lleva al id más bajo y el otro perfil sigue en su
    # URL numérica (los enlaces se construyen sin consultar la base, así que no pueden esquivar la colisión)
    twins = pd.DataFrame({'id': [7, 3], 'name': ['Opina', 'opina'], 'mtype': [None] * 2, 'quality': [50.0] * 2,
                          'rating': [None] * 2})
    monkeypatch.setattr(webapi.queries, 'get_pollsters', lambda: twins)
    webapi.queries._QUERIES.clear()
    assert pages.resolve_pollster('opina') == 3 and pages.resolve_pollster('7') == 7


def test_casa_profile_has_a_clean_url_and_the_old_one_redirects(houses):
    status, _, body = call(houses, '/casas/gad3')
    page = html(body)
    assert status == 200 and 'id="profile-effects"' in page
    assert '<title>GAD3: rating e historial de la encuestadora · Demoscopio</title>' in page
    assert initial(body)['path'][0]['event_date'] == '2021-05-04'  # el primer punto del camino
    status, headers, _ = call(houses, '/casas', query='id=2')
    assert status == 301 and headers['location'] == '/casas/gad3' and headers['cache-control'] == 'no-store'
    status, headers, _ = call(houses, '/casas', query='scope=es&id=2&mode=forecast')
    assert status == 301 and headers['location'] == '/casas/gad3?scope=es&mode=forecast'
    status, headers, body = call(houses, '/casas/nadie')
    assert status == 404 and 'Encuestadora no encontrada' in html(body) and headers['cache-control'] == 'no-store'


def test_casas_and_the_election_detail_link_the_profiles_by_slug(houses, fresh_app):
    page = html(call(houses, '/casas', query='scope=es')[2])
    ranking = re.search(r'<table[^>]*id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert '<td class="f l"><a href="/casas/gad3"><b>GAD3</b></a></td>' in ranking and '/casas?id=' not in page
    effects = page[page.index('id="house-effects"'):page.index('id="herding"')]
    assert re.search(r'href="/casas/[a-z0-9-]+"', effects) and '?id=' not in effects
    write_event(fresh_app.fs)
    webapi.site().manifest_cache_clear()
    webapi.site().files.clear()
    detail = html(call(houses, '/elecciones/es/generales/2023-07')[2])
    table = re.search(r'<table id="last-table">(.*?)</table>', detail, re.S).group(1)
    assert 'href="/casas/gad3"' in table and '/casas?id=' not in detail


def test_eleccion_detail_has_a_clean_url_and_the_old_one_redirects(events_site):
    status, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert status == 200 and 'id="last-table"' in page
    assert '<title>Generales 2023: resultado y errores de las encuestas · Demoscopio</title>' in page
    assert initial(body)['meta']['event_date'] == '2023-07-23'
    status, headers, _ = call(events_site, '/elecciones', query='scope=es&date=2023-07-23')
    assert status == 301 and headers['location'] == '/elecciones/es/generales/2023-07' and headers['cache-control'] == 'no-store'
    status, headers, _ = call(events_site, '/elecciones', query='date=2019-11-10&mode=forecast')
    assert status == 301 and headers['location'] == '/elecciones/es/generales/2019-11?mode=forecast'


@pytest.mark.parametrize('path, status, text', [
    ('/elecciones/es/marte/2023-07', 404, 'Ámbito desconocido.'),
    ('/elecciones/es/generales/2023-13', 400, 'Fecha no válida.'),
    ('/elecciones/es/generales/2020-01', 404, 'Elección no publicada.'),
    ('/elecciones/es/generales', 404, 'Página no encontrada.'),
])
def test_eleccion_detail_route_errors(events_site, path, status, text):
    got, headers, body = call(events_site, path)
    assert got == status and text in html(body) and headers['cache-control'] == 'no-store'


def test_history_links_the_elections_by_slug(history_two_scopes):
    status, _, body = call(history_two_scopes, '/elecciones')
    page = html(body)
    assert status == 200 and 'href="/elecciones/es/generales/2023-07"' in page and 'href="/elecciones/es/madrid/2021-05"' in page
    assert '/elecciones?scope=' not in page.replace('/elecciones?scope=es"', '')  # sólo queda el enlace al histórico
    events = {event['key']: event['href'] for event in initial(body)['events']}
    assert events['es:2023-07-23'] == '/elecciones/es/generales/2023-07' and events['es-md:2021-05-04'] == '/elecciones/es/madrid/2021-05'


# Seguimiento 2026-10-15 (recorrido de Luis): en el perfil, los cuatro listados van de la elección más nueva a la
# más antigua, la tarjeta de efectos se llama "Efectos de casa por elección" y encima va "Último sondeo por
# elección": cuánto se separó el último sondeo de la casa del resultado de cada partido o, con el conmutador, de
# la media de los últimos sondeos de las demás casas (los del histórico de errores).
LAST_ROWS = [
    {'scope': 'es', 'event_date': '2023-07-23', 'pollster': 'GAD3', 'days': 7},
    {'scope': 'es', 'event_date': '2023-07-23', 'pollster': 'Sigma Dos', 'days': 8},
    {'scope': 'es', 'event_date': '2023-07-23', 'pollster': 'CIS', 'days': 12},  # su sondeo del ciclo es del día 10
]
LAST_CYCLE = {'parties': ['PP', 'PSOE', 'VOX'], 'polls': [
    {'date': '2023-07-10', 'pollster': 'CIS', 'PP': 31.2, 'PSOE': 32.4, 'VOX': 14.0},
    {'date': '2023-07-15', 'pollster': '40dB', 'PP': 33.5, 'PSOE': 29.9, 'VOX': 13.1},  # sin fila en el análisis
    {'date': '2023-07-15', 'pollster': 'Sigma Dos', 'PP': 32.1, 'PSOE': 31.3, 'VOX': 12.0},
    {'date': '2023-07-16', 'pollster': 'GAD3', 'PP': 34.1, 'PSOE': 30.3, 'VOX': None},
    {'date': '2023-07-16', 'pollster': 'GAD3', 'PP': 36.0, 'PSOE': 28.0, 'VOX': 10.0},  # segundo del mismo día: no cuenta
]}
LAST_RESULTS = {'rows': [{'party': 'PP', 'pct': 33.06}, {'party': 'PSOE', 'pct': 31.44}, {'party': 'Cs', 'pct': 0.13}]}


def test_last_poll_records_ignore_the_late_polls_of_the_other_houses():
    """Desde 2026-11-06 `poll-errors` trae sondeos de más de 42 días: el consenso sigue siendo la media de los últimos
    sondeos de las demás casas en la recta final, y el sondeo tardío de la propia casa sí se mide (revisión final)."""
    rows = LAST_ROWS + [{'scope': 'es', 'event_date': '2023-07-23', 'pollster': 'SW Demoscopia', 'days': 387}]
    cycle = dict(LAST_CYCLE, polls=LAST_CYCLE['polls'] + [{'date': '2022-07-01', 'pollster': 'SW Demoscopia', 'PP': 40.0, 'PSOE': 20.0, 'VOX': 9.0}])
    records = pages.last_poll_records('es', rows, cycle, LAST_RESULTS, 'GAD3')
    assert [(r['party'], r['consensus']) for r in records] == [('PP', 2.0), ('PSOE', -1.0), ('VOX', None)]  # como sin SW
    records = pages.last_poll_records('es', rows, cycle, LAST_RESULTS, 'SW Demoscopia')
    # VOX: sin resultado publicado; frente al consenso, Sigma Dos es la única otra casa que lo da (12,0)
    assert [(r['party'], r['result'], r['consensus']) for r in records] == [('PP', 6.94, 6.9), ('PSOE', -11.44, -10.8), ('VOX', None, -3.0)]


def test_last_poll_records_measure_the_last_poll_against_the_result_and_the_other_houses():
    records = pages.last_poll_records('es', LAST_ROWS, LAST_CYCLE, LAST_RESULTS, 'GAD3')
    assert records == [
        {'event_scope': 'es', 'event_date': '2023-07-23', 'party': 'PP', 'result': 1.04, 'consensus': 2.0},
        {'event_scope': 'es', 'event_date': '2023-07-23', 'party': 'PSOE', 'result': -1.14, 'consensus': -1.0},
        {'event_scope': 'es', 'event_date': '2023-07-23', 'party': 'VOX', 'result': None, 'consensus': None},
    ]
    # para Sigma Dos la única otra casa con su último sondeo en el ciclo es GAD3, que no da VOX; VOX tampoco está en
    # el resultado publicado
    records = pages.last_poll_records('es', LAST_ROWS, LAST_CYCLE, LAST_RESULTS, 'Sigma Dos')
    assert [(row['party'], row['result'], row['consensus']) for row in records] == [
        ('PP', -0.96, -2.0), ('PSOE', -0.14, 1.0), ('VOX', None, None)]


def test_last_poll_records_without_the_poll_the_cycle_or_the_results():
    assert pages.last_poll_records('es', LAST_ROWS, LAST_CYCLE, LAST_RESULTS, 'CIS') == []  # no está en el ciclo
    assert pages.last_poll_records('es', LAST_ROWS, None, LAST_RESULTS, 'GAD3') == []
    assert pages.last_poll_records('es', [], LAST_CYCLE, LAST_RESULTS, 'GAD3') == []  # sin fila en el análisis
    records = pages.last_poll_records('es', LAST_ROWS, LAST_CYCLE, None, 'GAD3')
    assert [(row['result'], row['consensus']) for row in records] == [(None, 2.0), (None, -1.0), (None, None)]


def test_profile_rows_can_run_from_the_newest_event():
    records = [{'event_date': '2019-11-10', 'n': 1}, {'event_date': '2026-11-29', 'n': 2}, {'event_date': '2023-07-23', 'n': 3}]
    assert [row['n'] for row in pages.profile_rows(records, ('event_date', 'n'))] == [1, 3, 2]
    assert [row['n'] for row in pages.profile_rows(records, ('event_date', 'n'), newest_first=True)] == [2, 3, 1]


def test_effects_table_runs_from_the_newest_election():
    records = [{'event_date': '2019-11-10', 'event_scope': 'es', 'party': 'PP', 'dev_result_c': 0.4},
               {'event_date': '2023-07-23', 'event_scope': 'es-md', 'party': 'PP', 'dev_result_c': 0.2},
               {'event_date': '2023-07-23', 'event_scope': 'es', 'party': 'PP', 'dev_result_c': 1.5}]
    rows = pages.effects_table(records)['rows']
    assert [(row['event_date'], row['scope']) for row in rows] == [('2023-07-23', 'es'), ('2023-07-23', 'es-md'), ('2019-11-10', 'es')]


def test_casa_profile_lists_run_from_the_newest_election_to_the_oldest(houses, fresh_app):
    """Los cuatro listados del perfil van de la elección más nueva a la más antigua: el camino al rating (la próxima
    elección, la primera), la diana, los efectos (las dos vistas) y el rebaño; el gráfico del camino sigue en orden."""
    write_event(fresh_app.fs, date='2019-11-10')  # una segunda elección con su fila en el análisis: dos en la diana
    data = fixture_data('poll-errors')
    data['rows'].append(dict(data['rows'][0], event_date='2019-11-10', event='2019-10N', days=9))
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_analysis('es', 'poll-errors'), 'poll-errors', data, 'es')
    status, _, body = call(houses, '/casas/gad3')
    page = html(body)
    assert status == 200
    path = re.search(r'<table id="path-table">(.*?)</table>', page, re.S).group(1)
    assert path.index('Generales 2023') < path.index('4 may 2021 · Madrid') and 'de la más nueva a la más antigua' in path
    assert 'Hoy' not in path  # el rating de hoy es el final de la última elección; lo marca el gráfico
    bullseye = re.search(r'<table id="bullseye-table">(.*?)</table>', page, re.S).group(1)
    assert bullseye.count('<tr>') == 3 and bullseye.index('23 jul 2023') < bullseye.index('10 nov 2019')
    effects = re.search(r'<table id="profile-effects">(.*?)</table>', page, re.S).group(1)
    assert effects.index('Generales 2023') < effects.index('4 may 2021 · Madrid')
    cycle = re.search(r'<table id="profile-effects-cycle">(.*?)</table>', page, re.S).group(1)
    assert cycle.index('29 nov 2026') < cycle.index('Generales 2023') < cycle.index('4 may 2021 · Madrid')
    herding = re.search(r'<table id="profile-herding">(.*?)</table>', page, re.S).group(1)
    assert herding.index('29 nov 2026') < herding.index('Generales 2023') < herding.index('4 may 2021 · Madrid')
    data = initial(body)
    assert [row['event_date'] for row in data['bullseye']] == ['2023-07-23', '2019-11-10']
    assert [row['event_date'] for row in data['path']] == ['2021-05-04', '2023-05-28', '2023-07-23']


def test_casa_profile_shows_the_last_poll_by_election_over_the_house_effects(houses, fresh_app):
    """Encima de "Efectos de casa por elección" (antes "de encuestadora"), la tarjeta del último sondeo: cuánto se
    separó de cada partido frente al resultado o, con el conmutador, frente a la media de los últimos sondeos de las
    demás casas; los sondeos son los del histórico de errores, leídos del ciclo publicado de cada elección."""
    data = fixture_data('event-cycle')
    data['polls'][1] = dict(data['polls'][1], pollster_id=4, pollster='Sigma Dos', PP=32.1, PSOE=31.3, VOX=12.0)
    bundle.BundleWriter(fresh_app.fs).write_json(bundle.path_event('es', '2023-07-23', 'cycle'), 'event-cycle', data, 'es')
    page = html(call(houses, '/casas/gad3')[2])
    assert 'Efectos de casa por elección' in page and 'de encuestadora por elección' not in page
    assert page.index('id="bullseye"') < page.index('id="last"') < page.index('id="effects"') < page.index('id="herding"')
    card = page[page.index('id="last"'):page.index('id="effects"')]
    assert '<h2>Último sondeo por elección</h2>' in card
    assert '<fieldset id="last-view" class="seg" hidden>' in card
    assert 'name="lview" value="resultado" checked' in card and 'name="lview" value="consenso"' in card
    result = re.search(r'<table id="profile-last">(.*?)</table>', card, re.S).group(1)
    consensus = re.search(r'<table id="profile-last-consensus">(.*?)</table>', card, re.S).group(1)
    # VOX no tiene valor en ninguna fila: fuera de las columnas (2026-10-15)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', result) == ['Elección', 'PP', 'PSOE']
    assert re.findall(r'<td[^>]*>([^<]*)</td>', result) == ['Generales 2023', '1,0', '-1,1']
    assert re.findall(r'<td[^>]*>([^<]*)</td>', consensus) == ['Generales 2023', '2,0', '-1,0']
    # el fondo es rojo si el sondeo se quedó corto y verde si se pasó, más intenso cuanto mayor, hasta 8 puntos (2026-10-17)
    from mtpy.lib.pages.filters import shade
    assert '<td class="cell-shade" style="background-color: {}">-1,1</td>'.format(shade(-1.14, 0, -8, '#d62728')) in result
    assert '<td class="cell-shade" style="background-color: {}">2,0</td>'.format(shade(2.0, 0, 8, '#2ca02c')) in consensus
    assert '<div class="table-wrap" id="profile-last-consensus-wrap" hidden>' in card
    assert 'sondeo menos resultado' in card and 'demás encuestadoras' in card and 'verde si se pasó' in card
    # una casa sin sondeos en las elecciones analizadas: aviso en vez de tablas
    page = html(call(houses, '/casas/nueva')[2])
    card = page[page.index('id="last"'):page.index('id="effects"')]
    assert 'no tiene sondeos en las elecciones analizadas' in card and 'id="profile-last"' not in card


def test_casa_profile_last_poll_card_without_analysis(houses_without_analysis):
    page = html(call(houses_without_analysis, '/casas/gad3')[2])
    card = page[page.index('id="last"'):page.index('id="effects"')]
    assert 'Análisis no publicado todavía' in card and 'id="profile-last"' not in card


# Seguimiento 2026-10-15 (recorrido de Luis): "Camino al rating" rehecho. El gráfico es el rating con el que la casa
# llegó a cada elección que sondeó, de cualquier ámbito (las del mismo día, fundidas), de 0 a 100, hasta hoy; la
# tabla lleva las mismas filas, de la más nueva a la más antigua, con "Hoy" la primera, y «Qué mide cada columna»
# define justo sus columnas.
PATH_RATINGS = [
    {'event_scope': 'es', 'event_date': '2023-07-23', 'rating': 80.0, 'rating_adj': 80.5},
    {'event_scope': 'es', 'event_date': '2026-11-29', 'rating': 82.4, 'rating_adj': 83.1},
    {'event_scope': 'es-md', 'event_date': '2021-05-04', 'rating': 71.0, 'rating_adj': 70.2},
    {'event_scope': 'es-md', 'event_date': '2023-05-28', 'rating': 78.5, 'rating_adj': 77.9},
    {'event_scope': 'es-ar', 'event_date': '2023-05-28', 'rating': 78.5, 'rating_adj': 77.9},
    {'event_scope': 'es-md', 'event_date': '2027-05-23', 'rating': 82.4, 'rating_adj': 83.1},
]
PATH_EVENTS = [
    {'event_scope': 'es', 'event_date': '2023-07-23', 'n_polls': 14, 'error_avg': 1.3, 'error_blocks': 1.5, 'bias_dev_adj': -0.2},
    {'event_scope': 'es-md', 'event_date': '2021-05-04', 'n_polls': 7, 'error_avg': 2.1, 'error_blocks': -0.8, 'bias_dev_adj': -1.5},
    {'event_scope': 'es-md', 'event_date': '2023-05-28', 'n_polls': 3, 'error_avg': 1.8, 'error_blocks': 0.6, 'bias_dev_adj': -2.0},
    {'event_scope': 'es-ar', 'event_date': '2023-05-28', 'n_polls': 2, 'error_avg': 2.8, 'error_blocks': -0.4, 'bias_dev_adj': 0.5},
    {'event_scope': 'es-ct', 'event_date': '2024-05-12', 'n_polls': 4, 'error_avg': 1.1, 'error_blocks': None,
     'bias_dev_adj': None},  # sin rating
    {'event_scope': 'es-an', 'event_date': '2026-05-17', 'n_polls': 4, 'error_avg': 0.9, 'error_blocks': 0.1,
     'bias_dev_adj': -1.8},  # tras "hoy"
]
PATH_SCOPES = {'es': 'España', 'es-an': 'Andalucía', 'es-ar': 'Aragón', 'es-ct': 'Cataluña', 'es-md': 'Madrid'}


def path_label(scope, date):
    return 'Generales 2023' if (scope, date) == ('es', '2023-07-23') else '{} · {}'.format(pages.fmt_date(date), PATH_SCOPES[scope])


def test_rating_path_has_a_point_per_polled_election_date_up_to_today():
    path = pages.rating_path(PATH_RATINGS, PATH_EVENTS, path_label, PATH_SCOPES, list(PATH_SCOPES), date(2025, 1, 1))
    assert list(path) == ['points', 'today']
    # las medidas de una fecha con varios ámbitos: la media de sus sondeos, ponderada por ámbito; el rating es el que le
    # quedó tras ese evento (el del siguiente cálculo, que ya lo incluye) y el cambio, frente al que tenía al llegar (la
    # fila de ese evento o, sin ella, la última anterior)
    assert path['points'] == [
        {'event_date': '2021-05-04', 'scopes': ['es-md'], 'label': '4 may 2021 · Madrid', 'kind': 'regional', 'n_polls': 7,
         'error_avg': 2.1, 'error_blocks': -0.8, 'bias_dev_adj': -1.5, 'rating': 78.5, 'change': 7.5},
        {'event_date': '2023-05-28', 'scopes': ['es-ar', 'es-md'], 'label': '28 may 2023 · Aragón y Madrid', 'kind': 'regional',
         'n_polls': 5, 'error_avg': 2.2, 'error_blocks': 0.2, 'bias_dev_adj': -1.0, 'rating': 80.0, 'change': 1.5},
        {'event_date': '2023-07-23', 'scopes': ['es'], 'label': 'Generales 2023', 'kind': 'general', 'n_polls': 14,
         'error_avg': 1.3, 'error_blocks': 1.5, 'bias_dev_adj': -0.2, 'rating': 82.4, 'change': 2.4},
        {'event_date': '2024-05-12', 'scopes': ['es-ct'], 'label': '12 may 2024 · Cataluña', 'kind': 'regional', 'n_polls': 4,
         'error_avg': 1.1, 'error_blocks': None, 'bias_dev_adj': None, 'rating': 82.4, 'change': 2.4},
    ]
    # hoy: el rating de la próxima elección general, sin sondeos, medidas ni cambio
    assert path['today'] == {'event_date': '2025-01-01', 'scopes': [], 'label': 'Hoy', 'kind': 'today', 'n_polls': None,
                             'error_avg': None, 'error_blocks': None, 'bias_dev_adj': None, 'rating': 82.4, 'change': None}


def test_rating_path_names_many_scopes_and_falls_back_without_a_national_row():
    events = [{'event_scope': scope, 'event_date': '2015-05-24', 'n_polls': 1} for scope in ('es-an', 'es-ar', 'es-ct', 'es-md')]
    ratings = [{'event_scope': 'es-md', 'event_date': '2015-05-24', 'rating': 58.6, 'rating_adj': 39.8},
               {'event_scope': 'es-ct', 'event_date': '2028-06-26', 'rating': 70.0, 'rating_adj': 71.0}]
    path = pages.rating_path(ratings, events, path_label, PATH_SCOPES, list(PATH_SCOPES), date(2026, 10, 15))
    assert [point['label'] for point in path['points']] == ['24 may 2015 · Andalucía, Aragón y 2 más']
    assert path['points'][0]['n_polls'] == 4 and path['points'][0]['rating'] == 70.0  # el siguiente cálculo tras esa fecha
    assert path['points'][0]['change'] == 11.4  # frente al rating con el que llegó (58,6)
    assert path['today']['rating'] == 70.0 and path['today']['event_date'] == '2026-10-15'  # la última fila, sin nacional
    empty = pages.rating_path([], events, path_label, PATH_SCOPES, list(PATH_SCOPES), date(2026, 10, 15))
    assert empty['today'] is None and empty['points'][0]['rating'] is None and empty['points'][0]['change'] is None


def test_casa_profile_path_card_lists_every_polled_election_and_defines_its_columns(houses):
    status, _, body = call(houses, '/casas/gad3')
    page = html(body)
    assert status == 200 and 'id="rating-path"' in page
    card = page[page.index('id="path"'):page.index('id="bullseye"')]
    table = re.search(r'<table id="path-table">(.*?)</table>', card, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', table) == [
        'Evento', 'Sondeos', 'Diferencial', 'Error medio', 'Sesgo bloques', 'Rating', 'Cambio']
    cells = lambda row: [re.sub(r'<[^>]+>', '', cell).strip() for cell in re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)]
    trs = re.findall(r'<tr>(.*?)</tr>', table, re.S)[1:]
    assert [cells(row) for row in trs] == [['Generales 2023', '14', '-0,2', '1,3', '1,5', '82,4', '2,4'],
                                            ['28 may 2023 · Aragón y Madrid', '5', '-1,0', '2,2', '0,2', '80,0', '1,5'],
                                            ['4 may 2021 · Madrid', '7', '-1,5', '2,1', '-0,8', '78,5', '7,5']]
    # los formatos (2026-10-17): barra divergente del diferencial en ±2 (verde a la izquierda, roja a la derecha), rojos
    # del error medio de 0 a 8, barra divergente del sesgo de bloques en ±8 en el color del bloque al que favorece (la
    # fixture sólo trae el primero, azul; el segundo, gris) y doble gradiente del cambio (rojo de -10 a 0, verde de 0 a 10)
    from mtpy.lib.pages.filters import bar_sides, shade
    first = trs[0]
    assert '<td class="cell-shade" style="background-color: {}">1,3</td>'.format(shade(1.3, 0, 8, '#d62728')) in first
    assert '<td class="cell-bar cell-diverging"><i class="fill pos" style="left: 45.0%; width: 5.0%"></i><span>-0,2</span></td>' in first
    bias = bar_sides(1.5, 8)
    assert '<td class="cell-bar cell-diverging"><i class="fill block" style="left: {}%; width: {}%; background: #1d84ce"></i><span>1,5</span></td>'.format(bias['left'], bias['width']) in first
    assert '<td class="cell-shade" style="background-color: {}">2,4</td>'.format(shade(2.37, 0, 10, '#2ca02c')) in first
    bias = bar_sides(-0.8, 8)
    assert '<i class="fill block" style="left: {}%; width: {}%; background: #9e9e9e"></i><span>-0,8</span>'.format(bias['left'], bias['width']) in trs[2]
    glossary = re.search(r'<details class="how" id="glosario">(.*?)</details>', card, re.S).group(1)
    assert re.findall(r'<dt>([^<]*)</dt>', glossary) == ['Evento', 'Sondeos', 'Diferencial', 'Error medio', 'Sesgo bloques', 'Rating', 'Cambio']
    assert 'a Derecha' in glossary and 'sube el rating' in glossary and 'Error de bloques' not in card and 'Rebaño' not in card
    assert header_tooltips(table) == glossary_entries(glossary)  # el tooltip de cada cabecera es su entrada del glosario
    assert 'de 0 a 100' in card and 'hasta hoy' in card
    data = initial(body)
    assert [(point['event_date'], point['kind'], point['n_polls']) for point in data['path']] == [
        ('2021-05-04', 'regional', 7), ('2023-05-28', 'regional', 5), ('2023-07-23', 'general', 14)]
    assert data['today']['rating'] == 82.37 and data['today']['label'] == 'Hoy'


def test_effects_table_drops_the_parties_without_any_value():
    records = [{'event_date': '2023-07-23', 'event_scope': 'es', 'party': 'PP', 'dev_result_c': 0.4, 'dev_cycle': 0.1},
               {'event_date': '2023-07-23', 'event_scope': 'es', 'party': 'VOX', 'dev_result_c': None, 'dev_cycle': -0.3},
               {'event_date': '2019-11-10', 'event_scope': 'es', 'party': 'VOX', 'dev_result_c': None, 'dev_cycle': None}]
    result = pages.effects_table(records)
    assert result['columns'] == ['PP'] and [row['cells'] for row in result['rows']] == [[0.4]]
    cycle = pages.effects_table(records, key='dev_cycle')
    assert cycle['columns'] == ['PP', 'VOX'] and [row['cells'] for row in cycle['rows']] == [[0.1, -0.3]]


def test_casas_glossary_explains_every_ranking_column_in_order(houses):
    """«Qué mide cada columna» del ranking: las siete columnas de la tabla, en su orden, con la regla de puntos del
    la confianza leída del catálogo; el glosario del perfil (camino al rating) no cambia."""
    page = html(call(houses, '/casas')[2])
    glossary = re.search(r'<details class="how" id="glosario">(.*?)</details>', page, re.S).group(1)
    assert re.findall(r'<dt>([^<]*)</dt>', glossary) == ['Encuestadora', 'Rating', 'Confianza', 'Elecciones', 'Sondeos',
                                                          'Diferencial', 'Error medio', 'Sesgo bloques', 'Rebaño']
    table = re.search(r'<table class="et et-rank" id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert header_tooltips(table) == glossary_entries(glossary)  # el tooltip de cada cabecera es su entrada del glosario
    assert 'entra en el promedio de la próxima elección' in glossary  # el rating del ranking es el de hoy
    # la fixture sólo trae un bloque en `vs`: el segundo queda sin nombre (y su barra, gris)
    assert 'más margen a Derecha del que hubo; negativo, más margen al segundo' in glossary
    assert 'Cada punto vale 8 de confianza, con un mínimo de 5.' in glossary
    assert 'cada ámbito y fecha por separado' in glossary  # elecciones
    assert ('Entre paréntesis, cuántas de ellas fueron elecciones generales: el dato con el que se calcula el criterio '
            '«Implantación» de la confianza.') in glossary
    assert 'todas se explican en «Qué mide cada columna»' in re.sub(r'\s+', ' ', page)
    profile = html(call(houses, '/casas/gad3')[2])
    profile_glossary = re.search(r'<details class="how" id="glosario">(.*?)</details>', profile, re.S).group(1)
    assert re.findall(r'<dt>([^<]*)</dt>', profile_glossary) == ['Evento', 'Sondeos', 'Diferencial', 'Error medio',
                                                                  'Sesgo bloques', 'Rating', 'Cambio']


def test_casas_ranking_shows_the_general_elections_in_brackets_in_elecciones(houses):
    """«Elecciones» lleva entre paréntesis las generales («28 (5)»), con «(generales)» bajo la cabecera; sin
    columna ni filtro aparte (2026-10-20)."""
    page = html(call(houses, '/casas')[2])
    table = re.search(r'<table class="et et-rank" id="ranking-table">(.*?)</table>', page, re.S).group(1)
    heads = re.findall(r'<th scope="col"[^>]*>([^<]*)', table)
    assert heads == ['Encuestadora', 'Rating', 'Confianza', 'Elecciones', 'Sondeos', 'Diferencial',
                     'Error medio', 'Sesgo bloques', 'Rebaño']
    assert '>Elecciones<span class="th-sub">(generales)</span></th>' in table
    assert table.count('<col ') == len(heads)
    assert '<td>2 (3)</td>' in table  # GAD3: 2 elecciones de la fixture, 3 generales
    assert 'ranking-national-events' not in page and 'data-national-events' not in page and 'Sólo con experiencia' not in page


def test_casas_ranking_with_a_known_zero_shows_zero_in_brackets(houses, monkeypatch):
    """A known count of 0 shows «(0)»; only an unknown count omits the brackets."""
    known = pd.DataFrame({
        'event_date': pd.to_datetime(['2026-11-29']), 'pollster_id': [1], 'pollster': ['CIS'], 'quality': [50.0],
        'num_events': [1], 'num_national_events': [0], 'num_polls': [3], 'error_avg': [1.0], 'error_blocks': [0.5],
        'bias_blocks': [0.5], 'rating': [60.0],
    })
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: known)
    webapi.queries._QUERIES.clear()
    page = html(call(houses, '/casas')[2])
    table = re.search(r'<table class="et et-rank" id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert '<td>1 (0)</td>' in table


def test_casas_ranking_without_num_national_events_shows_only_the_elections(houses, monkeypatch):
    """Old ratings rows (before the database column exists): the elections without brackets."""
    old = pd.DataFrame({
        'event_date': pd.to_datetime(['2026-11-29']), 'pollster_id': [1], 'pollster': ['CIS'], 'quality': [50.0],
        'num_events': [1], 'num_polls': [3], 'error_avg': [1.0], 'error_blocks': [0.5], 'bias_blocks': [0.5],
        'rating': [60.0],
    })
    monkeypatch.setattr(webapi.queries, 'get_ratings', lambda scope: old)
    webapi.queries._QUERIES.clear()
    page = html(call(houses, '/casas')[2])
    table = re.search(r'<table class="et et-rank" id="ranking-table">(.*?)</table>', page, re.S).group(1)
    assert '<td>1</td>' in table and '<td>1 (' not in table


def test_casas_ranking_shows_the_differential_and_the_block_bias_with_their_bars(houses):
    """Ranking: el diferencial con la barra del perfil (negativo en verde, menos sesgo que las demás, en ±2) y el sesgo
    de bloques con la barra divergente en ±8 pintada con el color del bloque al que favorece (positivo, el primero:
    Derecha, azul; negativo, el segundo, que la fixture no define: gris)."""
    from mtpy.lib.pages.filters import bar_sides
    page = html(call(houses, '/casas')[2])
    start = page.index('id="ranking-table"')
    table = page[start:page.index('</table>', start)]
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table, re.S)[1:]
    cis = next(row for row in rows if '>CIS<' in row)
    gad3 = next(row for row in rows if '>GAD3<' in row)
    assert '<i class="fill neg" style="left: 50.0%; width: 5.0%"></i><span>0,2</span>' in cis
    assert '<i class="fill pos" style="left: 25.0%; width: 25.0%"></i><span>-1,0</span>' in gad3
    bias = bar_sides(4.1, 8)
    assert '<i class="fill block" style="left: {}%; width: {}%; background: #1d84ce"></i><span>4,1</span>'.format(bias['left'], bias['width']) in cis
    bias = bar_sides(-3.0, 8)
    assert '<i class="fill block" style="left: {}%; width: {}%; background: #9e9e9e"></i><span>-3,0</span>'.format(bias['left'], bias['width']) in gad3
    assert 'class="help"' not in page


def test_block_bar_colors_follow_the_two_blocks_of_the_margin():
    """Los colores de la barra del sesgo de bloques: el del primer bloque de `vs` para el lado positivo, el del segundo
    para el negativo, gris cuando falta el bloque o la barra está vacía."""
    meta = {'bmaps': {'vs': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}},
            'parties': [{'name': 'PP', 'color': '#1d84ce'}, {'name': 'VOX', 'color': '#63be21'},
                        {'name': 'PSOE', 'color': '#ef1c27'}]}
    blocks, colors = pages.block_bar_colors(meta, pages.catalog(meta))
    assert blocks == ['Derecha', 'Izquierda']
    assert colors == {'pos': '#1d84ce', 'neg': '#ef1c27', 'zero': pages.OTHERS_COLOR}
    blocks, colors = pages.block_bar_colors({'bmaps': {'vs': {'Derecha': ['PP']}}}, pages.catalog(meta))
    assert blocks == ['Derecha'] and colors['pos'] == '#1d84ce' and colors['neg'] == pages.OTHERS_COLOR
    assert pages.block_bar_colors({}, pages.catalog(meta)) == ([], {'pos': pages.OTHERS_COLOR, 'neg': pages.OTHERS_COLOR,
                                                                   'zero': pages.OTHERS_COLOR})


def test_casa_profile_bullseye_table_shades_the_block_errors(houses):
    """Diana de errores: las celdas de cada bloque llevan doble gradiente, rojo de -8 a 0 y verde de 0 a 8, sobre el
    valor publicado (el de la isla de datos)."""
    from mtpy.lib.pages.filters import fmt_num, shade
    body = call(houses, '/casas/gad3')[2]
    table = re.search(r'<table id="bullseye-table">(.*?)</table>', html(body), re.S).group(1)
    data = initial(body)
    assert data['bullseye'] and data['blocks']
    for row in data['bullseye']:
        for block in data['blocks']:
            value = row[block]
            colour = shade(value, 0, -8, '#d62728') if value is not None and value < 0 else shade(value, 0, 8, '#2ca02c')
            assert '<td class="cell-shade" style="background-color: {}">{}</td>'.format(colour, fmt_num(value, 1)) in table, (block, value)
    assert 'rojo si se quedó corto y verde si se pasó' in re.sub(r'\s+', ' ', html(body))


# Seguimiento 2026-10-17 (recorrido de Luis): degradados y barras en las tablas de Histórico Errores, del detalle de una
# elección, del perfil y de Promedios; el tipo de la encuestadora en castellano; el filtro de años de la diana hasta hoy.

def test_shade_around_filter_shades_both_ways_from_a_centre():
    """`shade_around`: el color de abajo crece del centro hacia centro - span y el de arriba, hacia centro + span."""
    from mtpy.lib.pages.filters import shade, shade_around
    assert shade_around(-4, 0, 8, '#d62728', '#2ca02c') == shade(-4, 0, -8, '#d62728') == 'rgba(214, 39, 40, 0.275)'
    assert shade_around(4, 0, 8, '#d62728', '#2ca02c') == shade(4, 0, 8, '#2ca02c') == 'rgba(44, 160, 44, 0.275)'
    assert shade_around(0, 0, 8, '#d62728', '#2ca02c') == 'rgba(44, 160, 44, 0.0)'  # el centro, transparente
    assert shade_around(0.5, 1, 1, '#d62728', '#7f7f7f') == 'rgba(214, 39, 40, 0.275)'  # el rebaño: rojo bajo 1
    assert shade_around(1.5, 1, 1, '#d62728', '#7f7f7f') == 'rgba(127, 127, 127, 0.275)'  # y gris sobre 1
    assert shade_around(-20, 0, 8, '#d62728', '#2ca02c') == 'rgba(214, 39, 40, 0.55)'  # saturado en el tope
    for value, span in ((None, 8), (float('nan'), 8), (True, 8), (3, 0), (3, -1)):
        assert shade_around(value, 0, span, '#d62728', '#2ca02c') == 'transparent'
    assert pages.environment().filters['shade_around'] is pages.shade_around


def test_year_range_runs_from_the_first_year_to_today():
    assert pages.year_range({2019, 2023}, date(2026, 10, 17)) == [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    assert pages.year_range([2023, 2019], date(2021, 1, 1)) == [2019, 2020, 2021, 2022, 2023]  # nunca antes del último año
    assert pages.year_range([], date(2026, 10, 17)) == []


def test_table_blocks_put_the_left_block_first_and_bias_colors_follow_the_blocks():
    """Las columnas de bloque de las tablas van con Izquierda a la izquierda (los ejes de la diana no cambian) y la barra
    del sesgo toma el color del bloque al que favorece: el primero a la derecha (positivo), el segundo a la izquierda."""
    assert pages.table_blocks(['Derecha', 'Izquierda']) == ['Izquierda', 'Derecha']
    assert pages.table_blocks(['Izquierda', 'Derecha']) == ['Izquierda', 'Derecha']
    assert pages.table_blocks(['Derecha', 'Izquierda', 'Otros']) == ['Izquierda', 'Derecha', 'Otros']
    assert pages.table_blocks(['Derecha']) == ['Derecha'] and pages.table_blocks([]) == []
    meta = fixture_data('meta')
    grey = pages.OTHERS_COLOR
    assert pages.bias_colors(['Derecha', 'Izquierda'], meta, pages.catalog(meta)) == {'pos': '#1d84ce', 'neg': grey, 'zero': grey}
    assert pages.bias_colors(['Derecha'], meta, pages.catalog(meta)) == {'pos': '#1d84ce', 'neg': grey, 'zero': grey}
    assert pages.bias_colors([], meta, pages.catalog(meta)) == {'pos': grey, 'neg': grey, 'zero': grey}


def test_mtype_label_names_the_type_of_the_pollster_in_spanish():
    assert pages.mtype_label('state') == 'Pública' and pages.mtype_label('aggr') == 'Agregador'  # el sustantivo, como la prosa del sitio
    assert pages.mtype_label('online') == 'Panel Online'  # con las iniciales en mayúscula (Luis, 2026-10-17)
    assert pages.mtype_label('ivr') == 'Llamadas Automáticas'  # sin entrevistador; en el promedio con descuento (2026-11-30)
    for missing in (None, '', '-', float('nan')):
        assert pages.mtype_label(missing) == 'Privada'  # sin tipo en el catálogo: una encuestadora privada corriente
    assert pages.mtype_label('otro') == 'otro'  # un valor desconocido sale tal cual


def test_elecciones_events_table_shades_the_mean_error_and_bars_the_block_bias(events_site):
    """Elecciones publicadas: sin «Error de bloques» ni «Modelo»; el error medio con fondo rojo de 0 a 8 y el sesgo
    bloques con barra divergente en ±8 en el color del bloque al que favorecieron los sondeos (el primero, azul, a la
    derecha; el segundo a la izquierda, gris en la fixture porque no tiene partido)."""
    from mtpy.lib.pages.filters import bar_sides, fmt_num, shade
    body = call(events_site, '/elecciones', query='scope=es')[2]
    page = html(body)
    table = re.search(r'<table id="events-table">(.*?)</table>', page, re.S).group(1)
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col">(.*?)</th>', table)] == [
        'Elección', 'Sondeos', 'Encuestadoras', 'Error medio', 'Sesgo bloques']
    context = pages.elecciones_context(pages.parse_state({'scope': 'es'}))
    assert context['bias_colors'] == {'pos': '#1d84ce', 'neg': pages.OTHERS_COLOR, 'zero': pages.OTHERS_COLOR}
    assert len(context['events']) == 2
    for event in context['events']:
        bias = bar_sides(event['error_blocks'], 8)
        assert event['error_blocks'] > 0 and event['error_avg'] > 0
        assert '<td class="cell-shade" style="background-color: {}">{}</td>'.format(
            shade(event['error_avg'], 0, 8, '#d62728'), fmt_num(event['error_avg'], 1)) in table
        assert ('<td class="cell-bar cell-diverging"><i class="fill block" style="left: {}%; width: {}%; background: #1d84ce"></i>'
                '<span>{}</span></td>').format(bias['left'], bias['width'], fmt_num(event['error_blocks'], 1)) in table
    assert 'Modelo' not in table and '>sí<' not in table and table.count('<td') == 2 * 5
    card = re.sub(r'\s+', ' ', page[page.index('id="events"'):page.index('id="closing"')])
    assert 'hasta 8 puntos de margen' in card and 'más rojo cuanto mayor' in card and 'tiene backtest' not in card


def test_eleccion_last_table_shows_the_signed_bias_and_the_blocks_left_first(events_site):
    """Último sondeo de cada encuestadora: el error medio con fondo rojo de 0 a 8; «Sesgo bloques», con signo y barra
    divergente en ±8 en el color del bloque favorecido, en lugar del error de bloques sin signo; Izquierda antes que
    Derecha, ambas con doble gradiente rojo-verde en ±8. Los ejes de la diana siguen en el orden publicado."""
    from mtpy.lib.pages.filters import bar_sides, fmt_num, shade, shade_around
    body = call(events_site, '/elecciones/es/generales/2023-07')[2]
    page = html(body)
    table = re.search(r'<table id="last-table">(.*?)</table>', page, re.S).group(1)
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col">(.*?)</th>', table)] == [
        'Encuestadora', 'Muestra', 'Días antes', 'Error medio', 'Sesgo bloques', 'Izquierda', 'Derecha']
    data = initial(body)
    assert data['blocks'] == ['Derecha', 'Izquierda'] and 'table_blocks' not in data
    rows = re.findall(r'<tr>(.*?)</tr>', table, re.S)[1:]
    assert len(rows) == len(data['last']) == 3
    colors = {'pos': data['block_colors']['Derecha'], 'neg': data['block_colors']['Izquierda'], 'zero': pages.OTHERS_COLOR}
    for row, rendered in zip(data['last'], rows):
        cells = re.findall(r'<td[^>]*>.*?</td>', rendered, re.S)
        assert len(cells) == 7
        bias = bar_sides(row['error_blocks'], 8)
        assert cells[3] == '<td class="cell-shade" style="background-color: {}">{}</td>'.format(
            shade(row['error_avg'], 0, 8, '#d62728'), fmt_num(row['error_avg'], 2))  # dos decimales (Luis, 2026-12-02)
        assert cells[4] == ('<td class="cell-bar cell-diverging"><i class="fill block" style="left: {}%; width: {}%; background: {}"></i>'
                            '<span>{}</span></td>').format(bias['left'], bias['width'], colors[bias['side']], fmt_num(row['error_blocks'], 2))
        for cell, block in zip(cells[5:], ('Izquierda', 'Derecha')):
            assert cell == '<td class="cell-shade" style="background-color: {}">{}</td>'.format(
                shade_around(row[block], 0, 8, '#d62728', '#2ca02c'), fmt_num(row[block], 2))
    assert table.index('GAD3') < table.index('40dB') < table.index('CIS')  # el orden sigue siendo el error de bloques sin signo
    card = re.sub(r'\s+', ' ', page[page.index('id="last"'):page.index('id="poll-histogram"')])
    assert 'Error de bloques' not in table and 'rojo si se quedó corto y verde si se pasó' in card and 'hasta 8 puntos de margen' in card
    assert '<div class="l">Error de bloques</div>' in page  # las cajas de arriba siguen dando la magnitud


def test_casa_profile_tables_shade_both_ways_and_the_bullseye_years_run_to_today(houses):
    """Perfil: la tabla de la diana pone Izquierda antes que Derecha; el último sondeo y los efectos de casa llevan
    doble gradiente rojo-verde en ±8 (ya no el rojo sin signo); el rebaño, rojo de 1 a 0 y gris de 1 a 2; el filtro
    de años ofrece todos los años desde el primer evento hasta hoy."""
    from mtpy.lib.pages.filters import fmt_num, shade_around
    body = call(houses, '/casas/gad3')[2]
    page = html(body)
    data = initial(body)
    context = pages.casa_context(pages.parse_state({}), 2)
    bullseye = re.search(r'<table id="bullseye-table">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col">([^<]*)</th>', bullseye) == ['Elección', 'Fecha', 'Días antes', 'Izquierda', 'Derecha']
    assert data['blocks'] == ['Derecha', 'Izquierda'] and context['table_blocks'] == ['Izquierda', 'Derecha']
    cells = re.findall(r'<td class="cell-shade" style="background-color: ([^"]*)">([^<]*)</td>', bullseye)
    assert cells == [(shade_around(row[block], 0, 8, '#d62728', '#2ca02c'), fmt_num(row[block], 1))
                     for row in data['bullseye'] for block in ('Izquierda', 'Derecha')]
    years = list(range(2023, date.today().year + 1))
    assert context['bullseye_years'] == years and len(years) > 1
    for table_id, table in (('profile-last', context['last_table']), ('profile-last-consensus', context['last_consensus_table']),
                            ('profile-effects', context['effects_table']), ('profile-effects-cycle', context['cycle_table'])):
        rendered = re.search(r'<table id="{}">(.*?)</table>'.format(table_id), page, re.S).group(1)
        expected = [(shade_around(value, 0, 8, '#d62728', '#2ca02c'), fmt_num(value, 1)) for row in table['rows'] for value in row['cells']]
        assert re.findall(r'<td class="cell-shade" style="background-color: ([^"]*)">([^<]*)</td>', rendered) == expected, table_id
    assert context['last_table']['rows'] and context['effects_table']['rows']  # las tablas comprobadas tienen filas
    herding = re.search(r'<table id="profile-herding">(.*?)</table>', page, re.S).group(1)
    expected = [(shade_around(row['ratio'], 1, 1, '#d62728', '#7f7f7f'), fmt_num(row['ratio'], 2)) for row in context['herding_table']]
    assert expected and re.findall(r'<td class="cell-shade" style="background-color: ([^"]*)">([^<]*)</td>', herding) == expected
    effects = page[page.index('id="effects"'):page.index('id="herding"')]
    assert 'rojo si le daba menos voto' in effects and 'verde si le daba más' in effects
    assert 'más rojo cuanto más por debajo de 1' in page[page.index('id="herding"'):]


def test_promedios_result_tables_carry_the_probabilities_again(api):
    """La tabla de resultados es la única de la página del evento (2026-11-04): vuelven P(escaño), P(primero) y
    P(mayoría), que el 2026-10-17 se habían ido a la pestaña Escaños; el KPI «Primer partido» conserva su P(primero)."""
    page = html(call(api, '/es')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    assert 'P(primero)' in parties and 'P(mayoría)' in blocks and '%</td>' in parties
    # Partido, % Voto, Escaños, Rango 95% y las tres probabilidades (sin elección publicada: sin columnas «vs»)
    assert all(row.count('<td') == 7 for row in re.findall(r'<tr>(.*?)</tr>', parties, re.S)[1:])
    assert all(row.count('<td') == 5 for row in re.findall(r'<tr>(.*?)</tr>', blocks, re.S)[1:])
    card = page[page.index('<section class="card" id="seats"'):page.index('id="coalition"')]
    assert 'sus probabilidades' in card.split('<details')[0]  # the card lead promises them
    assert 'pestaña' not in card and re.search(r'<div class="s">P\(primero\) [\d,]+%</div>', page)  # the KPI keeps it


# 2026-10-17 (segunda petición de Luis): Promedios compara con la última elección publicada del ámbito en las dos tablas
# de resultados, en puntos y en escaños, por partido y por bloque.

def test_last_results_sum_the_previous_blocks_with_the_catalogue(events_site):
    """`last_results` con catálogo añade los totales por bloque del resultado anterior, con cada partido de entonces en
    el bloque que le dan los parámetros de esa elección (Cs en Derecha aunque ya no exista)."""
    catalog = pages.catalog(fixture_data('meta'))
    results = pages.last_results('es', catalog)
    assert results['date'] == '2023-07-23' and results['parties']['PP'] == {'seats': 160, 'pct': 33.06}
    assert results['blocks'] == {'Derecha': {'pct': 45.48, 'seats': 200}, 'Izquierda': {'pct': 31.44, 'seats': 150},
                                 'Otros': {'pct': 23.08, 'seats': 0}}
    assert 'blocks' not in pages.last_results('es')  # sin catálogo, como lo usa Inicio


def test_result_rows_carry_the_deltas_against_the_previous_election():
    summary = {'parties': [{'name': 'PP', 'pct': 33.1, 'seats': 135, 'p_first': 0.6},
                           {'name': 'Sumar', 'pct': 12.4, 'seats': 25, 'p_first': 0.0}],
               'blocks': [{'name': 'Derecha', 'pct': 45.2, 'seats': 178, 'p_majority': 0.4},
                          {'name': 'Izquierda', 'pct': 40.0, 'seats': 160, 'p_majority': 0.1}]}
    results = {'date': '2023-07-23', 'year': 2023, 'parties': {'PP': {'seats': 160, 'pct': 33.06}, 'UP': {'seats': 31, 'pct': 12.3}},
               'blocks': {'Derecha': {'pct': 45.48, 'seats': 200}, 'Izquierda': {'pct': 31.44, 'seats': 150}}}
    rows = pages.result_rows(summary, results)
    assert [(row['name'], row['prev_pct'], row['prev_seats'], row['delta_pct'], row['delta_seats']) for row in rows] == [
        ('PP', 33.06, 160, 0.04, -25), ('Sumar', None, None, None, None)]  # Sumar no concurrió: sin diferencia
    meta = fixture_data('meta')
    blocks = pages.block_result_rows(summary, meta, pages.Catalog(meta), results)
    assert [(row['name'], row['prev_pct'], row['prev_seats'], row['delta_pct'], row['delta_seats']) for row in blocks] == [
        ('Derecha', 45.48, 200, -0.28, -22), ('Izquierda', 31.44, 150, 8.56, 10)]
    # sin resultados anteriores, o sin bloques en ellos, las cuatro claves van a None
    assert all(row[key] is None for row in pages.result_rows(summary) for key in ('prev_pct', 'prev_seats', 'delta_pct', 'delta_seats'))
    assert all(row['delta_seats'] is None for row in pages.block_result_rows(summary, meta, pages.Catalog(meta), {'date': '2023-07-23', 'parties': {}}))
    # las diferencias de escaños que llevan los hemiciclos y la barra de Escaños: sólo las que existen, con el año
    assert pages.seat_deltas(summary, meta, pages.Catalog(meta), results) == {'parties': {'PP': -25}, 'blocks': {'Derecha': -22, 'Izquierda': 10}, 'year': 2023}
    assert pages.seat_deltas(summary, meta, pages.Catalog(meta), None) == {'parties': {}, 'blocks': {}, 'year': None}


def test_promedios_tables_compare_with_the_previous_election(events_site, fresh_app):
    """Con una elección publicada en el ámbito, las dos tablas llevan una columna «vs 2023» tras el voto y otra tras
    los escaños: una insignia con flecha verde si sube y roja si baja (sin degradados, Luis 2026-10-17) y un guion
    sin cambio o para un partido que no concurrió entonces."""
    summary = fixture_data('summary')
    summary['parties'].append(dict(summary['parties'][0], name='XX', seats=3, pct=1.0, seats_lo=0, seats_hi=5, p_first=0))
    summary['totals']['XX'] = 3
    writer = write_bundle(fresh_app.fs)
    for mode in bundle.MODES:  # the page reads the summary of its default mode (Elección for a run 52 days away)
        writer.write_json(bundle.path_part('es', RUN, 'summary', mode), 'summary', summary, 'es', run_id=RUN, mode=mode)
    webapi.site().manifest_cache_clear()
    page = html(call(events_site, '/es')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', parties) == [
        'Partido', '% Voto', 'vs 2023', 'Escaños', 'vs 2023', 'Rango 95%', 'P(escaño)', 'P(primero)', 'P(mayoría)']
    assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', blocks) == [
        'Bloque', '% Voto', 'vs 2023', 'Escaños', 'vs 2023', 'Rango 95%', 'P(mayoría)']
    assert parties.count('title="Diferencia en puntos frente al resultado oficial del 23 jul 2023"') == 1
    assert parties.count('title="Diferencia en escaños frente al resultado oficial del 23 jul 2023"') == 1
    rows = re.findall(r'<tr>(.*?)</tr>', parties, re.S)[1:]
    cells = lambda row: re.findall(r'<td><span class="dlt (\w+)">([^<]*)</span></td>', row)
    # PP: 33,1 − 33,06 = +0,04 → sin cambio apreciable; 135 − 160 = ▼ 25
    assert cells(rows[0]) == [('flat', '–'), ('down', '▼ 25')]
    assert cells(rows[1]) == [('flat', '–'), ('flat', '–')]  # XX no concurrió en 2023
    assert 'cell-shade' not in parties and 'cell-shade' not in blocks  # sin degradados en estas columnas
    # Derecha: 33,1 − 45,48 = −12,38 → ▼ 12,4; 135 − 200 = ▼ 65
    rows = re.findall(r'<tr>(.*?)</tr>', blocks, re.S)[1:]
    assert cells(rows[0]) == [('down', '▼ 12,4'), ('down', '▼ 65')]
    cards = re.sub(r'\s+', ' ', page[page.index('id="hemicycle-card"'):page.index('id="coalition"')])
    assert 'frente al resultado oficial' in cards and 'un guion' in cards and 'ya no existen' not in cards
    assert 'reagrupado con los bloques de hoy' in cards and 'Otros es el resto hasta 100' in cards
    assert 'flecha verde si sube y roja si baja' in cards and 'cuánto cambia frente a 2023' in cards  # el hemiciclo también lo dice
    # el hemiciclo recibe sólo las diferencias que existen (XX no concurrió), con el año
    assert initial(call(events_site, '/es')[2])['deltas'] == {'parties': {'PP': -25}, 'blocks': {'Derecha': -65}, 'year': 2023}


def test_promedios_tables_without_a_published_election_have_no_comparison(api):
    page = html(call(api, '/es')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    assert 'vs ' not in parties and 'cell-shade' not in parties and 'frente al resultado oficial' not in page


# Recorrido de Luis (2026-10-17, tarde): insignias con flecha en vez de degradados en las diferencias, también en los
# hemiciclos de Inicio y Promedios y en la barra de Escaños.

def test_delta_badge_filter_gives_an_arrow_and_a_direction():
    from mtpy.lib.pages.filters import delta_badge
    assert delta_badge(6) == {'dir': 'up', 'text': '▲ 6'} and delta_badge(-1) == {'dir': 'down', 'text': '▼ 1'}
    assert delta_badge(0) == {'dir': 'flat', 'text': '–'}
    assert delta_badge(0.04, 1) == {'dir': 'flat', 'text': '–'}  # redondea a 0,0: sin cambio apreciable
    assert delta_badge(-12.38, 1) == {'dir': 'down', 'text': '▼ 12,4'} and delta_badge(1.0, 1) == {'dir': 'up', 'text': '▲ 1,0'}
    assert delta_badge(-0.05, 1) == {'dir': 'down', 'text': '▼ 0,1'}  # medio punto arriba, como `delta`
    for missing in (None, float('nan'), True, 'x'):
        assert delta_badge(missing) == {'dir': 'flat', 'text': '–'}
    assert pages.environment().filters['badge'] is pages.delta_badge


def test_home_and_event_pages_embed_the_seat_deltas_for_their_hemicycles(events_site):
    """Los hemiciclos de Inicio y de la página del evento reciben las diferencias de escaños frente a la última
    elección."""
    hero = initial(call(events_site, '/')[2])['hero']
    assert hero['deltas'] == {'PP': -25} and hero['results_year'] == 2023
    data = initial(call(events_site, '/es')[2])
    assert data['deltas'] == {'parties': {'PP': -25}, 'blocks': {'Derecha': -65}, 'year': 2023}


def test_event_page_tables_put_the_seat_arrow_after_the_seats(events_site):
    """En las dos tablas de resultados la flecha de los escaños va justo después de la cifra (la cabecera y las
    columnas del voto: `test_promedios_tables_compare_with_the_previous_election`)."""
    page = html(call(events_site, '/es')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', page, re.S).group(1)
    assert re.search(r'<td><strong>135</strong></td>\s*<td><span class="dlt down">▼ 25</span></td>', parties)
    assert re.search(r'<td><strong>135</strong></td>\s*<td><span class="dlt down">▼ 65</span></td>', blocks)


def test_event_page_tables_without_a_published_election_have_no_comparison(api):
    body = call(api, '/es')[2]
    plain = html(body)
    assert 'vs 2023' not in plain and 'class="dlt' not in plain
    assert initial(body)['deltas'] == {'parties': {}, 'blocks': {}, 'year': None}


# Seguimiento 2026-10-20 (Luis): un partido que absorbe a otro en el `smap` del evento (FA a Sumar, PP a UPN) se compara
# con lo que obtuvieron ambos en la última elección, en vez de salir sin diferencia.

def test_lineage_blocks_follow_the_heirs_and_count_each_previous_party_once():
    """`lineage_blocks`: cada partido previo cuenta una vez, en el bloque del `vs` actual que lo lista o que lista a
    quien lo hereda; Otros es el resto."""
    previous = {'PP': {'pct': 33.0, 'seats': 136}, 'UPN': {'pct': 0.2, 'seats': 1}, 'VOX': {'pct': 12.4, 'seats': 33},
                'PSOE': {'pct': 31.7, 'seats': 121}, 'SUMAR': {'pct': 12.3, 'seats': 31}, 'PNV': {'pct': 1.1, 'seats': 5},
                'ERC': {'pct': 1.9, 'seats': 7}, 'BNG': {'pct': 0.6, 'seats': 1}, 'CC': {'pct': 0.5, 'seats': 1},
                'JxCat': {'pct': 1.6, 'seats': 7}, 'EHB': {'pct': 1.4, 'seats': 6}}
    inherited = dict(previous, PP={'pct': 33.2, 'seats': 137, 'inherited': ['PP', 'UPN']},
                     FA={'pct': 12.3, 'seats': 31, 'inherited': ['SUMAR']})
    vs = {'Derecha': ['PP', 'VOX', 'SALF'], 'Izquierda': ['PSOE', 'SUMAR', 'FA', 'UP']}
    out = pages.lineage_blocks(previous, inherited, vs)
    assert out['Derecha'] == {'pct': 45.6, 'seats': 170}          # UPN's seat is Derecha's already
    assert out['Izquierda'] == {'pct': 44.0, 'seats': 152}        # Sumar counted once, not twice through FA
    assert out['Otros']['seats'] == 349 - 170 - 152 and out['Otros']['pct'] == round(100 - 45.6 - 44.0, 2)


def test_event_page_block_deltas_follow_the_lineage_of_a_two_sided_vs(events_site, fresh_app):
    """Con un `vs` de dos lados en la meta del run, la columna «vs 2023» de los bloques (celdas y `deltas.blocks`)
    compara con el resultado de 2023 reagrupado por ese `vs`: Izquierda, Derecha y Otros (el resto)."""
    writer = bundle.BundleWriter(fresh_app.fs)
    meta = fixture_data('meta')
    meta['bmaps']['vs'] = {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}
    writer.write_json(bundle.path_part('es', RUN, 'meta'), 'meta', meta, 'es', run_id=RUN)
    summary = fixture_data('summary')
    summary['blocks'] = [dict(summary['blocks'][0], name=name, pct=pct, seats=seats)
                         for name, pct, seats in (('Izquierda', 30.0, 120), ('Derecha', 33.1, 135), ('Otros', 36.9, 95))]
    for mode in bundle.MODES:
        writer.write_json(bundle.path_part('es', RUN, 'summary', mode), 'summary', summary, 'es', run_id=RUN, mode=mode)
    body = call(events_site, '/es')[2]
    blocks = re.search(r'<table id="blocks-table">(.*?)</table>', html(body), re.S).group(1)
    # the seat column of each block (the vote column comes first in each row), by seats: Derecha, Izquierda, Otros
    assert re.findall(r'<strong>\d+</strong></td>\s*<td><span class="dlt (?:up|down|flat)">([^<]*)<', blocks) == [
        '▼ 65', '▼ 30', '▲ 95']
    assert initial(body)['deltas']['blocks'] == {'Izquierda': -30, 'Derecha': -65, 'Otros': 95}


def test_lineage_blocks_without_a_mapped_party_or_without_seats_have_no_value():
    """`lineage_blocks`: un lado sin ningún partido previo, o sin escaños en ellos, no tiene valor (no 0) y Otros
    tampoco lo tiene."""
    vs = {'Derecha': ['PP'], 'Izquierda': ['PSOE']}
    no_left = pages.lineage_blocks({'PP': {'pct': 40.0, 'seats': 150}, 'ERC': {'pct': 2.0, 'seats': 7}}, {}, vs)
    assert no_left['Izquierda'] == {'pct': None, 'seats': None} and no_left['Otros'] == {'pct': None, 'seats': None}
    assert no_left['Derecha'] == {'pct': 40.0, 'seats': 150}
    no_seats = pages.lineage_blocks({'PP': {'pct': 40.0, 'seats': None}, 'PSOE': {'pct': 30.0, 'seats': 100},
                                     'ERC': {'pct': 2.0, 'seats': 7}}, {}, vs)
    assert no_seats['Derecha'] == {'pct': 40.0, 'seats': None} and no_seats['Izquierda'] == {'pct': 30.0, 'seats': 100}
    assert no_seats['Otros'] == {'pct': 30.0, 'seats': None}


def test_inherited_results_replace_the_blocks_with_the_lineage_of_the_run_vs():
    """`inherited_results`: con `bmaps.vs` de dos lados los bloques del resultado previo siguen el linaje del smap."""
    results = {'date': '2023-07-23', 'year': 2023,
               'parties': {'PP': {'seats': 137, 'pct': 33.06}, 'UPN': {'seats': 1, 'pct': 0.21},
                           'SUMAR': {'seats': 31, 'pct': 12.33}, 'PNV': {'seats': 5, 'pct': 1.12}},
               'blocks': {'Derecha': {'seats': 137, 'pct': 33.06}}}
    meta = {'parties': [{'name': 'PP'}, {'name': 'FA'}],
            'smap': {'FA': [{'type': 'agg', 'names': ['SUMAR']}], 'PP': {'type': 'agg', 'names': ['UPN']}},
            'bmaps': {'vs': {'Derecha': ['PP'], 'Izquierda': ['FA']}}}
    out = pages.inherited_results(results, meta)
    assert out['blocks'] == {'Izquierda': {'pct': 12.33, 'seats': 31}, 'Derecha': {'pct': 33.27, 'seats': 138},
                             'Otros': {'pct': round(100 - 12.33 - 33.27, 2), 'seats': 174 - 31 - 138}}
    assert pages.inherited_results(results, {**meta, 'bmaps': {}})['blocks'] == results['blocks']


def test_inherited_results_sum_the_parties_a_run_party_absorbs():
    """`inherited_results`: el resultado previo de un partido es el suyo más el de los que absorbe por reglas `agg`
    sin regiones (el linaje del promedio de encuestas, `Simulator.poll_blocks`); las reglas `sub`, las regionales y
    las fuentes que el run simula aparte no cuentan; los resultados originales no se tocan."""
    results = {'date': '2023-07-23', 'year': 2023,
               'parties': {'PP': {'seats': 137, 'pct': 33.06}, 'SUMAR': {'seats': 31, 'pct': 12.33},
                           'UPN': {'seats': 1, 'pct': 0.21}, 'VOX': {'seats': 33, 'pct': 12.38}},
               'blocks': {'Derecha': {'seats': 171, 'pct': 45.65}}}
    meta = {'parties': [{'name': name} for name in ('PP', 'VOX', 'FA', 'UP', 'SALF', 'COMPROMIS')],
            'smap': {'FA': [{'type': 'agg', 'names': ['SUMAR']},
                            {'type': 'agg', 'names': [], 'regions': {'exclude': ['3', '12', '46']}}],
                     'UP': [{'type': 'sub', 'names': ['FA']}],
                     'COMPROMIS': [{'type': 'agg', 'names': ['SUMAR'], 'regions': ['3', '12', '46']}],
                     'PP': {'type': 'agg', 'names': ['UPN']},  # una regla suelta, sin lista, también vale
                     'SALF': [{'type': 'agg', 'names': ['VOX']}],  # VOX se simula aparte: conserva su resultado
                     'VOX': 'VOX'}}  # el formato antiguo del fixture se ignora
    out = pages.inherited_results(results, meta)
    assert out['parties']['FA'] == {'seats': 31, 'pct': 12.33, 'inherited': ['SUMAR']}
    assert out['parties']['PP'] == {'seats': 138, 'pct': 33.27, 'inherited': ['PP', 'UPN']}
    assert 'UP' not in out['parties'] and 'COMPROMIS' not in out['parties'] and 'SALF' not in out['parties']
    assert out['parties']['VOX'] == {'seats': 33, 'pct': 12.38} and out['parties']['SUMAR'] == {'seats': 31, 'pct': 12.33}
    assert out['blocks'] == results['blocks'] and out['year'] == 2023 and out['date'] == '2023-07-23'
    assert 'FA' not in results['parties'] and results['parties']['PP'] == {'seats': 137, 'pct': 33.06}  # sin tocar
    assert pages.inherited_results(None, meta) is None
    assert pages.inherited_results(results, {})['parties'] == results['parties']
    # sin escaños ni voto en ninguna de las partes, la diferencia queda sin valor
    bare = pages.inherited_results({'parties': {'SUMAR': {'seats': None, 'pct': None}}}, meta)
    assert bare['parties']['FA'] == {'seats': None, 'pct': None, 'inherited': ['SUMAR']}
    # a rule that only leaves out some provinces is still the lineage of the party (FA without Valencia, 2026-10-28)
    meta_exclude = {'parties': meta['parties'], 'smap': {'FA': {'type': 'agg', 'names': ['SUMAR'], 'regions': {'exclude': ['3']}}}}
    assert pages.inherited_results(results, meta_exclude)['parties']['FA'] == {'seats': 31, 'pct': 12.33, 'inherited': ['SUMAR']}


def test_result_rows_and_cards_carry_whom_a_party_is_compared_with():
    """Las filas y las tarjetas de Promedios llevan `prev_from`, los partidos cuyo resultado suma la comparación
    (vacío cuando es el propio), y las diferencias se calculan sobre esa suma."""
    summary = fixture_data('summary')  # PP: 135 escaños, 33,1 %
    meta = fixture_data('meta') | {'smap': {'PP': [{'type': 'agg', 'names': ['PSOE']}]}}
    results = {'date': '2023-07-23', 'year': 2023, 'blocks': {},
               'parties': {'PP': {'seats': 160, 'pct': 33.06}, 'PSOE': {'seats': 150, 'pct': 31.44}}}
    previous = pages.inherited_results(results, meta)
    row = pages.result_rows(summary, previous)[0]
    assert (row['prev_pct'], row['prev_seats'], row['delta_pct'], row['delta_seats']) == (64.5, 310, -31.4, -175)
    assert row['prev_from'] == ['PP', 'PSOE']
    assert pages.result_rows(summary, results)[0]['prev_from'] == []
    card = pages.party_cards(summary, meta, pages.Catalog(meta), previous)[0]
    assert (card['delta_seats'], card['delta_pct'], card['prev_from']) == (-175, -31.4, ['PP', 'PSOE'])
    assert pages.seat_deltas(summary, meta, pages.Catalog(meta), previous)['parties'] == {'PP': -175}


def test_promedios_compares_a_successor_with_the_parties_it_absorbs(events_site, fresh_app):
    """Con una regla `agg` en el `smap` del run (el PP absorbe al PSOE en el fixture), las columnas «vs 2023», las
    tarjetas, el hemiciclo y las tablas de la página del evento y el hemiciclo de Inicio comparan con la suma de ambos
    resultados, y la flecha dice con quién al pasar el ratón."""
    meta = fixture_data('meta') | {'smap': {'PP': [{'type': 'agg', 'names': ['PSOE']}]}}
    writer = write_bundle(fresh_app.fs)
    writer.write_json(bundle.path_part('es', RUN, 'meta'), 'meta', meta, 'es', run_id=RUN)
    webapi.site().manifest_cache_clear()
    page = html(call(events_site, '/es')[2])
    parties = re.search(r'<table id="parties-table">(.*?)</table>', page, re.S).group(1)
    row = re.findall(r'<tr>(.*?)</tr>', parties, re.S)[1]
    # PP: 33,1 − (33,06 + 31,44) = −31,4; 135 − (160 + 150) = −175
    assert re.findall(r'<td><span class="dlt (\w+)" title="([^"]*)">([^<]*)</span></td>', row) == [
        ('down', 'Frente a PP + PSOE en 2023', '▼ 31,4'), ('down', 'Frente a PP + PSOE en 2023', '▼ 175')]
    card = re.search(r'<article class="pc"[^>]*data-name="PP">(.*?)</article>', page, re.S).group(1)
    assert 'title="Flechas: frente al resultado de PP + PSOE el 23 jul 2023"' in card and '▼ 175' in card and '▼ 31,4' in card
    assert initial(call(events_site, '/es')[2])['deltas']['parties'] == {'PP': -175}
    assert 'suma lo que obtuvieron ambos' in re.sub(r'\s+', ' ', page)  # «Cómo leerlo» lo explica
    assert re.search(r'<td><strong>135</strong></td>\s*<td><span class="dlt down" title="Frente a PP \+ PSOE en 2023">▼ 175</span></td>', parties)
    assert initial(call(events_site, '/')[2])['hero']['deltas'] == {'PP': -175}


# Seguimiento 2026-10-19: el rating de la encuestadora en «Todas las encuestas» (Promedios y detalle de una elección),
# como badge en degradado rojo (0) - gris (50) - verde (100) entre la encuestadora y la fecha; el nombre enlaza al perfil.

def test_gradient_filter_mixes_the_stops_spread_over_the_range():
    """`gradient`: el color de un valor en una escala de varios tramos, los colores repartidos por igual entre los
    extremos; recortado en los extremos; transparente sin valor, sin rango o sin dos colores hexadecimales."""
    from mtpy.lib.pages.filters import gradient
    stops = ['#d62728', '#7f7f7f', '#2ca02c']
    assert gradient(0, 0, 100, stops) == '#d62728' and gradient(50, 0, 100, stops) == '#7f7f7f'
    assert gradient(100, 0, 100, stops) == '#2ca02c'
    assert gradient(25, 0, 100, stops) == '#ab5354' and gradient(75, 0, 100, stops) == '#569056'
    assert gradient(5, 0, 100, stops) == '#cd3031'
    assert gradient(-10, 0, 100, stops) == '#d62728' and gradient(140, 0, 100, stops) == '#2ca02c'  # recortado
    assert gradient(75, 100, 0, stops) == '#ab5354'  # el rango puede ir hacia abajo
    assert gradient(0.5, 0, 1, ['#000000', '#ffffff']) == '#808080'  # el medio redondea hacia arriba, como en JS
    for value, start, end, colors in ((None, 0, 100, stops), (float('nan'), 0, 100, stops), (True, 0, 100, stops),
                                      (3, 1, 1, stops), (3, 0, 100, ['#d62728']), (3, 0, 100, ['red', '#7f7f7f']),
                                      (3, 0, 100, [])):
        assert gradient(value, start, end, colors) == 'transparent', (value, start, end, colors)
    assert pages.RATING_COLORS == ('#d62728', '#7f7f7f', '#2ca02c')
    assert pages.environment().filters['gradient'] is pages.gradient


def test_polls_table_rows_carry_the_rating_badge_and_the_profile_link():
    polls = [
        {'date': '2026-10-01', 'pollster': 'Sigma Dos', 'pollster_id': 7, 'rating': 73.08, 'PP': 31.1},
        {'date': '2026-09-04', 'pollster': 'Ateneo del Dato', 'pollster_id': 9, 'rating': 5, 'PP': 25.5},
        {'date': '2026-09-02', 'pollster': 'CIS', 'PP': 30.0},
    ]
    rows = pages.polls_table(polls, ['PP'], {})['rows']
    assert [(row['rating'], row['rating_color']) for row in rows] == [
        ('73,1', pages.gradient(73.08, 0, 100, pages.RATING_COLORS)), ('5,0', '#cd3031'), ('–', None)]
    assert [row['href'] for row in rows] == ['/casas/sigma-dos', '/casas/ateneo-del-dato', None]


def test_chart_polls_keep_the_rating_and_add_the_profile_link():
    polls = {'parties': ['PP'], 'polls': [
        {'date': '2026-10-01', 'pollster': 'Sigma Dos', 'pollster_id': 7, 'rating': 73.08, 'PP': 31.1},
        {'date': '2026-09-02', 'pollster': 'CIS', 'PP': 30.0},
    ]}
    out = pages.chart_polls(polls)['polls']
    assert out[0]['rating'] == 73.08 and out[0]['href'] == '/casas/sigma-dos'
    assert 'rating' not in out[1] and out[1]['href'] is None


def test_promedios_polls_table_shows_the_rating_badge_between_the_house_and_the_date_and_links_the_profile(api, fresh_app):
    polls = fixture_data('polls')
    base = polls['polls'][0]
    polls['polls'] = [base | {'date': '2026-10-01', 'rating': 73.08},
                      base | {'date': '2026-09-01', 'pollster': 'Ateneo del Dato', 'pollster_id': 9, 'rating': 5.0},
                      base | {'date': '2026-08-01', 'pollster': 'Sin casa', 'pollster_id': None}]
    writer = bundle.BundleWriter(fresh_app.fs)
    writer.write_json(bundle.path_part('es', RUN, 'polls'), 'polls', polls, 'es', run_id=RUN)
    webapi.site().files.clear()
    body = call(api, '/es')[2]
    page = html(body).replace('\n', ' ')
    start = page.index('id="polls-table"')
    head = page[start:page.index('<tbody>', start)]
    assert '<col class="c-f"><col class="c-r"><col class="c-d"><col class="c-s">' in head
    assert head.index('data-key="pollster"') < head.index('data-key="rating"') < head.index('data-key="date"')
    assert re.search(r'<th scope="col" data-key="rating" title="[^"]+"><button type="button" class="sort">Rating \(0-100\)</button></th>', head)
    rows = re.findall(r'<tr>(.*?)</tr>', polls_tbody(page))
    assert len(rows) == 3
    assert '<a href="/casas/sigma-dos"><b>Sigma Dos</b></a>' in rows[0]
    assert '<td><span class="rt" style="background: {}">73,1</span></td>'.format(pages.gradient(73.08, 0, 100, pages.RATING_COLORS)) in rows[0]
    assert rows[0].index('</a>') < rows[0].index('class="rt"') < rows[0].index('1 Oct')
    assert '<td><span class="rt" style="background: #cd3031">5,0</span></td>' in rows[1]
    assert '<b>Sin casa</b>' in rows[2] and '<a href="/casas' not in rows[2] and '<td class="na">—</td>' in rows[2]
    foot = page[page.index('<tfoot>', start):page.index('</tfoot>', start)]
    assert foot.count('<td></td>') == 3  # rating, fecha y muestra vacías bajo la media simple
    assert 'El rating (0-100)' in page and 'rojo (0)' in page and 'su perfil' in page


def test_eleccion_cycle_table_shows_the_rating_each_house_arrived_with_and_links_its_profile(events_site):
    body = call(events_site, '/elecciones/es/generales/2023-07')[2]
    page = html(body).replace('\n', ' ')
    tbody = polls_tbody(page)
    assert 'Rating (0-100)' in page and 'llegó a esta elección' in page
    assert '<a href="/casas/gad3"><b>GAD3</b></a>' in tbody
    assert '<span class="rt" style="background: {}">0,9</span>'.format(pages.gradient(0.9, 0, 100, pages.RATING_COLORS)) in tbody
    data = initial(body)['polls']['polls']
    assert data[0]['rating'] == 0.8 and data[0]['href'] == '/casas/cis'


# --- Análisis ------------------------------------------------------------------------------------------------------

STUDY_VERDICTS = [('q1', 'SÍ'), ('q2', 'SIN EVIDENCIA'), ('q3', 'NO')]


def publish_study(fs, meta=None, parts=None, study='voto-cera'):
    """Publica el estudio de los fixtures y vacía las cachés del sitio."""
    write_study(fs, study=study, meta=meta, parts=parts)
    webapi.site().manifest_cache_clear()


def verdict_pills(page):
    """`(tono, etiqueta)` de las píldoras de veredicto de una página, en orden."""
    return re.findall(r'<span class="pill (q[123])"[^>]*>([^<]+)</span>', page)


def study_cards_html(page):
    """El HTML de la rejilla `#studies` de las tarjetas de los estudios (las tarjetas no anidan `div`)."""
    cards = page[page.index('<div class="studies" id="studies">'):]
    return cards[:cards.index('</div>')]


def test_menu_has_analisis_between_ranking_and_metodo(api):
    page = html(call(api, '/metodo')[2])
    nav = page[page.index('<nav aria-label="Secciones">'):]
    nav = nav[:nav.index('</nav>')]
    assert re.findall(r'href="([^"]+)"', nav) == ['/', '/elecciones', '/casas', '/analisis', '/metodo']
    assert '>Análisis</a>' in nav and 'aria-current' not in nav.split('/analisis')[1].split('</a>')[0]
    # the tab bar of the phones keeps its five entries: the Análisis pages light none
    assert [row['key'] for row in pages.TABBAR] == ['inicio', 'event', 'historico', 'ranking', 'metodo']
    assert '/analisis' not in pages.common.TABBAR_ACTIVE
    page = html(call(api, '/analisis')[2])
    tabbar = page[page.index('class="tabbar'):]
    assert 'aria-current' not in tabbar[:tabbar.index('</nav>')]


def test_analisis_index_lists_the_study_or_says_none(api, fresh_app):
    status, _, body = call(api, '/analisis')
    page = html(body)
    assert status == 200 and '<title>Análisis electorales con datos oficiales · Demoscopio</title>' in page
    assert 'href="/analisis" aria-current="page">Análisis</a>' in page
    assert 'Preguntas del debate electoral contestadas con datos oficiales, comprobables después de cada elección' in page
    assert 'Todavía no hay ningún análisis publicado.' in page and 'href="/analisis/voto-cera"' not in page
    publish_study(fresh_app.fs)
    page = html(call(api, '/analisis')[2])
    meta = fixture_data('study-meta')
    assert 'Todavía no hay ningún análisis publicado.' not in page
    # two cards per row on desktop, each with only the title, the subtitle and the link to the study
    cards = study_cards_html(page)
    assert meta['title'] in cards and meta['subtitle'] in cards
    assert '<a class="btn pri" href="/analisis/voto-cera">Ver el análisis completo' in cards
    assert verdict_pills(cards) == [] and 'Predicción registrada' not in cards and 'Comprobada el' not in cards


def test_analisis_unknown_study_is_404(api, fresh_app):
    for path in ('/analisis/nope', '/analisis/voto-cera'):
        status, headers, body = call(api, path)
        assert status == 404 and headers['cache-control'] == 'no-store', path
        assert 'Ese análisis no existe o no está publicado.' in html(body), path
    publish_study(fresh_app.fs)
    assert call(api, '/analisis/nope')[0] == 404
    status, _, body = call(api, '/analisis/voto-cera')
    page = html(body)
    assert status == 200
    assert '<title>El voto CERA en España y el efecto de la «Ley de Nietos» · Demoscopio</title>' in page
    assert '¿Es posible orquestar con éxito un fraude electoral significativo a través del censo exterior?' in page
    assert 'href="/analisis" aria-current="page">Análisis</a>' in page
    assert 'class="kpis"' in page and '2.769.645' in page
    assert '<span class="dlt up">▲ 19%</span> frente a 2023 (2.327.388)' in page  # the arrow is not escaped
    assert set(initial(body)) == {'state', 'census', 'origins', 'participation', 'ecological', 'slope', 'cannibal',
                                  'sensitive'}


def test_inicio_shows_the_studies_band_only_with_a_study(api, fresh_app):
    write_event(fresh_app.fs)  # a past election, for the «vs 2023» of the hero
    page = html(call(api, '/')[2])
    assert 'id="analisis"' not in page and 'href="/analisis/voto-cera"' not in page
    publish_study(fresh_app.fs)
    page = html(call(api, '/')[2])
    assert '<div class="sec-h" id="analisis"><h2>Análisis</h2><a href="/analisis">Ver los análisis ›</a></div>' in page
    band = page[page.index('id="analisis"'):]
    assert page.index('id="how"') < page.index('id="analisis"')
    # the same card as the index of the Análisis: title, subtitle and the button, no verdicts and no dates
    meta = fixture_data('study-meta')
    cards = study_cards_html(band)
    assert '<article class="card study-card">' in cards
    assert '<h3>{}</h3>'.format(meta['title']) in cards and meta['subtitle'] in cards
    assert '<a class="btn pri" href="/analisis/voto-cera">Ver el análisis completo' in cards
    assert verdict_pills(cards) == [] and 'Predicción registrada' not in cards and 'Comprobada el' not in cards


def test_api_url_study():
    assert pages.api_url('voto-cera', 'prediction', kind='study', fmt='csv', table='last-seat') == \
        '/api/v1/studies/voto-cera/prediction?format=csv&table=last-seat'
    assert pages.api_url('voto-cera', 'meta', kind='study') == '/api/v1/studies/voto-cera/meta'


def test_cera_context_figures_come_from_the_parts(api, fresh_app):
    publish_study(fresh_app.fs)
    context = pages.cera_context(pages.parse_state({}))
    meta, check = fixture_data('study-meta'), fixture_data('study-check')
    scenario = fixture_data('study-prediction')['scenarios']['convocatoria']
    previous = next(row for row in check['elections'] if row['date'] == '2023-07-23')
    figures = context['figures']
    assert figures['n_over_gap_2023'] == previous['n_over_gap']
    assert figures['decided_2023'] == [row['name'] for row in previous['decided']]
    assert figures['net_psoe_2023'] == previous['net_psoe']
    assert figures['census_total'] == 2769645 == meta['election']['census_total']
    assert figures['electors_2023'] == scenario['census'] - scenario['new_electors']
    assert figures['growth_abs'] == scenario['new_electors']
    assert figures['growth_pct'] == pytest.approx(100 * scenario['new_electors'] / figures['electors_2023'])
    assert figures['voters_projected'] == scenario['voters_projected']
    assert figures['votes_projected'] == scenario['votes_projected']
    assert figures['voters_2023'] == scenario['voters_2023'] and figures['changed'] is False
    assert figures['net_before'] == meta['regression']['net_before']
    assert figures['p_slope'] == meta['regression']['p_slope']
    # the page shows the periods updated to the last close (`now`); the article's window stays for «Cómo leerlo»
    assert (figures['g1'], figures['g2'], figures['ratio'], figures['periods_version']) == (600, 900, 1.5, 'now')
    assert (figures['g1_article'], figures['g2_article'], figures['ratio_article']) == (600, 1200, 2.0)
    assert figures['r'] == -0.743 and figures['n_ecological'] == 3
    assert figures['max_gain'] == 1 and figures['pool'] == 181032
    assert figures['report']['n_max'] == 3 and figures['sensitive_all'] == {'stock_share': 25.0, 'growth_share': 18.1}
    assert figures['sensitive_countries'] == {'stock_share': 31.0, 'growth_share': 27.5}
    assert figures['sensitive_version'] == 'now'
    # the litigation and the participation rates come from `params`
    assert figures['litigation'] == 163020 and figures['latam_rate'] == 5 and figures['rest_rate'] == 10
    assert context['registered'] == {'at': '2026-10-18', 'claim': meta['registered']['claim']}
    assert context['checked'] is False and context['sources'] == meta['sources']
    assert [verdict['label'] for verdict in context['verdicts']] == ['SÍ', 'SIN EVIDENCIA', 'NO']
    assert [kpi['label'] for kpi in context['kpis']] == ['Censo CERA 29-N', 'Inscripciones en litigio',
                                                         'Votantes CERA esperados']
    assert context['kpis'][0]['value'] == '2.769.645' and context['kpis'][2]['value'] == '239.221'
    assert len(context['csv_links']) == 15
    assert {'label': 'Último escaño por provincia (sobre 2023)',
            'href': '/api/v1/studies/voto-cera/prediction?format=csv&table=last-seat'} in context['csv_links']
    assert context['article']['date'] == '2026-06-30' and context['article']['url'].startswith('https://medium.com/')
    assert [page['href'] for page in context['pages'] if page['active']] == ['/analisis']
    # the KPI rows quote the litigation and the rates of `params`
    kpis = context['kpis']
    assert '<span class="dlt up">▲ 19%</span> frente a 2023 (2.327.388)' in str(kpis[0]['support'])
    assert kpis[1]['value'] == '163.020'
    assert kpis[1]['support'] == ('suspendidas por el Supremo el 10-09, mantenido el 12-10 · '
                                  'censo vigente: cerrado el 1-10-2026')
    assert kpis[2]['support'] == '~5% Latam · ~10% resto · 2023: 208.431'
    # without them in `params` and without a registration: no error, `None`, and the KPI notes drop their pieces
    publish_study(fresh_app.fs, meta={'params': {'election': meta['params']['election']}, 'registered_at': None,
                                      'registered': None})
    context = pages.cera_context(pages.parse_state({}))
    assert context['registered'] is None and context['figures']['litigation'] is None
    assert context['figures']['latam_rate'] is None and context['figures']['rest_rate'] is None
    assert context['kpis'][1]['support'] == 'censo vigente: cerrado el 1-10-2026'
    assert context['kpis'][2]['support'] == '2023: 208.431'


def test_lean_context_figures_come_from_the_parts(api, fresh_app):
    publish_study(fresh_app.fs, study='sesgo-cis')
    context = pages.lean_context(pages.parse_state({}))
    summary = fixture_data('sesgo-cis-summary')
    assert [k['label'] for k in context['kpis']] == ['Elecciones con la izquierda sobreestimada', 'Cuánto sobreestima a la izquierda frente a la derecha', 'A la izquierda del consenso de las demás encuestadoras']
    assert context['kpis'][0]['value'] == '{} de {}'.format(summary['with']['k_left'], summary['with']['n'])
    assert [t['key'] for t in context['tests']] == ['coin', 'dates', 'consensus'] and context['tests'][2]['highlight'] is True
    assert set(context['initial']) == {'state', 'bull', 'matrix', 'consensus', 'ranking', 'election', 'distance'}
    assert [link['label'] for link in context['csv_links']] == list(pages.CSV_LABELS['sesgo-cis'].values())
    assert context['elections'][0]['event_date'] >= context['elections'][-1]['event_date'] and all(e['period'] == 'with' for e in context['elections'])
    assert context['verdicts'][0]['label'] == 'SÍ' and context['verdicts'][1]['tone'] == 'q3'
    # figures, links and the distance ranking
    assert context['kpis'][1]['value'] == '8,3 puntos' and context['tests'][0]['value'] == '1 entre 9'
    assert [h['href'] for h in context['houses']] == ['/casas/gad3', '/casas/sigma-dos', '/casas/cis']
    assert [c['after'] for c in context['compare']] == [False, True]
    distance = context['initial']['distance']
    assert [d['dist'] for d in distance] == sorted(d['dist'] for d in distance)
    assert sum(d['consensus'] for d in distance) == 1 and context['initial']['bull']['blocks'] == ['Derecha', 'Izquierda']


def test_lean_context_survives_missing_parts(api, fresh_app):
    publish_study(fresh_app.fs, study='sesgo-cis')
    bundle.BundleWriter(fresh_app.fs).remove(bundle.path_study('sesgo-cis', 'election'))
    webapi.site().manifest_cache_clear()
    context = pages.lean_context(pages.parse_state({}))
    assert context['election'] is None and context['initial']['distance'] == []
    assert context['initial']['election']['consensus'] is None


def test_lean_view_models_return_empty_for_missing_keys():
    assert [k['value'] for k in pages.lean.kpis(None, None)] == [None, None, None]
    assert [t['value'] for t in pages.lean.tests({})] == [None, None, None]
    assert pages.lean.tech_note(None)['with']['all'] == '–'
    assert pages.lean.island({})['ranking'] == [] and pages.lean.island({})['distance'] == []


def test_lean_page_structure_and_wording(api, fresh_app):
    publish_study(fresh_app.fs, study='sesgo-cis')
    status, _, body = call(api, '/analisis/sesgo-cis'); page = html(body)
    assert status == 200 and '<h1 class="study-title">El sesgo del CIS de Tezanos</h1>' in page
    assert '/dist/js/pages/analisis-sesgo-cis.js' in page and 'id="initial-data"' in page
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page) == ['SÍ', 'NO', 'NO']
    assert page.count('<div class="kpi">') == 3 and 'Cuánto sobreestima a la izquierda frente a la derecha' in page
    for chart in ('bull-without', 'bull-with', 'matrix-chart', 'consensus-chart', 'ranking-chart', 'bull-2023', 'distance-chart'):
        assert re.search(r'<div class="chart[^"]*" id="%s" role="img" aria-label="[^"]+"></div>' % chart, page), chart
    assert 'class="chart square" id="bull-with"' in page and 'class="chart square wide" id="bull-2023"' in page
    assert page.count('class="pill brand" href="/api/v1/studies/sesgo-cis/') == 4
    assert 'Diferencia</td>' in page and 'Ganador' not in page
    # in the fixture Sigma Dos (6 de 6) beats the CIS (5 de 6): the neutral titles of question 2 (controller ruling)
    assert '<p class="ctitle">Casa por casa y elección por elección</p>' in page and 'monocolor' not in page
    assert '<p class="ctitle">Las casas, en proporción y magnitud</p>' in page and 'Ninguna otra encuestadora' not in page
    # question 1 has no table of elections (2026-10-27): the two bullseyes and the two boxes carry the figures
    assert 'elections-table' not in page and 'elections-more' not in page and 'Ver las ' not in page
    assert_public_wording(page, '/analisis/sesgo-cis')
    assert 'empresa' not in visible_text(page).lower() and 'max-width' not in page


def herd_today(monkeypatch, day):
    """Fix the day the texts of /analisis/rebano count from (``pages.herd.today``)."""
    monkeypatch.setattr(pages.herd, 'today', lambda: day)


def test_herd_chance_text():
    t = pages.herd.chance_text
    assert [t(None), t(0.0005), t(0.0013), t(0.05), t(0.5)] == [
        None, 'menos de 1 entre 1.000', '1 entre 769', '1 entre 20', 'como una moneda']


def test_herd_ci_and_pooled_texts():
    ci, pooled, both = pages.herd.ci_text, pages.herd.pooled_text, pages.herd.pooled_both_text
    assert ci({'ci': {'lo': -0.348, 'hi': -0.032}}) == 'entre el 3 y el 35 %'
    assert ci({'ci': {'lo': -0.281, 'hi': 0.186}}) == 'entre una subida del 19 % y una bajada del 28 %'
    assert ci({'ci': {'lo': 0.05, 'hi': 0.12}}) == 'entre el 5 y el 12 % de subida'
    assert ci({'ci': {'lo': -0.152, 'hi': -0.148}}) == 'en torno al 15 %' and ci({}) is None
    assert ci({'ci': {'lo': 0.101, 'hi': 0.104}}) == 'en torno al 10 % de subida'
    ff = {'pooled': {'change': -0.274, 'p': 0.0}}
    assert pooled(ff, 'al final', 'lejos de la votación') == (
        'Con todas las parejas de todas las elecciones juntas, la separación al final es un 27 % menor que lejos de '
        'la votación: por azar, menos de 1 entre 1.000.')
    assert pooled({'pooled': {'change': 0.004, 'p': 0.5}}, 'al final', 'lejos') == (
        'Con todas las parejas de todas las elecciones juntas, la separación al final es igual que lejos: como una '
        'moneda.')
    assert pooled({}, 'al final', 'lejos') is None
    text = both({'pooled': {'change': -0.232, 'p': 0.0}}, {'pooled': {'change': -0.062, 'p': 0.0575}})
    assert text == ('Con todas las parejas juntas: un 23 % menos en las tres últimas semanas que entre 3 y 8 semanas '
                    'antes (por azar, menos de 1 entre 1.000), y un 6 % menos hasta tres semanas antes que lejos '
                    '(por azar, 1 entre 17).')
    assert both({'pooled': {'change': 0.08, 'p': 0.9}}, {}) == (
        'Con todas las parejas juntas: un 8 % más en las tres últimas semanas que entre 3 y 8 semanas antes (como una '
        'moneda).')
    assert both({}, {}) is None


def test_herd_robustness_text_and_rows():
    summary = fixture_data('rebano-summary')
    assert pages.herd.robustness_text(summary) == (
        'Con 3, 5, 7 o 10 días entre los dos sondeos, la bajada conjunta al final queda entre el 23 y el 27 %, y en '
        'las tres últimas semanas entre el 21 y el 23 %; el recuento de elecciones que se acercan al final va de 11 '
        'de 18 con 3 días a 19 de 23 con 7. Con un mínimo de 6 comparaciones por pareja de casas (dos parejas de '
        'sondeos) quedan pocas elecciones: la tabla las enseña.')
    rows = pages.herd.robustness_rows(summary)
    assert len(rows) == 8 and rows[0]['default'] is True and (rows[0]['pair_days'], rows[0]['min_rows']) == (7, 3)
    assert rows[0]['far_final'] == {'count': '19 de 23', 'change': '−27 %', 'chance': 'menos de 1 entre 1.000'}
    assert rows[1]['far_final'] == {'count': '11 de 18', 'change': '−23 %', 'chance': 'menos de 1 entre 1.000'}
    assert rows[2]['far_final'] == {'count': '2 de 3', 'change': '−6 %', 'chance': 'como una moneda'}
    assert [(r['pair_days'], r['min_rows']) for r in rows] == [
        (7, 3), (3, 3), (3, 6), (5, 3), (5, 6), (7, 6), (10, 3), (10, 6)]
    assert pages.herd.robustness_text({}) is None and pages.herd.robustness_rows({}) == []
    # a cell without elections: dashes
    empty = dict(summary, robustness={'pair_days': [3], 'min_rows': [6], 'rows': [
        {'pair_days': 3, 'min_rows': 6, 'default': False, 'comparison': 'far_final', 'n': 0, 'k': 0,
         'median_change': None, 'change': None, 'p': None}]})
    assert pages.herd.robustness_rows(empty)[0]['far_final'] == {'count': '–', 'change': '–', 'chance': '–'}
    assert pages.herd.robustness_text(empty) is None


def test_herd_robustness_text_guards():
    summary = fixture_data('rebano-summary')
    rows = summary['robustness']['rows']

    # a rise in any cell of the sentence: the table speaks for itself
    rising = copy.deepcopy(summary)
    cell = next(r for r in rising['robustness']['rows']
                if (r['pair_days'], r['min_rows'], r['comparison']) == (3, 3, 'far_final'))
    cell['change'] = 0.12
    assert pages.herd.robustness_text(rising) is None

    # a malformed row (n without k) does not raise: its count is skipped
    broken = copy.deepcopy(summary)
    cell = next(r for r in broken['robustness']['rows']
                if (r['pair_days'], r['min_rows'], r['comparison']) == (3, 3, 'far_final'))
    cell.update(n=10, k=None)
    text = pages.herd.robustness_text(broken)
    assert 'va de 14 de 20 con 5 días a 19 de 23 con 7' in text and 'None' not in text

    # the warning is only for a larger minimum, in parentheses only for 6
    clause = 'Con un mínimo de'
    for min_rows, expected in (([1, 3], None), ([3, 8], 'Con un mínimo de 8 comparaciones por pareja de casas '
                                                        'quedan pocas elecciones: la tabla las enseña.')):
        other = copy.deepcopy(summary)
        other['robustness']['min_rows'] = min_rows
        text = pages.herd.robustness_text(other)
        assert (clause not in text) if expected is None else text.endswith(expected)


def test_herd_verdicts_branches():
    # the first two questions, as before the third (``chance=None``)
    v = lambda summary: {key: value for key, value in pages.herd.verdicts(summary).items() if key != 'q3'}  # noqa: E731
    sig = {'n': 23, 'k': 19, 'sign_p': 0.0013}
    flat = {'n': 17, 'k': 9, 'sign_p': 0.5}
    assert v({'comparisons': {'far_final': sig, 'far_mid': flat, 'mid_final': sig}}) == {
        'q1': {'label': 'SÍ, EN CONJUNTO', 'tone': 'q1'},
        'q2': {'label': 'SÍ, EN LAS TRES ÚLTIMAS SEMANAS', 'tone': 'q1'}}
    assert v({'comparisons': {'far_final': flat, 'far_mid': sig, 'mid_final': sig}})['q2']['label'] == 'SÍ, DESDE ANTES'
    assert v({'comparisons': {'far_final': {'n': 9, 'k': 6, 'sign_p': 0.25}, 'far_mid': flat, 'mid_final': flat}}) == {
        'q1': {'label': 'NO SE PUEDE DECIR', 'tone': 'q2'}, 'q2': {'label': 'NO', 'tone': 'q3'}}
    assert v({'comparisons': {'far_final': {'n': 9, 'k': 4, 'sign_p': 0.9}, 'far_mid': flat,
                              'mid_final': flat}})['q1'] == {'label': 'NO', 'tone': 'q3'}
    empty = {'n': 0, 'k': 0, 'sign_p': None}
    assert v({'comparisons': {'far_final': empty, 'far_mid': empty, 'mid_final': empty}}) == {
        'q1': {'label': 'SIN DATOS', 'tone': 'q2'}, 'q2': {'label': 'SIN DATOS', 'tone': 'q2'}}
    assert v(None)['q1']['label'] == 'SIN DATOS'
    assert pages.herd.verdicts(None)['q3'] == {'label': 'SIN DATOS', 'tone': 'q2'}


def test_herd_p_text_and_null_texts():
    herd = pages.herd
    assert herd.p_text(0.00005) == 'p < 0,0001' and herd.p_text(0.0004) == 'p < 0,001'
    assert herd.p_text(0.047) == 'p = 0,047' and herd.p_text(None) is None
    chance = fixture_data('rebano-chance')['chance']
    assert herd.null_text(chance) == (
        'Ninguna de las 20.000 barajas bajó del −12\u00a0%; lo observado es un −26\u00a0%, de 1,58 a 1,17 veces el '
        'error de las muestras: p\u00a0<\u00a00,0001 a dos colas. Las separaciones de las tres últimas semanas son un '
        '26\u00a0% menores que en el resto del ciclo (entre el 4 y el 38\u00a0%). En 25 de las 34 elecciones las '
        'mismas casas se acercan.')
    assert herd.null_sentences(chance)[0].endswith('a dos colas.')
    assert herd.null_sentences(chance)[1].startswith('Las separaciones')
    some = dict(chance, count_two=240, p_two=0.012, ci=None)
    assert herd.null_text(some).startswith(
        '240 de las 20.000 barajas llegaron tan lejos como lo observado (−26\u00a0%), que va de 1,58 a '
        '1,17 veces el error de las muestras: p\u00a0=\u00a00,012 a dos colas. Las separaciones')
    assert '(entre' not in herd.null_text(some)
    rise = dict(chance, change=0.12, count_two=900, p_two=0.045, ci={'lo': 0.02, 'hi': 0.2})
    assert ('son un 12\u00a0% mayores que en el resto del ciclo (entre el 2 y el 20\u00a0% de subida).'
            in herd.null_text(rise))
    assert herd.null_summary_text(chance) == (
        'Barajando 20.000 veces, ninguna baraja llega a lo observado: p\u00a0<\u00a00,0001.')
    assert herd.null_summary_text(some) == '240 de 20.000 barajas llegan a lo observado: p\u00a0=\u00a00,012.'
    assert herd.null_summary_text(dict(some, count_two=1, p_two=0.0001)) == (
        '1 de 20.000 barajas llega a lo observado: p\u00a0<\u00a00,001.')
    assert herd.sigmas(chance) == 8 and herd.sigmas(dict(chance, null=dict(chance['null'], sd=0))) is None
    assert herd.sigmas(dict(chance, null=None)) is None and herd.sigmas(None) is None
    assert herd.null_text(None) is None and herd.null_summary_text({}) is None and herd.null_sentences(None) is None
    assert herd.verdicts(fixture_data('rebano-summary'), chance)['q3'] == {'label': 'NO', 'tone': 'q1'}
    assert herd.verdicts({}, dict(chance, p_two=0.03))['q3'] == {'label': 'DIFÍCILMENTE', 'tone': 'q2'}
    assert herd.verdicts({}, dict(chance, p_two=0.3))['q3'] == {'label': 'SÍ, PODRÍA', 'tone': 'q3'}
    assert herd.verdicts({}, None)['q3'] == {'label': 'SIN DATOS', 'tone': 'q2'}
    # the first two verdicts do not read the third test
    summary = fixture_data('rebano-summary')
    assert {key: value for key, value in herd.verdicts(summary, chance).items() if key != 'q3'} == {
        key: value for key, value in herd.verdicts(summary).items() if key != 'q3'}


def test_herd_bars_sorted_and_clipped():
    rows = fixture_data('rebano-elections')['rows']
    b = pages.herd.bars(rows)
    assert [x['label'] for x in b][:2] == ['Generales 2015', 'Madrid 2021'] and b[-1]['label'] == 'Cataluña 2021'
    assert (b[0]['text'], b[0]['side'], b[0]['width']) == ('−45 %', 'down', 45)
    assert (b[-1]['text'], b[-1]['side'], b[-1]['width']) == ('+623 %', 'up', 100)
    assert pages.herd.bars([]) == [] and pages.herd.bars(None) == []


def test_herd_bars_side_follows_falls_and_small_changes_keep_a_decimal():
    rows = [{'comparison': 'far_final', 'label': label, 'change': change, 'falls': falls}
            for label, change, falls in (('A', -0.0, True), ('B', -0.003, True), ('C', 0.004, False),
                                         ('D', 0.12, False), ('E', -0.2, True))]
    b = {bar['label']: bar for bar in pages.herd.bars(rows)}
    # a change that rounds to −0 % still falls: its bar goes to the left, with its decimal
    assert (b['A']['side'], b['B']['side'], b['C']['side']) == ('down', 'down', 'up')
    assert (b['B']['text'], b['C']['text'], b['D']['text'], b['E']['text']) == ('−0,3 %', '+0,4 %', '+12 %', '−20 %')
    assert b['B']['width'] == 0.3


def test_herd_squares():
    s = pages.herd.squares({'n': 4, 'k': 3, 'sign_p': 0.3125})
    assert s == {'k': 3, 'n': 4, 'cells': [True, True, True, False], 'chance': 'como una moneda'}
    assert pages.herd.squares(None) == {'k': 0, 'n': 0, 'cells': [], 'chance': None}


def test_herd_live_text_states(monkeypatch):
    meta, current = fixture_data('rebano-meta'), fixture_data('rebano-current')['current']
    live = pages.herd.live_text

    def at(day, cur=current):
        herd_today(monkeypatch, day)
        flag = pages.herd.flags(meta, cur)
        return flag, live(cur, flag)

    flag, text = at(date(2026, 11, 6))
    assert text == 'El tramo de las tres últimas semanas empieza el 9 de noviembre.'
    assert (flag['has_run'], flag['held'], flag['days_left'], flag['year']) == (True, False, 23, '2026')
    assert (flag['election_day'], flag['veda_date'], flag['final_start']) == (
        '29 de noviembre', '23 de noviembre', '9 de noviembre')
    assert not flag['final_started'] and not flag['after_veda']
    during = dict(current, mid_final={'change': -0.12})
    assert at(date(2026, 11, 12), during)[1] == (
        'Por ahora, las mismas parejas de casas difieren un 12 % menos que entre 3 y 8 semanas antes.')
    assert 'un 12 % más que' in at(date(2026, 11, 12), dict(current, mid_final={'change': 0.12}))[1]
    flag, text = at(date(2026, 11, 30))
    assert text == 'Elección celebrada: entra en la cuenta con el escrutinio.' and flag['held']
    assert at(date(2026, 11, 6), None)[1] is None
    no_window = {key: value for key, value in current.items() if key != 'windows'}
    assert at(date(2026, 11, 6), no_window)[1] is None


def test_herd_kpis_with_and_without_a_run(monkeypatch):
    summary, meta = fixture_data('rebano-summary'), fixture_data('rebano-meta')
    current = fixture_data('rebano-current')['current']
    herd_today(monkeypatch, date(2026, 11, 6))
    flag = pages.herd.flags(meta, current)
    first, second, third = pages.herd.kpis(summary, current, flag)
    assert (first['value'], second['value']) == ('19 de 23', '23 de 29')
    assert first['support'] == 'por azar, 1 entre 769'
    assert second['support'] == 'hasta tres semanas antes, 9 de 17: como una moneda'
    assert third['label'] == 'Generales 2026, en directo' and third['value'] == '−5 %'
    assert 'el tramo final empieza el 9 de noviembre' in third['support'] and 'a 23 días' in third['support']
    assert third['support'].startswith('de separación entre las mismas parejas de casas, frente a más de 8 semanas')
    herd_today(monkeypatch, date(2026, 11, 12))
    third = pages.herd.kpis(summary, dict(current, mid_final={'change': -0.12}), pages.herd.flags(meta, current))[2]
    assert third['value'] == '−12 %' and 'empieza' not in third['support']
    herd_today(monkeypatch, date(2026, 11, 28))
    third = pages.herd.kpis(summary, current, pages.herd.flags(meta, current))[2]
    assert 'a 1 día' in third['support'] and 'a 1 días' not in third['support']
    third = pages.herd.kpis(summary, None, pages.herd.flags(meta, None))[2]
    assert (third['label'], third['value']) == ('Generales y autonómicas', '10 y 13')
    assert pages.herd.kpis(None, None, pages.herd.flags(None, None))[2]['value'] == '0 y 0'


def test_herd_context_assembles_the_parts(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    context = pages.herd_context(pages.parse_state({}))
    assert context['verdicts']['q1']['label'] == 'SÍ, EN CONJUNTO' and len(context['kpis']) == 3
    assert context['bars'][-1]['label'] == 'Cataluña 2021' and context['initial']['weeks']['buckets'][0]['lo'] == 27
    assert context['weeks_rows'] is True and context['weeks_since'] == '2008' and 'state' in context['initial']
    assert set(context['squares']) == {'far_mid', 'mid_final'} and context['has_run'] and context['year'] == '2026'
    assert context['live'].startswith('El tramo de las tres') and context['current']['label'] == 'Generales 2026'


def test_herd_live_rows(monkeypatch):
    current = fixture_data('rebano-current')['current']
    rows = pages.herd.live_rows(current)
    assert len(rows) == 1 and rows[0]['key'] == 'far_mid'
    assert (rows[0]['pairs'], rows[0]['r_a'], rows[0]['r_b'], rows[0]['change']) == (6, 1.05, 1.0, '−5 %')
    both = pages.herd.live_rows(dict(current, mid_final={'pairs': 4, 'r_a': 1.0, 'r_b': 1.2, 'change': 0.2}))
    assert [row['key'] for row in both] == ['far_mid', 'mid_final'] and both[1]['change'] == '+20 %'
    empty = pages.herd.live_rows(dict(current, far_mid={'pairs': 2, 'r_a': None, 'r_b': None, 'change': None}))
    assert (empty[0]['r_a'], empty[0]['change']) == (None, '–')
    assert pages.herd.live_rows(None) == [] and pages.herd.live_rows({}) == []


def herd_page(api):
    """The page of the herd study, its HTML and its visible text on one line."""
    status, _, body = call(api, '/analisis/rebano')
    page = html(body)

    return status, page, re.sub(r'\s+', ' ', visible_text(page))


def test_herd_page_structure_and_wording(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    status, page, text = herd_page(api)
    assert status == 200 and '<h1 class="study-title">¿Se comportan las encuestadoras como un rebaño?</h1>' in page
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page) == [
        'SÍ, EN CONJUNTO', 'SÍ, EN LAS TRES ÚLTIMAS SEMANAS', 'NO']
    assert page.count('<div class="kpi">') == 3
    assert '19 de 23' in text and '23 de 29' in text and '9 de 17' in text and 'como una moneda' in text
    assert '1 entre 769' in text and 'sólo en 3 la bajada es clara por sí sola' in text
    assert 'El tramo de las tres últimas semanas empieza el 9 de noviembre.' in text
    # elections + weeks + robustness + chance CSVs
    assert page.count('class="pill brand" href="/api/v1/studies/rebano/') == 4
    assert 'id="weeks-chart"' in page and 'matrix' not in page and 'id="initial-data"' in page
    for slug in ('resumen', 'pregunta-1', 'pregunta-2', 'pregunta-3', 'directo', 'como', 'datos'):
        assert 'rebano-%s.png' % slug in page, slug
    assert_public_wording(page, '/analisis/rebano')
    low = text.lower()
    # «copi» as a word start: the name of the site, Demoscopio, contains it
    assert not re.search(r'\bcopi', low)
    assert all(word not in low for word in ('vecino', 'empresa', 'indecis', 'rebaño por casa', 'none'))
    # the two questions of Luis everywhere (summary, index, cards), one form of the odds and the texts of the method
    # (question 1 is also the title of the page: <title> and <h1>)
    assert text.count('¿Se comportan las encuestadoras como un rebaño?') == 5
    assert text.count('¿Es mayor según se acerca la elección?') == 3
    assert 'Que ocurra en 19 de 23 sólo por azar: 1 entre 769.' in text and 'vez de cada' not in text
    assert 'por azar, 1 entre 769' in text and 'Tras el escrutinio, 2026 entra en los recuentos.' in text
    assert 'primero, lejos de la votación (a más de 8 semanas)' in text and 'mide cuánto cambia esa separación' in text
    assert 'más de lo que cabría esperar sólo por el azar' in text and 'el azar permite' not in text
    assert 'difieren lo que cabría esperar de sus muestras' in text and 'promedio' not in low
    assert 'al menos 3 comparaciones (pareja de sondeos y partido) por pareja de casas en cada tramo' in text
    assert ('baraja 2.000 veces el tramo de cada pareja de sondeos, con sus partidos juntos, '
            'dentro de cada pareja de casas') in text
    assert 'prueba conjunta' in text and 'remuestrear las elecciones 2.000 veces' in text
    assert 'intervalo (95 %) de la bajada mediana' in text
    assert 'con 3, 5, 7 y 10 días entre sondeos' in text
    assert 'bajada mediana del 15 % (entre el 3 y el 35 %)' in text
    assert 'un 27 % menor que lejos de la votación: por azar, menos de 1 entre 1.000' in text
    assert 'Con todas las parejas juntas: un 23 % menos en las tres últimas semanas' in text
    assert '(entre el 2 y el 27 %)' in text and 'id="robustness-table"' in page
    assert 'Con otros días entre sondeos y otro mínimo de comparaciones' in text
    assert page.count('<tr class="is-default">') == 1
    assert 'en los recuentos, una elección con muchos sondeos no pesa más' in text
    assert 'Las generales entran más a menudo' in text and 'a veces una sola pareja de sondeos' in text
    assert 'class="stack herd-page"' in page


def test_herd_page_without_pooled_ci_or_robustness(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    summary = fixture_data('rebano-summary')
    comparisons = {key: {name: value for name, value in comparison.items() if name not in ('pooled', 'ci')}
                   for key, comparison in summary['comparisons'].items()}
    publish_study(fresh_app.fs, study='rebano', parts={'summary': {'comparisons': comparisons, 'robustness': {}}})
    status, page, text = herd_page(api)
    assert status == 200 and 'bajada mediana del 15 %' in text and '1 entre 769' in text
    assert 'Con todas las parejas' not in text and 'entre el 3 y el 35 %' not in text
    assert 'robustness-table' not in page and 'Con otros días' not in text
    for absent in ('prueba conjunta', 'intervalo (95 %)', 'La robustez repite', 'en la prueba conjunta sí pesa más'):
        assert absent not in text
    assert 'así una elección con muchos sondeos no pesa más que otra con pocos.' in text
    assert_public_wording(page, '/analisis/rebano')


def test_herd_page_third_card_tests_the_null_hypothesis(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    status, _, body = call(api, '/analisis/rebano')
    page = html(body)
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert status == 200 and '<section class="card qcard shot q1" id="p3">' in page
    # after card 2 and before the live card
    assert page.index('id="p2"') < page.index('id="p3"') < page.index('id="directo"')
    assert 'rebano-pregunta-3.png' in page and '<a href="#p3" class="q1">3 · ¿Podría ser azar?</a>' in page
    # the visible text keeps the entities of the HTML: «p < 0,0001» is «p &lt; 0,0001»
    lt = lambda value: value.replace('<', '&lt;')  # noqa: E731
    # the index, the summary, the card and the label of its CSV
    assert text.count('¿Podría ser azar?') == 4
    assert 'PREGUNTA 3' in text
    assert lt('Barajando 20.000 veces, ninguna baraja llega a lo observado: p < 0,0001.') in text
    assert 'Tres preguntas, tres respuestas' in text and 'Dos preguntas' not in text
    assert '<div class="three">' in page
    assert ('Si en las tres últimas semanas las mismas casas se separasen igual que en el resto del ciclo, ¿qué bajada '
            'veríamos por puro azar? Para saberlo barajamos 20.000 veces qué parejas de sondeos de cada pareja de '
            'casas caen en las tres últimas semanas y cuáles en el resto, y medimos la bajada en cada baraja.') in text
    assert '<p class="ctitle">Lo que daría el azar, frente a lo observado</p>' in page
    assert ('20.000 barajas de las mismas 475 parejas de casas en 34 elecciones · cambio de la separación entre el '
            'resto del ciclo (de 3 semanas a un año antes) y las tres últimas semanas') in text
    sentence = pages.herd.null_text(fixture_data('rebano-chance')['chance'])
    assert '<div class="chart" id="chance-chart" role="img" aria-label="%s"></div>' % lt(sentence) in page
    sentence_text = sentence.replace('\u00a0', ' ')
    assert 'Cada barra cuenta las barajas que dieron ese cambio; la línea marca el observado.' in text
    assert lt(sentence_text) in text
    assert ('<b>Ninguna de las 20.000 barajas bajó del −12\u00a0%; lo observado es un −26\u00a0%, de 1,58 a 1,17 veces '
            'el error de las muestras: p\u00a0&lt;\u00a00,0001 a dos colas.</b> Las separaciones') in page
    assert '<summary>Qué se baraja y qué p damos</summary>' in page
    assert lt('Dentro de cada pareja de casas barajamos qué parejas de sondeos caen en las tres últimas semanas y '
              'cuáles en el resto, manteniendo cuántas hay en cada tramo y con las cifras de los partidos de cada '
              'pareja de sondeos juntas. La p es a dos colas: cuenta las barajas con un cambio tan grande como el '
              'observado en cualquier dirección, y suma una a las barajas y al total para no dar nunca cero; con '
              'ninguna de 20.000, p = 1/20.001. A una cola, p < 0,0001. Un sondeo que entra en varias parejas cuenta '
              'en todas, lo que hace la p algo optimista; con lo observado a unas 8 desviaciones típicas del azar, '
              'no cambia la conclusión. Las tarjetas 1 y 2 usan 2.000 barajas por elección.') in text
    assert ('La prueba de la tarjeta 3 baraja 20.000 veces, dentro de cada pareja de casas de cada elección, qué '
            'parejas de sondeos caen en las tres últimas semanas y cuáles en el resto del ciclo (21 a 365 días), y da '
            'la p a dos colas con la corrección (k + 1)/(B + 1).') in text
    slugs = re.findall(r'rebano-([a-z0-9-]+)\.png', page)
    assert 'pregunta-3' in slugs
    data = initial(body)
    assert data['chance']['permutations'] == 20000 and len(data['chance']['null']['bins']) == 28
    context = pages.herd_context(pages.parse_state({}))
    assert context['chance_test']['pairs'] == 475 and context['sigmas'] == 8
    assert context['null_summary'].startswith('Barajando') and context['null_text'] == sentence
    assert_public_wording(page, '/analisis/rebano')
    low = text.lower()
    assert not re.search(r'\bcopi', low) and 'permite el azar' not in low
    assert all(word not in low for word in ('vecino', 'empresa', 'none'))


def test_herd_null_sentences_round_the_edge_away_from_zero():
    herd = pages.herd
    chance = fixture_data('rebano-chance')['chance']
    assert chance['null']['min'] == -0.119 and 'bajó del −12\u00a0%' in herd.null_sentences(chance)[0]
    deeper = dict(chance, null=dict(chance['null'], min=-0.1234))
    assert 'bajó del −13\u00a0%' in herd.null_sentences(deeper)[0]
    assert 'bajó del −12\u00a0%' in herd.null_sentences(dict(chance, null=dict(chance['null'], min=-0.12)))[0]
    rise = dict(chance, change=0.12, null=dict(chance['null'], max=0.1234))
    assert 'subió del +13\u00a0%' in herd.null_sentences(rise)[0]


def test_herd_hard_spaces_hold_the_figures_together():
    herd = pages.herd
    assert herd.hard_spaces('un −12 % y p < 0,001, p = 0,02 en 3 p') == (
        'un −12\u00a0% y p\u00a0<\u00a00,001, p\u00a0=\u00a00,02 en 3 p')
    assert herd.hard_spaces(None) is None
    assert herd.percent(-0.26) == '−26 %'      # the shared helper keeps its plain space


def test_herd_page_note_has_the_one_sided_p_only_for_a_fall(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    _, page, text = herd_page(api)
    assert 'A una cola, p &lt; 0,0001.' in text
    assert 'A una cola, p\u00a0&lt;\u00a00,0001.' in page
    chance = fixture_data('rebano-chance')['chance']
    publish_study(fresh_app.fs, study='rebano', parts={'chance': {'chance': dict(chance, change=0.12)}})
    status, page, text = herd_page(api)
    assert status == 200 and 'A una cola' not in text and 'suma una a las barajas y al total' in text
    assert pages.herd_context(pages.parse_state({}))['null_p_one'] is None


def test_herd_method_text_keeps_the_space_between_sentences(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))

    def tech(parts=None):
        publish_study(fresh_app.fs, study='rebano', **({'parts': parts} if parts else {}))
        _, page, _ = herd_page(api)
        block = page.split('<div class="tech">')[1].split('</div>')[0]

        return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', block))

    with_chance = tech()
    assert 'cuenta en todas. El intervalo' in with_chance and 'veces. La prueba de la tarjeta 3' in with_chance
    assert '(k + 1)/(B + 1). La robustez' in with_chance
    without = tech({'chance': {'chance': None}})
    assert 'cuenta en todas. El intervalo' in without and 'veces. La robustez' in without
    assert 'prueba de la tarjeta 3' not in without

    for text in (with_chance, without):
        assert not re.search(r'[a-z0-9)]\.[A-Z]', text)


def test_herd_page_third_card_with_some_shuffles_and_no_interval_or_spread(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    chance = fixture_data('rebano-chance')['chance']
    chance = dict(chance, count_two=240, count_one=120, p_two=0.012, p_one=0.006, ci=None,
                  null=dict(chance['null'], sd=None))
    publish_study(fresh_app.fs, study='rebano', parts={'chance': {'chance': chance}})
    status, page, text = herd_page(api)
    assert status == 200 and '<section class="card qcard shot q2" id="p3">' in page
    assert 'DIFÍCILMENTE' in text and '240 de 20.000 barajas llegan a lo observado: p = 0,012.' in text
    assert 'con 240 de 20.000, p = 241/20.001. A una cola, p = 0,006.' in text
    assert 'desviaciones' not in text and 'lo que hace la p algo optimista. Las tarjetas 1 y 2' in text
    assert '(entre' not in text.split('Las separaciones de las tres últimas semanas')[1].split('.')[0]
    assert_public_wording(page, '/analisis/rebano')


def test_herd_page_without_the_chance_part_is_as_before(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano', parts={'chance': {'chance': None}})
    status, page, text = herd_page(api)
    assert status == 200 and 'id="p3"' not in page and 'Podría ser azar' not in text
    assert 'prueba de la tarjeta 3' not in text and 'chance-chart' not in page and 'PREGUNTA 3' not in text
    assert 'Dos preguntas, dos respuestas' in text and '<div class="three two">' in page
    # nor its CSV: the three of before
    assert page.count('class="pill brand" href="/api/v1/studies/rebano/') == 3 and '/rebano/chance' not in page
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page) == [
        'SÍ, EN CONJUNTO', 'SÍ, EN LAS TRES ÚLTIMAS SEMANAS']
    assert 'rebano-pregunta-3.png' not in page
    context = pages.herd_context(pages.parse_state({}))
    assert context['chance_test'] is None and context['null_text'] is None and context['initial']['chance'] is None
    assert_public_wording(page, '/analisis/rebano')


def test_herd_page_bars_and_squares(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    _, page, _ = herd_page(api)
    bars = re.findall(r'<div class="herd-bar" role="listitem"><span class="herd-label">([^<]+)</span>.*?'
                      r'<i class="(down|up)" style="width: ([\d.]+)%"></i>.*?<span class="herd-value">([^<]+)</span>',
                      page, re.S)
    assert [(b[0], b[1]) for b in bars] == [('Generales 2015', 'down'), ('Madrid 2021', 'down'),
                                             ('Generales 2016', 'down'), ('Generales 2023', 'up'),
                                             ('Cataluña 2021', 'up')]
    assert bars[0][2:] == ('45.0', '−45 %') and bars[-1][2:] == ('100.0', '+623 %')
    blocks = re.findall(r'<div class="herd-squares" role="img" aria-label="([^"]+)">(.*?)</div>', page, re.S)
    assert len(blocks) == 2
    assert 'Hasta tres semanas antes' in page and 'En las tres últimas semanas' in page
    far_mid, mid_final = blocks
    assert (far_mid[1].count('class="sq on"'), far_mid[1].count('class="sq"')) == (9, 8)
    assert (mid_final[1].count('class="sq on"'), mid_final[1].count('class="sq"')) == (23, 6)


def test_herd_page_live_card_states(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 30))
    publish_study(fresh_app.fs, study='rebano')
    status, page, text = herd_page(api)
    assert status == 200 and 'elección celebrada, pendiente del escrutinio' in text
    assert 'Elección celebrada: entra en la cuenta con el escrutinio.' in text and 'id="directo"' in page
    assert 'Tras el escrutinio' not in text and 'mediana de −' not in text
    herd_today(monkeypatch, date(2026, 11, 12))
    publish_study(fresh_app.fs, study='rebano', parts={'current': {'current': dict(
        fixture_data('rebano-current')['current'], mid_final={
            'pairs': 4, 'rows_a': 9, 'rows_b': 7, 'r_a': 1.0, 'r_b': 0.88, 'change': -0.12, 'falls': True, 'p': 0.2})}})
    _, page, text = herd_page(api)
    assert 'difieren un 12 % menos que entre 3 y 8 semanas antes' in text and 'se actualiza cada día' in text
    assert 'Tras el escrutinio' in text and 'bajada mediana del 15 %' in text and 'por azar, 1 entre 769' in text
    publish_study(fresh_app.fs, study='rebano', meta={'election': None}, parts={'current': {'current': None}})
    status, page, text = herd_page(api)
    assert status == 200 and 'id="directo"' not in page and 'Evidencia histórica' in text
    assert 'Generales y autonómicas' in text and '10 y 13' in text and 'None' not in text
    assert 'directo' not in re.findall(r'rebano-([a-z0-9-]+)\.png', page)


def test_herd_page_without_far_mid_elections(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    summary = fixture_data('rebano-summary')
    summary['comparisons']['far_mid'] = {'n': 0, 'k': 0, 'sign_p': None, 'clear': 0, 'median_change': None}
    publish_study(fresh_app.fs, study='rebano', parts={'summary': summary})
    status, page, text = herd_page(api)
    assert status == 200 and 'None' not in text
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page)[1] == 'SÍ, EN LAS TRES ÚLTIMAS SEMANAS'
    assert page.count('class="herd-squares"') == 1 and '<p class="ctitle">Hasta tres semanas antes' not in page


def test_herd_weeks_text_with_and_without_a_current_election():
    weeks = fixture_data('rebano-weeks')
    assert pages.herd.weeks_text(weeks) == (
        'La media de las 7 generales pasadas pasa de 1,65 a más de 27 semanas a 1,07 en las tres últimas; '
        'Generales 2026 va en 1,06 entre 3 y 4 semanas antes.')
    past = dict(weeks, rows=[row for row in weeks['rows'] if not row['current']])
    assert pages.herd.weeks_text(past) == (
        'La media de las 7 generales pasadas pasa de 1,65 a más de 27 semanas a 1,07 en las tres últimas.')
    # the current election with no ratio in any bucket ends the sentence there as well
    silent = dict(weeks, rows=[dict(row, ratio=None) if row['current'] else row for row in weeks['rows']])
    assert pages.herd.weeks_text(silent).endswith('a 1,07 en las tres últimas.')
    no_mean = dict(weeks, mean=[dict(row, ratio=None) for row in weeks['mean']])
    assert [pages.herd.weeks_text(w) for w in (None, {}, {'rows': [], 'mean': []}, no_mean)] == [None] * 4


def test_herd_page_draws_the_weeks_chart_before_the_squares(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano')
    status, _, body = call(api, '/analisis/rebano'); page = html(body)
    assert status == 200
    chart = page.index('id="weeks-chart"')
    assert page.index('id="p2"') < chart < page.index('class="herd-squares"')
    assert 'Separación entre casas por semanas hasta la elección' in page
    sentence = ('La media de las 7 generales pasadas pasa de 1,65 a más de 27 semanas a 1,07 en las tres últimas; '
                'Generales 2026 va en 1,06 entre 3 y 4 semanas antes.')
    assert '<div class="chart" id="weeks-chart" role="img" aria-label="%s"></div>' % sentence in page
    data = initial(body)
    assert data['weeks']['buckets'][0]['label'] == '27-52' and 'state' in data
    assert len(data['weeks']['rows']) == 56 and data['weeks']['mean'][-1]['ratio'] == 1.07
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert ('Generales desde 2008 y las de 2026, que se completa cada día · pares de sondeos de casas distintas '
            'con 7 días o menos de diferencia') in text
    assert ('Cada línea es una elección general; la discontinua, la media de las pasadas; la azul, 2026, que avanza '
            'con cada actualización. La línea en 1 es lo que cabría esperar sólo por el azar de las muestras. '
            'La curva usa todas las parejas de cada tramo; los recuentos de abajo comparan las mismas parejas. '
            'Un tramo con menos de dos parejas de sondeos no se dibuja.') in text
    assert_public_wording(page, '/analisis/rebano')
    assert 'empresa' not in text.lower() and not re.search(r'\bcopi', text.lower())


@pytest.mark.parametrize('day, csub, tnote', [
    (date(2026, 11, 25), 'Generales desde 2008 y las de 2026, congeladas en la veda',
     'la discontinua, la media de las pasadas; la azul, 2026, congelada en la veda.'),
    (date(2026, 11, 30), 'Generales desde 2008 y las de 2026, hasta el cierre de los sondeos',
     'la discontinua, la media de las pasadas; la azul, 2026, hasta el cierre de los sondeos.'),
])
def test_herd_page_weeks_texts_in_the_veda_and_after(api, fresh_app, monkeypatch, day, csub, tnote):
    herd_today(monkeypatch, day)
    publish_study(fresh_app.fs, study='rebano')
    status, _, body = call(api, '/analisis/rebano')
    text = re.sub(r'\s+', ' ', visible_text(html(body)))
    assert status == 200 and csub + ' · pares de sondeos' in text and tnote in text
    assert 'se completa cada día' not in text and 'avanza con cada actualización' not in text


def test_herd_weeks_text_names_the_bucket_in_words():
    weeks = {'mean': [{'lo': 0, 'hi': 2, 'ratio': 1.0}], 'rows': [
        {'event_date': 'a', 'label': 'G', 'current': True, 'lo': lo, 'hi': hi, 'ratio': 1.5}
        for lo, hi in ((0, 2), (27, 52), (5, 7))]}
    sentences = []
    for keep in (0, 1, 2):
        part = dict(weeks, rows=[weeks['rows'][keep]])
        sentences.append(pages.herd.weeks_text(part).split('; ')[1])
    assert sentences == ['G va en 1,50 en las tres últimas semanas.', 'G va en 1,50 a más de 27 semanas.',
                         'G va en 1,50 entre 5 y 7 semanas antes.']


def test_herd_page_weeks_without_a_current_election(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    weeks = fixture_data('rebano-weeks')
    weeks['rows'] = [row for row in weeks['rows'] if not row['current']]
    publish_study(fresh_app.fs, study='rebano', meta={'election': None},
                  parts={'current': {'current': None}, 'weeks': weeks})
    status, _, body = call(api, '/analisis/rebano'); page = html(body)
    text = re.sub(r'\s+', ' ', visible_text(page))
    assert status == 200 and 'id="weeks-chart"' in page
    assert 'Generales desde 2008 · pares de sondeos de casas distintas con 7 días o menos de diferencia' in text
    assert 'Cada línea es una elección general; la discontinua, la media de las pasadas. La línea en 1' in text
    assert 'se completa cada día' not in text and 'la azul' not in text
    assert ('aria-label="La media de las 7 generales pasadas pasa de 1,65 a más de 27 semanas a 1,07 en las tres '
            'últimas."') in page


def test_herd_page_without_weeks_rows_has_no_chart(api, fresh_app, monkeypatch):
    herd_today(monkeypatch, date(2026, 11, 6))
    publish_study(fresh_app.fs, study='rebano', parts={'weeks': {'buckets': [], 'rows': [], 'mean': []}})
    status, _, body = call(api, '/analisis/rebano'); page = html(body)
    assert status == 200 and 'weeks-chart' not in page and 'se completa cada día' not in page
    assert 'Separación entre casas por semanas' not in page and initial(body)['weeks']['rows'] == []
    context = pages.herd_context(pages.parse_state({}))
    assert context['weeks_rows'] is False and context['weeks_text'] is None and context['weeks_since'] is None


def test_analisis_index_lists_rebano_when_published(api, fresh_app):
    publish_study(fresh_app.fs, study='rebano')
    page = html(call(api, '/analisis')[2])
    assert '/analisis/rebano' in page and '¿Se comportan las encuestadoras como un rebaño?' in page


def test_shy_page_structure_and_wording(api, fresh_app):
    publish_study(fresh_app.fs, study='voto-oculto')
    status, _, body = call(api, '/analisis/voto-oculto'); page = html(body)
    assert status == 200 and '<h1 class="study-title">¿Voto oculto de quién?</h1>' in page
    assert '/dist/js/pages/analisis-voto-oculto.js' in page and 'id="initial-data"' in page
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page) == ['NO', 'NO', 'DE NADIE']
    assert page.count('<div class="kpi">') == 3 and '40 de 92' in page and '22 de 39' in page and '2,0<small> puntos</small>' in page
    assert 'Evidencia histórica · 92 elecciones con sondeos · 16 generales desde 1977 y 76 autonómicas desde 2009' in page
    for chart in ('left-chart', 'vox-chart', 'parties-chart'):
        assert re.search(r'<div class="chart[^"]*" id="%s" role="img" aria-label="[^"]+"></div>' % chart, page), chart
    assert page.count('class="pill brand" href="/api/v1/studies/voto-oculto/') == 2
    assert 'Refutada' in page and 'Tezanos' in page and 'con una moneda saldrían 19 ó 20' in page and 'del 26 %' in page
    assert 'más veces le dan de más que de menos' in page and '(1977, 1986, 1993, 1996, 2004 y 2023)' in page
    assert 'la cuenta que vale es Izquierda − Derecha, repartida 34 a 42' in page and 'en las 76 autonómicas la racha desaparece' in page
    assert 'Desde finales de 2018, en las 32 autonómicas' in page and 'de más en 30' in page and 'Andalucía 2018' in page
    assert 'Sondeos finales, hoy' in page and '35,4' in page and 'sondeos del 22 de octubre al 5 de noviembre (12)' in page
    assert 'Frente Amplio' not in page and 'FA' in visible_text(page)   # the column is the run's party name
    assert_public_wording(page, '/analisis/voto-oculto')
    assert 'empresa' not in visible_text(page).lower() and 'max-width' not in page
    assert 'permite el azar' not in page   # Luis, 2026-11-06: «cabría esperar sólo por el azar»
    data = initial(body)
    assert len(data['left_bars']) == 8 and all(isinstance(bar['general'], bool) for bar in data['left_bars'])
    assert len(data['vox_bars']) == 6
    assert len(data['party_strip']['order']) == 6 and data['party_strip']['means']['PSOE'] == -0.12


def test_shy_page_conditions_follow_the_figures(api, fresh_app):
    summary = fixture_data('voto-oculto-summary')
    summary = summary | {'verdicts': {'p1': 'SÍ', 'p2': 'SÍ', 'p3': 'DE PSOE'},
                         'left': summary['left'] | {'all': summary['left']['all'] | {'under': 60, 'over': 32, 'mean': -1.1, 'p_t': 0.004}},
                         'vox': summary['vox'] | {'under': 30, 'over': 9, 'mean': -1.4, 'p_t': 0.001, 'p_sign': 0.0004}}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page) == ['SÍ', 'SÍ', 'DE PSOE']
    assert 'Confirmada' in page and 'Refutada' not in page and 'más veces de menos que de más' in page
    assert 'la creencia se sostiene' in page and 'lo que se espera de unos sondeos sin sesgo' not in page and 'del 0,04 %' in page
    assert 'permite el azar' not in page


def test_shy_page_after_card_shows_only_the_values_present(api, fresh_app):
    summary = fixture_data('voto-oculto-summary')
    summary['current'] = summary['current'] | {'values': {'PSOE': 26.4, 'PP': 31.3}, 'names': ['PP', 'PSOE', 'VOX']}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    table = page[page.index('id="despues"'):]
    assert '<th>PP</th><th>PSOE</th>' in table and 'Izquierda' not in table[:table.index('</thead>')] and 'VOX' not in table[:table.index('</thead>')]


def test_shy_page_once_the_election_is_published(api, fresh_app):
    summary = fixture_data('voto-oculto-summary') | {'current': None, 'n_elections': 93, 'last_year': 2026}
    elections = fixture_data('voto-oculto-elections')
    elections['rows'].append(elections['rows'][-1] | {'scope': 'es', 'scope_name': 'España', 'event_date': '2026-11-29', 'label': 'Generales 2026',
                                                      'short': 'GEN 26', 'general': True, 'Izquierda': -1.2, 'Derecha': 0.8, 'incumbent': 'PSOE',
                                                      'polls': {'Izquierda': 35.4, 'Derecha': 52.6}, 'results': {'Izquierda': 36.6, 'Derecha': 51.8}})
    publish_study(fresh_app.fs, study='voto-oculto', meta={'election': None}, parts={'summary': summary, 'elections': elections})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert 'Página viva · con la fila de 2026' in page and 'La fila de 2026 ya está en las cuentas de arriba' in page
    assert 'Sondeos finales, hoy' not in page and 'Generales 2026' in page and '36,6' in page and '−1,2' in page


def test_shy_page_once_the_election_is_held(api, fresh_app, monkeypatch):
    """After the election, until ``publish event`` moves it to the past: the card «Después del 29-N» says the
    election is held and waits for the scrutiny, and its row of polls loses «hoy»."""
    monkeypatch.setattr(pages.shy, 'today', lambda: date(2026, 11, 30))
    publish_study(fresh_app.fs, study='voto-oculto')
    page = html(call(api, '/analisis/voto-oculto')[2])
    card = page[page.index('id="despues"'):]
    assert 'Lo que dijeron los sondeos de las dos últimas semanas' in card and 'Lo que dicen hoy' not in page
    assert 'La elección ya se ha celebrado: en cuanto haya escrutinio, esta tarjeta añade la fila de 2026' in card
    assert '<td class="b">Sondeos finales</td>' in card and 'Sondeos finales, hoy' not in page
    assert_public_wording(page, '/analisis/voto-oculto')


def test_shy_page_vox_chance_names_the_larger_count(api, fresh_app):
    """When Vox is overestimated more often, the chance is that of the overestimates («30 o más de más»), not of the
    count of underestimates shown before it."""
    summary = fixture_data('voto-oculto-summary')
    summary = summary | {'vox': summary['vox'] | {'n': 39, 'under': 9, 'over': 30, 'p_sign': 0.0004}}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert page.count('la probabilidad de 30 o más de más por azar es') == 2 and '9 de 39' in page
    assert 'la probabilidad de 9 o más por azar' not in page and 'la probabilidad de 30 o más por azar' not in page
    publish_study(fresh_app.fs, study='voto-oculto')
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert page.count('la probabilidad de 22 o más por azar es') == 2 and 'o más de más' not in page


def test_shy_page_wording_follows_the_chance_of_the_split(api, fresh_app):
    """«repartida» needs the regional lean split as chance does, and «La única excepción» needs the split of Podemos
    not to be explainable by chance."""
    summary = fixture_data('voto-oculto-summary')
    summary = summary | {'lean': summary['lean'] | {'regional': summary['lean']['regional'] | {'p_sign': 0.01}},
                         'podemos': summary['podemos'] | {'regional_recent': summary['podemos']['regional_recent']
                                                          | {'n': 32, 'under': 14, 'over': 18, 'p_sign': 0.3}}}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert 'la cuenta que vale es Izquierda − Derecha, inclinada 34 a 42' in page and 'repartida 34 a 42' not in page
    assert 'La única excepción' not in page and '<b>IU, Podemos y sus marcas desde 2018.</b>' in page


def test_shy_page_without_a_run_speaks_of_the_past(api, fresh_app):
    summary = fixture_data('voto-oculto-summary') | {'current': None}
    publish_study(fresh_app.fs, study='voto-oculto', meta={'election': None}, parts={'summary': summary})
    status, _, body = call(api, '/analisis/voto-oculto'); page = html(body)
    assert status == 200 and 'Sondeos finales, hoy' not in page and 'a 24 días' not in page and 'Si la creencia tuviera razón' not in page


def test_shy_page_table_rows_and_dashes(api, fresh_app):
    summary = fixture_data('voto-oculto-summary')
    summary['parties'][7] = summary['parties'][7] | {'figures': None}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    rows = re.findall(r'<tr[^>]*><td class="b">([^<]+)</td>', page[page.index('id="p3"'):page.index('id="despues"')])
    assert rows[:8] == ['PSOE', 'PP (AP, CD)', 'Vox', 'IU / Podemos / Sumar', 'Izquierda (bloque)', 'Derecha (bloque)', 'Gobierno, generales', 'Gobierno, autonómicas']
    assert 'Gobierno, autonómicas</td><td class="mut">–</td>' in page


def test_shy_page_says_the_beliefs_fail_only_when_they_do(api, fresh_app):
    """«no pasan la prueba» needs the PSOE figures and neither the PSOE nor the party in government underestimated
    beyond chance (the rule of the verdicts)."""
    summary = fixture_data('voto-oculto-summary')
    summary['parties'][6] = summary['parties'][6] | {'figures': summary['parties'][6]['figures'] | {'n': 17, 'under': 12, 'over': 5, 'p_t': 0.03}}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert 'no pasan la prueba' not in page and 'en 12 de 17 generales' in page and 'ni el partido que gobierna' not in page
    summary = fixture_data('voto-oculto-summary') | {'psoe_general': None}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert 'no pasan la prueba' not in page and 'El PSOE en las generales (' not in page


def test_shy_page_box_2_does_not_contradict_the_verdict(api, fresh_app):
    """A «SÍ» of question 2 comes from the t test: the box of the mean does not call it «indistinguishable from zero»
    even when the split of the signs is what chance gives; the third verdict names its parties from its label."""
    summary = fixture_data('voto-oculto-summary')
    summary = summary | {'verdicts': {'p1': 'NO', 'p2': 'SÍ', 'p3': 'DE PSOE'},
                         'vox': summary['vox'] | {'mean': -1.4, 'p_t': 0.01, 'p_sign': 0.26}}
    publish_study(fresh_app.fs, study='voto-oculto', parts={'summary': summary})
    page = html(call(api, '/analisis/voto-oculto')[2])
    assert 'no se distingue de cero' not in page and 'Mediana −0,2.' in page
    assert '<b>De PSOE.</b>' in page and 'dan a PSOE menos de lo que saca' in page


def test_analisis_index_lists_voto_oculto_when_published(api, fresh_app):
    publish_study(fresh_app.fs, study='voto-oculto')
    page = html(call(api, '/analisis')[2])
    assert '/analisis/voto-oculto' in page and '¿Voto oculto de quién?' in page
    home = html(call(api, '/')[2])
    assert '/analisis/voto-oculto' in home


# --- «Quién votó a quién el 29-N» (/analisis/perfil-voto) -----------------------------------------------------------

PROFILE_QUESTIONS = ['¿Por qué falló el CIS?', '¿Qué da una cocina por recuerdo de voto?', '¿Quién votó a cada partido?']


def profile_note(page):
    """The amber note of question 2 («Lo que la cocina no arregla»), as flat text."""
    text = flat_text(page)
    start = text.index('Lo que la cocina no arregla.')
    return text[start:text.index('Con estos datos no se puede distinguir.', start)]


def test_profile_page_structure_and_wording(api, fresh_app):
    publish_study(fresh_app.fs, study='perfil-voto')
    status, _, body = call(api, '/analisis/perfil-voto'); page = html(body)
    assert status == 200 and '<h1 class="study-title">Quién votó a quién el 29-N</h1>' in page
    assert '/dist/js/pages/analisis-perfil-voto.js' in page and 'id="initial-data"' in page
    assert re.findall(r'<h2 class="qt">([^<]+)</h2>', page) == PROFILE_QUESTIONS
    assert question_verdicts(page) == ['CORRIGE COMO EL RECUERDO', 'NO MEJORA', 'INGRESOS']
    text = flat_text(page)
    assert 'Por Luis Sancho · @luis_sancho' in text
    assert '<p class="pv-source">Origen de los datos: Centro de Investigaciones Sociológicas</p>' in page
    assert '<a href="https://www.cis.es/">Origen de los datos: Centro de Investigaciones Sociológicas</a>' in page
    assert page.count('<div class="kpi">') == 3 and '0 de 0' in text and '+24,7<small> puntos</small>' in page
    assert 'Encuesta preelectoral del CIS · estudio 3584 · 45.074 entrevistas del 7 al 30 de octubre' in text
    # the figures of question 1 come from the parts, never from the mockup
    assert 'El 41 % de la muestra dice que votó al PSOE en 2023; lo votó el 17 % del censo.' in text
    assert 'el CIS publicó 7,8 y el recuerdo de voto la deja en 9,7' in text and '33,0' not in text
    assert 'Cuentan sólo los que se dan un 9 ó un 10 sobre 10 de probabilidad de ir a votar: 402 de 600.' in text
    # the charts that the selector does not change are HTML and CSS from the server; each card has its image button
    assert page.count('<div class="pv-pair">') == 7 and page.count('<div class="pv-drow">') == 4
    assert page.count('class="card-img-btn"') == 6 and 'demoscopio-perfil-voto-pregunta-3.png' in page
    assert 'id="vote-seg"' in page and re.findall(r'<input type="radio" name="vote" value="([^"]+)"', page) == [
        'PP', 'PSOE', 'VOX', 'FA', 'Izquierda', 'Derecha']
    assert 'id="four-table"' in page and 'id="steps-table"' in page and 'id="estimate-table"' in page
    assert 'id="sample-table"' in page and 'id="profile-table-wrap"' in page
    assert_public_wording(page, '/analisis/perfil-voto')
    assert 'empresa' not in text.lower() and 'causa ' not in text.replace('no causas', '')
    data = initial(body)
    assert data['order'] == ['PP', 'PSOE', 'VOX', 'FA', 'Izquierda', 'Derecha'] and set(data['votes']) == set(data['order'])
    assert len(data['votes']['PP']['panels']) == 10 and data['votes']['VOX']['to'] == 'a Vox'


def test_profile_page_says_provisional_only_with_the_flag(api, fresh_app):
    publish_study(fresh_app.fs, study='perfil-voto')
    text = flat_text(html(call(api, '/analisis/perfil-voto')[2]))
    assert 'Resultado del 29-N provisional' in text and 'Resultado provisional.' in text
    meta = fixture_data('perfil-voto-meta')
    for flag in (False, None):
        election = {key: value for key, value in meta['election'].items() if key != 'provisional'}
        if flag is not None:
            election['provisional'] = flag
        publish_study(fresh_app.fs, study='perfil-voto', meta={
            'election': election, 'inputs': meta['inputs'] | {'provisional': bool(flag)},
            'subtitle': meta['subtitle'].replace(' (resultado provisional)', '')})
        page = html(call(api, '/analisis/perfil-voto')[2])
        assert 'provisional' not in flat_text(page).lower(), flag


def test_profile_page_verdict_of_question_2_follows_the_block_errors(api, fresh_app):
    """The fixture: the cooking misses the block margin by 20,1 and the published estimate by 0,05, so question 2
    must not say the cooking gets closer; with other errors, «SE ACERCA MÁS» and «ACIERTA LOS BLOQUES»."""
    publish_study(fresh_app.fs, study='perfil-voto')
    page = html(call(api, '/analisis/perfil-voto')[2])
    text = flat_text(page)
    assert question_verdicts(page)[1] == 'NO MEJORA'
    assert 'frente a los 0,1 de la estimación' not in text and 'se acerca' not in text.lower()
    assert 'Acierta los bloques' not in text and 'no mejora los 0,1 de la estimación que publicó el CIS' in text
    summary = fixture_data('perfil-voto-summary')
    for cooked, verdict in ((5.0, 'SE ACERCA MÁS'), (-0.54, 'ACIERTA LOS BLOQUES')):
        publish_study(fresh_app.fs, study='perfil-voto', parts={'summary': summary | {
            'block_margin_error_cooked': cooked, 'block_margin_error_published': 10.75}})
        page = html(call(api, '/analisis/perfil-voto')[2])
        assert question_verdicts(page)[1] == verdict
        assert 'frente a los 10,8 de la estimación que publicó el CIS' in flat_text(page)


def test_profile_page_note_of_question_2_names_pp_and_vox_with_their_errors(api, fresh_app):
    publish_study(fresh_app.fs, study='perfil-voto')
    note = profile_note(html(call(api, '/analisis/perfil-voto')[2]))
    # the fixture: both short (5,3 and 5,7), so the problem is their sum, not the split between them
    assert 'El PP se queda 5,3 puntos corto y Vox, 5,7 corto' in note and 'la suma de los dos sale 35,3 frente a 46,3' in note
    assert 'el reparto entre los dos, no' not in note
    summary = fixture_data('perfil-voto-summary') | {'error_pp_cooked': -6.468, 'error_vox_cooked': 5.504,
                                                     'pp_vox_cooked': 48.086, 'pp_vox_result': 49.05}
    publish_study(fresh_app.fs, study='perfil-voto', parts={'summary': summary})
    note = profile_note(html(call(api, '/analisis/perfil-voto')[2]))
    assert 'La suma del PP y Vox sale casi bien, 48,1 frente a 49,1, pero el reparto entre los dos, no' in note
    assert 'el PP se queda 6,5 puntos corto y Vox se pasa 5,5' in note and 'voto que pasó de Vox al PP' in note


def test_profile_page_note_of_question_2_takes_the_year_of_the_previous_election(api, fresh_app):
    meta = fixture_data('perfil-voto-meta')
    publish_study(fresh_app.fs, study='perfil-voto', meta={'params': meta['params'] | {'previous': '2019-11-10'}})
    note = profile_note(html(call(api, '/analisis/perfil-voto')[2]))
    assert 'que el recuerdo de 2019 no corrige' in note and '2023' not in note


def test_profile_page_says_much_more_only_past_the_recall_gap(api, fresh_app):
    """«mucho más» and «mucha menos» need a gap of RECALL_GAP points, in the card and in the summary of question 1."""
    publish_study(fresh_app.fs, study='perfil-voto')
    text = flat_text(html(call(api, '/analisis/perfil-voto')[2]))
    assert 'al PSOE en 2023 mucho más de lo que se votó' in text
    assert 'recuerda mucho más voto al PSOE del que tuvo en 2023 y mucha menos abstención de la que hubo' in text
    rows = [row | {'sample': {'PSOE': 19.0, 'ABST': 47.0}[row['cell']]} if row['cell'] in ('PSOE', 'ABST') else row
            for row in fixture_data('perfil-voto-sample')['rows']]
    publish_study(fresh_app.fs, study='perfil-voto', parts={'sample': {'rows': rows}})
    text = flat_text(html(call(api, '/analisis/perfil-voto')[2]))
    assert 'al PSOE en 2023 más de lo que se votó' in text
    assert 'recuerda más voto al PSOE del que tuvo en 2023 y menos abstención de la que hubo' in text
    assert 'mucho más' not in text and 'mucha menos' not in text


def test_profile_page_compares_with_the_published_estimate_only_when_closer(api, fresh_app):
    """A cooking that hits the blocks (under 1,5 points) but is not closer than the published estimate does not say
    «frente a los … de la estimación que publicó el CIS», which reads as a win."""
    summary = fixture_data('perfil-voto-summary') | {'block_margin_error_cooked': 1.2, 'block_margin_error_published': -0.8}
    assert pages.profile.verdicts(summary)['q2'] | {'question': None} == {
        'label': 'ACIERTA LOS BLOQUES', 'tone': 'q2', 'closer': False, 'question': None}
    assert pages.profile.verdicts(summary | {'block_margin_error_cooked': 0.5})['q2']['closer'] is True
    publish_study(fresh_app.fs, study='perfil-voto', parts={'summary': summary})
    page = html(call(api, '/analisis/perfil-voto')[2])
    text = flat_text(page)
    assert question_verdicts(page)[1] == 'ACIERTA LOS BLOQUES' and 'frente a los 0,8' not in text
    assert 'a 1,2 puntos del resultado; la estimación que publicó el CIS se queda a 0,8 puntos y sus pesos, a 24,7.' in text


def test_profile_page_writes_a_dash_for_the_missing_counts(api, fresh_app):
    """Counts the parts may lack (the schema lets the effective samples be null and the counts of the calibration and
    of the undecided go missing) show the dash, never a zero: the `int` filter of the site is `fmt_int`."""
    summary = {f'n_effective_{key}': None for key in ('cis', 'cooked', 'profile')}
    publish_study(fresh_app.fs, study='perfil-voto', parts={'summary': summary,
                                                           'estimate': {'calibration': {}, 'undecided': {}}})
    text = flat_text(html(call(api, '/analisis/perfil-voto')[2]))
    assert '«otros» (– de –)' in text and 'simpatía (–)' in text and 'quedan fuera –.' in text
    assert 'muestra efectiva: – entrevistas con los pesos del CIS, – con la cocina y – con los pesos' in text
    assert '(0 de 0)' not in text and '(0)' not in text and 'efectiva: 0' not in text


def test_profile_page_takes_the_party_colours_of_the_catalogue(api, fresh_app):
    """The colours of the published catalogue reach the island (a block takes the colour of its first party) and the
    bars of PSOE − PP; a party missing from the catalogue gets the grey of the others, without an error."""
    frame = pd.DataFrame({'id': [3, 4, 50], 'name': ['PSOE', 'VOX', 'FA'], 'fullname': ['PSOE', 'Vox', 'Frente Amplio'],
                          'parent_id': [None] * 3, 'color': ['#ef1c27', '#63be21', '#f03c00'],
                          'block': ['Izquierda', 'Derecha', 'Izquierda'], 'regional': [False] * 3})
    write_parties(fresh_app.fs, frame)
    publish_study(fresh_app.fs, study='perfil-voto')
    status, _, body = call(api, '/analisis/perfil-voto')
    pp = fixture_data('meta')['parties'][0]['color']
    colours = {vote: item['color'] for vote, item in initial(body)['votes'].items()}
    assert status == 200 and colours == {'PP': pp, 'PSOE': '#ef1c27', 'VOX': '#63be21', 'FA': '#f03c00',
                                         'Izquierda': '#ef1c27', 'Derecha': pp}
    bars = re.findall(r'<span class="fill" style="[^"]*background:([^"]+)"', html(body))
    assert bars == ['#ef1c27', '#ef1c27', '#ef1c27', pp]  # the PSOE ahead in the three estimates, the PP in the result
    write_parties(fresh_app.fs, frame[frame['name'] != 'FA'])
    publish_study(fresh_app.fs, study='perfil-voto')
    status, _, body = call(api, '/analisis/perfil-voto')
    assert status == 200 and initial(body)['votes']['FA']['color'] == pages.OTHERS_COLOR
    assert initial(body)['votes']['Izquierda']['color'] == '#ef1c27'


def test_profile_page_lists_only_the_associations_that_fade(api, fresh_app):
    publish_study(fresh_app.fs, study='perfil-voto')
    page = html(call(api, '/analisis/perfil-voto')[2])
    assert 'Lo que parece y no es' not in flat_text(page) and 'class="pv-fades' not in page
    rows = fixture_data('perfil-voto-profiles')['rows']
    faded = [index for index, row in enumerate(rows)
             if (row['vote'], row['variable'], row['category']) in (('PP', 'sexo', 'Mujer'), ('VOX', 'edad', '18-24'))]
    for index in faded:
        rows[index] = rows[index] | {'fades': True}
    publish_study(fresh_app.fs, study='perfil-voto', parts={'profiles': {'rows': rows}})
    page = html(call(api, '/analisis/perfil-voto')[2])
    text = flat_text(page)
    assert '<h3>Lo que parece y no es</h3>' in page
    items = re.findall(r'<li data-fade="([^"]+)">', page)
    assert items == ['PP|sexo|Mujer', 'VOX|edad|18-24']
    assert 'Sexo, «Mujer» frente a «Hombre»: a solas, 34 % frente a' in text
    assert 'En el voto al PSOE, ninguna.' in text and 'En el voto a la derecha, ninguna.' in text
    # only the group of the vote the selector starts with shows without the page script
    groups = re.findall(r'<div class="pv-fades-vote" data-vote="([^"]+)"( hidden)?>', page)
    assert groups == [('PP', ''), ('PSOE', ' hidden'), ('VOX', ' hidden'), ('FA', ' hidden'),
                      ('Izquierda', ' hidden'), ('Derecha', ' hidden')]


def test_profile_study_is_listed_linked_and_downloadable(api, fresh_app):
    publish_study(fresh_app.fs, study='perfil-voto')
    page = html(call(api, '/analisis')[2])
    assert 'href="/analisis/perfil-voto"' in study_cards_html(page) and 'Quién votó a quién el 29-N' in page
    assert '/analisis/perfil-voto' in pages.crawlers.study_paths()
    page = html(call(api, '/analisis/perfil-voto')[2])
    links = re.findall(r'<a class="pill brand" href="(/api/v1/studies/perfil-voto/[^"]+)">CSV: ([^<]+)</a>', page)
    assert [(href.split('?')[0], label) for href, label in links] == [
        ('/api/v1/studies/perfil-voto/profiles', 'perfiles, con toda la estadística'),
        ('/api/v1/studies/perfil-voto/estimate', 'estimación de voto y errores')]
    # «El sesgo del CIS de Tezanos» links the study once it is published
    publish_study(fresh_app.fs, study='sesgo-cis')
    page = html(call(api, '/analisis/sesgo-cis')[2])
    assert '<a href="/analisis/perfil-voto">Quién votó a quién el 29-N</a>' in page
    assert_public_wording(page, '/analisis/sesgo-cis')


def test_profile_page_is_404_until_published_and_sesgo_cis_does_not_link_it(api, fresh_app):
    status, _, _ = call(api, '/analisis/perfil-voto')
    assert status == 404
    publish_study(fresh_app.fs, study='sesgo-cis')
    page = html(call(api, '/analisis/sesgo-cis')[2])
    assert '/analisis/perfil-voto' not in page


def test_profile_verdicts_follow_the_thresholds():
    """P1 by the share of the PSOE − PP correction of the recall that the published estimate makes (½ and 0,9); P2
    by the block-margin error of the cooking (1,5 points, then against the published one); P3 the variables with the
    most effects that pass Holm with every variable, ties by the strongest effect."""
    def summary(raw=13.0, published=7.8, cooked=1.6, err_cooked=0.5, err_published=10.75):
        return {'psoe_pp_raw': raw, 'psoe_pp_published': published, 'psoe_pp_cooked': cooked,
                'block_margin_error_cooked': err_cooked, 'block_margin_error_published': err_published}

    def labels(**kwargs):
        found = pages.profile.verdicts(summary(**kwargs))
        return [(found[key]['label'], found[key]['tone']) for key in ('q1', 'q2')]

    assert labels() == [('CORRIGE POCO', 'q3'), ('ACIERTA LOS BLOQUES', 'q2')]
    assert labels(published=6.4, err_cooked=-1.5) == [('CORRIGE A MEDIAS', 'q2'), ('SE ACERCA MÁS', 'q2')]
    assert labels(published=2.6, err_cooked=11) == [('CORRIGE COMO EL RECUERDO', 'q1'), ('NO MEJORA', 'q3')]
    assert labels(cooked=13.0)[0] == ('–', 'q2') and pages.profile.verdicts({})['q2']['label'] == '–'

    def row(variable, category, odds_ratio, holm_alone=0.01, holm_adjusted=0.01):
        return {'vote': 'PP', 'variable': variable, 'category': category, 'reference': False,
                'alone': {'odds_ratio': odds_ratio, 'p_holm': holm_alone},
                'adjusted': {'odds_ratio': odds_ratio, 'p_holm': holm_adjusted}}

    profiles = [row('sexo', 'Mujer', 1.2), row('edad', '18-24', 0.5), row('edad', '25-34', 0.9),
                row('clase', 'Clase trabajadora', 0.3), row('estudios', 'F.P.', 1.1),
                row('ingresos', 'Más de 5.000 €', 0.7, holm_adjusted=0.4),
                {'vote': 'PP', 'variable': 'sexo', 'category': 'Hombre', 'reference': True, 'alone': None, 'adjusted': None}]
    q3 = pages.profile.verdicts(summary(), profiles)['q3']
    assert q3['label'] == 'EDAD, CLASE Y SEXO' and q3['tone'] == 'qb'
    assert q3['top'] == ['edad', 'clase', 'sexo'] and q3['vanish'] == ['ingresos']
    assert pages.profile.verdicts(summary(), [])['q3']['label'] == 'NADA CLARO'


def test_profile_tables_of_the_estimate():
    estimate = fixture_data('perfil-voto-estimate')
    rows = pages.profile.versions_table(estimate, provisional=True)
    assert [row['key'] for row in rows] == ['result', 'published', 'raw', 'cooked']
    assert rows[0]['label'] == 'Resultado (provisional)' and rows[0]['cls'] == 'res'
    assert [cell['value'] for cell in rows[0]['cells']] == ['32,3', '31,0', '14,0', '10,0']
    assert [cell['seats'] for cell in rows[1]['cells']] == ['98–106 esc.', '134–143 esc.', '57–65 esc.', '–']
    assert [cell['seats'] for cell in rows[3]['cells']] == ['5 esc.', '7 esc.', '0 esc.', '2 esc.']
    assert (rows[1]['psoe_pp'], rows[1]['margin'], rows[1]['error'], rows[1]['approx']) == ('+7,8', '−2,6', '−0,1', True)
    assert rows[0]['error'] == '–' and [cell['seats'] for cell in rows[2]['cells']] == ['–'] * 4
    assert pages.profile.versions_table(estimate)[0]['label'] == 'Resultado'
    steps = pages.profile.steps_table(estimate)
    assert [row['key'] for row in steps] == ['direct', 'recall', 'recall_turnout', 'cooked']
    assert steps[0]['cells'][0] == {'value': '27,2', 'move': None, 'dir': None}
    assert steps[1]['cells'][1] == {'value': '33,7', 'move': '−5,4', 'dir': 'down'}
    assert steps[2]['cells'][3] == {'value': '15,2', 'move': '−0,2', 'dir': 'down'}
    assert steps[3]['cells'][4] == {'value': '+9,7', 'move': '−0,5', 'dir': 'down'}
    assert pages.profile.versions_table({}) == [] and pages.profile.steps_table({}) == []


def test_profile_island_is_keyed_by_vote():
    profiles = fixture_data('perfil-voto-profiles')['rows']
    ideology = fixture_data('perfil-voto-ideology')['rows']
    meta = fixture_data('perfil-voto-meta')
    data = pages.profile.island(profiles, ideology, meta, fixture_data('perfil-voto-summary'),
                                {'PP': '#1d84ce', 'PSOE': '#ef1c27', 'VOX': '#63BE21', 'FA': '#F03C00'})
    assert data['order'] == ['PP', 'PSOE', 'VOX', 'FA', 'Izquierda', 'Derecha']
    left = data['votes']['Izquierda']
    assert left['color'] == '#ef1c27' and data['votes']['Derecha']['color'] == '#1d84ce'
    assert left['ideology_parties'] == ['PSOE', 'FA', 'UP'] and data['votes']['PP']['ideology_parties'] == []
    first = {row['vote']: row['pct'] for row in ideology if row['position'] == 1}
    assert left['ideology'][0] == {'position': 1, 'pct': round(first['PSOE'] + first['FA'], 3)}
    panels = data['votes']['PP']['panels']
    assert [panel['variable'] for panel in panels] == list(meta['params']['variables'])
    edad = panels[1]
    assert edad['title'] == 'Edad' and edad['reference'] == '45-54'
    assert [row['category'] for row in edad['rows']] == meta['params']['variables']['edad']['categories']
    assert data['votes']['VOX']['top'][0]['variable'] == 'ingresos' and data['votes']['PP']['top'] == []
    assert data['votes']['PP']['n'] == 392 and data['votes']['VOX']['n_adjusted'] == 366
    assert pages.profile.island([], [])['order'] == list(pages.profile.VOTES)


def test_metodo_promedio_links_to_voto_oculto_only_when_published(api, fresh_app):
    page = html(call(api, '/metodo/promedio')[2])
    assert '/analisis/voto-oculto' not in page
    publish_study(fresh_app.fs, study='voto-oculto')
    page = html(call(api, '/metodo/promedio')[2])
    assert '<a href="/analisis/voto-oculto">¿Voto oculto de quién?</a>' in page
    assert_public_wording(page, '/metodo/promedio')


def flat_text(page):
    """The visible text of a page with its runs of blanks collapsed (the templates wrap their sentences)."""
    return re.sub(r'\s+', ' ', visible_text(page))


def question_verdicts(page):
    """The verdicts of the question cards of a study page, in order (a question without a verdict has none)."""
    return re.findall(r'<span class="verdict">([^<]+)<i></i></span>', page)


def test_andorra_page_renders_the_mockup_figures(events_site, fresh_app):
    publish_study(fresh_app.fs, study='andorra')
    status, _, body = call(events_site, '/analisis/andorra'); page = html(body)
    assert status == 200 and 'El mercado de la fruta en Andorra' in page and 'sondeos de la veda' not in page
    assert question_verdicts(page) == ['SÍ', 'EN 4 DE 5', 'LOS GRANDES']
    assert '81 de 116' in page and '19 de 24' in page and '4 de 5' in page
    assert 'La ley.' in page and 'elconfidencial.com' in page
    assert initial(body)['pairs'][0]['label'] == 'GESOP · 2015'
    assert [row['label'] for row in initial(body)['pairs']][6:8] == ['GAD3 · 19 abr.', 'SocioMétrica · 19 abr.']
    assert '/dist/js/pages/analisis-andorra.js' in page and 'id="c-dumb"' in page
    for anchor in ('study-head', 'resumen', 'p1', 'p2', 'p3', 'veintinueve', 'datos'):
        assert 'id="%s"' % anchor in page, anchor
    text = flat_text(page)
    # the lead and the KPIs, from the parts
    assert 'Lo que no vio nadie, tampoco lo vio la fruta: en 2023 dejó al PSOE 3,0 puntos por debajo' in text
    assert 'del 1,70 del promedio congelado al 1,21 del consenso clandestino' in text
    assert 'en abril de 2019, de 1,56 a 1,58, la única que no' in text
    assert 'una moneda lo hace menos de 1 vez entre 10.000' in text
    assert ('En las cinco generales desde 2015, el consenso de los sondeos hechos esos días, los que salen fuera y '
            'los que esperan al cierre de las urnas, estuvo más cerca del resultado que el promedio congelado en '
            'cuatro, y quedó más cerca del resultado en 19 de las 24 cifras de partido.') in text
    assert 'Evidencia histórica · 5 generales con modelo · 116 pares de sondeos desde 1996, con las autonómicas' in text
    # the figures that were not closer, counted with the labels of the cells table below
    assert ('de las otras 5, 2 pasaron de largo y 3 se alejaron: el PSOE en 2015, el PSOE y Vox en abril de 2019, '
            'el PSOE y UP en noviembre de 2019') in text
    assert 'apuntaron en la dirección correcta' not in text
    # question 1: the table by election, the sums and the exception
    assert '1996 – 2014' in text and 'Autonómicas' in text and '(40 elecciones)' in text and '24 (73%)' in text
    assert 'Cataluña es la excepción: 17 pares y sólo 6 más cerca' in text
    assert 'Sí: en el 70% de los pares el sondeo clandestino estuvo más cerca' in text
    # question 2: the movement of each cell, the model table and the counterfactual
    for move in ('hacia el resultado · +0,3 de +1,0', 'se alejó · −0,4', 'clavado · +3,1 de +3,1',
                 'pasó de largo · −2,3 cuando faltaban −0,7', 'pasó de largo, pero más cerca · +1,9 cuando faltaba +1,0',
                 'hacia el resultado · apenas (−0,05)'):
        assert move in text, move
    assert '<td class="ok mv">clavado' in page and '<td class="kol mv">se alejó · −0,4' in page
    assert 'habría bajado su error de 1,70 a 1,38' in text and 'peor en abril de 2019 (de 1,56 a 1,74)' in text
    # question 3: the houses with their profile, the big polls
    assert 'href="/casas/gad3"' in page and 'Sigma Dos · RTVE' in text and '17.550' in text
    assert 'Los grandes afinan: 11 de los 12 sondeos de la jornada' in text
    assert ('Entre las casas con diez vedas o más, GAD3 (16 de 20) y Sigma Dos (10 de 13) son las que más afinan; '
            'la que menos, SocioMétrica (8 de 12, sin mejora media).') in text
    # the card of the election in progress, closed; the data and the downloads
    assert 'El 29-N: el mercado de la fruta de 2026' in text and 'class="locked"' in page
    assert page.count('class="pill brand" href="/api/v1/studies/andorra/') == 5
    assert_public_wording(page, '/analisis/andorra')
    lower = text.lower()
    assert 'empresa' not in lower and 'sondeo de la veda' not in lower and 'sondeo legal medio' in lower


def test_andorra_page_keeps_the_card_closed_without_results(events_site, fresh_app):
    """While ``meta.next.open`` is false nothing of the election in progress reaches the page, not even when the
    ``latest`` part were (wrongly) the election in progress."""
    latest = fixture_data('andorra-latest')
    latest |= {'event_date': '2026-11-29', 'label': '2026',
               'polls': [dict(latest['polls'][0], pollster='Frutería Clandestina', sponsor='Diario Vedado',
                              date='2026-11-27')]}
    publish_study(fresh_app.fs, study='andorra', parts={'latest': latest})
    page = html(call(events_site, '/analisis/andorra')[2])
    assert 'class="locked"' in page and 'Se abre tras el cierre de urnas del 29 de noviembre' in page
    assert '<span class="pill warn">Se completa con 2026 tras el cierre de urnas del 29-N</span>' in page
    assert 'Frutería Clandestina' not in page and 'Diario Vedado' not in page and 'id="latest-table"' not in page
    assert 'Desde el 24 de noviembre los sondeos de 2026 sólo se publican fuera de España' in flat_text(page)
    card = pages.ban_context(pages.parse_state({}))['latest']
    assert card['open'] is False and card['polls'] == [] and 'Frutería' not in json.dumps(card)


def test_andorra_card_dates_the_veda_five_days_before_the_vote():
    """The LOREG (art. 69.7) bans polls «durante los cinco días anteriores al de la votación»: with the vote on
    Sunday the 29th the ban starts on Tuesday the 24th, and Monday the 23rd is the last day with legal polls."""
    from mtpy.lib.pages import ban

    assert ban.latest_card(None, {'event_date': '2026-11-29', 'open': False})['veda_from'] == '24 de noviembre'
    assert ban.latest_card(None, {'event_date': '2023-07-23', 'open': False})['veda_from'] == '18 de julio'


def test_andorra_page_says_where_the_polls_of_the_day_are_published(events_site, fresh_app):
    """Los sondeos de la jornada (RTVE, Mediaset…) se hacen durante la veda pero se publican en España al cerrar las
    urnas: la página no dice que salgan fuera la víspera, y llama clandestinos a los dos tipos diciéndolo."""
    publish_study(fresh_app.fs, study='andorra')
    text = flat_text(html(call(events_site, '/analisis/andorra')[2]))
    for wrong in ('también se publican fuera la víspera', 'publican fuera antes', 'publicados durante la veda',
                  'publican fuera de España la víspera', 'sólo que fuera', 'que publicó durante la veda'):
        assert wrong not in text, wrong
    for right in ('se hacen esos mismos días pero no salen fuera: se publican en España a las ocho de la tarde de la '
                  'jornada electoral, al cerrar las urnas.',
                  'Aquí llamamos sondeos «clandestinos» a todos los que se hacen durante la veda: los que se publican '
                  'fuera esos días y llegan como fruta, y los que se guardan hasta el cierre de las urnas. Unos y '
                  'otros, hechos y publicados con todas las de la ley.',
                  'frente al último que hizo durante la veda, en la misma elección.',
                  'para la noche electoral y publican al cerrar las urnas.',
                  'Sondeos clandestinos con 5.000 entrevistas o más: los que las televisiones y otros medios publican '
                  'en España al cerrar las urnas',
                  '(los que Wikipedia marca como hechos después del inicio de la veda, se publicaran fuera de España '
                  'o al cerrar las urnas; la base no distingue unos de otros)'):
        assert right in text, right


def test_andorra_question_1_gives_the_share_as_a_percentage_and_the_exact_coin():
    """58 de 88 es el 66%, no «7 de cada 10», y la moneda sale de la binomial exacta de los pares (1 entre 534), no
    de la probabilidad publicada con tres cifras (0,00187, que daría 535)."""
    ban = pages.ban
    pairs = {'n': 88, 'k': 58, 'ties': 0, 'share': 0.66, 'mean_d': -0.34, 'p': 0.00187,
             'generals': {'n': 33, 'k': 24, 'n_events': 10}, 'regional': {'n': 55, 'k': 34, 'n_events': 26}}
    summary = {'pairs': pairs, 'elections': None, 'big': {'threshold': 5000, 'n': 0, 'k': 0}}
    text = ban.p1_sum(summary)
    assert text['strong'] == ('Sí: en el 66% de los pares el sondeo clandestino estuvo más cerca del resultado que el '
                              'último legal de su casa')
    assert 'Que una moneda acierte 58 veces de 88 pasa 1 vez entre 534: no es azar.' in text['rest']
    assert ban.kpis(summary, [], [], {'since': '1996-01-01'})[2]['support'].endswith(
        'una moneda lo hace 1 vez entre 534')
    # the ties are left out of the coin, as in the test of the study: 58 of 86 is rarer
    tied = {**summary, 'pairs': {**pairs, 'ties': 2, 'p': 0.000803}}
    assert 'Que una moneda acierte 58 veces de 86 pasa 1 vez entre 1.246: no es azar.' in ban.p1_sum(tied)['rest']
    # without the pairs, the published probability; from 0,05 on, no coin
    assert ban.coin_text(0.00187, 58, 88) == '1 vez entre 534' and ban.coin_text(0.00187) == '1 vez entre 535'
    assert ban.coin_text(0.2, 5, 7) is None and ban.coin_text(0.00001, 81, 116) == 'menos de 1 vez entre 10.000'
    # the other two verdicts
    low = {**summary, 'pairs': {**pairs, 'k': 35, 'share': 0.4, 'p': 0.98}}
    assert ban.p1_sum(low)['strong'].startswith('No: sólo en el 40% de los pares el sondeo clandestino')
    half = {**summary, 'pairs': {**pairs, 'k': 48, 'share': 0.55, 'p': 0.23}}
    assert ban.p1_sum(half)['strong'].startswith('A medias: en el 55% de los pares el sondeo clandestino')


def test_andorra_question_3_names_the_best_and_the_worst_of_two_houses():
    """Con sólo dos casas de diez vedas o más, la segunda no es de «las que más afinan»: es la que menos."""
    ban = pages.ban
    summary = {'pairs': {'n': 88, 'k': 58, 'share': 0.66, 'p': 0.00187}, 'elections': None,
               'big': {'threshold': 5000, 'n': 9, 'k': 8, 'mean_d': -0.63}}
    gad3 = {'pollster': 'GAD3', 'n': 15, 'k': 11, 'share': 0.73, 'mean_d': -0.51}
    panel = {'pollster': 'ElectoPanel', 'n': 14, 'k': 8, 'share': 0.57, 'mean_d': -0.12}
    few = {'pollster': 'Sigma Dos', 'n': 8, 'k': 6, 'share': 0.75, 'mean_d': -0.48}
    assert ban.p3_sum(summary, [few, gad3, panel])['rest'].endswith(
        ' Entre las casas con diez vedas o más, GAD3 es la que más afina (11 de 15) y ElectoPanel, la que menos '
        '(8 de 14).')
    flat = dict(panel, mean_d=0.01)
    assert ban.p3_sum(summary, [gad3, flat])['rest'].endswith(
        'GAD3 es la que más afina (11 de 15) y ElectoPanel, la que menos (8 de 14, sin mejora media).')
    # level, neither is the best nor the worst: the sentence is left out
    level = dict(panel, n=15, k=11, share=0.73)
    assert 'vedas o más' not in ban.p3_sum(summary, [gad3, level])['rest']
    # a single house, as before
    assert ban.p3_sum(summary, [few, gad3])['rest'].endswith(
        ' Entre las casas con diez vedas o más, GAD3 (11 de 15) es la que más afina.')


def test_andorra_kpi_counts_the_other_figures_with_the_labels_of_the_table():
    """Las cifras que no quedaron más cerca se cuentan como las nombra la tabla de debajo («pasó de largo», «se
    alejó», «no se movió»), con el singular y sin repartir cuando todas hicieron lo mismo."""
    ban = pages.ban

    def cell(party, closer, crossed=False, move=1.0, gap=2.0):
        return {'event_date': '2023-07-23', 'label': '2023', 'party': party, 'closer': closer, 'crossed': crossed,
                'move': move, 'gap': gap, 'frozen': 20.0, 'consensus': 20.0 + move, 'official': 20.0 + gap}

    def support(cells):
        missed = [{'label': c['label'], 'party': c['party']} for c in cells if not c['closer']]
        summary = {'pairs': {}, 'elections': {'n': 1, 'k_beaten': 1},
                   'cells': {'n': len(cells), 'k_closer': len(cells) - len(missed), 'missed': missed}}
        return ban.kpis(summary, [], cells, {'since': '1996-01-01'})[1]['support']

    crossed, away = cell('PSOE', False, crossed=True, move=3.0, gap=1.0), cell('Vox', False, move=-1.0, gap=2.0)
    still, closer = cell('Sumar', False, move=0.0, gap=2.0), cell('PP', True)
    assert support([closer, crossed, away, dict(away, party='UP')]).endswith(
        ' · de las otras 3, 1 pasó de largo y 2 se alejaron: el PSOE, Vox y UP en 2023')
    assert support([closer, crossed, away, still]).endswith(
        ' · de las otras 3, 1 pasó de largo, 1 se alejó y 1 no se movió: el PSOE, Vox y Sumar en 2023')
    assert support([closer, away, dict(away, party='UP')]).endswith(' · las otras 2 se alejaron: Vox y UP en 2023')
    assert support([closer, crossed]).endswith(' · la otra pasó de largo: el PSOE en 2023')
    assert support([closer, away]).endswith(' · la otra se alejó: Vox en 2023')
    # every figure closer: nothing to add
    assert 'otra' not in support([closer, dict(closer, party='PSOE')])


def test_andorra_page_opens_the_card_with_the_published_election(events_site, fresh_app):
    publish_study(fresh_app.fs, study='andorra', meta={'next': {'event_date': '2023-07-23', 'open': True}})
    page = html(call(events_site, '/analisis/andorra')[2])
    assert 'class="locked"' not in page and '<span class="pill ok">Completada con 2023</span>' in page
    assert 'El 23-J: el mercado de la fruta de 2023' in flat_text(page)
    table = re.search(r'<table id="latest-table">(.*?)</table>', page, re.S).group(1)
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col">(.*?)</th>', table)] == [
        'Casa', 'Medio', 'Fin de campo', 'Entrevistas', 'PP', 'PSOE', 'Vox', 'Sumar', 'Error']
    assert len(re.findall(r'<tr class="poll">', table)) == 8 and 'YouGov' in table and '17.550' in table
    rows = re.findall(r'<tr class="sum-row[^"]*"><td><b>([^<]+)</b>', table)
    assert rows == ['Consenso clandestino', 'Promedio congelado', 'Resultado']
    assert ('el consenso clandestino erró 1,22 puntos por partido; el promedio congelado, 1,52; con la fruta '
            'dentro, 1,20') in flat_text(page)
    assert_public_wording(page, '/analisis/andorra')


def test_andorra_page_shows_an_election_without_pairs(events_site, fresh_app):
    elections = fixture_data('andorra-elections')
    for row in elections['rows']:
        if row['event_date'] == '2016-06-26':
            row.update(n_pairs=0, k_closer=0, mean_d=None)
    publish_study(fresh_app.fs, study='andorra', parts={'elections': elections})
    page = html(call(events_site, '/analisis/andorra')[2])
    table = re.search(r'<table id="elections-table">(.*?)</table>', page, re.S).group(1)
    row = re.search(r'<tr><td><b>2016</b></td>(.*?)</tr>', table, re.S).group(1)
    assert re.findall(r'<td[^>]*>(.*?)</td>', row) == ['0', '–', '<span class="dlt flat">–</span>']


def test_andorra_page_without_a_model_has_no_verdict_in_p2(events_site, fresh_app):
    # what the study publishes without a general election with a model: no elections block, the cells empty
    cells = {'n': 0, 'k_closer': 0, 'k_direction': 0, 'k_crossed': 0, 'k_half': 0, 'missed': []}
    summary = fixture_data('andorra-summary') | {'elections': None, 'cells': cells}
    elections = fixture_data('andorra-elections')
    for row in elections['rows']:
        row['model'] = None
    publish_study(fresh_app.fs, study='andorra',
                  parts={'summary': summary, 'elections': elections, 'cells': {'rows': []}})
    status, _, body = call(events_site, '/analisis/andorra'); page = html(body)
    assert status == 200 and question_verdicts(page) == ['SÍ', 'LOS GRANDES']
    text = flat_text(page)
    assert 'Elecciones con sondeos clandestinos' in text and '<div class="v">50<small>' in page
    assert 'No hay generales con modelo publicado' in text and 'id="cells-table"' not in page
    assert 'Generales en que la fruta afinó' not in text and 'Lo que no vio nadie' not in text
    assert_public_wording(page, '/analisis/andorra')


def test_analisis_index_lists_andorra_after_the_others(api, fresh_app):
    for study in bundle.STUDIES:
        publish_study(fresh_app.fs, study=study)
    page = html(call(api, '/analisis')[2])
    hrefs = re.findall(r'href="(/analisis/[a-z-]+)"', study_cards_html(page))
    assert hrefs == ['/analisis/voto-cera', '/analisis/sesgo-cis', '/analisis/rebano', '/analisis/voto-oculto',
                     '/analisis/andorra', '/analisis/perfil-voto']


def test_andorra_verdicts_follow_the_thresholds():
    """P1 «SÍ» from 6 in 10 with p < 0,05, «NO» below half; P2 «SÍ» or «NO» at the ends; P3 «LOS GRANDES» from 5
    big polls with 3 in 4 closer, otherwise the count, and the best house without big polls."""
    def labels(pairs, elections, big, houses=()):
        return [(row['label'], row['tone'])
                for row in pages.ban.verdicts({'pairs': pairs, 'elections': elections, 'big': big}, list(houses))]

    houses = [{'pollster': 'GAD3', 'n': 20, 'k': 16, 'share': 0.8}]
    assert labels({'share': 0.6, 'p': 0.01}, {'n': 5, 'k_beaten': 5}, {'n': 5, 'k': 4}) == [
        ('SÍ', 'q1'), ('SÍ', 'q1'), ('LOS GRANDES', 'qb')]
    assert labels({'share': 0.6, 'p': 0.2}, {'n': 5, 'k_beaten': 0}, {'n': 4, 'k': 4}) == [
        ('A MEDIAS', 'q2'), ('NO', 'q3'), ('4 DE 4 GRANDES', 'qb')]
    assert labels({'share': 0.4, 'p': 0.9}, None, {'n': 0, 'k': 0}, houses) == [
        ('NO', 'q3'), (None, 'q2'), ('GAD3', 'qb')]



def test_andorra_texts_with_a_single_general_election():
    """Con una sola general con modelo, los textos no dicen «las una» («En las una generales», «Error medio de las
    una»): «la única general», «la misma elección», y sin «en todas» ni «cada una»."""
    ban = pages.ban
    params = {'since': '1996-01-01', 'chart_since': '2015-01-01', 'frozen_horizon': 6, 'min_pairs': 3}
    row = {'scope': 'es', 'event_date': '2023-07-23', 'label': '2023', 'national': True,
           'model': {'error_legal': 1.89, 'error_frozen': 1.52, 'error_consensus': 1.22, 'error_with': 1.2,
                     'beaten': True, 'beaten_with': True}}
    missed = dict(row, model=dict(row['model'], error_consensus=1.6, beaten=False))
    cells = [{'event_date': '2023-07-23', 'label': '2023', 'party': party, 'closer': True, 'direction': True,
              'crossed': False, 'half': True, 'move': 1.0, 'gap': 0.5} for party in ('PP', 'PSOE', 'VOX', 'SUMAR')]
    summary = {'pairs': {'n': 7, 'k': 5, 'ties': 0, 'share': 5 / 7, 'mean_d': -0.3, 'p': 0.2,
                         'generals': {'n': 7, 'k': 5}},
               'elections': {'n': 1, 'k_beaten': 1, 'mean_legal': 1.89, 'mean_frozen': 1.52, 'mean_consensus': 1.22,
                             'mean_with': 1.2, 'k_with': 1},
               'cells': {'n': 4, 'k_closer': 4, 'k_direction': 4, 'k_crossed': 0, 'k_half': 4, 'missed': []},
               'big': {'threshold': 5000, 'n': 0, 'k': 0}}
    lost = dict(summary, elections=dict(summary['elections'], k_beaten=0, mean_consensus=1.6))
    texts = [ban.lead_text(summary, cells, params), ban.lead_text(lost, cells, params),
             ' '.join(str(box) for box in ban.tests(summary, [row], cells)),
             ' '.join(ban.answers(lost, [missed], [])), str(ban.p2_sum(summary, [row], cells)),
             ' '.join(str(kpi) for kpi in ban.kpis(summary, [row], cells, params))]
    joined = ' '.join(texts)
    assert 'las una' not in joined and 'una generales' not in joined and 'Error medio de la única' in joined
    assert texts[0].startswith('En la única general desde 2015, el consenso de los sondeos hechos esos días, los '
                               'que salen fuera y los que esperan al cierre de las urnas, estuvo más cerca del '
                               'resultado que el promedio congelado, y quedó')
    assert 'no estuvo más cerca del resultado que el promedio congelado, y' in texts[1] and 'en ninguna' not in texts[1]
    assert 'no bate al promedio congelado en la única general.' in texts[3]
    assert 'mejor en la misma elección' in texts[4] and 'una general, con cuatro partidos principales' in texts[5]
    assert ban.p2_sum(summary, [row], cells)['strong'] == ('En la única general los sondeos clandestinos habrían '
                                                           'afinado el promedio')
    assert ban.p2_sum(lost, [missed], cells)['strong'].startswith('En la única general los sondeos clandestinos no')
    assert 'las 1 generales' not in joined
    assert 'cada una' not in texts[5]
    words = ban.counts(summary, params)
    assert (words['model'], words['model_previous']) == ('la única general', 'la única general anterior')
    five = ban.counts(dict(summary, elections=dict(summary['elections'], n=5)), params)
    assert (five['model'], five['model_previous']) == ('las cinco generales', 'las cinco generales anteriores')
    assert ban.the_count(5) == 'las cinco' and ban.the_count(1) == 'la única'

# a ranking where the CIS leads: two houses behind it, one of them with the same share as the next
LEAN_HOUSES = [{'pollster': 'GAD3', 'n': 30, 'k_left': 12, 'share_left': 0.4, 'mean_lean': -1.0, 'cis': False},
               {'pollster': 'Sigma Dos', 'n': 30, 'k_left': 23, 'share_left': 23 / 30, 'mean_lean': 2.5, 'cis': False},
               {'pollster': 'CIS', 'n': 41, 'k_left': 38, 'share_left': 38 / 41, 'mean_lean': 8.0, 'cis': True}]


def test_lean_runner_up_is_the_house_that_follows_the_cis(api, fresh_app):
    """La casa que sigue al CIS en el ranking (la de más elecciones con la izquierda sobreestimada) y su moneda, para
    el resumen de la pregunta 2; sólo cuando de verdad le sigue (proporción estrictamente menor que la del CIS)."""
    assert pages.lean.runner_up(LEAN_HOUSES) == {'name': 'Sigma Dos', 'href': '/casas/sigma-dos', 'k': 23, 'n': 30,
                                                 'odds': '380'}
    # without other houses, without the CIS, or with a house level with or above the CIS: none
    assert pages.lean.runner_up([]) is None and pages.lean.runner_up(LEAN_HOUSES[2:]) is None
    assert pages.lean.runner_up(LEAN_HOUSES[:2]) is None
    level = [dict(LEAN_HOUSES[1], share_left=38 / 41)] + LEAN_HOUSES[2:]
    assert pages.lean.runner_up(level) is None
    # the fixture: Sigma Dos (6 de 6) is above the CIS (5 de 6), so the page drops the clause
    publish_study(fresh_app.fs, study='sesgo-cis')
    assert pages.lean_context(pages.parse_state({}))['runner_up'] is None
    page = html(call(api, '/analisis/sesgo-cis')[2])
    assert 'la casa que le sigue' not in page


def test_lean_cis_leads_is_the_condition_of_the_strong_titles(api, fresh_app):
    """Los títulos fuertes de la pregunta 2 («el CIS es la única casa prácticamente monocolor», «Ninguna otra
    encuestadora se acerca») sólo con el CIS estrictamente primero del ranking."""
    assert pages.lean.cis_leads(LEAN_HOUSES) is True and pages.lean.cis_leads(LEAN_HOUSES[2:]) is True
    level = [dict(LEAN_HOUSES[1], share_left=38 / 41)] + LEAN_HOUSES[2:]
    assert pages.lean.cis_leads(level) is False and pages.lean.cis_leads(LEAN_HOUSES[:2]) is False
    assert pages.lean.cis_leads([]) is False
    rows = [dict(row, slug=None, active_2026=True, n_lean=row['n'], mean_left=1.0) for row in LEAN_HOUSES]
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'houses': {'rows': rows}})
    context = pages.lean_context(pages.parse_state({}))
    assert context['cis_leads'] is True and context['runner_up']['name'] == 'Sigma Dos'
    page = html(call(api, '/analisis/sesgo-cis')[2])
    assert '<p class="ctitle">Casa por casa y elección por elección: el CIS es la única casa prácticamente monocolor</p>' in page
    assert '<p class="ctitle">Ninguna otra encuestadora se acerca</p>' in page
    assert re.search(r'la casa que le sigue en el ranking, <a href="/casas/sigma-dos">Sigma Dos</a>, con\s+23 de 30, '
                     r'está en 1 entre 380', page)


def test_lean_bullseye_reading_needs_the_mean_errors_on_its_side(api, fresh_app):
    """La lectura de la diana con Tezanos («arriba a la izquierda») sólo con la izquierda sobreestimada y la derecha
    subestimada de media; si no, el subtítulo neutro."""
    publish_study(fresh_app.fs, study='sesgo-cis')
    assert 'Los puntos se concentran arriba a la izquierda' in html(call(api, '/analisis/sesgo-cis')[2])
    summary = fixture_data('sesgo-cis-summary')
    summary['with'] = dict(summary['with'], mean_right=0.5)
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    page = html(call(api, '/analisis/sesgo-cis')[2])
    assert 'se concentran' not in page
    assert '<p class="csub">Error del último sondeo del CIS por bloques en el periodo con Tezanos</p>' in page


def test_lean_summaries_claim_only_what_the_figures_show(api, fresh_app):
    """Las frases de los resúmenes salen de las cifras que las sostienen: la inclinación común de las demás casas sólo
    se nombra cuando su media sobreestimó a la izquierda en más elecciones de las que la subestimó, y la del CIS se
    cuenta con su cifra frente al consenso, no como un hecho sobre las demás casas."""
    publish_study(fresh_app.fs, study='sesgo-cis')
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    # the fixture: the other houses leaned right (0 of 2), so there is no common lean to discount
    assert 'Frente a las demás casas en la misma elección, el CIS quedó a la izquierda del consenso en 5 de 6 elecciones, 4,3 puntos de media' in text
    assert 'se descuenta esa inclinación común' not in text and 'desaparece para todas' not in text
    assert 'como todos' not in text and 'más rojo que azul' not in text and 'el de siempre' not in text
    summary = fixture_data('sesgo-cis-summary')
    summary['with'] = dict(summary['with'], industry={'n_events': 2, 'left': 2, 'right': 0, 'mean': 1.0})
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert ('Al comparar cada casa con las demás en la misma elección se descuenta esa inclinación común. La del CIS no '
            'desaparece: quedó a la izquierda del consenso en 5 de 6 elecciones, 4,3 puntos de media') in text


CARD_IMAGE_BUTTON = ('<button type="button" class="card-img-btn" hidden data-file="{file}" data-sign="{sign}" '
                     'title="Descargar la tarjeta como imagen" aria-label="Descargar la tarjeta como imagen">')


def card_image_buttons(page):
    """`(id de la tarjeta, fichero, firma)` de cada botón de descarga de tarjeta, en orden; la tarjeta lleva `shot`."""
    found = []
    for match in re.finditer(r'<section class="card ([^"]*)" id="([^"]+)">(.*?)</section>', page, re.S):
        classes, card_id, body = match.groups()
        button = re.search(r'<button type="button" class="card-img-btn" hidden data-file="([^"]+)" data-sign="([^"]+)"', body)
        if button:
            assert 'shot' in classes.split(), card_id
            found.append((card_id, button.group(1), button.group(2)))
    return found


def test_study_cards_carry_a_card_image_button(api, fresh_app):
    """Cada tarjeta de los dos análisis lleva el botón cuadrado que la descarga entera como imagen (oculto sin JS):
    fichero por tarjeta y firma con el estudio, el sitio y el autor; el módulo y la librería vendorizada existen."""
    publish_study(fresh_app.fs, study='sesgo-cis')
    page = html(call(api, '/analisis/sesgo-cis')[2])
    sign = 'El sesgo del CIS de Tezanos · demoscopio.es · @luis_sancho'
    assert card_image_buttons(page) == [(card, 'demoscopio-sesgo-cis-%s.png' % slug, sign) for card, slug in
                                        [('resumen', 'resumen'), ('p1', 'pregunta-1'), ('p2', 'pregunta-2'),
                                         ('p3', 'pregunta-3'), ('datos', 'datos')]]
    assert CARD_IMAGE_BUTTON.format(file='demoscopio-sesgo-cis-pregunta-1.png', sign=sign) in page
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    assert 'card-image.js' in open(os.path.join(root, 'web', 'dist', 'js', 'pages', 'analisis-sesgo-cis.js')).read()
    publish_study(fresh_app.fs)
    page = html(call(api, '/analisis/voto-cera')[2])
    sign = 'El voto CERA y la «Ley de Nietos» · demoscopio.es · @luis_sancho'
    assert [(card, file) for card, file, _ in card_image_buttons(page)] == [
        (card, 'demoscopio-voto-cera-%s.png' % slug) for card, slug in
        [('resumen', 'resumen'), ('p1', 'pregunta-1'), ('p2', 'pregunta-2'), ('p3', 'pregunta-3'),
         ('debate', 'debate'), ('comprobacion', 'comprobacion'), ('datos', 'datos')]]
    assert {s for _, _, s in card_image_buttons(page)} == {sign}
    assert 'card-image.js' in open(os.path.join(root, 'web', 'dist', 'js', 'pages', 'analisis-cera.js')).read()
    vendor = os.path.join(root, 'web', 'dist', 'vendor')
    assert os.path.getsize(os.path.join(vendor, 'html2canvas-1.4.1.min.js')) > 150_000
    assert 'Permission is hereby granted' in open(os.path.join(vendor, 'LICENSE-html2canvas.txt')).read()
    module = open(os.path.join(root, 'web', 'dist', 'js', 'card-image.js')).read()
    assert "vendor: '/dist/vendor/html2canvas-1.4.1.min.js'" in module


def test_lean_systematic_sentence_needs_a_large_share_of_elections(api, fresh_app):
    """«Pasó a sobreestimar a la izquierda de forma sistemática» sólo con una proporción de elecciones mayor que sin
    Tezanos y de al menos el 80%: con 5 de 6 (83%) frente a 2 de 4 sale; con 4 de 6 (67%) no."""
    publish_study(fresh_app.fs, study='sesgo-cis')
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert ('La misma institución, tras la llegada de un nuevo presidente, pasó a sobreestimar a la izquierda de forma '
            'sistemática.') in text
    assert 'otro presidente y otro método' not in text and 'proporción mayor' not in text
    summary = fixture_data('sesgo-cis-summary')
    summary['with'] = dict(summary['with'], k_left=4)
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert 'de forma sistemática' not in text
    assert 'Sin Tezanos (2008 – 2017), el CIS sobreestimó a la izquierda en 2 de 4' in text


def lean_t(*ps):
    """La parte `t` de un periodo del resumen con un valor p por prueba (`None` para una prueba que falta)."""
    return {key: None if p is None else {'n': 6, 'mean': 4.1, 'sd': 4.8, 't': 2.1, 'p': p}
            for key, p in zip(('all', 'dates', 'consensus'), ps)}


def test_lean_tech_note_states_the_chance_of_the_largest_p(api, fresh_app):
    """La nota técnica dice la probabilidad por azar de la mayor de las p presentes, con su cifra: «mil millones»
    sólo por debajo de 1e-9 (revisión final: con p de 5e-06 decía «inferior a una entre mil millones»); y «compatibles
    con el azar» sin Tezanos sólo con la menor p del periodo de control en 0,05 o más."""
    note = pages.lean.tech_note({'with': {'t': lean_t(1.2e-05, 5e-06, 3e-10)}, 'without': {'t': lean_t(0.6, 0.5, None)}})
    assert note['with']['chance'] == ('Cualquiera de las tres equivale a una probabilidad por azar inferior a una '
                                      'entre 82.000.')
    assert note['without']['random'] is True
    note = pages.lean.tech_note({'with': {'t': lean_t(4e-10, None, 3e-12)}, 'without': {'t': lean_t(0.0496, 0.5, 0.6)}})
    assert note['with']['chance'] == ('Cualquiera de las dos equivale a una probabilidad por azar inferior a una '
                                      'entre mil millones.')
    assert note['without']['random'] is False
    note = pages.lean.tech_note({'with': {'t': lean_t(0.09, None, None)}, 'without': {'t': lean_t(None, None, None)}})
    assert note['with']['chance'] == 'No basta para descartar el azar: su probabilidad es del 9,0%.'
    assert note['without']['random'] is False and pages.lean.tech_note(None)['with']['chance'] is None
    summary = fixture_data('sesgo-cis-summary')
    summary['with'] = dict(summary['with'], t=lean_t(1.2e-05, 5e-06, 3e-10))
    summary['without'] = dict(summary['without'], t=lean_t(0.0496, 0.5, 0.6))
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert 'inferior a una entre 82.000.' in text and 'mil millones' not in text
    assert 'compatibles con el azar' not in text
    summary['without'] = dict(summary['without'], t=lean_t(0.05, 0.5, 0.6))
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert ': compatibles con el azar.' in text


def test_lean_2023_summary_and_data_wording(api, fresh_app):
    """Sin ninguna casa más cerca del resultado que el CIS en 2023, «Ninguna quedó más cerca» (no «0 de ellas»); y el
    periodo sin Tezanos lleva la etiqueta de los parámetros (2008 – 2017 desde el 2026-10-27) y los años de sus
    elecciones (revisión final)."""
    summary = fixture_data('sesgo-cis-summary')
    summary['election'] = dict(summary['election'], closer=0)
    publish_study(fresh_app.fs, study='sesgo-cis', parts={'summary': summary})
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert 'Ninguna quedó más cerca del resultado que el CIS.' in text and '0 de ellas' not in text
    assert '«sin Tezanos» (2008 – 2017), las elecciones de 2008 a 2017.' in text
    assert 'las elecciones anteriores con sondeo del CIS' not in text
    publish_study(fresh_app.fs, study='sesgo-cis')
    text = re.sub(r'\s+', ' ', visible_text(html(call(api, '/analisis/sesgo-cis')[2])))
    assert '2 de ellas quedaron más cerca del resultado que el CIS.' in text


@pytest.mark.parametrize('part', ['summary', 'elections', 'houses', 'matrix', 'election'])
def test_lean_page_survives_a_missing_part(api, fresh_app, part):
    """Sin una de las partes, la página se sirve igual (dashes donde faltan cifras), sin un error de plantilla."""
    publish_study(fresh_app.fs, study='sesgo-cis')
    bundle.BundleWriter(fresh_app.fs).remove(bundle.path_study('sesgo-cis', part))
    webapi.site().manifest_cache_clear()
    status, _, body = call(api, '/analisis/sesgo-cis')
    assert status == 200, part
    assert_public_wording(html(body), part)


def test_analisis_lists_each_study_only_when_published(api, fresh_app):
    assert call(api, '/analisis/sesgo-cis')[0] == 404
    publish_study(fresh_app.fs, study='sesgo-cis')
    page = html(call(api, '/analisis')[2]); home = html(call(api, '/')[2])
    assert page.count('class="card study-card"') == 1 and 'href="/analisis/sesgo-cis"' in page and 'href="/analisis/sesgo-cis"' in home
    publish_study(fresh_app.fs)
    page = html(call(api, '/analisis')[2])
    assert [m for m in re.findall(r'href="(/analisis/[a-z-]+)"', page)] == ['/analisis/voto-cera', '/analisis/sesgo-cis']


def test_cera_page_loads_its_module_and_the_island_carries_what_the_charts_draw(api, fresh_app):
    publish_study(fresh_app.fs)
    body = call(api, '/analisis/voto-cera')[2]
    assert '<script type="module" src="/dist/js/pages/analisis-cera.js"></script>' in html(body)
    island = initial(body)
    census = fixture_data('study-census')
    assert set(island['census']) == {'series', 'marks', 'periods'}
    assert island['census']['periods'] == census['periods']['now']  # the updated periods, as the page
    assert island['origins'][0] == {'name': 'Latinoamérica', 'g1': 100, 'g2': 150, 'ratio': 1.5}
    assert island['sensitive'] == fixture_data('study-placement')['sensitive']['now']


def cera_census(n):
    """La parte `census` del fixture con `n` provincias sintéticas (`P01`...): las altas se duplican de un periodo
    del artículo al otro (×1,5 en los periodos actualizados) y crecen con el número de la provincia del inicio del
    segundo al censo de la convocatoria."""
    census = fixture_data('study-census')
    provinces = [{'region_id': i, 'name': 'P{:02d}'.format(i), 'c1_start': 900, 'c1_end': 1000, 'c2_start': 1000,
                  'c2_end': 1200, 'g1': 100, 'g2': 200, 'ratio': 2.0, 'c1_start_now': 900, 'c1_end_now': 1000,
                  'c2_start_now': 1000, 'c2_end_now': 1150, 'g1_now': 100, 'g2_now': 150, 'ratio_now': 1.5}
                 for i in range(1, n + 1)]
    growth = [{'region_id': i, 'name': 'P{:02d}'.format(i), 'baseline': 1100, 'election': 1000 + 10 * i,
               'growth': 10 * i - 100, 'pct': None} for i in range(1, n + 1)]
    return census | {'provinces': provinces, 'election_provinces': growth}


def cera_page(api):
    """La página del estudio CERA con los espacios normalizados (las frases de las plantillas cortan líneas)."""
    return re.sub(r'\s+', ' ', html(call(api, '/analisis/voto-cera')[2]))


def test_cera_page_head_and_question_1(api, fresh_app):
    publish_study(fresh_app.fs, parts={'census': cera_census(12)})
    page = cera_page(api)
    assert '<title>El voto CERA en España y el efecto de la «Ley de Nietos» · Demoscopio</title>' in page
    assert ('<p class="study-subtitle">¿Es posible orquestar con éxito un fraude electoral significativo a través '
            'del censo exterior?</p>') in page
    head = page[page.index('id="study-head"'):page.index('class="study-title"')]
    assert re.findall(r'<span class="(pill[^"]*)">([^<]+)</span>', head) == [
        ('pill brand', 'Análisis'), ('pill', 'Generales del 29 de noviembre de 2026'),
        ('pill warn', 'Predicción registrada · se comprueba tras el escrutinio CERA')]
    toc = page[page.index('<nav class="section-nav toc"'):]
    toc = toc[:toc.index('</nav>')]
    assert re.findall(r'href="([^"]+)"', toc) == ['#resumen', '#p1', '#p2', '#p3', '#debate', '#comprobacion', '#datos']
    assert '<a href="#p1" class="q1">1 · ¿Se dispara el censo?</a>' in toc
    assert 'class="q2">2 · ¿Sesgo o colocación?</a>' in toc and 'class="q3">3 · ¿Quitan la mayoría?</a>' in toc
    assert '2.769.645' in page[page.index('class="kpis"'):page.index('id="resumen"')]
    resumen = page[page.index('id="resumen"'):page.index('id="p1"')]
    assert re.findall(r'<div class="vv">([^<]+)</div>', resumen) == ['SÍ', 'SIN EVIDENCIA', 'NO']
    assert re.findall(r'<a class="(q[123])" href="#(p[123])">', resumen) == [('q1', 'p1'), ('q2', 'p2'), ('q3', 'p3')]
    assert '(×1,5)' in resumen and '~5%' in resumen and '~10%' in resumen  # the pace of the updated periods
    assert 'el 18% de las altas con el 25% del censo' in resumen
    assert ('Si el voto CERA se comporta como en años anteriores, no cambia ningún escaño del reparto central del '
            'modelo, y sólo en el 0,12% de sus simulaciones cambia el sentido de la mayoría.') in resumen
    assert 'class="note blue"' in resumen and 'los datos por encima de bandos y consignas.</p>' in resumen
    assert page[:page.index('id="p1"')].endswith('<section class="card qcard shot q1" ')
    p1 = page[page.index('id="p1"'):]
    p1 = p1[:p1.index('</section>')]
    assert '<div class="qn">1</div><h2 class="qt">¿Se dispara el censo de los españoles en el exterior?</h2>' in p1
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', p1) == ['SÍ']
    for chart in ('census-chart', 'periods-chart'):
        assert re.search(r'<div class="chart" id="{}" role="img" aria-label="[^"]+"></div>'.format(chart), p1)
    countries = p1[p1.index('id="countries-table"'):]
    countries = countries[:countries.index('</table>')]
    assert '<td><b>Venezuela</b></td><td>200</td><td><b>300</b></td><td>×1,5</td>' in countries
    assert countries.index('Venezuela') < countries.index('Argentina')  # by the additions after the law
    provinces = p1[p1.index('id="provinces-table"'):]
    provinces = provinces[:provinces.index('</table>')]
    assert '<th scope="col">Censo 01-2026</th>' in provinces  # the start of the second updated period
    rows = re.findall(r'<tr( hidden)?>\s*<td><b>(P\d\d)</b></td>', provinces)
    assert [name for _, name in rows] == ['P{:02d}'.format(i) for i in range(12, 0, -1)]  # by growth
    assert [bool(hidden) for hidden, _ in rows] == [False] * 8 + [True] * 4
    assert '<td><b>P12</b></td><td>1.000</td><td>1.120</td><td><b>+120</b></td><td>+12%</td>' in provinces
    assert '<button type="button" class="more" id="provinces-more" hidden>Ver las 12 provincias</button>' in p1
    summary = p1[p1.index('class="sum"'):]
    summary = summary[:summary.index('</div>')]
    assert '<b>Sí, y no tiene sentido negarlo.</b>' in summary and '(×1,5: de 1.200 a 1.800)' in summary
    assert 'suma 442.257 electores desde las generales de 2023 (+19%)' in summary
    assert '(Argentina ×1,5)' in summary and 'Cuba' not in summary  # no row for Cuba: its clause goes
    assert 'class="how"' in p1 and 'p &lt; 0,001' in p1
    how = p1[p1.index('class="how"'):]
    assert 'del 1 ene 2025 al 1 dic 2025, antes de la ley, y del 1 ene 2026 al 1 sept 2026, después' in how
    assert 'Los periodos se actualizan con cada cierre; el último publicado es el 1 sept 2026.' in how
    assert ('En la réplica del artículo con su ventana (enero 2022 – diciembre 2022 y enero 2023 – junio 2023), son '
            '1.200 altas antes de la ley y 2.400 después (×2,0).') in how
    assert '×2,0' not in p1[:p1.index('class="how"')]  # the article's pace only in «Cómo leerlo»
    assert 'aria-label="Altas netas: 1.200 antes de la ley y 1.800 después, ×1,5"></div>' in p1
    assert 'medium.com' not in page[:page.index('id="datos"')]  # the article appears only in «Datos y método» (task 17)
    # the default fixture has three provinces: no hidden rows and no button; a checked study says so
    publish_study(fresh_app.fs, meta={'checked_at': '2026-12-03'}, parts={'check': {'verdict': 'acierto'}})
    page = cera_page(api)
    provinces = page[page.index('id="provinces-table"'):]
    assert 'id="provinces-more"' not in page and ' hidden>' not in provinces[:provinces.index('</table>')]
    assert '<span class="pill ok">Comprobada con el escrutinio del 3 dic 2026</span>' in page
    assert 'Predicción registrada' not in page[:page.index('class="study-title"')]  # the head: the check's note has it
    publish_study(fresh_app.fs, meta={'registered_at': None, 'registered': None})
    page = cera_page(api)
    assert '<span class="pill">Borrador · predicción sin registrar</span>' in page
    assert 'Predicción registrada' not in page and 'medium.com' not in page[:page.index('id="datos"')]


def test_cera_question_1_helpers():
    analisis, cera = pages.analisis, pages.cera
    assert analisis._long_date('2026-11-29') == '29 de noviembre de 2026' and analisis._long_date(None) is None
    assert cera._months('2019-03-01', '2022-10-01') == 43 and cera._months(None, '2022-10-01') is None
    assert cera._country_name('ESTADOS UNIDOS DE AMÉRICA') == 'Estados Unidos de América'
    assert cera._country_name('MÉXICO') == 'México' and cera._country_name('Argentina') == 'Argentina'
    assert cera._p_value(0.000415) == '< 0,001' and cera._p_value(0.0421) == '= 0,042'
    assert [cera._pace_tone(x) for x in (5.1, 1.6, 0.7, None)] == ['pos', None, 'neg', None]
    # a country of the INE in capitals: the summary finds it, the table shows it in the case of the prose
    census = {'countries': [{'name': 'CUBA', 'g1': 15000, 'g2': 16463, 'ratio': 1.1}], 'periods': {'article': [
        ['2019-03-01', '2022-10-01'], ['2022-10-01', '2026-05-01']]}}
    q1 = cera._question_1(census, {'p_slope': 0.2})
    assert q1['exile']['name'] == 'Cuba' and q1['latam'] == [] and q1['countries'][0]['name'] == 'Cuba'
    assert q1['months'] == [43, 43] and q1['equal'] and q1['start_label'] == '10-2022'
    assert q1['provinces'] == [] and q1['provinces_hidden'] == 0 and q1['slope_significant'] is False
    assert q1['version'] == 'article' and q1['window'] == 'marzo 2019 – octubre 2022 – mayo 2026'  # no `now`
    assert cera._window([['2022-01-01', '2022-12-01'], ['2023-01-01', '2023-06-01']]) == (
        'enero 2022 – diciembre 2022 y enero 2023 – junio 2023')
    assert cera._window(None) is None and cera._window([['2022-01-01', None], ['2023-01-01', '2023-06-01']]) is None
    assert cera._version({'article': {'a': 1}, 'now': None}) == 'article' and cera._version({'now': {'a': 1}}) == 'now'


def cera_section(page, id):
    """La tarjeta `<section … id="{id}">` de la página del estudio, hasta su cierre."""
    section = page[page.index('id="{}"'.format(id)):]
    return section[:section.index('</section>')]


def cera_table(section, id, tables=1):
    """El bloque con `id` de una tarjeta, hasta el cierre de su tabla (o de la última de sus `tables` tablas)."""
    block = section[section.index('id="{}"'.format(id)):]
    end = -1
    for _ in range(tables):
        end = block.index('</table>', end + 1)
    return block[:end + len('</table>')]


def regional_vote(community, previous, last, d_psoe, d_other_left, d_block):
    """Dos filas `autonomicas` de `vote.processes` (comicio anterior y último) con su margen y cuota de izquierda."""
    base = fixture_data('study-vote')['processes'][1]
    return [base | {'community': community, 'step': 'previous', 'date': previous[0], 'margin': previous[1],
                    'left_share': previous[2]},
            base | {'community': community, 'step': 'last', 'date': last[0], 'margin': last[1], 'left_share': last[2],
                    'd_psoe': d_psoe, 'd_other_left': d_other_left, 'd_block': d_block}]


def test_cera_page_questions_2_and_3(api, fresh_app):
    publish_study(fresh_app.fs)
    page = cera_page(api)
    assert page[:page.index('id="p2"')].endswith('<section class="card qcard shot q2" ')
    p2 = cera_section(page, 'p2')
    assert ('<div class="qn">2</div><h2 class="qt">¿Sesgo de izquierdas o reparto en provincias «estratégicas»?</h2>'
            in p2)
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', p2) == ['SIN EVIDENCIA']
    for chart in ('origin-chart', 'ecological-chart', 'slope-chart', 'cannibal-chart', 'sensitive-chart'):
        assert re.search(r'<div class="chart" id="{}" role="img" aria-label="[^"]+"></div>'.format(chart), p2), chart
    assert '<p class="ctitle">Las nuevas altas participan la mitad</p>' in p2  # ~5% frente a ~10%
    assert '<p class="ctitle">A más censo latinoamericano, menos voto a la izquierda</p>' in p2
    assert '3 provincias, generales · r = −0,74' in p2
    assert '<p class="ctitle">Las provincias sensibles reciben menos altas que el peso que ya tenían</p>' in p2
    band = p2[p2.index('<div class="band">'):]  # the three regional elections of `vote.processes`, both steps
    band = band[:band.index('</div>')]
    assert '<b>No.</b>' in band and 'cae en las 3 comunidades' in band
    assert 'Castilla y León 6,0 → 1,3; Andalucía 5,0 → 2,5; Aragón 4,0 → 2,0' in band
    madrid = cera_table(p2, 'madrid-table')
    assert '<td><b>Madrid, Venezuela</b></td><td>8,5%</td><td>–</td><td>10%</td>' in madrid  # the `_now` shares
    assert '<td><b>Madrid, conjunto</b></td>' in madrid
    assert 'La adscripción de quien nunca vivió en España' in p2
    assert 'Madrid, con 3 escaños,' in p2 and 'el neto del CERA favorece al PSOE' in p2  # region 28 of last_seat
    assert 'el sitio más caro' not in p2  # Valencia has more seats in the fixture
    summary = p2[p2.index('class="sum"'):]
    summary = summary[:summary.index('</div>')]
    assert '<b>Ni concentración estratégica ni giro a la izquierda.</b>' in summary
    assert 'Las nuevas altas participan al ~5%, frente al ~10% del resto' in summary
    assert 'pasan del 25% del censo al 18% de las altas' in summary  # `sensitive.now`
    assert 'las altas de Argentina, Cuba y Venezuela pasan del 31% al 28%' in summary
    assert 'class="how"' in p2 and 'falacia ecológica' in p2
    how = p2[p2.index('class="how"'):]
    assert 'del 1 ene 2025 con su cuota de las altas hasta el 1 sept 2026' in how
    assert ('En la réplica del artículo con su ventana (enero 2022 – diciembre 2022 y enero 2023 – junio 2023), su '
            'cuota pasa del 24,1% del censo al 17,4% de las altas; con Argentina, Cuba y Venezuela, del 30,0% al '
            '26,7%.') in how
    assert '17,4%' not in p2[:p2.index('class="how"')]
    # question 3
    p3 = cera_section(page, 'p3')
    assert page[:page.index('id="p3"')].endswith('<section class="card qcard shot q3" ')
    assert ('<div class="qn">3</div><h2 class="qt">¿Puede arrebatar la mayoría absoluta a la Derecha el 29-N?</h2>'
            ) in p3
    assert re.findall(r'<span class="verdict">([^<]+)<i></i></span>', p3) == ['NO']
    text = visible_text(p3)
    for piece in ('Foto fija · datos hasta el 23 de noviembre', '190 escaños', '−10 escaños', '2.769.645', '+442.257',
                  '239.221', '+30.790', 'la conservaría en el 88% de las simulaciones', '8,93%', '5,65%',
                  '3,58% a la baja y 2,07% al alza', 'Sólo en el', '0,12%', 'cambia el sentido de la mayoría',
                  'Madrid', '1,76%', 'Ocurre alguna vez en 50 de las 52',
                  'El censo incluye las 163.020 inscripciones suspendidas por el Tribunal Supremo, actualmente en '
                  'litigio.', 'La línea discontinua, los 15 escaños que tendría que perder',
                  'pierde la mayoría (parte de 190)', '9% voto + 50% izq.', 'como en 2023', '50% voto + 80% izq.',
                  'muy improbable', '100% voto + 100% PSOE', 'votos colocados a conciencia',
                  '30% voto + 60% izq.', '70% voto + 80% izq.', '(hoy, 88%)',
                  'Escaños que pierde la Derecha', 'del voto a los dos bloques, la mitad fue a cada uno',
                  'entre 1 y 4 escaños', 'su mayoría quedaría entre el 87% (con la participación de 2023',
                  'y el 76% (si votaran todos, y todos al PSOE)',
                  'ni un escaño: la Derecha sigue en 190', 'el 80% lo hiciera a la Izquierda, ni un escaño',
                  'ni el escenario más extremo llega (10)'):
        assert piece in text, piece
    # the levels (the probability that the Derecha keeps the majority) go without decimals, as everywhere else on
    # the web (Luis, 2026-11-26): the base figure, the ruler, the grid and the placement
    assert re.findall(r'<span class="rv"><b>[^<]*</b><span>([^<]*)</span>', p3) == [
        '88%', '86%', '76%', '85%', '78%', '71%', '62%']
    assert re.findall(r'<span class="cell-p">([^<]*)</span>', p3) == [
        '88%', '87%', '86%', '86%', '88%', '86%', '84%', '82%', '88%', '85%', '82%', '78%',
        '87%', '82%', '77%', '71%', '87%', '80%', '72%', '62%']
    # the small effects are exact counts on the same simulations and keep their two decimals; from the ruler to the
    # summary (the ruler, the grid and the placement) no per cent carries one
    assert text.count('(hoy, 88%)') == 2 and '87,9%' not in text  # under the titles of the ruler and of the grid
    assert p3.count('class="ruler"') == 1 and p3.count('<div class="sum">') == 1
    assert re.findall(r'\d,\d+%', visible_text(p3[p3.index('class="ruler"'):p3.index('<div class="sum">')])) == []
    # «el escenario más extremo» is the grid's last cell: the blind placement keeps its own name
    assert 'escenario extremo' not in text
    # card 3 names the two blocks with a capital letter; the only lower-case one is the direction of the ruler
    assert re.findall(r'\b[Ll]a (?:derecha|izquierda)\b', text) == ['la derecha']
    assert 'A la derecha, la probabilidad de que la conserve' in text
    assert p3.count('class="rrow"') == 7 and len(re.findall(r'<td[^>]*class="[^"]*cell-shade', p3)) == 20
    # a single dashed line, what it takes from the central allocation (15 of 16 on the axis), on every row
    assert p3.count('<i class="rln" style="left: 93.75%"></i>') == 7 and p3.count('class="rtick"') == 1
    assert 'Colocación a ciegas' not in text and 'a ciegas' not in text
    for gone in ('gap-chart', 'radar-chart', 'id="scenario"', 'prediction-table', 'placement-table', 'la consigue en',
                 'Qué pasó el 29-N', 'None'):
        assert gone not in p3, gone
    assert '<a href="#p3" class="q3">3 · ¿Quitan la mayoría?</a>' in page
    summary = visible_text(cera_section(page, 'resumen'))
    assert '¿Puede arrebatar la mayoría absoluta a la Derecha el 29-N?' in summary
    assert 'sólo en el 0,12% de sus simulaciones cambia el sentido de la mayoría' in summary
    assert 'medium.com' not in page[:page.index('id="datos"')]
    # richer parts: the gated sentences follow the data (margins that fall, the countries of the placement)
    vote = fixture_data('study-vote')
    processes = (vote['processes'][:1] + regional_vote('Castilla y León', ('2022-02-13', 6.0, 45.0),
                                                       ('2026-03-15', 1.3, 40.0), 2.0, -2.5, -0.5)
                 + regional_vote('Aragón', ('2023-05-28', 4.0, 44.0), ('2026-02-08', 2.0, 42.0), 1.5, -1.9, -0.4))
    params = fixture_data('study-meta')['params'] | {
        'sensitive_magnitude': 5, 'madrid_countries': ['MÉXICO', 'VENEZUELA'], 'split_source': '2023-07-23',
        'placement_countries': ['ARGENTINA', 'MÉXICO', 'CUBA', 'VENEZUELA']}
    publish_study(fresh_app.fs, meta={'params': params}, parts={'vote': {'processes': processes}})
    page = cera_page(api)
    p2, p3 = cera_section(page, 'p2'), cera_section(page, 'p3')
    band = p2[p2.index('class="band"'):]
    band = band[:band.index('</div>')]
    assert '¿Y la ventaja de la izquierda fuera no ha crecido en las últimas autonómicas?' in band
    assert '<b>No.</b>' in band and 'cae en las 2 comunidades' in band
    assert 'Castilla y León 6,0 → 1,3' in band and 'absorbe a SUMAR/Podemos' in band
    assert 'el bloque de izquierda apenas se mueve: −0,5 · −0,4' in p2 and 'de 2022 a 2026' in p2
    assert 'la cuota de izquierda del CERA baja en todos los procesos desde 2022' in p2
    assert 'Cuota de las provincias de 5 escaños o menos' in p2 and '3 provincias, generales 2023' in p2
    assert 'Cuota de Madrid en las altas de México y Venezuela' in p2 and 'Madrid, 2 países' in p2
    assert 'los 181.032 electores que entraron con la ley desde Argentina, México, Cuba y Venezuela' in p3


def cera_outcome(right, right_without, moved, net_right, checked=True):
    """Un `outcome` de la parte `majority` hecho a mano (mayoría 176, la del fixture) y el `checked_at` de la meta."""
    outcome = {'right': right, 'left': 300 - right, 'right_without': right_without, 'left_without': 300 - right_without,
               'has_majority': right >= 176, 'majority_without': right_without >= 176,
               'changed': (right >= 176) != (right_without >= 176), 'moved': moved,
               'net': {'Derecha': net_right, 'Izquierda': -net_right}}
    return outcome, {'checked_at': '2026-12-04' if checked else None}


@pytest.mark.parametrize('outcome, meta, sentence', [
    (*cera_outcome(181, 181, 0, 0), 'Qué pasó el 29-N. La Derecha obtuvo 181 escaños: tiene mayoría absoluta (176). '
     'El voto CERA, contado el 4 dic 2026, no movió ningún escaño y no cambió la mayoría.'),
    (*cera_outcome(181, 182, 1, -1), 'Qué pasó el 29-N. La Derecha obtuvo 181 escaños: tiene mayoría absoluta (176). '
     'El voto CERA, contado el 4 dic 2026, movió 1 escaño (Derecha −1, Izquierda +1) y no cambió la mayoría.'),
    (*cera_outcome(175, 176, 1, -1), 'Qué pasó el 29-N. La Derecha obtuvo 175 escaños: no llega a la mayoría absoluta '
     '(176). El voto CERA, contado el 4 dic 2026, movió 1 escaño (Derecha −1, Izquierda +1) y cambió la mayoría: sin '
     'el voto exterior, la Derecha habría tenido mayoría absoluta.'),
    (*cera_outcome(176, 174, 3, 2), 'Qué pasó el 29-N. La Derecha obtuvo 176 escaños: tiene mayoría absoluta (176). '
     'El voto CERA, contado el 4 dic 2026, movió 3 escaños (Derecha +2, Izquierda −2) y cambió la mayoría: sin el '
     'voto exterior, la Derecha no habría tenido mayoría absoluta.'),
    (*cera_outcome(170, 169, 1, 1, checked=False), 'Qué pasó el 29-N. La Derecha obtuvo 170 escaños: no llega a la '
     'mayoría absoluta (176). El voto CERA movió 1 escaño (Derecha +1, Izquierda −1) y no cambió la mayoría.'),
], ids=['none-moved', 'one-moved', 'loses-it', 'keeps-it', 'no-date'])
def test_cera_page_shows_what_happened_once_the_part_has_an_outcome(api, fresh_app, outcome, meta, sentence):
    """La banda «Qué pasó el 29-N» dice los cuatro hechos de la spec (D7): los escaños de la derecha, si tiene mayoría,
    cuántos escaños movió el voto CERA y si sin él la mayoría habría sido otra, y hacia dónde; sin fecha de
    comprobación, sin «contado el»."""
    publish_study(fresh_app.fs, meta=meta, parts={'majority': {'outcome': outcome}})
    p3 = cera_section(cera_page(api), 'p3')
    band = p3[p3.index('<div class="band">'):]
    band = re.sub(r'\s+', ' ', visible_text(band[:band.index('</div>')])).strip()
    assert band == sentence + ' Lo que sigue es la foto del 23 de noviembre, tal como se publicó antes de votar: no se ' \
                              'ha recalculado.'
    text = visible_text(p3)
    for piece in ('190 escaños', '0,12%'):
        assert piece in text, piece
    assert_public_wording(p3, 'banda del 29-N')


def test_cera_page_without_the_majority_part_keeps_rendering(api, fresh_app):
    publish_study(fresh_app.fs)  # then the bundle of a study published before this change: no such part
    bundle.BundleWriter(fresh_app.fs).remove(bundle.path_study('voto-cera', 'majority'))
    webapi.site().manifest_cache_clear()
    page = cera_page(api)
    p3 = visible_text(cera_section(page, 'p3'))
    assert 'Esta pregunta se está actualizando' in p3 and 'None' not in p3
    assert 'id="p1"' in page and 'id="debate"' in page and 'id="comprobacion"' in page
    third = cera_section(page, 'resumen')
    third = third[third.index('href="#p3"'):]
    third = third[:third.index('</a>')]
    assert '¿Puede arrebatar' in third and '<div class="vv">NO</div>' in third and '<p>' not in third


def test_cera_page_how_to_read_question_3_names_the_candidatures(api, fresh_app):
    """«Cómo leerlo» de la pregunta 3: las siglas que cambian van aparte de la regla y el verbo concuerda en número con
    los partidos sin voto CERA propio."""
    publish_study(fresh_app.fs)
    text = visible_text(cera_section(cera_page(api), 'p3'))
    assert ('cada candidatura pasa al partido del 29-N con su misma sigla; las que ahora se presentan dentro de otro '
            'partido pasan a él (SUMAR → FA, UPN → PP), y las que el modelo no simula van al resto') in text
    assert 'SALF y UP no reciben voto exterior: en 2023 no tuvieron voto CERA propio.' in text
    # the votes to candidatures come from the raw part (`expected.convocatoria.counts.votes`), the voters from the table
    assert ('La tabla da los 30.790 votantes nuevos; 30.482 de ellos son votos a candidaturas, los que se suman al '
            'reparto (el resto son votos en blanco y nulos).') in text
    blocks = {'Derecha': ['PP', 'VOX', 'SALF'], 'Izquierda': ['PSOE', 'FA'], 'Otros': ['ERC']}
    publish_study(fresh_app.fs, parts={'majority': {'blocks': blocks}})
    text = visible_text(cera_section(cera_page(api), 'p3'))
    assert 'SALF no recibe voto exterior: en 2023 no tuvo voto CERA propio.' in text


def test_cera_page_question_1_copy_fixes(api, fresh_app):
    """Cuba «apenas se mueve» sólo bajo `PACE_FAST`; la frase de los periodos dice el último cierre publicado."""
    census = fixture_data('study-census')
    cuba = {'country_code': 'CUB', 'name': 'CUBA', 'g1': 100, 'g2': 110, 'ratio': 1.1, 'g1_now': 100, 'g2_now': 110,
            'ratio_now': 1.1}
    publish_study(fresh_app.fs, parts={'census': census | {'countries': census['countries'] + [cuba]}})
    p1 = cera_section(cera_page(api), 'p1')
    assert 'pero Cuba, el país símbolo del exilio, apenas se mueve (×1,1)' in p1
    assert 'Los periodos se actualizan con cada cierre; el último publicado es el 1 sept 2026.' in p1
    countries = census['countries'] + [cuba | {'ratio_now': 2.4}]
    publish_study(fresh_app.fs, parts={'census': census | {'countries': countries}})
    p1 = cera_section(cera_page(api), 'p1')
    assert 'apenas se mueve' not in p1 and 'Cuba ×2,4' in p1


def test_cera_page_falls_back_to_the_article_periods_and_says_so(api, fresh_app):
    """A census part without `now` (an older one): the page shows the article's periods and «Cómo leerlo» says so."""
    census = fixture_data('study-census')
    old = {key: [{col: value for col, value in row.items() if not col.endswith('_now')} for row in census[key]]
           for key in ('provinces', 'countries', 'origins', 'exposure')}
    placement = fixture_data('study-placement')
    publish_study(fresh_app.fs, parts={
        'census': census | old | {'periods': {'article': census['periods']['article']}},
        'placement': placement | {'sensitive': {'article': placement['sensitive']['article']},
                                  'correlations': {'article': placement['correlations']['article']}}})
    body = call(api, '/analisis/voto-cera')[2]
    page = re.sub(r'\s+', ' ', html(body))
    p1, p2 = cera_section(page, 'p1'), cera_section(page, 'p2')
    assert '(×2,0)' in page[page.index('id="resumen"'):page.index('id="p1"')]
    assert 'Los periodos se actualizan' not in p1
    assert ('Este cierre no trae los periodos actualizados: las cifras son las de la réplica del artículo con su '
            'ventana (enero 2022 – diciembre 2022 y enero 2023 – junio 2023).') in p1
    assert 'pasan del 24% del censo al 17% de las altas' in p2
    assert 'Este cierre no trae los periodos actualizados: las cuotas son las de la réplica del artículo' in p2
    assert 'r = 0,80 con el tamaño de la provincia' in cera_section(page, 'debate')
    island = initial(body)
    assert island['census']['periods'] == census['periods']['article']
    assert island['sensitive'] == placement['sensitive']['article']


def cera_rows(table):
    """`(provincia, celdas)` de cada fila de una tabla de la página del estudio, con `hidden` en las ocultas."""
    return re.findall(r'<tr( hidden)?>\s*<td><b>([^<]+)</b></td>(.*?)</tr>', table)


def check_row(region_id, name, gap, voters, decided=False):
    """Una fila de `check.rows` (el último escaño con y sin CERA de una provincia)."""
    return {'region_id': region_id, 'name': name, 'magnitude': 5, 'winner_with': 'PP',
            'winner_without': 'PSOE' if decided else 'PP', 'gap': gap, 'voters_cera': voters,
            'over_gap': voters > gap, 'decided': decided, 'crosses_block': decided}


def test_cera_page_debate_check_and_sources(api, fresh_app):
    publish_study(fresh_app.fs)
    page = cera_page(api)
    debate = cera_section(page, 'debate')
    assert page[:page.index('id="debate"')].endswith('<section class="card shot" ')
    assert '<h2>Lo que dice el debate, y por qué no se sostiene <span class="pill bad">' in debate
    assert 'Cada cifra mide algo; ninguna mide escaños.' in debate
    # the claim of the 23 seats, with the replication of the report from `prediction.report`
    claim = debate[debate.index('<article class="claim">'):]
    claim = claim[:claim.index('</article>')]
    assert '<h3>«Hasta 23 escaños»</h3>' in claim and 'The Objective, 4-9-2026' in claim
    assert 'la media desde 2019 o la máxima provincial' in claim  # the first general election of the parts
    assert 'con el 0,3% de participación, 12 votos y 1 provincia;' in claim  # n_mean 1,2: one province
    assert 'con el 0,9%, 40 votos y 3 provincias.' in claim
    assert '<dt>Problema 1 · no reparte entre partidos</dt>' in claim
    assert '<dt>Problema 3 · participación de otro censo</dt>' in claim
    # the parts carry no general election before the voto rogado: the qualitative sentence, no figure
    assert 'sobre todo de emigrantes europeos; el escenario «máximo» supone 40 votantes' in claim
    assert ('<div class="verd">Con el criterio del informe, en 2023 había 3 escaños en juego; cambió uno, en Madrid, '
            'y en contra de la hipótesis.</div>') in claim
    # 2023 already passed the test: the over-gap rows of `check.rows`, by gap, with the D'Hondt with and without CERA
    passed = cera_table(debate, 'passed-table')
    assert ('<p class="ctitle">2023 ya pasó la prueba: el voto CERA real superó la brecha en 3 provincias y cambió 1 '
            'escaño</p>') in debate
    rows = cera_rows(passed)
    assert [name for _, name, _ in rows] == ['Girona', 'Cantabria', 'Madrid']  # Valencia stays under its gap
    assert ('<td>PP</td><td>PSOE</td><td>1.339</td><td><b>44.807</b></td>'
            '<td class="pos">Sí, al PP, cruza de bloque</td>') in rows[2][2]
    assert rows[0][2].rstrip().endswith('<td class="mut">No</td>')
    assert 'Esta misma tabla se rellenará con el escrutinio del 29-N.' in debate
    assert debate.count('<article class="claim">') == 4
    for title in ('«16 provincias decisivas»', '«162 pueblos con más electores fuera que dentro»',
                  '«Un censo fabricado para la izquierda»'):
        assert '<h3>{}</h3>'.format(title) in debate, title
    assert 'la cuota de izquierda del CERA baja en todas' in debate  # the three regional elections of the fixture
    assert 'r = 0,82 con el tamaño de la provincia' in debate  # `correlations.now`
    assert 'cómo se adscribe a una provincia a quien nunca vivió en España' in debate
    assert 'class="how"' in debate
    # the check, before the scrutiny: the two elections and the registered row of the 29-N
    check = cera_section(page, 'comprobacion')
    assert ('<h2>Comprobación: ¿decidió el voto CERA algún escaño, y a favor de quién? '
            '<span class="pill warn">Pendiente del escrutinio CERA</span></h2>') in check
    table = cera_table(check, 'check-table')
    rows = cera_rows(table)
    assert [name for _, name, _ in rows] == ['Generales 2019', 'Generales 2023', 'Generales 29 nov 2026']
    assert ('<td>208.431</td><td>0,6%</td><td>3</td><td><b>1</b></td><td>Madrid: PSOE → PP</td><td>−1</td>'
            '<td>−1</td>') in rows[1][2]
    assert 'no dará al PSOE ni a la izquierda un saldo neto de más de 1 escaño' in rows[2][2]
    assert 'registrada el 18 oct 2026' in rows[2][2] and 'borrador' not in table
    assert 'id="check-rows"' not in page and 'id="check-more"' not in page
    note = check[check.index('<p class="note">'):]
    note = note[:note.index('</p>')]
    assert 'Lo que se registra: el saldo neto del PSOE y de la izquierda por el voto CERA no mayor que 1 escaño;' in note
    assert 'Madrid (PSOE frente a PP)' in note and 'se multiplicara por 1,5' in note
    assert 'class="how"' in check
    assert ('Los votantes CERA de la tabla son el «Total votantes CERA» de los resultados por provincia de '
            'Infoelectoral: 208.431 en 2023. La Oficina del Censo Electoral da 233.688 para esas generales, pero '
            'cuenta otra cosa: los sobres de voto recibidos, no los votantes del escrutinio.') in check
    # data and method: the sources, the CSV and, last, the article
    datos = cera_section(page, 'datos')
    assert '<ul class="src-list">' in datos and '<a href="https://infoelectoral.interior.gob.es/">' in datos
    assert datos.count('class="pill brand" href="/api/v1/studies/voto-cera/') == 15
    assert page.count('medium.com') == 1 and page.index('medium.com') > page.index('id="datos"')
    assert datos.rstrip().endswith('El voto CERA en España y el efecto de la «Ley de Nietos»</a>.</p>')
    assert 'se publicó en Medium el 30 jun 2026' in datos
    glossary = page[page.index('<details class="how" id="glosario">'):]
    glossary = glossary[:glossary.index('</details>')]
    assert page.index('id="glosario"') > page.index('id="datos"')
    assert '<summary>Glosario</summary>' in glossary and '<dt>Voto rogado</dt>' in glossary
    assert re.findall(r'<dt>([^<]+)</dt>', glossary) == [
        'CERA', 'Voto rogado', 'Ley de Nietos', 'Censo de la convocatoria', 'Brecha del último escaño', 'Efecto neto',
        'Inferencia ecológica', 'Provincias sensibles', 'Colocación de electores', 'Reparto central']
    assert 'sólo podía guiarse por los resultados de 2023, el plan se decide con ellos' in glossary
    assert 'Es un límite, no una previsión.' in glossary
    assert "D'Hondt sobre el voto central de cada provincia" in glossary
    assert not re.search(r'(?<![\d.,])1 (escaños|provincias)\b', page)  # a real singular everywhere
    # a draft: the row of the 29-N says so; with one seat at stake in 2023 and none changed, the verdict says it
    base = fixture_data('study-check')
    one = base['elections'][-1] | {'n_over_gap': 1, 'n_decided': 0, 'decided': []}
    publish_study(fresh_app.fs, meta={'registered_at': None, 'registered': None},
                  parts={'check': {'elections': base['elections'][:-1] + [one]}})
    page = cera_page(api)
    table = cera_table(cera_section(page, 'comprobacion'), 'check-table')
    assert 'borrador: predicción sin registrar' in table and 'registrada el' not in table
    assert 'la media desde 2019 o' in page
    publish_study(fresh_app.fs, parts={'participation': {'generales': []}})
    assert 'la media desde 1986 o' in cera_page(api)  # no general election in the parts: the typed fallback
    publish_study(fresh_app.fs, meta={'registered_at': None, 'registered': None},
                  parts={'check': {'elections': base['elections'][:-1] + [one]}})
    page = cera_page(api)
    assert ('<div class="verd">Con el criterio del informe, en 2023 había 1 escaño en juego; no cambió '
            'ninguno.</div>') in page
    assert not re.search(r'(?<![\d.,])1 (escaños|provincias)\b', page)
    # after the scrutiny: the row of the 29-N filled, the provinces of the 29-N and the verdict from the data
    rows = [check_row(100 + i, 'Provincia {:02d}'.format(i), 1000 + i, 500) for i in range(21)]
    rows[0] = check_row(28, 'Madrid', 900, 40000, decided=True)
    election = base['elections'][-1] | {'date': '2026-11-29', 'voters': 250000, 'rate': 9.0, 'n_over_gap': 1,
                                         'net_psoe': 0, 'net_left': 0}
    publish_study(fresh_app.fs, meta={'checked_at': '2026-12-03'}, parts={'check': {
        'elections': base['elections'] + [election], 'rows': rows, 'verdict': 'acierto'}})
    page = cera_page(api)
    check = cera_section(page, 'comprobacion')
    assert '<span class="pill ok">Escrutinio del 3 dic 2026 cargado</span>' in check
    assert [name for _, name, _ in cera_rows(cera_table(check, 'check-table'))] == [
        'Generales 2019', 'Generales 2023', 'Generales 2026']
    provinces = cera_rows(cera_table(check, 'check-rows'))
    assert len(provinces) == 21 and [hidden for hidden, _, _ in provinces].count(' hidden') == 1
    assert provinces[0][1] == 'Madrid' and '<td class="pos">Sí, cruza de bloque</td>' in provinces[0][2]
    assert '<button type="button" class="more" id="check-more" hidden>Ver más</button>' in check
    note = check[check.index('<p class="note ok">'):]
    note = note[:note.index('</p>')]
    assert 'Predicción registrada el 18 oct 2026' in note and 'acierto' in note
    assert 'Resultado: saldo del PSOE 0, de la izquierda 0' in note
    debate = cera_section(page, 'debate')
    assert 'Con el escrutinio del 29-N: el voto CERA real superó la brecha en 1 provincia y' in debate
    assert 'Esta misma tabla se rellenará' not in debate
    # a failure, the same way
    publish_study(fresh_app.fs, meta={'checked_at': '2026-12-03'}, parts={'check': {
        'elections': base['elections'] + [election | {'net_psoe': 2, 'net_left': 2}], 'rows': rows,
        'verdict': 'fallo'}})
    check = cera_section(cera_page(api), 'comprobacion')
    assert '<p class="note ok">' not in check and 'fallo' in check and 'saldo del PSOE +2' in check


def test_cera_page_names_the_candidatures_by_their_siglas(api, fresh_app):
    """The parts carry the full Infoelectoral names and their siglas: the page prints only the siglas."""
    publish_study(fresh_app.fs)
    body = call(api, '/analisis/voto-cera')[2]
    page = re.sub(r'\s+', ' ', html(body))
    for name in ('PARTIDO POPULAR', 'PARTIDO SOCIALISTA OBRERO ESPAÑOL', 'JUNTS PER CATALUNYA'):
        assert name not in page, name
    debate, check = cera_section(page, 'debate'), cera_section(page, 'comprobacion')
    assert '<td>JxCat</td><td>JxCat</td>' in cera_table(debate, 'passed-table')
    assert '<td class="pos">Sí, al PP, cruza de bloque</td>' in debate
    assert '<td>Madrid: PSOE → PP</td>' in cera_table(check, 'check-table')
    assert 'Madrid (PSOE frente a PP)' in check and 'el neto del CERA favorece al PSOE' in cera_section(page, 'p2')


def test_cera_majority_view_model_reads_everything_from_the_part():
    """El modelo de vista de la tarjeta de la mayoría sale entero de la parte publicada (la foto fija real)."""
    q3 = pages.cera._majority(fixture_data('study-majority'), fixture_data('study-meta'))
    assert (q3['as_of'], q3['n_sim'], q3['majority'], q3['litigation']) == ('2026-11-23', 10000, 176, 163020)
    # the levels are probabilities in [0, 1], exact (count / n_sim): the page rounds them once, with `prob`
    assert q3['base'] == {'right': 190, 'needed': 15, 'p': 0.8794, 'quartile': 181, 'needed_quartile': 6,
                          'p_quartile': 0.2658, 'p_without': 0.1206}
    assert q3['expected'] == {'seats': 0, 'right': 190, 'p': 0.879, 'net': 4}
    assert q3['extreme'] == {'seats': -10, 'right': 180, 'p': 0.6217, 'participation': 70, 'left_frac': 80}
    assert q3['table'] == [{'label': 'Censo CERA', 'before': 2327388, 'after': 2769645, 'change': 442257},
                           {'label': 'Votantes CERA', 'before': 208431, 'after': 239221, 'change': 30790}]
    assert q3['changes'] == {'moved': 8.93, 'total': 5.65, 'down': 3.58, 'up': 2.07, 'majority': 0.12}
    assert q3['provinces']['rows'][0] == {'name': 'Madrid', 'p': 1.76, 'lost': 0.64, 'gained': 0.35, 'other': 0.77,
                                          'width': 100.0}
    assert (len(q3['provinces']['rows']), q3['provinces']['ever'], q3['provinces']['total']) == (10, 50, 52)
    rows = [row for group in q3['ruler']['groups'] for row in group['rows']]
    assert [(r['name'], r['seats'], r['lo'], r['hi'], r['p']) for r in rows] == [
        ('9% voto + 50% izq.', 0, 0, 1, 0.879), ('50% voto + 80% izq.', 0, 0, 3, 0.8591),
        ('100% voto + 100% PSOE', 4, 0, 8, 0.7645), ('30% voto + 60% izq.', 2, 0, 5, 0.8489),
        ('30% voto + 80% izq.', 4, 1, 8, 0.7848), ('50% voto + 80% izq.', 8, 3, 12, 0.7087),
        ('70% voto + 80% izq.', 10, 5, 15, 0.6217)]
    assert [r['detail'] for r in rows[:3]] == ['como en 2023', 'muy improbable', 'votos colocados a conciencia']
    assert [len(group['rows']) for group in q3['ruler']['groups']] == [3, 4]
    assert q3['ruler']['mark'] == 15  # what the right must lose from the central allocation (190 − 176 + 1)
    assert (q3['ruler']['max'], q3['ruler']['ticks']) == (16, [0, 2, 4, 6, 8, 10, 12, 14, 16])
    assert q3['grid']['rows'][0]['label'] == '9% voto'
    assert q3['grid']['cols'] == ['50% izq.', '60% izq.', '70% izq.', '80% izq.']
    assert q3['grid']['rows'][4]['cells'][3] == {'seats': -10, 'p': 0.6217, 'drop': 25.77}
    assert q3['grid']['max_drop'] == 25.77 and q3['grid']['electors'] == 2769645
    assert q3['placement'] == {'pool': 181032, 'countries': [], 'seats': [1, 4], 'p': [0.8721, 0.7645]}
    assert q3['summary'] == {'needed': 15, 'extreme': 10, 'middle': 0} and q3['outcome'] is None


def test_cera_majority_view_model_skips_a_row_the_part_does_not_have():
    """Una fila de la regla cuya celda no está en los ejes de la parte se omite; el resumen sigue su identidad."""
    meta = fixture_data('study-meta')
    part = copy.deepcopy(fixture_data('study-majority'))
    part['new_electors']['participations'][0] = 0.1
    q3 = pages.cera._majority(part, meta)
    rows = [row['name'] for group in q3['ruler']['groups'] for row in group['rows']]
    assert '9% voto + 50% izq.' not in rows and len(rows) == 6
    assert q3['summary']['middle'] == 0  # la segunda entrada de la regla sigue en los ejes
    part = copy.deepcopy(fixture_data('study-majority'))
    part['new_electors']['participations'][3] = 0.4
    q3 = pages.cera._majority(part, meta)
    rows = [row['name'] for group in q3['ruler']['groups'] for row in group['rows']]
    assert len(rows) == 6 and q3['summary']['middle'] is None
    assert pages.cera._majority({}, meta) is None and pages.cera._majority(None, meta) is None


def test_cera_increment_keeps_what_the_debate_and_the_check_read():
    """_increment conserva lo que leen «Lo que dice el debate» y «Comprobación» de cada escenario."""
    scenarios = pages.cera._increment(fixture_data('study-prediction'))['scenarios']
    assert [s['key'] for s in scenarios] == ['convocatoria', 'sin_litigio']
    assert set(scenarios[0]) == {'key', 'label', 'changed', 'unchanged'} and scenarios[0]['unchanged'] is True


def test_shade_scale_filter_grows_green_from_lo_to_hi():
    """`shade_scale`: nada sin valor; el verde más claro en `lo`, el más intenso en `hi`, recortado a los extremos."""
    from mtpy.lib.pages.filters import shade_scale
    assert shade_scale(None, 0, 10) == '' and shade_scale(float('nan'), 0, 10) == '' and shade_scale(True, 0, 10) == ''
    assert shade_scale(0, 0, 10) == 'rgba(22, 163, 74, 0.08)'
    assert shade_scale(10, 0, 10) == 'rgba(22, 163, 74, 0.55)'
    assert shade_scale(5, 0, 10) == 'rgba(22, 163, 74, 0.315)'
    assert shade_scale(-3, 0, 10) == shade_scale(0, 0, 10) and shade_scale(40, 0, 10) == shade_scale(10, 0, 10)
    assert shade_scale(0, 0, 0) == shade_scale(0, 0, 10)  # an empty range: the lightest
    assert pages.environment().filters['shade_scale'] is pages.shade_scale


def test_run_less_colours_take_the_colours_from_the_vs_of_the_election():
    """Sin run del ámbito: el margen es el de la elección, Izquierda y Derecha se colorean con su primer partido y
    Otros va siempre en gris."""
    meta = {'blocks': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}}
    out = pages.run_less_colours(meta)
    assert out['bmaps']['vs'] == meta['blocks'] and out['bmaps']['blocks'] == {}
    catalog = pages.Catalog({name: {'fullname': name, 'color': color} for name, color in
                             [('PP', '#1d84ce'), ('PSOE', '#ef1c27'), ('VOX', '#63be21')]})
    assert pages.block_color('Derecha', out, catalog) == '#1d84ce'
    assert pages.block_color('Izquierda', out, catalog) == '#ef1c27'
    assert pages.block_color('Otros', out, catalog) == pages.OTHERS_COLOR


# ---------------------------------------------------------------------------------------------------------------------
# Detalle de un sondeo
# ---------------------------------------------------------------------------------------------------------------------


def test_poll_detail_href_builds_the_route_from_the_poll():
    poll = {'date': '2026-11-09', 'pollster_id': 12, 'pollster': 'NC Report', 'sponsor': 'La Razón'}
    assert pages.poll_detail_href('es', poll) == '/es/sondeos/2026-11-09/nc-report/la-razon'
    assert pages.poll_detail_href('es-md', poll | {'sponsor': None}) == '/es-md/sondeos/2026-11-09/nc-report'
    assert pages.poll_detail_href('es', poll | {'sponsor': '—'}) == '/es/sondeos/2026-11-09/nc-report'  # a sponsor without a slug
    assert pages.poll_detail_href('es', poll | {'pollster': '???'}) == '/es/sondeos/2026-11-09/12/la-razon'
    assert pages.poll_detail_href('es', poll | {'date': '2026-11-09T00:00:00'}) == '/es/sondeos/2026-11-09/nc-report/la-razon'
    assert pages.poll_detail_href('es', poll | {'date': None}) is None
    assert pages.poll_detail_href('es', {'date': '2026-11-09', 'pollster': None, 'pollster_id': None}) is None


POLLS_OF_A_DAY = [
    {'date': '2026-10-01', 'pollster_id': 3, 'pollster': 'GAD3', 'sponsor': 'ABC', 'PP': 33.0},
    {'date': '2026-10-01', 'pollster_id': 3, 'pollster': 'GAD3', 'sponsor': 'El Mundo', 'PP': 34.0},
    {'date': '2026-10-01', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'PP': 32.0},
    {'date': '2026-10-02', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El Mundo', 'PP': 31.0},
    {'date': '2026-10-03', 'pollster_id': 9, 'pollster': 'Casa', 'sponsor': '—', 'PP': 30.0},
]


def test_find_poll_matches_the_date_the_house_and_the_sponsor():
    assert pages.find_poll(POLLS_OF_A_DAY, '2026-10-01', 'gad3', 'abc')['PP'] == 33.0
    assert pages.find_poll(POLLS_OF_A_DAY, '2026-10-01', 'sigma-dos')['PP'] == 32.0
    assert pages.find_poll(POLLS_OF_A_DAY, '2026-10-02', 'sigma-dos')['PP'] == 31.0  # the only one of the house that day
    assert pages.find_poll(POLLS_OF_A_DAY, '2026-10-03', 'casa')['PP'] == 30.0  # a sponsor without a slug
    assert pages.find_poll(POLLS_OF_A_DAY, '2026-10-01', '1')['PP'] == 32.0  # the id stands for a house without a slug
    assert pages.MESSAGES['poll not found'] == 'Sondeo no encontrado.'
    for args in (('2026-10-01', 'gad3'), ('2026-10-01', 'gad3', 'la-razon'), ('2026-10-03', 'gad3'), ('2026-10-01', 'nadie'),
                 ('2026-10-02', 'sigma-dos', 'el-pais')):
        with pytest.raises(HttpError) as err:
            pages.find_poll(POLLS_OF_A_DAY, *args)
        assert (err.value.status, err.value.message) == (404, 'poll not found')


POLL = {'date': '2026-11-09', 'pollster_id': 12, 'pollster': 'NC Report', 'sponsor': 'La Razón', 'start_date': '2026-11-05',
        'end_date': '2026-11-07', 'sample_size': 1000, 'mtype': 'cati', 'rating': 64.23, 'weight': 0.8412, 'weight_over': 1.0,
        'weight_sample': 0.8412, 'weight_rating': 1.0, 'url': 'https://www.larazon.es/encuesta', 'PP': 32.6, 'PSOE': 25.6,
        'VOX': 19.3, 'ERC': None, 'seats': {'PP': [136, 138], 'PSOE': [99, 101], 'VOX': [67, 69]}}
COLORS = {'PP': '#1d84ce', 'PSOE': '#ef1c27', 'VOX': '#63be21', 'ERC': '#ffb232'}


def test_vote_rows_order_the_parties_of_the_poll_with_their_seats():
    rows = pages.vote_rows(POLL, ['PSOE', 'PP', 'VOX', 'ERC'], COLORS)
    assert [row['name'] for row in rows] == ['PP', 'PSOE', 'VOX']  # ERC has no value in the poll
    assert rows[0] == {'name': 'PP', 'color': '#1d84ce', 'value': 32.6, 'seats': '136–138', 'change': None,
                       'seats_change': None}
    bare = pages.vote_rows(POLL | {'seats': {'PP': [136, 136]}}, ['PP', 'PSOE'], COLORS)
    assert bare[0]['seats'] == '136' and bare[1]['seats'] is None
    assert pages.seats_text([]) is None and pages.seats_text(None) is None


def test_weight_card_shows_the_factors_and_the_kernel_of_the_day():
    weights = {'date': '2026-11-09', 'parties': ['PP', 'PSOE'], 'rows': [
        {'name': 'PSOE', 'date': '2026-11-09', 'pollster_id': 12, 'sponsor': 'La Razón', 'weight_kernel': 0.97, 'weight': 0.816},
        {'name': 'PP', 'date': '2026-11-09', 'pollster_id': 12, 'sponsor': 'La Razón', 'weight_kernel': 0.98, 'weight': 0.824},
        {'name': 'PP', 'date': '2026-11-09', 'pollster_id': 12, 'sponsor': None, 'weight_kernel': 0.5, 'weight': 0.4},
    ], 'line': {'PP': {'dates': ['2026-09-20', '2026-11-09'], 'mean': [30.0, 32.0], 'lo': [29.0, 31.0], 'hi': [31.0, 33.0]}},
        'kernel': {}, 'stats': {}}
    card = pages.weight_card(POLL, weights)
    assert [(f['label'], f['value']) for f in card['factors']] == [('F(solape)', '1,00'), ('F(muestra)', '0,84'), ('F(rating)', '1,00')]
    assert card['has_part'] and card['status'] == 'today' and not card['overlap']
    assert card['today'] == {'date': '2026-11-09', 'kernel': '0,98', 'weight': '0,82', 'party': 'PP'}
    old = pages.weight_card({k: v for k, v in POLL.items() if not k.startswith('weight_')} | {'date': '2026-08-01'}, weights)
    assert [f['value'] for f in old['factors']] == ['–', '–', '–'] and old['today'] is None and old['status'] == 'outside'
    inside = pages.weight_card(POLL | {'date': '2026-10-20'}, weights)
    assert inside['today'] is None and inside['status'] == 'absent'
    zero = pages.weight_card(POLL | {'date': '2026-11-09', 'weight': 0.0, 'weight_over': 0.0}, weights)
    assert zero['status'] == 'zero' and zero['overlap'] and zero['today'] is None  # the rows of a poll of weight 0 are not looked up
    assert pages.weight_card(POLL | {'weight': 0.0, 'weight_over': 1.0}, weights)['overlap'] is False
    assert pages.weight_card(POLL, None) == {'factors': card['factors'], 'has_part': False, 'today': None, 'status': None,
                                             'overlap': False, 'method': None}


def test_weight_card_adds_the_methodology_factor_only_when_it_discounts():
    """Un sondeo por llamadas automáticas lleva un cuarto factor propio, F(método), y su valor tal como se escribe en
    el texto («0,13»); el resto (factor 1, o un run anterior a la enmienda del 2026-11-30, sin la columna) conserva
    sus tres factores."""
    ivr = pages.weight_card(POLL | {'mtype': 'ivr', 'weight_mtype': 0.13, 'weight': 0.109}, None)
    assert [(f['label'], f['value']) for f in ivr['factors']] == [
        ('F(solape)', '1,00'), ('F(muestra)', '0,84'), ('F(rating)', '1,00'), ('F(método)', '0,13')]
    assert ivr['method'] == '0,13'
    for plain in (POLL, POLL | {'weight_mtype': 1.0}, POLL | {'weight_mtype': None}, POLL | {'weight_mtype': float('nan')}):
        card = pages.weight_card(plain, None)
        assert [f['label'] for f in card['factors']] == ['F(solape)', 'F(muestra)', 'F(rating)'] and card['method'] is None


def test_poll_kpis_title_fieldwork_and_sheet():
    # the rating and the weight of the poll, at the head of the weight card (Luis, 2026-11-09)
    kpis = pages.poll_kpis(POLL)
    assert [(k['label'], k['value'], k['unit']) for k in kpis] == [('Rating', '64,2', ''), ('Peso en el promedio', '0,84', '')]
    assert kpis[0]['color'] == pages.gradient(64.23, 0, 100, pages.RATING_COLORS)
    assert pages.poll_kpis(POLL | {'rating': None, 'weight': None})[0]['color'] is None
    assert [k['value'] for k in pages.poll_kpis(POLL | {'rating': None, 'weight': None})] == ['–', '–']
    assert pages.poll_title(POLL) == 'NC Report para La Razón' and pages.poll_title(POLL | {'sponsor': None}) == 'NC Report'
    assert pages.fieldwork_text(POLL) == '5 nov 2026 – 7 nov 2026'
    assert pages.fieldwork_text(POLL | {'end_date': None}) == '5 nov 2026' and pages.fieldwork_text({'date': '2026-11-09'}) is None
    sheet = pages.sheet_rows(POLL, '/casas/nc-report', 'Elecciones generales · 29 nov 2026')
    # neither the source nor the model update (Luis, 2026-11-09), nor the rating and the weight (in the weight card, 2026-11-10)
    assert [row['label'] for row in sheet] == ['Encuestadora', 'Medio', 'Tipo', 'Trabajo de campo', 'Muestra', 'Elección']
    assert sheet[0] == {'label': 'Encuestadora', 'text': 'NC Report', 'href': '/casas/nc-report'}
    assert sheet[3]['text'] == '5 nov 2026 – 7 nov 2026'
    assert all(row['label'] != 'Fuente' for row in sheet)  # no source row (Luis, 2026-11-09)
    assert pages.sheet_rows({'date': '2026-11-09', 'pollster': 'X'}, '/casas/x', 'E')[3]['text'] == '9 nov 2026'  # the poll's date is its last fieldwork day


def test_rating_badge_colours_the_rating_of_the_house():
    assert pages.rating_badge(POLL) == {'text': '64,2', 'color': pages.gradient(64.23, 0, 100, pages.RATING_COLORS), 'width': 64.2}
    assert pages.rating_badge(POLL | {'rating': 104.0})['width'] == 100.0
    assert pages.rating_badge(POLL | {'rating': None}) is None and pages.rating_badge(POLL | {'rating': float('nan')}) is None


def test_lead_drops_a_missing_sample():
    """Sin muestra, la entradilla de la tarjeta no la nombra (nunca «– entrevistas», revisión final 2026-11-09)."""
    for sample in (None, float('nan'), 0):
        assert pages.sample_text(POLL | {'sample_size': sample}) is None
    assert pages.sample_text(POLL | {'sample_size': 1200}) == '1.200 entrevistas'


PREV_POLLS = [
    {'date': '2026-10-05', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El Mundo', 'PP': 33.0},
    {'date': '2026-10-05', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'PP': 31.0},
    {'date': '2026-09-20', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'PP': 30.0},
    {'date': '2026-09-28', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'PP': 30.5},
    {'date': '2026-09-28', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'PP': 30.8},
    {'date': '2026-10-04', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'ABC', 'PP': 29.0},
    {'date': '2026-10-04', 'pollster_id': 3, 'pollster': 'GAD3', 'sponsor': None, 'PP': 28.0},
]


def test_previous_poll_is_the_last_earlier_delivery_of_the_same_house_and_sponsor():
    poll = PREV_POLLS[1]
    assert pages.previous_poll(PREV_POLLS, poll)['PP'] == 30.8  # same day of 28 sep: the later one in the part
    assert pages.previous_poll(PREV_POLLS, PREV_POLLS[0]) is None  # El Mundo: no earlier delivery for that sponsor
    assert pages.previous_poll(PREV_POLLS, PREV_POLLS[2]) is None  # the first of the cycle
    assert pages.previous_poll(PREV_POLLS, PREV_POLLS[4])['PP'] == 30.5  # same date earlier in the part
    assert pages.previous_poll(PREV_POLLS, PREV_POLLS[3])['PP'] == 30.0
    assert pages.previous_poll([], poll) is None


def test_previous_poll_keys_the_house_like_its_chart_and_the_sponsor_by_its_slug():
    """La casa, como el gráfico de la casa: por `pollster_id` y, si el sondeo no lo tiene, por el nombre (dos casas sin id
    con el mismo medio no se mezclan); el medio, por su slug, como `find_poll` y las URL (revisión final 2026-11-09)."""
    polls = [
        {'date': '2026-09-20', 'pollster_id': None, 'pollster': 'Hamalgama', 'sponsor': 'OKDiario', 'PP': 30.0},
        {'date': '2026-09-25', 'pollster_id': None, 'pollster': 'Data10', 'sponsor': 'OKDiario', 'PP': 31.0},
        {'date': '2026-10-02', 'pollster_id': None, 'pollster': 'Hamalgama', 'sponsor': 'OKDiario', 'PP': 32.0},
        {'date': '2026-09-28', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El mundo', 'PP': 33.0},
        {'date': '2026-10-05', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El Mundo', 'PP': 34.0},
        {'date': '2026-10-06', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El Mundo Hoy', 'PP': 35.0},
    ]
    assert pages.previous_poll(polls, polls[2])['PP'] == 30.0  # not Data10's delivery of 25 sep for the same outlet
    assert pages.previous_poll(polls, polls[1]) is None
    assert pages.previous_poll(polls, polls[4])['PP'] == 33.0  # «El Mundo» and «El mundo» are the same outlet
    assert pages.previous_poll(polls, polls[5]) is None


def test_fieldwork_overlaps_compares_the_last_day_of_the_previous_with_the_first_of_the_poll():
    poll = {'date': '2026-10-14', 'start_date': '2026-10-01', 'end_date': '2026-10-14'}
    assert pages.fieldwork_overlaps({'date': '2026-10-08', 'start_date': '2026-10-01', 'end_date': '2026-10-08'}, poll)
    assert pages.fieldwork_overlaps({'date': '2026-10-01'}, poll)  # without end_date, its date; the same day counts
    assert not pages.fieldwork_overlaps({'date': '2026-09-30', 'end_date': '2026-09-30'}, poll)
    assert not pages.fieldwork_overlaps({'date': '2026-10-08'}, {'date': '2026-10-14'})  # without start_date: unknown
    assert not pages.fieldwork_overlaps({'date': None, 'end_date': float('nan')}, poll)


def test_vote_rows_compare_with_the_previous_delivery():
    poll = {'PP': 32.6, 'PSOE': 25.6, 'UP': 1.2, 'seats': {'PP': [136, 138], 'PSOE': [99, 101]}}
    previous = {'PP': 31.4, 'PSOE': 25.6, 'seats': {'PP': [130, 134]}}
    rows = pages.vote_rows(poll, ['PP', 'PSOE', 'UP'], {}, previous=previous)
    assert [(r['name'], r['change'], r['seats_change']) for r in rows] == [('PP', 1.2, 5), ('PSOE', 0.0, None), ('UP', None, None)]
    assert all(r['change'] is None for r in pages.vote_rows(poll, ['PP'], {}))


DETAIL_POLLS = [
    {'date': '2026-10-05', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'start_date': '2026-10-01', 'end_date': '2026-10-04',
     'sample_size': 2000, 'mtype': 'cati', 'rating': 71.2, 'weight': 1.265, 'weight_over': 1.0, 'weight_sample': 1.265,
     'weight_rating': 1.0, 'url': 'https://www.elmundo.es/sondeo', 'PP': 33.5, 'seats': {'PP': [150, 152]}},
    {'date': '2026-09-24', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'El Mundo', 'sample_size': 1000, 'rating': 71.2,
     'weight': 0.8, 'PP': 32.0},
    {'date': '2026-10-01', 'pollster_id': 3, 'pollster': 'GAD3', 'sponsor': 'ABC', 'sample_size': 1200, 'rating': 80.0, 'weight': 0.9, 'PP': 32.4},
    {'date': '2026-10-01', 'pollster_id': 3, 'pollster': 'GAD3', 'sponsor': 'El Mundo', 'sample_size': 1200, 'rating': 80.0, 'weight': 0.9, 'PP': 32.9},
    {'date': '2026-10-03', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': 'Tracking', 'sample_size': 500, 'rating': 71.2,
     'weight': 0.0, 'weight_over': 0.0, 'weight_sample': 0.6, 'weight_rating': 1.0, 'PP': 33.0},
    {'date': '2026-09-28', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'sample_size': 1500, 'rating': 71.2,
     'weight': 1.0, 'PP': 32.1, 'seats': {'PP': [146, 148]}},
]


def write_detail_polls(fs, polls=DETAIL_POLLS, scope='es', run_id=RUN):
    """La parte `polls` del run con `polls` (sólo el PP, como el fixture), una serie de tres días alrededor de ellos y una
    parte `weights` leída el 8 de octubre cuya recta empieza el 26 de septiembre, con la fila del sondeo del día 5."""
    writer = bundle.BundleWriter(fs)
    part = fixture_data('polls') | {'polls': polls}
    writer.write_json(bundle.path_part(scope, run_id, 'polls'), 'polls', part, scope, run_id=run_id)
    # from the fixture's series, so the part keeps every key of its schema (`blocks`, `first_polls` since 2026-11-09)
    series = fixture_data('series') | {
        'dates': ['2026-09-20', '2026-10-01', '2026-10-05'], 'parties': ['PP'], 'mean': {'PP': [31.0, 31.5, 32.0]},
        'lo': {'PP': [30.0, 30.5, 31.0]}, 'hi': {'PP': [32.0, 32.5, 33.0]}}
    writer.write_json(bundle.path_part(scope, run_id, 'series'), 'series', series, scope, run_id=run_id)
    weights = fixture_data('weights') | {
        'date': '2026-10-08', 'parties': ['PP'],
        'rows': [{'name': 'PP', 'date': '2026-10-05', 'pollster_id': 1, 'pollster': 'Sigma Dos', 'sponsor': None, 'sample_size': 2000,
                  'pct': 33.5, 'pct_adj': 33.2, 'weight': 1.24, 'weight_kernel': 0.98, 'weight_over': 1.0, 'weight_sample': 1.265,
                  'weight_rating': 1.0}],
        'line': {'PP': {'dates': ['2026-09-26', '2026-10-08'], 'mean': [31.2, 32.0], 'lo': [30.2, 31.0], 'hi': [32.2, 33.0]}},
    }
    writer.write_json(bundle.path_part(scope, run_id, 'weights'), 'weights', weights, scope, run_id=run_id)
    webapi.site().files.clear()
    return writer


def test_sondeo_page_shows_the_methodology_factor_of_a_poll_by_automated_calls(api, fresh_app):
    """Un sondeo por llamadas automáticas entra en el promedio con el peso descontado (enmienda 2026-11-30): su tarjeta
    enseña el cuarto factor y lo explica; la de un sondeo sin descuento sigue hablando de tres factores."""
    discounted = dict(DETAIL_POLLS[0], mtype='ivr', weight=0.164, weight_mtype=0.13)
    write_detail_polls(fresh_app.fs, polls=[discounted] + DETAIL_POLLS[1:])
    page = html(call(api, '/es/sondeos/2026-10-05/sigma-dos')[2])
    weight = ' '.join(page[page.index('id="weight"'):page.index('id="house"')].split())
    assert '>F(método)<' in weight and '>0,13<' in weight and 'el producto de sus cuatro factores propios' in weight
    assert weight.index('>F(rating)<') < weight.index('>F(método)<')
    assert ('Este sondeo está hecho con llamadas automáticas: entra en el promedio, pero su peso se multiplica por '
            '0,13 (F(método)).') in weight
    assert 'F(método) es el descuento de los sondeos hechos con llamadas automáticas' in weight
    closeness = 'la altura media de la campana de ese día sobre los días del trabajo de campo del sondeo'   # método 20
    assert closeness in weight and 'vale 1 el día que se lee el promedio' not in weight

    write_detail_polls(fresh_app.fs)
    page = html(call(api, '/es/sondeos/2026-10-05/sigma-dos')[2])
    weight = ' '.join(page[page.index('id="weight"'):page.index('id="house"')].split())
    assert 'F(método)' not in weight and 'el producto de sus tres factores propios' in weight
    assert 'llamadas automáticas' not in weight
    assert closeness in weight and 'vale 1 el día que se lee el promedio' not in weight
    assert 'Vale 1 si todo su campo cae en el día que se lee el promedio' in weight


def test_sondeo_page_renders_the_card_the_detail_and_the_sheet(api, fresh_app):
    write_detail_polls(fresh_app.fs)
    status, headers, body = call(api, '/es/sondeos/2026-10-05/sigma-dos')
    page = html(body)
    assert status == 200 and headers['cache-control'] == 'public, max-age=60'
    assert '<title>Encuesta Sigma Dos · 5 oct 2026 · Elecciones generales 2026 · Demoscopio</title>' in page
    assert '<link rel="canonical" href="https://demoscopio.es/es/sondeos/2026-10-05/sigma-dos">' in page
    assert 'id="event-bar"' in page and 'href="/es?mode=forecast#promedio"' in page  # the index goes back to the event page
    assert '<a href="/es?mode=forecast#tabla">← Todas las encuestas</a>' in page
    for card in ('poll-card', 'vote', 'weight', 'house', 'sheet', 'closing'):
        assert 'id="%s"' % card in page
    assert 'class="card shot poll-card"' in page and 'data-file="demoscopio-sondeo-es-2026-10-05-sigma-dos.png"' in page
    assert 'id="poll-bars"' in page and 'id="poll-hemi"' in page and 'Escaños según Sigma Dos' in page
    assert 'Trabajo de campo 1 oct 2026 – 4 oct 2026' in page and '2.000' in page and 'ublicad' not in page  # the date is the last fieldwork day
    assert pages.mtype_label('cati') in page
    # the card: the poll and its change against the previous delivery, never the average (Luis, 2026-11-09); the previous
    # delivery has no fieldwork dates: its date, as the last day of its fieldwork
    card = page[page.index('id="poll-card"'):page.index('id="vote"')]
    assert '<p class="muted pc-note">Flechas: frente al sondeo anterior de Sigma Dos (campo hasta el 28 sept 2026).</p>' in card
    assert 'En gris' not in card
    assert 'class="kpis"' not in card and 'promedio' not in card and 'Distancia' not in card
    # under the election, the rating of the house: its figure in the colour of the badge of the polls table and a 0-100
    # bar, the label linking the path of the rating in its profile (Luis, 2026-11-09)
    color = pages.gradient(71.2, 0, 100, pages.RATING_COLORS)
    gauge = ' '.join(card[card.index('<p class="pc-gauge">'):card.index('</p>', card.index('<p class="pc-gauge">'))].split())
    assert gauge == ('<p class="pc-gauge"><a class="lbl" href="/casas/sigma-dos#path" title="Cómo ha llegado Sigma Dos a este rating">Rating '
                     'de Sigma Dos:</a> <span class="val"><b style="color: %s">71,2</b>/100</span> <span class="bar" aria-hidden="true"><i style="width: 71.2%%; '
                     'background: %s"></i></span>' % (color, color))
    assert card.index('class="pc-event"') < card.index('class="pc-gauge"') < card.index('id="poll-bars"')
    assert 'En el hemiciclo, el cambio de los escaños compara el punto medio de las dos horquillas.' in ' '.join(card.split())
    # the table of the vote and the weight card share a row
    assert page.index('<div class="poll-pair">') < page.index('id="vote"') < page.index('id="weight"') < page.index('id="house"')
    assert '2.000 entrevistas · ' in card and 'El arco gris, «Otros», completa la cámara' in card
    # the description says whose poll it is and its figures
    assert ('<meta name="description" content="Elecciones generales 2026: sondeo de Sigma Dos (5 oct 2026). '
            'PP 33,5%.">') in page
    # the table: % Voto, vs Anterior, Escaños and vs Anterior (midpoints of the ranges); nothing of the average nor of the
    # house effect (Luis, 2026-11-09)
    vote = page[page.index('id="vote"'):page.index('id="weight"')]
    heads = re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', vote)
    assert heads == ['Partido', '% Voto', 'vs Anterior', 'Escaños', 'vs Anterior']
    row = re.search(r'<tr>\s*<td title="[^"]*"><span class="pn">.*?</tr>', vote, re.S).group(0)
    cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)
    assert cells[1:4] == ['33,5', '<span class="dlt up">▲ 1,4</span>', '150–152'] and '▲ 4' in cells[4] and len(cells) == 5
    assert 'Promedio' not in vote and 'Diferencia' not in vote
    assert ('Anterior: <a href="/es/sondeos/2026-09-28/sigma-dos?mode=forecast">sondeo de Sigma Dos, campo hasta el '
            '28 sept 2026</a>.') in vote
    vote_flat = ' '.join(vote.split())
    assert 'Las columnas «vs Anterior» comparan con la entrega anterior de la misma casa para el mismo medio' in vote_flat
    assert 'En los escaños se compara el punto medio de cada horquilla.' in vote_flat
    assert 'Efecto de casa' not in vote and 'efecto de casa' not in vote_flat
    # the rating and the weight, at the head of the weight card, over the three factors
    weight = page[page.index('id="weight"'):page.index('id="house"')]
    assert '>Rating<' in weight and '>71,2<' in weight and '>Peso en el promedio<' in weight and '>1,27<' in weight
    assert '>F(solape)<' in weight and '>F(muestra)<' in weight and '>F(rating)<' in weight
    assert weight.index('>Rating<') < weight.index('>F(solape)<') and 'En el promedio del 8 oct 2026' in weight
    sheet = page[page.index('id="sheet"'):page.index('id="closing"')]
    assert '<a href="/casas/sigma-dos">Sigma Dos</a>' in sheet and 'elmundo.es' not in page and 'Fuente' not in sheet
    assert '<h2><a href="/casas/sigma-dos">Sigma Dos</a></h2>' in page  # the house in the heading of the card links its profile
    assert 'id="poll-house-chart"' in page and 'id="house-chart"' not in page  # not the square bullseye of the other pages
    assert 'data-file="demoscopio-encuestadora-es-sigma-dos-2026-10-05.png"' in page
    assert '/dist/js/pages/sondeo.js' in page  # the module that draws the charts
    assert_public_wording(page, 'sondeo')
    data = initial(body)
    assert set(data) == {'state', 'meta', 'series', 'key_dates', 'polls', 'projection', 'vote', 'catalog', 'inks',
                         'poll', 'previous', 'seats', 'n_seats', 'majority'}
    # the key dates of the election of the run, the marks of the chart of the house, and the sentence that reads them
    assert call_and_campaign(data['key_dates']) == CALL_29N
    house = ' '.join(page[page.index('id="poll-house-chart"'):page.index('id="closing"')].split())
    assert KEY_DATES_SENTENCE + ' ' + NARROW_KEY_DATES_SENTENCE in house
    assert data['previous'] == {'values': {'PP': 32.1}, 'seats': {'PP': [146, 148]}}
    assert [p['date'] for p in data['polls']['polls']] == ['2026-10-05', '2026-09-24', '2026-10-03', '2026-09-28']  # only the house's polls, in the order of the part
    assert data['poll']['PP'] == 33.5 and data['seats'] == {'PP': [150, 152]}
    assert data['n_seats'] == 350 and data['majority'] == 176


def test_sondeo_page_without_seats_factors_or_parts_degrades(api, fresh_app):
    write_detail_polls(fresh_app.fs)
    page = html(call(api, '/es/sondeos/2026-09-24/sigma-dos/el-mundo')[2])
    assert 'Sigma Dos para El Mundo' in page and 'id="poll-hemi"' not in page and 'Sigma Dos no publicó escaños con este sondeo' in page
    # without seats nor a previous delivery: the note says so, and the table has only the vote (and the house effect)
    # without a previous delivery the card has no note of the arrows; the missing seats are said apart
    card = page[page.index('id="poll-card"'):page.index('id="vote"')]
    assert 'Flechas' not in card and 'Primer sondeo' not in card
    assert '<p class="muted pc-note">Sigma Dos no publicó escaños con este sondeo.</p>' in card
    # without a previous delivery the charts write no change at all, not even a dash: the island carries none
    assert initial(call(api, '/es/sondeos/2026-09-24/sigma-dos/el-mundo')[2])['previous'] is None
    assert 'vs Anterior' not in page and 'Las columnas «vs Anterior»' not in page and 'El arco gris' not in page
    assert 'Primer sondeo de Sigma Dos para El Mundo en este ciclo: no hay entrega anterior con la que comparar.' in page
    description = re.search(r'<meta name="description" content="([^"]*)">', page).group(1)
    assert description == 'Elecciones generales 2026: sondeo de Sigma Dos para El Mundo (24 sept 2026). PP 32,0%.'
    vote = page[page.index('id="vote"'):page.index('id="weight"')]
    assert '<th scope="col">Escaños</th>' not in vote and 'Promedio' not in vote
    weight = page[page.index('id="weight"'):page.index('id="house"')]
    assert weight.count('>–<') >= 3 and 'ya no pesa en el promedio del 8 oct 2026' in weight  # before the line starts (26 sep)
    assert initial(call(api, '/es/sondeos/2026-09-24/sigma-dos/el-mundo')[2])['seats'] is None
    # inside the window but without a row: no claim about the window
    inside = html(call(api, '/es/sondeos/2026-10-01/gad3/abc')[2])
    assert 'no entra en la recta del promedio del 8 oct 2026' in inside and 'ventana' not in inside[inside.index('id="weight"'):inside.index('id="house"')]
    # a poll of weight 0 (an overlapping wave): never «fuera de la ventana»
    zero = html(call(api, '/es/sondeos/2026-10-03/sigma-dos/tracking')[2])
    assert 'no entra en el promedio: su peso es 0' in zero and 'se solapa con otro sondeo de la misma casa' in zero and 'ventana' not in zero[zero.index('id="weight"'):zero.index('id="house"')]


def test_sondeo_page_names_the_fieldwork_of_the_previous_delivery_and_its_overlap(api, fresh_app):
    """El pie de la tabla da el campo de la entrega anterior y avisa cuando comparte días de campo con este sondeo, como
    las oleadas de un tracking; sin cambio de escaños, un guion; sin cifra en la anterior, la columna vacía (revisión
    final 2026-11-09; la tarjeta ya no compara, Luis 2026-11-09)."""
    overlap = dict(DETAIL_POLLS[5], date='2026-10-02', start_date='2026-09-28', end_date='2026-10-02', seats={'PP': [150, 152]})
    write_detail_polls(fresh_app.fs, polls=DETAIL_POLLS[:5] + [overlap])
    page = html(call(api, '/es/sondeos/2026-10-05/sigma-dos')[2])
    vote = page[page.index('id="vote"'):page.index('id="weight"')]
    assert ('Anterior: <a href="/es/sondeos/2026-10-02/sigma-dos?mode=forecast">sondeo de Sigma Dos, campo 28 sept 2026 – '
            '2 oct 2026</a>, con días de campo en común.') in vote
    assert 'parte de las entrevistas pueden ser las mismas' in ' '.join(vote.split())
    assert '<td>150–152</td>' in vote and '▲ 4' not in vote and '<td><span class="dlt flat">–</span></td>' in vote  # 151 → 151
    assert '▲ 1,4' in vote  # 32,1 → 33,5
    assert ('<p class="muted pc-note">Flechas: frente al sondeo anterior de Sigma Dos (campo 28 sept 2026 – 2 oct 2026), con días '
            'de campo en común.</p>') in page
    assert_public_wording(page, 'sondeo con anterior solapada')

    # a previous delivery whose fieldwork ends before this one starts, and without a figure for the PP
    before = {key: value for key, value in DETAIL_POLLS[5].items() if key != 'PP'} | {
        'start_date': '2026-09-25', 'end_date': '2026-09-28'}
    write_detail_polls(fresh_app.fs, polls=DETAIL_POLLS[:5] + [before])
    page = html(call(api, '/es/sondeos/2026-10-05/sigma-dos')[2])
    vote = page[page.index('id="vote"'):page.index('id="weight"')]
    assert 'sondeo de Sigma Dos, campo 25 sept 2026 – 28 sept 2026</a>.' in vote and 'en común' not in page
    row = re.search(r'<tr>\s*<td title="[^"]*"><span class="pn">.*?</tr>', vote, re.S).group(0)
    cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)
    assert cells[2] == '' and cells[3] == '150–152' and '▲ 4' in cells[4]  # no vote figure before; the seats compare: 147 → 151


def test_sondeo_page_of_a_run_without_weights_nor_house_effects(api, fresh_app):
    """Un run sin las partes `weights` ni `house-effects` (anterior a ellas): la página sale sin la línea del peso del
    día; la página ya no usa el efecto de casa (Luis, 2026-11-09)."""
    other = '20261007-120000'
    write_bundle(fresh_app.fs, run_id=other, manifest=False)
    write_detail_polls(fresh_app.fs, run_id=other)
    for name in ('weights', 'house-effects'):
        fresh_app.fs.remove(os.path.join(bundle.PREFIX, bundle.path_part('es', other, name)))
    webapi.site().files.clear()
    for path in ('/es/sondeos/2026-10-05/sigma-dos', '/es/sondeos/2026-09-24/sigma-dos/el-mundo', '/es/sondeos/2026-10-01/gad3/abc'):
        status, _, body = call(api, path, query='run=' + other)
        page = html(body)
        assert status == 200, path
        weight = page[page.index('id="weight"'):page.index('id="house"')]
        assert 'En el promedio del' not in weight and 'ya no pesa' not in weight and 'no entra en' not in weight, path
        assert 'Efecto de casa' not in page, path


def test_sondeo_page_without_sample_nor_source(api, fresh_app):
    """Un sondeo sin muestra: ni «– entrevistas» en la entradilla (revisión final 2026-11-09); y su `url`, sea la que sea,
    no sale en la página: la ficha no tiene fuente (Luis, 2026-11-09)."""
    polls = [dict(DETAIL_POLLS[0], sample_size=None, url='javascript:alert(1)')] + DETAIL_POLLS[1:]
    write_detail_polls(fresh_app.fs, polls=polls)
    status, _, body = call(api, '/es/sondeos/2026-10-05/sigma-dos')
    page = html(body)
    assert status == 200 and 'entrevistas' not in page[page.index('id="poll-card"'):page.index('id="vote"')]
    assert 'Trabajo de campo 1 oct 2026 – 4 oct 2026 · ' + pages.mtype_label('cati') in page
    sheet = page[page.index('id="sheet"'):page.index('id="closing"')]
    assert 'javascript:' not in page and 'Fuente' not in sheet


def test_sondeo_page_of_a_run_without_polls_is_not_found(api, fresh_app):
    """Un run sin la parte `polls`: la página de cualquier sondeo es un 404 «Sondeo no encontrado.»."""
    other = '20261007-120000'
    write_bundle(fresh_app.fs, run_id=other, manifest=False)
    write_detail_polls(fresh_app.fs)
    fresh_app.fs.remove(os.path.join(bundle.PREFIX, bundle.path_part('es', other, 'polls')))
    webapi.site().files.clear()
    status, _, body = call(api, '/es/sondeos/2026-10-05/sigma-dos', query='run=' + other)
    assert status == 404 and 'Sondeo no encontrado.' in html(body)
    assert call(api, '/es/sondeos/2026-10-05/sigma-dos')[0] == 200  # the run with the part has the page


def test_sondeo_page_errors_and_pinned_run(api, fresh_app):
    write_detail_polls(fresh_app.fs)
    assert call(api, '/es/sondeos/2026-10-01/gad3')[0] == 404  # two sponsors that day
    status, _, body = call(api, '/es/sondeos/2020-01-01/nadie')
    assert status == 404 and 'Sondeo no encontrado.' in html(body)
    assert call(api, '/es/sondeos/abc/gad3')[0] == 400 and call(api, '/es-zz/sondeos/2026-10-01/gad3')[0] == 404
    status, _, body = call(api, '/es/sondeos/2026-10-01/gad3/abc', query='mode=nowcast&run=' + RUN)
    page = html(body)
    assert status == 200 and 'GAD3 para ABC' in page
    assert 'href="/es?mode=nowcast&amp;run=%s#tabla"' % RUN in page and 'href="/es?mode=nowcast&amp;run=%s#resultados"' % RUN in page
    assert 'href="/es?mode=nowcast&amp;run=%s#escanos"' % RUN in page  # the fixture run has districts
    assert '<link rel="canonical" href="https://demoscopio.es/es/sondeos/2026-10-01/gad3/abc">' in page
    assert initial(body)['state'] == {'scope': 'es', 'mode': 'nowcast', 'run': RUN, 'pinned': True}


def test_api_serves_the_seat_odds_part_of_a_mode(api):
    status, _, body = call(api, '/api/v1/forecast/es/forecast/seat-odds')
    payload = json.loads(body)
    assert status == 200 and (payload['schema'], payload['mode']) == ('seat-odds@1', 'forecast')
    assert payload['data'] == fixture_data('seat-odds')


def test_eleccion_detail_compares_the_results_with_the_election_before(events_site):
    """«Resultados por partido» lleva el cambio de voto y de escaños frente a la elección publicada justo antes
    (2019 para 2023, con las mismas siglas); la primera elección del ámbito no tiene esas columnas."""
    _, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    table = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    heads = [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col"[^>]*>(.*?)</th>', table)]
    assert heads == ['Partido', 'Votos', '% Voto', 'vs 2019', 'Escaños', 'vs 2019'] and 'frente al 10 nov 2019' in table
    # los votos de cada partido, la primera columna tras el nombre (Luis, 2026-12-03), y los de cada bloque
    first = re.search(r'<tbody>\s*<tr[^>]*>(.*?)</tr>', table, re.S).group(1)
    assert re.findall(r'<td[^>]*>(.*?)</td>', first, re.S)[1] == '8.160.837'
    blocks = re.search(r'<table id="blocks-result-table">(.*?)</table>', page, re.S).group(1)
    assert [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col"[^>]*>(.*?)</th>', blocks)][:3] == ['Bloque', 'Votos', '% Voto']
    assert 'href="/elecciones/es/generales/2019-11"' in page and 'class="bar"' not in table
    _, _, body = call(events_site, '/elecciones/es/generales/2019-11')
    assert 'vs 2015' not in html(body)  # the first election of the scope has nothing to compare with


def test_eleccion_detail_has_the_participation_boxes(events_site):
    """Las cajas de arriba (Luis, 2026-12-02: antes, la tarjeta «Participación») dan la participación, los votantes, la
    abstención, el censo y los votos en blanco y nulos de la parte `results`; la participación, los votantes y el
    censo, con su cambio frente a la elección anterior, que nombra «Cómo leerlo», y el censo sólo en su caja, no otra
    vez bajo los votantes (Luis, 2026-12-03). Las de los sondeos van encima del promedio."""
    _, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    assert 'id="participation"' not in page
    boxes = page[page.index('id="kpis"'):page.index('id="pcards"')]
    labels = re.findall(r'<div class="l">(.*?)</div>', boxes)
    assert labels == ['Participación', 'Votantes', 'Abstención', 'Censo', 'En blanco', 'Nulos']
    assert '66,59<small>%</small>' in boxes and '24.952.447' in boxes and '37.469.458' in boxes
    supports = dict(re.findall(r'<div class="l">(.*?)</div>.*?(?:<div class="s">(.*?)</div>)?</div>\s*(?=<div class="kpi">|</div>)', boxes, re.S))
    assert 'de 37.469.458 electores' not in boxes
    assert supports['Votantes'].endswith(' votantes') and supports['Censo'].endswith(' electores')
    assert '+0,00 puntos' in boxes and '0,81% de los votos válidos' in boxes
    assert '1,06% de los votantes' in boxes and '33,41% del censo' in boxes
    # las de los sondeos abren la sección del promedio, justo encima de él (Luis, 2026-12-02)
    polls = page[page.index('id="kpis-polls"'):page.index('id="series"')]
    assert page.index('<section class="event-section" id="promedio">') < page.index('id="kpis-polls"')
    assert re.findall(r'<div class="l">(.*?)</div>', polls) == [
        'Sondeos', 'Encuestadoras', 'Error medio', 'Error de bloques', 'Sesgo bloques']
    how = ' '.join(page[page.index('id="pcards"'):page.index('id="resultados"')].split())
    assert 'frente a la elección anterior del mismo ámbito, la del <a href="/elecciones/es/generales/2019-11">10 nov 2019</a>' in how


def test_participation_kpis_without_a_participation_or_an_election_before():
    assert pages.elecciones.participation_kpis(None) == []
    current = {'registered': 100, 'voters': 70, 'valid': 68, 'blank': 1, 'invalid': 2, 'abstentions': 30,
               'turnout': 70.0, 'blank_pct': 1.47, 'invalid_pct': 2.86}
    rows = pages.elecciones.participation_kpis(current, {'date': '2019-11-10', 'participation': None})
    assert rows[0]['value'] == '70,00' and rows[0]['support'] is None
    assert [row['label'] for row in rows] == ['Participación', 'Votantes', 'Abstención', 'Censo', 'En blanco', 'Nulos']
    assert rows[1]['support'] is None and rows[3]['support'] is None
    rows = pages.elecciones.participation_kpis(current, {'date': '2019-11-10', 'participation': dict(current, turnout=72.5, registered=90, voters=65)})
    assert rows[0]['support'] == '−2,50 puntos' and rows[1]['support'] == '+5 votantes' and rows[3]['support'] == '+10 electores'


def test_eleccion_detail_has_the_result_by_territory(events_site):
    """«Resultado por territorio» dibuja los escaños de cada circunscripción de la parte `districts`, por nombre y
    con la fila TOTAL del ámbito, y embebe lo que el navegador necesita para las otras vistas."""
    _, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    table = re.search(r'<table id="district-table" class="geo">(.*?)</table>', page, re.S).group(1)
    assert re.findall(r'data-key="([^"]+)"', table) == ['name', 'PP', 'PSOE', 'VOX', 'total']
    rows = [re.findall(r'<td>(.*?)</td>', row) for row in re.findall(r'<tr(?: class="total")?>(.*?)</tr>', table, re.S)[1:]]
    assert rows[0] == ['Madrid', '17', '10', '5', '37'] and rows[1] == ['Soria', '1', '1', '—', '2']
    assert rows[2][0] == 'TOTAL' and rows[2][-1] == '39'
    assert 'value="turnout"' in page and 'id="territory-level"' in page  # two communities: the CCAA level
    territory = initial(body)['territory']
    assert territory['districts']['parties'] == ['PP', 'PSOE', 'VOX'] and len(territory['districts']['regions']) == 2
    assert {row['name'] for row in territory['districts']['rows']} == {'PP', 'PSOE', 'VOX'}  # no `-` nor Cs
    assert territory['scenario']['rows'][1] == {'region_id': 28, 'seats': [17, 10, 5]}
    assert territory['participation']['turnout'] == 66.59


def test_eleccion_detail_without_districts_has_no_territory_card(events_site, monkeypatch):
    """Una elección de una sola circunscripción, o publicada antes de la parte, no tiene la tarjeta."""
    read = pages.elecciones.event_part
    monkeypatch.setattr(pages.elecciones, 'event_part',
                        lambda scope, date, name: None if name == 'districts' else read(scope, date, name))
    context = pages.eleccion_context(pages.parse_state({}, 'es'), '2023-07-23')
    assert context['territory'] is None and 'territory' not in context['initial']


def test_eleccion_detail_has_the_model_by_district(events_site):
    """«El modelo, provincia a provincia» compara a cada horizonte los escaños del modelo con los oficiales: las
    circunscripciones acertadas van ocultas tras su botón y la línea de arriba cuenta aciertos y escaños mal
    colocados."""
    _, _, body = call(events_site, '/elecciones/es/generales/2023-07')
    page = html(body)
    card = re.search(r'id="model-districts"(.*?)</section>', page, re.S).group(1)
    assert 'name="dhorizon" value="6"' in card and 'name="dhorizon" value="30"' in card
    six = re.search(r'data-horizon="6">(.*?)</table>', card, re.S).group(1)
    assert 'clavó el reparto de 1 de las 2 circunscripciones; en la otra dio a otro partido 1 de los 33 escaños' in ' '.join(six.split())
    assert '<td class="miss" title="PSOE: el modelo dio 9, salieron 10">9 → 10</td>' in six
    assert '<tr hidden>' in six and 'id="md-more-6"' in card
    thirty = re.search(r'data-horizon="30" hidden>(.*?)</table>', card, re.S).group(1)
    assert 'clavó el reparto de todas las circunscripciones' in ' '.join(thirty.split())
    _, _, body = call(events_site, '/elecciones/es/generales/2019-11')
    assert 'id="model-districts"' not in html(body)  # without the backtest


def test_model_district_tables_count_the_misplaced_seats():
    part = {'horizons': [6], 'rows': [
        {'horizon': 6, 'region': 1, 'region_name': 'Álava', 'party': 'PP', 'official_seats': 1, 'model_seats': 2},
        {'horizon': 6, 'region': 1, 'region_name': 'Álava', 'party': 'EHB', 'official_seats': 1, 'model_seats': 0},
        {'horizon': 6, 'region': 2, 'region_name': 'Albacete', 'party': 'PP', 'official_seats': 2, 'model_seats': 2},
        {'horizon': 6, 'region': 2, 'region_name': 'Albacete', 'party': 'VOX', 'official_seats': 0, 'model_seats': 1},
        {'horizon': 6, 'region': 2, 'region_name': 'Albacete', 'party': 'PSOE', 'official_seats': 2, 'model_seats': 1},
        {'horizon': 6, 'region': 2, 'region_name': 'Albacete', 'party': 'SALF', 'official_seats': 0, 'model_seats': 0},
    ]}
    table, = pages.elecciones.model_district_tables(part)
    assert table['parties'] == ['PP', 'PSOE', 'EHB', 'VOX']  # by official then model seats; SALF has none
    assert [row['name'] for row in table['rows']] == ['Álava', 'Albacete']  # accents folded
    assert [row['misses'] for row in table['rows']] == [1, 1] and table['misplaced'] == 2 and table['exact'] == 0
    assert table['rows'][0]['cells'][2] == {'model': 0, 'official': 1, 'miss': True}
    assert table['rows'][1]['cells'][2] == {'model': 0, 'official': 0, 'miss': False}  # EHB not in Albacete
    assert pages.elecciones.model_district_tables(part, [30]) == []
    assert pages.elecciones.model_district_tables(None) == []


def test_inherit_previous_follows_the_source_map_of_the_election():
    """FA compara con SUMAR (agg de FA en el `smap` del 29-N) y PP con PP + UPN; un partido que se presenta en la
    elección no se suma a otro (Cs en 2023, absorbido por PP en el `smap`); la fila del resto no hereda."""
    previous = {'date': '2023-07-23', 'pct': {'PP': 33.05, 'SUMAR': 12.31, 'UPN': 0.15, 'Cs': 1.0, '-': 2.0},
                'seats': {'PP': 137, 'SUMAR': 31, 'UPN': 1, 'Cs': 0, '-': 0}, 'participation': None}
    params = {'smap': {'FA': [{'type': 'agg', 'names': ['SUMAR', 'FV']}], 'PP': {'type': 'agg', 'names': ['UPN', 'Cs']},
                       'AA': {'type': 'sub', 'names': ['FA'], 'regions': ['4']}},
              'parties': {'event': ['PP', 'PSOE', 'FA', 'AA']}}
    out = pages.elecciones.inherit_previous(previous, params, ['PP', 'FA', 'Cs', '-'])
    assert out['inherited'] == {'FA': ['SUMAR'], 'PP': ['PP', 'UPN']}
    assert (out['pct']['FA'], out['seats']['FA']) == (12.31, 31) and (out['pct']['PP'], out['seats']['PP']) == (33.2, 138)
    assert out['pct']['Cs'] == 1.0 and out['pct']['-'] == 2.0 and out['date'] == '2023-07-23'
    rows = pages.elecciones.with_changes([{'party': 'FA', 'pct': 6.7, 'seats': 13}, {'party': '-', 'pct': 1.0, 'seats': 0},
                                          {'party': 'SALF', 'pct': 1.6, 'seats': 0}], out)
    assert rows[0]['seats_change'] == -18 and round(rows[0]['pct_change'], 2) == -5.61 and rows[0]['prev_from'] == ['SUMAR']
    assert [rows[1]['pct_change'], rows[2]['pct_change'], rows[2]['prev_from']] == [None, None, None]
    assert pages.elecciones.inherit_previous(None, params) is None


def test_previous_label_names_the_month_when_both_elections_share_the_year():
    assert pages.elecciones.previous_label({'date': '2023-07-23'}, '2026-11-29') == 'vs 2023'
    assert pages.elecciones.previous_label({'date': '2019-04-28'}, '2019-11-10') == 'vs abr 2019'
    assert pages.elecciones.previous_label(None, '2019-11-10') is None


def test_eleccion_detail_names_the_rest_otros_without_a_change(events_site, fresh_app):
    """La fila del resto de candidaturas se llama «Otros» y lleva guion en las dos columnas de cambio, como un
    partido nuevo."""
    from tests.test_pages_event_images import write_results
    write_results(fresh_app.fs, '2023-07-23', [{'party': 'PP', 'pct': 33.1, 'seats': 137},
                                               {'party': 'XX', 'pct': 2.0, 'seats': 0},
                                               {'party': '-', 'pct': 1.0, 'seats': 0}])
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    table = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    rows = re.findall(r'<tr(?: hidden)?>(.*?)</tr>', table, re.S)[1:]
    cells = [re.findall(r'<td[^>]*>(.*?)</td>', row, re.S) for row in rows]
    other = [row for row in cells if 'Otros' in row[0]][0]
    assert 'Resto de candidaturas' in table and '>-<' not in table
    assert other[3] == other[5] == '<span class="dlt flat">–</span>'
    new = [row for row in cells if 'XX' in row[0]][0]
    assert new[3] == new[5] == '<span class="dlt flat">–</span>' and 'nuevo' not in table


def test_eleccion_detail_blocks_table_has_the_changes_and_the_parties_of_each_block(events_site):
    """«Resultados por bloque» lleva las columnas de «Resultados por partido» (cambio frente a la anterior, con sus
    partidos reagrupados en los bloques de esta) y, en la cabecera, los partidos de cada bloque, como Promedios."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    table = re.search(r'<table id="blocks-result-table">(.*?)</table>', page, re.S).group(1)
    heads = [re.sub(r'<.*?>', '', th) for th in re.findall(r'<th scope="col"[^>]*>(.*?)</th>', table)]
    assert heads == ['Bloque', 'Votos', '% Voto', 'vs 2019', 'Escaños', 'vs 2019']
    caption = re.search(r'<caption class="bm-caption">(.*?)</caption>', table, re.S).group(1)
    # the parties of the fixture that stood, in the order of the results table; Otros is not named
    assert [re.sub(r'<.*?>', '', span) for span in re.findall(r'<span>(.*?)</span>', caption)] == [
        'Izquierda: PSOE', 'Derecha: PP + VOX + Cs']
    assert table.count('class="dlt') == 6


def test_with_block_changes_and_block_composition():
    rows = [{'name': 'Derecha', 'pct': 50.8, 'seats': 186}, {'name': 'Izquierda', 'pct': 37.1, 'seats': 129},
            {'name': 'Otros', 'pct': 12.1, 'seats': 35}]
    previous = {'blocks': {'Derecha': {'pct': 45.1, 'seats': 171}, 'Izquierda': {'pct': 44.0, 'seats': 152},
                           'Otros': {'pct': None, 'seats': None}}}
    out = pages.elecciones.with_block_changes(rows, previous)
    assert [(r['pct_change'], r['seats_change']) for r in out] == [(5.7, 15), (-6.9, -23), (None, None)]
    assert [r['pct_change'] for r in pages.elecciones.with_block_changes(rows, None)] == [None] * 3
    results = [{'party': 'PP', 'pct': 33.0}, {'party': 'PSOE', 'pct': 28.9}, {'party': 'FA', 'pct': 6.7},
               {'party': 'UP', 'pct': 0.3}, {'party': 'SUMAR', 'pct': None}, {'party': 'ERC', 'pct': 3.0}]
    blocks_of = {'PP': 'Derecha', 'PSOE': 'Izquierda', 'FA': 'Izquierda', 'UP': 'Izquierda', 'SUMAR': 'Izquierda',
                 'ERC': 'Otros'}
    assert pages.elecciones.block_composition(results, blocks_of) == {'Izquierda': 'PSOE + FA + UP', 'Derecha': 'PP'}


def test_horizon_tables_carry_the_three_seat_probabilities_of_the_horizon_run(events_site):
    """Cada partido de «Lo que dijo el modelo» lleva P(escaño), P(primero) y P(mayoría), las de la ejecución del
    horizonte cuando la hay, como los escaños; la página las escribe como Promedios y un backtest anterior va con
    guion."""
    model = {'horizons': [6],
             'shares': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 33.05, 'model': 32.41}],
             'seats': [{'horizon': 6, 'party': 'PP', 'main': True, 'official': 137, 'model': 140, 'model_h': 142,
                        'p_seats': 1.0, 'p_first': 0.8, 'p_majority': 0.01, 'p_first_h': 0.85, 'p_majority_h': 0.02,
                        'p_seats_h': 1.0, 'seats_valid': True}],
             'blocks': []}
    [table] = pages.horizon_tables(model)
    assert {key: table['rows'][0][key] for key in ('p_seats', 'p_first', 'p_majority')} == {
        'p_seats': 1.0, 'p_first': 0.85, 'p_majority': 0.02}
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    six = re.search(r'<table id="model-table-6">(.*?)</table>', page, re.S).group(1)
    row = re.search(r'<td>PP</td>(.*?)</tr>', six, re.S).group(1)
    assert row.count('<td class="na">—</td>') == 2  # the fixture backtest predates the two columns


# --- La parte de arriba de la página de una elección, como Promedios (Luis, 2026-12-02) ---

def test_eleccion_detail_has_the_event_bar_with_its_sections(events_site):
    """La barra de la elección, como la de Promedios: el nombre, la fecha y la cámara, y el índice de las secciones que
    la página dibuja (sin la línea del run: una elección pasada no tiene); cada entrada lleva a su sección."""
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    bar = page[page.index('id="event-bar"'):page.index('<main')]
    assert '<h2>Elecciones generales<small>23 jul 2023 · Congreso, 350 escaños</small></h2>' in bar
    assert 'class="run"' not in bar and 'Actualizado' not in bar
    links = re.findall(r'<a href="#([\w-]+)">([^<]*)</a>', bar)
    assert [label for _, label in links] == ['Resultados', 'Territorio', 'Promedio', 'Modelo', 'Encuestadoras', 'Tabla']
    for anchor, _ in links:
        assert '<section class="event-section" id="{}">'.format(anchor) in page


def test_election_bar_lists_only_the_sections_rendered():
    bar = pages.elecciones.election_bar('es', '2023-07-23', None, ['resultados', 'encuestadoras', 'tabla'], [])
    assert [section['href'] for section in bar['sections']] == ['#resultados', '#encuestadoras', '#tabla']
    assert bar['chamber'] is None and bar['run_at'] is None and bar['days_text'] is None


def test_summary_kpis_give_the_errors_with_two_decimals_and_the_lean_of_the_margin():
    event = {'n_polls': 370, 'n_pollsters': 28, 'summary': {'error_avg': 1.284, 'error_blocks': -0.49, 'error_blocks_abs': 2.74}}
    rows = pages.elecciones.summary_kpis(event, ['Derecha', 'Izquierda'])
    assert [(row['label'], row['value']) for row in rows] == [
        ('Sondeos', '370'), ('Encuestadoras', '28'), ('Error medio', '1,28'), ('Error de bloques', '2,74'),
        ('Sesgo bloques', '-0,49')]
    assert rows[-1]['support'] == 'más margen a Izquierda del que hubo'
    rows = pages.elecciones.summary_kpis(dict(event, summary={'error_blocks': -1.0}), [])
    assert rows[2]['value'] == rows[3]['value'] == '–'  # un meta sin error_blocks_abs no lo saca del sesgo
    rows = pages.elecciones.summary_kpis(dict(event, summary={'error_blocks': None}), [])
    assert rows[2]['value'] == rows[4]['value'] == '–' and rows[4]['support'] is None


def test_election_cards_follow_the_results_table():
    rows = [{'party': 'PP', 'fullname': 'Partido Popular', 'color': '#1d84ce', 'pct': 33.06, 'seats': 137, 'shown': True,
             'pct_change': 12.2, 'seats_change': 48, 'prev_from': None},
            {'party': 'FA', 'fullname': 'Frente Amplio', 'color': '#f03c00', 'pct': 6.74, 'seats': 13, 'shown': True,
             'pct_change': -5.6, 'seats_change': -18, 'prev_from': ['SUMAR']},
            {'party': 'PACMA', 'fullname': 'PACMA', 'color': '#999999', 'pct': 0.3, 'seats': 0, 'shown': False,
             'pct_change': None, 'seats_change': None, 'prev_from': None},
            {'party': '-', 'fullname': '-', 'color': '#999999', 'pct': 1.0, 'seats': 0, 'shown': True,
             'pct_change': None, 'seats_change': None, 'prev_from': None}]
    cards = pages.elecciones.election_cards(rows)
    assert [(card['rank'], card['name'], card['delta_seats'], card['prev_from']) for card in cards] == [
        (1, 'PP', 48, None), (2, 'FA', -18, ['SUMAR'])]


def test_eleccion_detail_draws_a_card_per_party_with_its_result_and_trend(events_site):
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    strip = page[page.index('id="pcards"'):page.index('id="resultados"')]
    names = re.findall(r'<article class="pc" style="--c: [^"]*" data-name="([^"]*)">', strip)
    table = re.search(r'<table id="results-table">(.*?)</table>', page, re.S).group(1)
    shown = [name for name in re.findall(r'<tr>\s*<td[^>]*><span class="pn"><span class="dot"[^>]*></span>([^<]*)</span>', table)
             if name != 'Otros']
    assert names and names == shown
    assert strip.count('<svg class="spark"') == len(names) and 'Último año' in strip
    assert 'title="Flechas: frente al resultado' in strip


def test_eleccion_detail_with_a_provisional_scrutiny_does_not_compare_its_participation(events_site, monkeypatch):
    """Con el escrutinio provisional (`scrutiny` en los parámetros de la elección, Luis 2026-12-02: el del 29-N no trae
    el voto exterior y su censo es el de residentes, como da Interior la participación), las cajas no comparan la
    participación ni el censo con la elección anterior, que es definitiva y sí lo incluye, y una línea lo dice."""
    real = pages.elecciones.event_params
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    boxes = page[page.index('id="kpis"'):page.index('id="pcards"')]
    assert '+0,00 puntos' in boxes and 'Escrutinio provisional' not in page
    monkeypatch.setattr(pages.elecciones, 'event_params',
                        lambda scope, date: dict(real(scope, date), scrutiny='provisional'))
    page = html(call(events_site, '/elecciones/es/generales/2023-07')[2])
    boxes = page[page.index('id="kpis"'):page.index('id="pcards"')]
    assert 'puntos' not in boxes and ' votantes</div>' not in boxes.replace('% de los votantes', '') and 'electores' not in boxes
    assert '66,59<small>%</small>' in boxes
    assert 'Escrutinio provisional: sin el voto de los residentes en el extranjero (CERA)' in ' '.join(page.split())
