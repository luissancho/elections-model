"""Opciones de ECharts de la diana (`web/dist/js/charts/bullseye.js`) y de las barras divergentes
(`charts/diverging.js`), comprobadas con `node` (se salta sin él). Los módulos de gráficos leen `window.echarts` al
cargarse, así que el arnés carga el ECharts empaquetado antes (sin `window`, para que zrender se sepa en node) y
después define `window` e importa el módulo."""
import json
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DIST = os.path.join(ROOT, 'web', 'dist')
ECHARTS = os.path.join(DIST, 'vendor', 'echarts-5.6.0.min.js')
BULLSEYE_JS = pathlib.Path(DIST, 'js', 'charts', 'bullseye.js').as_uri()
DIVERGING_JS = pathlib.Path(DIST, 'js', 'charts', 'diverging.js').as_uri()
HEMICYCLE_JS = pathlib.Path(DIST, 'js', 'charts', 'hemicycle.js').as_uri()
SERIES_JS = pathlib.Path(DIST, 'js', 'charts', 'series.js').as_uri()
BASE_JS = pathlib.Path(DIST, 'js', 'charts', 'base.js').as_uri()
RIDGE_JS = pathlib.Path(DIST, 'js', 'charts', 'ridge.js').as_uri()
PATH_JS = pathlib.Path(DIST, 'js', 'charts', 'path.js').as_uri()
WEIGHTS_JS = pathlib.Path(DIST, 'js', 'charts', 'weights.js').as_uri()
STACKED_JS = pathlib.Path(DIST, 'js', 'charts', 'stacked.js').as_uri()
CENSUS_JS = pathlib.Path(DIST, 'js', 'charts', 'census.js').as_uri()
SCATTER_JS = pathlib.Path(DIST, 'js', 'charts', 'scatter.js').as_uri()
SLOPE_JS = pathlib.Path(DIST, 'js', 'charts', 'slope.js').as_uri()
GROUPED_JS = pathlib.Path(DIST, 'js', 'charts', 'grouped.js').as_uri()
SERIES_WIRE_JS = pathlib.Path(DIST, 'js', 'pages', 'series-wire.js').as_uri()
MATRIX_JS = pathlib.Path(DIST, 'js', 'charts', 'matrix.js').as_uri()
RANKING_JS = pathlib.Path(DIST, 'js', 'charts', 'ranking.js').as_uri()
DISTANCE_JS = pathlib.Path(DIST, 'js', 'charts', 'distance.js').as_uri()
WEEKS_JS = pathlib.Path(DIST, 'js', 'charts', 'weeks.js').as_uri()
CHANCE_JS = pathlib.Path(DIST, 'js', 'charts', 'chance.js').as_uri()
CATALOG_JS = pathlib.Path(DIST, 'js', 'catalog.js').as_uri()
ERRORS_JS = pathlib.Path(DIST, 'js', 'charts', 'errors.js').as_uri()
DUMBBELL_JS = pathlib.Path(DIST, 'js', 'charts', 'dumbbell.js').as_uri()
FORMAT_JS = pathlib.Path(DIST, 'js', 'format.js').as_uri()
BULLSEYE_WIRE_JS = pathlib.Path(DIST, 'js', 'pages', 'bullseye-wire.js').as_uri()

pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='node no disponible')

ROWS = [
    {'event': '2023-23J', 'scope': 'es', 'event_date': '2023-07-23', 'days': 7, 'Derecha': 0.7, 'Izquierda': -0.7},
    {'event': '2019-10N', 'scope': 'es', 'event_date': '2019-11-10', 'days': 5, 'Derecha': -2.1, 'Izquierda': 1.4},
    {'event': '2023-28M', 'scope': 'es-md', 'event_date': '2023-05-28', 'days': 4, 'Derecha': 0.8, 'Izquierda': None},
    {'event': '2021-4M', 'scope': 'es-md', 'event_date': '2021-05-04', 'days': 3, 'Derecha': 6.5, 'Izquierda': -4.2},
]


def run_js(expr, rows=ROWS):
    """Evalúa `expr` con `b` (diana), `d` (divergentes), `h` (hemiciclo), `s` (series), `base` (tema), `sw` (el
    cableado compartido del promedio), `c` (el catálogo), los gráficos del estudio CERA (`ce` censo, `sc`
    dispersión, `sl` pendientes, `g` barras agrupadas), los del estudio del CIS (`mx` matriz, `rk`
    ranking, `ds` distancia), los del estudio del rebaño (`wk` semanas, `ch` azar), el del voto oculto (`er`
    errores), el de Andorra (`db` mancuernas) y `rows` definidos y devuelve su JSON (las funciones de la opción se
    pierden en la serialización, como en `JSON.stringify`)."""
    script = (
        'import {{createRequire}} from "node:module"; '
        'const echarts = createRequire(import.meta.url)({}); globalThis.window = {{echarts}}; '
        'const b = await import("{}"); const d = await import("{}"); const h = await import("{}"); '
        'const s = await import("{}"); const base = await import("{}"); const r = await import("{}"); '
        'const p = await import("{}"); const w = await import("{}"); const st = await import("{}"); '
        'const sw = await import("{}"); const c = await import("{}"); '
        'const ce = await import("{}"); const sc = await import("{}"); const sl = await import("{}"); '
        'const g = await import("{}"); const mx = await import("{}"); '
        'const rk = await import("{}"); const ds = await import("{}"); const wk = await import("{}"); '
        'const ch = await import("{}"); const er = await import("{}"); '
        'const db = await import("{}"); const bw = await import("{}"); '
        'const rows = {}; '
        'console.log(JSON.stringify({})); process.exit(0);'
    ).format(json.dumps(ECHARTS), BULLSEYE_JS, DIVERGING_JS, HEMICYCLE_JS, SERIES_JS, BASE_JS, RIDGE_JS, PATH_JS,
             WEIGHTS_JS, STACKED_JS, SERIES_WIRE_JS, CATALOG_JS, CENSUS_JS, SCATTER_JS, SLOPE_JS, GROUPED_JS,
             MATRIX_JS, RANKING_JS, DISTANCE_JS, WEEKS_JS, CHANCE_JS, ERRORS_JS, DUMBBELL_JS, BULLSEYE_WIRE_JS,
             json.dumps(rows), expr)
    out = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def scatter(option):
    """Series de puntos y sus gemelas de etiquetas (silenciosas), en orden."""
    series = [s for s in option['series'] if s['type'] == 'scatter']
    return [s for s in series if not s.get('silent')], [s for s in series if s.get('silent')]


def test_bullseye_names_the_axes_at_the_edges_and_draws_small_points():
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], color: "#1d4f86"})')
    assert option['xAxis']['name'] == 'Derecha' and option['yAxis']['name'] == 'Izquierda'
    assert option['xAxis']['nameLocation'] == 'middle' and option['yAxis']['nameLocation'] == 'middle'
    # los ejes en los bordes (no sobre el cero) y la cruz del cero como series de línea, tras los tres anillos
    assert option['xAxis']['axisLine']['onZero'] is False and option['yAxis']['axisLine']['onZero'] is False
    assert option['xAxis']['axisLabel'] == {'color': '#5a5f72', 'fontSize': 10.5, 'showMinLabel': False, 'showMaxLabel': False}
    lines = [s for s in option['series'] if s['type'] == 'line']
    assert len(lines) == 5 and lines[3]['data'] == [[-11, 0], [11, 0]] and lines[4]['data'] == [[0, -11], [0, 11]]
    points, labels = scatter(option)
    assert len(points) == 1 and points[0]['symbolSize'] == 8 and points[0]['z'] == 10 and points[0]['color'] == '#1d4f86'
    assert points[0]['label'] == {'show': False} and 'tooltip' not in points[0]
    # la fila sin error en un bloque no se dibuja
    assert [p['row']['event'] for p in points[0]['data']] == ['2023-23J', '2019-10N', '2021-4M']
    # las etiquetas van en una gemela invisible y silenciosa, sin tooltip: sólo los puntos lo abren
    assert len(labels) == 1 and labels[0]['itemStyle'] == {'opacity': 0} and labels[0]['tooltip'] == {'show': False}
    assert labels[0]['label']['show'] is True and labels[0]['label']['position'] == 'right' and labels[0]['labelLayout'] == {'hideOverlap': True}
    assert labels[0]['symbolSize'] == 8 and labels[0]['z'] == 10 and [p['row']['event'] for p in labels[0]['data']] == ['2023-23J', '2019-10N', '2021-4M']
    assert option['xAxis']['min'] == -11 and option['yAxis']['max'] == 11 and 'legend' not in option


def test_bullseye_draws_the_groups_on_top_over_the_others():
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], '
                    'groupOf: (row) => (row.scope === "es" ? "Generales" : "Autonómicas"), '
                    'colors: {Generales: "#1d4f86", "Autonómicas": "#c0672e"}, legend: true, '
                    'onTop: (group) => group === "Generales", alphaOf: (row) => (row.scope === "es" ? 1 : 0.5)})')
    points, labels = scatter(option)
    assert [s['name'] for s in points] == ['Generales', 'Autonómicas'] and [s['name'] for s in labels] == ['Generales', 'Autonómicas']
    assert [s['z'] for s in points] == [12, 10] and [s['z'] for s in labels] == [12, 10]
    assert points[0]['symbolSize'] == 8 and points[1]['color'] == '#c0672e' and labels[1]['color'] == '#c0672e'
    assert option['legend']['data'] == ['Generales', 'Autonómicas'] and option['grid']['bottom'] == 52
    # un punto atenuado: la opacidad en el punto y el color de la etiqueta en la gemela, nunca al revés (la gemela
    # debe seguir invisible)
    assert points[1]['data'][0]['itemStyle'] == {'opacity': 0.5} and 'label' not in points[1]['data'][0]
    assert labels[1]['data'][0]['label'] == {'color': 'rgba(26, 28, 34, 0.5)'} and 'itemStyle' not in labels[1]['data'][0]
    assert points[0]['data'][0]['itemStyle'] == {'opacity': 1} and labels[0]['data'][0]['label'] == {'color': 'rgba(26, 28, 34, 1)'}
    # sin `onTop`, todos los grupos al mismo nivel; sin `alphaOf`, los datos van sin estilos
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], groupOf: (row) => row.scope})')
    assert [s['z'] for s in option['series'] if s['type'] == 'scatter'] == [10, 10, 10, 10]
    points, labels = scatter(option)
    assert all(set(item) == {'value', 'row'} for series in points + labels for item in series['data'])


def test_diverging_grows_each_side_from_zero_as_magnitudes():
    rows = [{'name': 'GAD3', 'Derecha': 0.68, 'Izquierda': -0.68}, {'name': 'Sigma Dos', 'Derecha': None, 'Izquierda': 2.4},
            {'name': 'CIS', 'Derecha': -4.5, 'Izquierda': 3.9}]
    option = run_js('d.divergingOption(rows, {left: {key: "Izquierda", name: "Izquierda", color: "#c0392b"}, '
                    'right: {key: "Derecha", name: "Derecha", color: "#2c6fbb"}})', rows=rows)
    left, right = option['series']
    assert left['name'] == 'Izquierda' and right['name'] == 'Derecha' and left['stack'] == right['stack']
    assert left['data'] == [-0.68, -2.4, -3.9] and right['data'] == [0.68, None, 4.5]  # sin signo, cada lado al suyo
    assert left['color'] == '#c0392b' and right['color'] == '#2c6fbb'
    assert left['label']['position'] == 'left' and right['label']['position'] == 'right'
    assert left['markLine']['data'] == [{'xAxis': 0}]  # la línea del cero
    assert option['xAxis']['min'] == -option['xAxis']['max'] and option['xAxis']['max'] == pytest.approx(5.2)
    assert option['xAxis']['axisLabel']['showMinLabel'] is False
    assert option['yAxis']['data'] == ['GAD3', 'Sigma Dos', 'CIS'] and option['yAxis']['inverse'] is True
    assert option['yAxis']['axisLine']['onZero'] is False  # los nombres en el borde, no sobre el cero
    assert option['legend']['data'] == ['Izquierda', 'Derecha']
    # sin color, el azul neutro de las barras
    option = run_js('d.divergingOption(rows, {left: {key: "Izquierda", name: "I"}, right: {key: "Derecha", name: "D"}})', rows=rows)
    assert option['series'][0]['color'] == '#3a6ea5'


def test_hemicycle_puts_the_labels_inside_and_marks_the_majority():
    option = run_js('h.hemicycleOption({PP: 140, PSOE: 107, VOX: 63, ERC: 9, BNG: 2}, {colors: {PP: "#1d84ce"}, nSeats: 350, majority: 176, width: 600, height: 330})')
    pies = [s for s in option['series'] if s['type'] == 'pie']
    assert len(pies) == 2 and pies[0]['startAngle'] == 180 and pies[0]['endAngle'] == 0
    # R = max(40, min(600 / 2 - 10, 330 - 36)) = 290; centro en [width / 2, height - 12]
    assert pies[0]['center'] == [300, 318] and pies[0]['radius'] == [150.8, 290]
    assert pies[1]['center'] == [300, 318] and pies[1]['radius'] == [145, 300]
    labels = {row['name']: row['label']['show'] for row in pies[0]['data']}
    assert labels == {'PP': True, 'PSOE': True, 'VOX': True, 'ERC': False, 'BNG': False}
    assert pies[0]['label']['position'] == 'inside' and pies[0]['labelLine']['show'] is False
    assert pies[0]['label']['rich']['seats']['fontSize'] == 24 and 'Outfit' in pies[0]['label']['rich']['seats']['fontFamily']
    assert pies[1]['silent'] is True and [round(d['value'], 2) for d in pies[1]['data']] == [175.65, 0.7, 173.65]
    texts = [g for g in option['graphic'] if g['type'] == 'text']
    # dos líneas bajo el total (Luis, 2026-10-20): «ESCAÑOS» y «MAYORÍA ABSOLUTA: 176», con 18 px entre ellas
    # («un poquito más de aire» que los 14 de una línea) y la pila subida otro tanto
    assert [g['style']['text'] for g in texts] == ['176', '350', 'ESCAÑOS', 'MAYORÍA ABSOLUTA: 176']
    assert [g['y'] for g in texts[1:]] == [318 - 48, 318 - 32, 318 - 14] and all(g['x'] == 300 for g in texts)
    assert [g for g in option['graphic'] if g['type'] == 'rect'][0]['shape'] == {'x': 284, 'y': 4, 'width': 32, 'height': 16, 'r': 8}
    assert pies[0]['data'][0]['itemStyle']['color'] == '#1d84ce' and pies[0]['data'][3]['itemStyle']['color'] == '#9e9e9e'
    assert option['tooltip']['borderRadius'] == 10


def test_hemicycle_writes_the_seat_delta_under_the_seats():
    """Con `deltas`, cada sector lleva su diferencia frente a la última elección bajo los escaños (flecha y magnitud, en
    el blanco de la etiqueta) y el tooltip la repite con el año; sin ella, la etiqueta de siempre."""
    data = run_js('h.hemicycleData({PP: 140, PSOE: 107}, {nSeats: 350, deltas: {PP: -25}})')
    assert [(d['name'], d['value'], d['delta']) for d in data] == [('PP', 140, -25), ('PSOE', 107, None)]
    assert run_js('h.hemicycleLabel({name: "PP", value: 140, data: {delta: -25}})') == '{name|PP}\n{seats|140}\n{delta|▼ 25}'
    assert run_js('h.hemicycleLabel({name: "PSOE", value: 107, data: {delta: null}})') == '{name|PSOE}\n{seats|107}'
    assert run_js('h.hemicycleLabel({name: "VOX", value: 33, data: {}})') == '{name|VOX}\n{seats|33}'
    option = run_js('h.hemicycleOption({PP: 140, PSOE: 107}, {nSeats: 350, majority: 176, width: 600, height: 330, deltas: {PP: -25}, year: 2023})')
    pie = [s for s in option['series'] if s['type'] == 'pie'][0]
    # un poco de aire sobre la flecha, bajo la cifra de escaños (Luis, 2026-10-17)
    assert pie['label']['rich']['delta'] == {'fontFamily': pie['label']['rich']['seats']['fontFamily'], 'fontWeight': 700, 'fontSize': 12, 'color': '#fff',
                                             'align': 'center', 'padding': [3, 0, 0, 0]}
    assert pie['data'][0]['delta'] == -25 and 'formatter' not in pie['label']  # la función no sobrevive al JSON


def test_hemicycle_labels_the_arcs_with_a_range_and_fills_the_chamber_with_others():
    """La tarjeta de un sondeo: los arcos se rotulan con la horquilla de la casa y un arco gris «Otros» completa la
    cámara (los escaños de los partidos sin cifra propia y el redondeo de las horquillas; revisión final 2026-11-09)."""
    assert run_js('h.hemicycleLabel({name: "PP", value: 137, data: {text: "136–138", delta: null}})') == '{name|PP}\n{seats|136–138}'
    assert run_js('h.hemicycleLabel({name: "PP", value: 137, data: {text: null}})') == '{name|PP}\n{seats|137}'
    data = run_js('h.hemicycleData({PP: 137, PSOE: 100}, {nSeats: 350, labels: {PP: "136–138"}})')
    assert [item['text'] for item in data] == ['136–138', None]
    option = run_js('h.hemicycleOption({PP: 137, PSOE: 100}, {nSeats: 350, majority: 176, width: 600, height: 330, '
                    'labels: {PP: "136–138", PSOE: "99–101"}, rest: 113})')
    items = option['series'][0]['data']
    assert [(item['name'], item['value']) for item in items] == [('PP', 137), ('PSOE', 100), ('Otros', 113)]
    # named «Otros» in the arc when it is big enough (113 of 350), in a dark ink
    assert items[2]['itemStyle']['color'] == '#d8dbe3' and items[2]['rest'] is True
    assert items[2]['label'] == {'show': True, 'formatter': '{other|Otros}'}
    assert option['series'][0]['label']['rich']['other']['color'] == '#5a5f72'
    small = run_js('h.hemicycleOption({PP: 340}, {nSeats: 350, width: 600, height: 330, rest: 10})')
    assert small['series'][0]['data'][-1]['label']['show'] is False  # 10 of 350: too small for a name
    assert any(g.get('style', {}).get('text') == '350' for g in option['graphic'])
    # the tooltip of the grey arc says what it holds; a party arc keeps its own; the majority ring still adds up to
    # the chamber with the rest
    probe = run_js('(() => { const o = h.hemicycleOption({PP: 137, PSOE: 100}, {nSeats: 350, majority: 176, width: 600, '
                   'height: 330, rest: 113}); const items = o.series[0].data; '
                   'return {rest: o.tooltip.formatter({name: items[2].name, value: items[2].value, data: items[2]}), '
                   'party: o.tooltip.formatter({name: "PP", value: 137, data: items[0]}), '
                   'ring: o.series[1].data.reduce((sum, d) => sum + d.value, 0), '
                   'pie: items.reduce((sum, d) => sum + d.value, 0)}; })()')
    assert probe['rest'] == 'Otros: 113 escaños (partidos sin cifra propia en esta tabla y redondeo de las horquillas)'
    assert probe['party'].startswith('PP: 137 escaños (39,1') and 'Otros' not in probe['party']
    assert probe['ring'] == pytest.approx(350) and probe['pie'] == 350
    plain = run_js('h.hemicycleOption({PP: 137, PSOE: 100}, {nSeats: 350, majority: 176, width: 600, height: 330})')
    assert len(plain['series'][0]['data']) == 2 and 'text' in plain['series'][0]['data'][0] and plain['series'][0]['data'][0]['text'] is None


def test_hemicycle_shrinks_the_ranges_with_the_radius():
    """Los rótulos de horquilla («115–123») encogen con el radio para caber en su arco en un móvil (revisión final
    2026-11-09); sin horquillas, o con radio de sobra, los escaños siguen a 24 px."""
    sizes = run_js(
        '[[324, 178, true], [120, 80, true], [600, 330, true], [324, 178, false]].map(([width, height, ranged]) => '
        'h.hemicycleOption({PP: 130, PSOE: 119}, {nSeats: 350, majority: 176, width, height, '
        'labels: ranged ? {PP: "124–137", PSOE: "115–123"} : null}).series[0].label.rich.seats.fontSize)')
    # a phone (radius 142), a tiny box (the floor), the desktop (radius 290) and a phone without ranges
    assert sizes == [17, 13, 24, 24]


def test_stacked_bar_labels_each_segment_with_its_seats_and_delta():
    option = run_js('st.stackedOption([{name: "PP", seats: 140}, {name: "PSOE", seats: 107}, {name: "BNG", seats: 2}], {total: 350, majority: 176, deltas: {PP: -25, PSOE: 0}})')
    bars = [s for s in option['series'] if s['type'] == 'bar']
    # el nombre y los escaños en negrita y la flecha en peso normal (Luis, 2026-10-17); sin delta, sólo los escaños
    assert [s['label']['formatter'] for s in bars] == ['{seats|PP 140} {delta|▼ 25}', '{seats|PSOE 107} {delta|–}', '{seats|BNG 2}']
    assert all(s['label']['rich'] == {'seats': {'fontWeight': 700, 'color': '#fff'}, 'delta': {'fontWeight': 400, 'color': '#fff'}} for s in bars)
    assert [s['label']['show'] for s in bars] == [True, True, False] and option['xAxis']['max'] == 350
    assert [s['type'] for s in option['series']] == ['bar', 'bar', 'bar', 'line']
    plain = run_js('st.stackedOption([{name: "PP", seats: 140}], {total: 350})')
    assert plain['series'][0]['label']['formatter'] == '{seats|PP 140}' and len(plain['series']) == 1


def test_stacked_bar_draws_the_muted_segments_in_grey_with_muted_labels():
    """La barra de la calculadora de mayorías: lo que no se marca va en gris, con la etiqueta en el gris del texto."""
    option = run_js('st.stackedOption([{name: "PP", seats: 140}, {name: "PSOE", seats: 107}], '
                    '{total: 350, colors: {PP: "#1d84ce", PSOE: "#ef1c27"}, muted: ["PSOE"]})')
    pp, psoe = [s for s in option['series'] if s['type'] == 'bar']
    assert pp['color'] == '#1d84ce' and pp['label']['color'] == '#fff'
    assert psoe['color'] == '#d3d7df' and psoe['label']['color'] == '#5a5f72'
    assert psoe['label']['rich'] == {'seats': {'fontWeight': 700, 'color': '#5a5f72'}, 'delta': {'fontWeight': 400, 'color': '#5a5f72'}}


def test_hemicycle_shortens_the_centre_text_when_small():
    option = run_js('h.hemicycleOption({PP: 140, PSOE: 107}, {nSeats: 350, majority: 176, width: 358, height: 197})')
    assert [g['style']['text'] for g in option['graphic'] if g['type'] == 'text'] == ['176', '350', 'ESCAÑOS']


def test_hemicycle_without_majority_has_no_mark():
    option = run_js('h.hemicycleOption({A: 10, B: 5}, {nSeats: 15, width: 400, height: 220})')
    assert len([s for s in option['series'] if s['type'] == 'pie']) == 1
    assert [g['style']['text'] for g in option['graphic'] if g['type'] == 'text'] == ['15', 'ESCAÑOS']
    assert [g for g in option['graphic'] if g['type'] == 'rect'] == []


SERIES_ARGS = ("{series: {dates: ['2026-10-01', '2026-10-02'], parties: ['PP'], mean: {PP: [30, 31]}, lo: {PP: [29, 30]}, "
               "hi: {PP: [31, 32]}}, polls: {parties: ['PP'], polls: []}, projection: null, parties: ['PP'], selected: null, "
               "colors: {PP: '#1d84ce'}, asOf: '2026-10-02', when: '2026-10-02', window: 'all', legend: %s}")


def test_series_hidden_legend_keeps_the_component_and_the_theme():
    option = run_js('s.seriesOption(%s)' % (SERIES_ARGS % "'hidden'"))
    assert option['legend'] == {'show': False, 'selectedMode': True, 'type': 'scroll', 'top': 0, 'data': ['PP'], 'selected': {'PP': True}}
    assert option['grid']['top'] == 24 and option['yAxis']['axisLabel']['color'] == '#5a5f72'
    assert option['yAxis']['splitLine']['lineStyle']['color'] == 'rgba(0,0,0,.08)' and option['tooltip']['borderRadius'] == 10
    shown = run_js('s.seriesOption(%s)' % (SERIES_ARGS % 'true'))
    assert shown['legend']['show'] is True and shown['grid']['top'] == 40
    theme = run_js('base.THEME')
    assert theme['fontFamily'].startswith("'DM Sans'") and theme['headFamily'].startswith("'Outfit'") and theme['mutedColor'] == '#5a5f72'


RESULT_ARGS = SERIES_ARGS.replace("legend: %s", "legend: 'hidden', asOfLabel: 'A 6 días', result: {date: '2026-10-08', values: {PP: 31.5}}")


def test_series_result_draws_a_diamond_at_the_election_and_extends_the_axis():
    option = run_js('s.seriesOption(%s)' % RESULT_ARGS)
    election = run_js('s.dayTime("2026-10-08")')
    diamonds = [s for s in option['series'] if s['type'] == 'scatter' and s.get('symbol') == 'diamond']
    assert [(s['name'], s['data'], s['symbolSize'], s['z']) for s in diamonds] == [('PP', [[election, 31.5]], 12, 5)]
    assert diamonds[0]['itemStyle'] == {'borderColor': '#fff', 'borderWidth': 1.5, 'opacity': 0.8}  # explicit, kept on blur
    marks = option['series'][-1]['markLine']['data']
    assert [m['label']['formatter'] for m in marks] == ['A 6 días', 'Elección'] and marks[1]['xAxis'] == election
    # «Estimación» reads to the left of its line and «Elección» to the right: no overlap on a short horizon (2026-10-26)
    assert [m['label']['align'] for m in marks] == ['right', 'left'] and option['grid']['right'] >= 72
    assert option['dataZoom'][0]['endValue'] == election
    plain = run_js('s.seriesOption(%s)' % (SERIES_ARGS % "'hidden'"))
    assert not [s for s in plain['series'] if s.get('symbol') == 'diamond']
    assert [m['label']['formatter'] for m in plain['series'][-1]['markLine']['data']] == ['Estimación']
    assert run_js('s.axisDatesOf({dates: ["2026-10-01", "2026-10-02"]}, null, {date: "2026-10-08", values: {}})') == ['2026-10-01', '2026-10-02', '2026-10-08']
    assert run_js('s.axisDatesOf({dates: ["2026-10-01", "2026-10-02"]}, null, {date: "2026-10-02", values: {}})') == ['2026-10-01', '2026-10-02']


def test_series_window_of_three_months_keeps_the_result_in_view():
    option = run_js('s.seriesOption(%s)' % RESULT_ARGS.replace("window: 'all'", "window: '3m', anchor: '2026-10-08'"))
    assert option['dataZoom'][0]['endValue'] == run_js('s.dayTime("2026-10-08")')


def test_series_axis_follows_the_window_and_the_parties_shown():
    """El eje vertical no arranca en cero: se ajusta a los datos de la ventana y de los partidos visibles (Luis,
    2026-10-19), con marcas de 5 en 5 puntos sobre múltiplos de 5 (Luis, 2026-10-28): `min` y `max` son funciones
    del tramo visible (se pierden en el JSON) que resuelve `axisBounds`."""
    option = run_js('s.seriesOption(%s)' % (SERIES_ARGS % "'hidden'"))
    assert option['yAxis']['interval'] == 5 and 'scale' not in option['yAxis']
    assert option['dataZoom'][0]['filterMode'] == 'filter'  # la ventana recorta los datos y el eje se recalcula
    assert run_js('[s.axisBounds({min: 27.3, max: 33.1}), s.axisBounds({min: 30, max: 33}), s.axisBounds({min: 25, max: 35}), '
                  's.axisBounds({min: 31, max: 31}), s.axisBounds({min: 30, max: 30}), s.axisBounds({min: Infinity, max: -Infinity})]') == \
        [[25, 35], [30, 35], [25, 35], [30, 35], [30, 35], [None, None]]
    assert run_js('[s.axisPctLabel(32), s.axisPctLabel(32.2), s.axisPctLabel(0), s.axisPctLabel(32.000000001)]') == ['32%', '32,2%', '0%', '32%']


PROBE_DATA = """{
    series: {dates: ['2026-10-01', '2026-10-02', '2026-10-03'], parties: ['PP', 'PSOE'], mean: {PP: [30, 31, 31], PSOE: [26, 26, 27]},
             lo: {PP: [29, 30, 30], PSOE: [25, 25, 26]}, hi: {PP: [31, 32, 32], PSOE: [27, 27, 28]}},
    polls: {parties: ['PP', 'PSOE'], polls: [{date: '2026-10-02', pollster: 'A', PP: 30.5, PSOE: 26.5}]},
    projection: {dates: ['2026-10-03', '2026-10-04', '2026-10-05'], groups: {parties: {mean: {PP: [31, 31, 31], PSOE: [27, 27, 27]},
                lo: {PP: [29, 28, 27], PSOE: [25, 24, 23]}, hi: {PP: [33, 34, 35], PSOE: [29, 30, 31]}}}},
    parties: ['PP', 'PSOE'], selected: null, colors: {PP: '#1d84ce', PSOE: '#ef1c27'}, asOf: '2026-10-03', when: '2026-10-05',
    window: 'all', legend: 'hidden', layers: 'ambos', result: {date: '2026-10-05', values: {PSOE: 27.5}},
  }"""

AXIS_PROBE = """(() => {
  const data = %s;
  const axisOf = (layers, selected = null) => {
    const chart = echarts.init(null, null, {renderer: 'svg', ssr: true, width: 600, height: 300});
    chart.setOption(s.seriesOption({...data, layers, selected}));
    const axis = chart.getModel().getComponent('yAxis').axis;
    return {extent: axis.scale.getExtent(), ticks: axis.scale.getTicks().map((t) => t.value)};
  };
  return {ambos: axisOf('ambos'), sondeos: axisOf('sondeos'), promedio: axisOf('promedio'),
          pp: [axisOf('ambos', ['PP']), axisOf('sondeos', ['PP']), axisOf('promedio', ['PP'])]};
})()""" % PROBE_DATA


def test_series_axis_ticks_every_five_points_with_the_same_span_in_every_layer():
    """Luis, 2026-10-28: marcas de 5 en 5 y la misma escala con Sondeos, Promedio o Ambos. En el motor real, el eje
    abarca los mismos valores (sondeos, promedio, proyección y rango) en los tres modos y sigue a la leyenda: sólo
    el PP, de 27 a 35, da 25–35 en los tres."""
    probe = run_js(AXIS_PROBE)
    assert probe['ambos'] == {'extent': [20, 35], 'ticks': [20, 25, 30, 35]}
    assert probe['sondeos'] == probe['ambos'] and probe['promedio'] == probe['ambos']
    assert probe['pp'] == [{'extent': [25, 35], 'ticks': [25, 30, 35]}] * 3

LAYER_ARGS = (SERIES_ARGS % "'hidden', projection: {dates: ['2026-10-02', '2026-10-03'], groups: {parties: {mean: {PP: [31, 31.5]}, "
              "lo: {PP: [30, 30]}, hi: {PP: [32, 33]}}}}, result: {date: '2026-10-08', values: {PP: 31.5}}, layers: %s")
LAYER_ARGS = LAYER_ARGS.replace("polls: {parties: ['PP'], polls: []}", "polls: {parties: ['PP'], polls: [{date: '2026-10-01', pollster: 'Casa A', PP: 30.5}]}")


def series_roles(option):
    """Papel de cada serie de la opción del promedio, deducido de su forma: `mean`, `poll`, `projection`, `range`,
    `result` y `marks`, sin repetir y ordenados (las bandas ya no se dibujan, 2026-10-26)."""
    roles = set()
    for entry in option['series']:
        if entry['name'] == 'marks':
            roles.add('marks')
        elif entry['type'] == 'scatter':
            roles.add('result' if entry.get('symbol') == 'diamond' else 'poll')
        elif entry['type'] == 'custom':
            roles.add('range')  # the bar of the 95 % range at the election (2026-10-26)
        elif entry.get('silent') and entry['type'] == 'line':
            roles.add('extent')  # the invisible series that keeps the axis span of the hidden layer (2026-10-28)
        elif entry.get('lineStyle', {}).get('type') == 'dashed':
            roles.add('projection')
        else:
            roles.add('mean')
    return sorted(roles)


def extent_series(option):
    """Las series invisibles que guardan el tramo de la capa oculta: líneas silenciosas que no son la de las marcas."""
    return [entry for entry in option['series'] if entry.get('silent') and entry['type'] == 'line' and entry['name'] != 'marks']


def test_series_layers_draw_the_polls_the_average_or_both():
    """«Sondeos / Promedio / Ambos» (Luis, 2026-10-23): la capa elegida decide qué se dibuja. Sólo sondeos: los
    puntos, el resultado y las marcas, sin líneas, barras ni proyección; sólo promedio: sin puntos; ambas (por
    defecto): todo. El tooltip sigue a las series que quedan, y la imagen respeta la capa. La capa oculta deja una
    serie invisible por partido con sus valores (`extent`), para que el eje no cambie de escala (2026-10-28)."""
    everything = ['marks', 'mean', 'poll', 'projection', 'range', 'result']
    assert series_roles(run_js('s.seriesOption(%s)' % (LAYER_ARGS % "'ambos'"))) == everything
    assert series_roles(run_js('s.seriesOption(%s)' % (SERIES_ARGS % "'hidden'"))) == ['marks', 'mean', 'poll']
    polls_only = run_js('s.seriesOption(%s)' % (LAYER_ARGS % "'sondeos'"))
    assert series_roles(polls_only) == ['extent', 'marks', 'poll', 'result']
    assert [len(entry['data']) for entry in polls_only['series'] if entry['type'] == 'scatter'] == [1, 1]
    # the hidden average: the mean, the projection and the range of the election, in a silent line without symbols
    extent = extent_series(polls_only)
    assert [(e['name'], e['symbol'], e['lineStyle'], [v for _, v in e['data']]) for e in extent] == [('PP', 'none', {'opacity': 0}, [30, 31, 31, 31.5, 30, 33])]
    assert polls_only['series'].index(extent[0]) > max(i for i, e in enumerate(polls_only['series']) if e['type'] == 'scatter')
    average_only = run_js('s.seriesOption(%s)' % (LAYER_ARGS % "'promedio'"))
    assert series_roles(average_only) == ['extent', 'marks', 'mean', 'projection', 'range', 'result']
    assert [[v for _, v in e['data']] for e in extent_series(average_only)] == [[30.5]]
    # the first series is now the poll points: its tooltip is the box of the poll, not a day of the average
    box = run_js("(() => { const o = s.seriesOption(%s); return o.tooltip.formatter({seriesIndex: 0, seriesName: 'PP', "
                 "dataIndex: 0, data: o.series[0].data[0]}); })()" % (LAYER_ARGS % "'sondeos'"))
    assert '<strong>Casa A</strong>' in box and 'PP 30,5' in box
    image = run_js('s.seriesImageOption(%s)' % (LAYER_ARGS % "'sondeos'"))
    assert series_roles(image) == ['extent', 'marks', 'poll', 'result'] and image['legend']['data'] == ['PP']


def test_series_draws_the_election_range_as_a_bar_instead_of_the_bands():
    """Luis, 2026-10-26: fuera la banda del promedio y la franja de la proyección; en Elección, una barra por partido
    con el rango del 95 % del último día de la proyección y el punto del voto central, al frente al pasar."""
    option = run_js('s.seriesOption(%s)' % (LAYER_ARGS % "'ambos'"))
    assert not [s for s in option['series'] if s.get('lineStyle', {}).get('opacity') == 0]  # no bands at all
    bars = [s for s in option['series'] if s['type'] == 'custom']
    last = run_js('s.dayTime("2026-10-03")')
    assert [(s['name'], s['data'], s['z'], s['color']) for s in bars] == [('PP', [[last, 30, 33, 31.5]], 6, '#1d84ce')]
    assert bars[0]['encode'] == {'x': 0, 'y': [1, 2, 3]}
    # the bar is drawn after the lines, so it sits over them; hidden with the polls-only layer and without projection
    lines = [i for i, s in enumerate(option['series']) if s['type'] == 'line' and s['name'] == 'PP']
    assert option['series'].index(bars[0]) > max(lines)
    assert not [s for s in run_js('s.seriesOption(%s)' % (LAYER_ARGS % "'sondeos'"))['series'] if s['type'] == 'custom']
    assert not [s for s in run_js('s.seriesOption(%s)' % (SERIES_ARGS % "'hidden'"))['series'] if s['type'] == 'custom']
    # the tooltip of the bar: «Elección» and the figure with its range at the election day
    box = run_js("(() => { const o = s.seriesOption(%s); const i = o.series.findIndex((x) => x.type === 'custom'); "
                 "return o.tooltip.formatter({seriesIndex: i, seriesName: 'PP', dataIndex: 0, data: o.series[i].data[0]}); })()" % (LAYER_ARGS % "'ambos'"))
    assert box.startswith('Elección<br>') and box.endswith('PP: 31,5% (30,0–33,0) · 3 oct 2026')
    # the history keeps its value and date, without the interval of the average
    line = run_js("(() => { const o = s.seriesOption(%s); return o.tooltip.formatter({seriesIndex: 0, seriesName: 'PP', dataIndex: 0}); })()" % (SERIES_ARGS % "'hidden'"))
    assert line.endswith('PP: 30,0% · 1 oct 2026') and '(' not in line
    # a party whose projection ends in null gets no bar and breaks nothing
    missing = LAYER_ARGS.replace("hi: {PP: [32, 33]}", "hi: {PP: [32, null]}")
    assert not [s for s in run_js('s.seriesOption(%s)' % (missing % "'ambos'"))['series'] if s['type'] == 'custom']


def test_series_range_bar_renders_a_rounded_line_and_a_white_point():
    shape = run_js("(() => { const o = s.seriesOption(%s); const bar = o.series.find((x) => x.type === 'custom'); "
                   "const api = {value: (k) => [1, 30, 33, 31.5][k], coord: ([x, y]) => [x === 1 ? 100 : 0, y === 0 ? 0 : 400 - y * 10]}; "
                   "const g = bar.renderItem({}, api); return {type: g.type, focus: g.focus, blurScope: g.blurScope, kinds: g.children.map((c) => c.type), silent: g.children.map((c) => Boolean(c.silent)), "
                   "line: g.children[0].shape, lineStyle: g.children[0].style, emphasis: g.children[0].emphasis, blur: g.children[0].blur, "
                   "point: g.children[1].shape, pointStyle: g.children[1].style}; })()" % (LAYER_ARGS % "'ambos'"))
    # ECharts reads `focus`/`blurScope` of a custom series from the root element of `renderItem`, not from the series
    assert shape['type'] == 'group' and shape['kinds'] == ['line', 'circle']
    assert (shape['focus'], shape['blurScope']) == ('series', 'coordinateSystem')
    assert shape['silent'] == [True, False]  # only the point reacts to the pointer (Luis, 2026-10-26)
    assert shape['line'] == {'x1': 100, 'y1': 100, 'x2': 100, 'y2': 70}  # lo 30 → 100, hi 33 → 70
    assert shape['lineStyle'] == {'stroke': '#1d84ce', 'lineWidth': 4, 'lineCap': 'round', 'opacity': 0.45}
    assert shape['emphasis'] == {'style': {'opacity': 1}} and shape['blur'] == {'style': {'opacity': 0.15}}
    assert shape['point'] == {'cx': 100, 'cy': 85, 'r': 4} and shape['pointStyle'] == {'fill': '#fff', 'stroke': '#1d84ce', 'lineWidth': 2}


HOVER_PROBE = """(() => {
  const option = s.seriesOption({
    series: {dates: ['2026-10-01', '2026-10-02', '2026-10-03'], parties: ['PP', 'PSOE'], mean: {PP: [30, 31, 31], PSOE: [26, 26, 27]},
             lo: {PP: [29, 30, 30], PSOE: [25, 25, 26]}, hi: {PP: [31, 32, 32], PSOE: [27, 27, 28]}},
    polls: {parties: ['PP', 'PSOE'], polls: [{date: '2026-10-02', pollster: 'A', PP: 30.5, PSOE: 26.5}]},
    projection: {dates: ['2026-10-03', '2026-10-04', '2026-10-05'], groups: {parties: {mean: {PP: [31, 31, 31], PSOE: [27, 27, 27]},
                lo: {PP: [29, 28, 27], PSOE: [25, 24, 23]}, hi: {PP: [33, 34, 35], PSOE: [29, 30, 31]}}}},
    parties: ['PP', 'PSOE'], selected: null, colors: {PP: '#1d84ce', PSOE: '#ef1c27'}, asOf: '2026-10-03', when: '2026-10-05',
    window: 'all', legend: 'hidden', layers: 'ambos', result: {date: '2026-10-05', values: {PSOE: 27.5}},
  });
  const chart = echarts.init(null, null, {renderer: 'svg', ssr: true, width: 600, height: 300});
  // state changes apply on the next frame of the engine, animated: no animation, and a frame is forced by hand
  chart.setOption({...option, stateAnimation: {duration: 0}});
  const frame = () => chart.getZr().animation.trigger('frame');
  const all = chart.getZr().storage.getDisplayList(true);
  const bars = all.filter((el) => el.style && el.style.lineWidth === 4 && el.style.lineCap === 'round');
  const pp = bars.find((el) => el.style.stroke === '#1d84ce'), psoe = bars.find((el) => el.style.stroke === '#ef1c27');
  const snap = () => ({
    pp: pp.style.opacity, psoe: psoe.style.opacity, states: [pp.currentStates, psoe.currentStates],
    lines: all.filter((el) => el.type === 'ec-polyline').map((l) => l.style.opacity),
    marks: all.filter((el) => el.type === 'ec-line').map((l) => l.style.opacity),
    points: all.filter((el) => el.type !== 'ec-polyline' && el.style && el.style.fill === '#ef1c27').map((p) => p.style.opacity),
  });
  // the pointer goes through zrender's hit testing (`handler.dispatch('mousemove')`), which is what `silent` governs
  const moveTo = (x, y) => { chart.getZr().handler.dispatch('mousemove', {zrX: x, zrY: y}); frame(); };
  const ppPoint = pp.parent.childrenRef()[1];
  const before = snap();
  moveTo(pp.shape.x1, pp.shape.y1 - 15);  // on the bar, away from its point: silent
  const overLine = snap();
  moveTo(ppPoint.shape.cx, ppPoint.shape.cy);  // on the point: the whole bar reacts
  const hovered = snap();
  moveTo(5, 5);  // away from everything
  const after = snap();
  return {before, overLine, hovered, after};
})()"""


def test_series_hovering_a_range_bar_dims_only_the_other_bars():
    """Luis, 2026-10-26: al pasar por el punto de un partido su barra viene al frente y se ve completa. Comprobado en el
    motor real: la barra pasa a opacidad 1, las demás barras bajan a 0,15 y el resto del gráfico (líneas, sondeos) no
    se atenúa; al salir, todo vuelve."""
    probe = run_js(HOVER_PROBE)
    assert probe['before']['pp'] == 0.45 and probe['before']['psoe'] == 0.45 and probe['before']['states'] == [[], []]
    assert probe['overLine'] == probe['before']  # the bar itself is silent: only its central point activates it
    assert probe['hovered']['pp'] == 1 and probe['hovered']['psoe'] == 0.15
    assert probe['hovered']['states'] == [['emphasis'], ['blur']]
    # the lines, the mark lines and the poll points of the other party keep their opacity: only the bars react
    assert probe['hovered']['lines'] == probe['before']['lines'] and all(o == 1 for o in probe['hovered']['lines'])
    assert probe['hovered']['marks'] == probe['before']['marks'] and probe['hovered']['points'] == probe['before']['points']
    assert len(probe['before']['marks']) == 2 and len(probe['before']['points']) >= 1
    assert probe['after'] == probe['before']


def test_series_views_carry_the_result_of_each_view():
    initial = {'series': {'dates': ['2026-10-01'], 'parties': ['PP', 'VOX', 'PSOE'], 'mean': {'PP': [30], 'VOX': [10], 'PSOE': [28]},
                          'lo': {'PP': [29], 'VOX': [9], 'PSOE': [27]}, 'hi': {'PP': [31], 'VOX': [11], 'PSOE': [29]}},
               'polls': {'parties': ['PP', 'VOX', 'PSOE'], 'polls': []}, 'projection': None,
               'result': {'date': '2026-10-08', 'values': {'PP': 31, 'PSOE': 27.5}},
               'catalog': {'parties': [{'name': n, 'color': '#000000', 'fullname': n, 'block': None} for n in ('PP', 'VOX', 'PSOE')],
                           'bmaps': {'main': ['PP', 'PSOE'], 'blocks': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}}}}
    views = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(initial), json.dumps(initial)))
    assert views['partidos']['result'] == initial['result'] and views['partidos']['defaults'] == ['PP', 'PSOE']
    assert views['bloques']['result'] == {'date': '2026-10-08', 'values': {'Derecha': 31, 'Izquierda': 27.5}}
    assert views['bloques']['parties'] == ['Derecha', 'Izquierda'] and views['bloques']['projection'] is None
    assert run_js('sw.seriesViews(%s, new c.Catalog({}))' % json.dumps({**initial, 'result': None}))['partidos']['result'] is None
    # the colour of a block is the one the page already uses for it (`block_colors`), else that of its first party
    painted = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps({**initial, 'block_colors': {'Derecha': '#112233'}}), json.dumps(initial)))
    assert painted['bloques']['colors'] == {'Derecha': '#112233', 'Izquierda': '#000000'}
    # the block view carries the published block projection, so the range bars of the blocks come from it
    with_projection = {**initial, 'projection': {'dates': ['2026-10-01', '2026-10-02'], 'groups': {
        'parties': {'mean': {'PP': [30, 30]}, 'lo': {'PP': [28, 27]}, 'hi': {'PP': [32, 33]}},
        'blocks': {'mean': {'Derecha': [40, 40]}, 'lo': {'Derecha': [37, 36]}, 'hi': {'Derecha': [43, 44]}}}}}
    bloques = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog)).bloques' % (json.dumps(with_projection), json.dumps(initial)))
    assert bloques['projection']['groups']['parties']['lo'] == {'Derecha': [37, 36]}


def test_series_views_of_blocks_carry_their_members_and_the_breakdown():
    """La vista Bloques lleva el mapa de bloques (la línea de la composición) y el desglose del tooltip: las medias de
    los partidos y sus colores; la vista Partidos no lleva ninguno."""
    initial = {'series': {'dates': ['2026-10-01'], 'parties': ['PP', 'VOX', 'PSOE'], 'mean': {'PP': [30], 'VOX': [10], 'PSOE': [28]},
                          'lo': {'PP': [29], 'VOX': [9], 'PSOE': [27]}, 'hi': {'PP': [31], 'VOX': [11], 'PSOE': [29]}},
               'polls': {'parties': ['PP', 'VOX', 'PSOE'], 'polls': []}, 'projection': None,
               'catalog': {'parties': [{'name': 'PP', 'color': '#0000ff', 'fullname': 'PP', 'block': None},
                                       {'name': 'VOX', 'color': '#00ff00', 'fullname': 'VOX', 'block': None},
                                       {'name': 'PSOE', 'color': '#ff0000', 'fullname': 'PSOE', 'block': None}],
                           'bmaps': {'blocks': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE'], 'Otros': []}}}}
    views = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(initial), json.dumps(initial)))
    assert views['bloques']['members'] == {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE'], 'Otros': []}
    # Luis, 2026-11-09: la vista Bloques sale con Izquierda y Derecha encendidos y Otros apagado; sin Otros, todos
    assert views['bloques']['defaults'] == ['Derecha', 'Izquierda']
    assert run_js('sw.chosenNames(sw.seriesViews(%s, new c.Catalog(%s.catalog)).bloques, {Otros: false})'
                  % (json.dumps(initial), json.dumps(initial))) is None
    bare = {**initial, 'catalog': {**initial['catalog'], 'bmaps': {'blocks': {'Derecha': ['PP', 'VOX'], 'Izquierda': ['PSOE']}}}}
    assert run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog)).bloques' % (json.dumps(bare), json.dumps(bare)))['defaults'] is None
    assert views['bloques']['breakdown'] == {'members': views['bloques']['members'], 'values': initial['series']['mean'],
                                             'colors': {'PP': '#0000ff', 'VOX': '#00ff00', 'PSOE': '#ff0000'}}
    assert views['partidos'].get('members') is None and views['partidos'].get('breakdown') is None


BREAKDOWN_ARGS = ("{series: {dates: ['2026-10-01', '2026-10-02'], parties: ['Derecha', 'Otros'], "
                  "mean: {Derecha: [40, 41], Otros: [12, 12]}, lo: {}, hi: {}}, polls: {parties: [], polls: []}, "
                  "projection: null, parties: ['Derecha', 'Otros'], selected: null, colors: {}, asOf: '2026-10-02', "
                  "when: '2026-10-02', window: 'all', legend: 'hidden', layers: 'promedio', breakdown: {members: "
                  "{Derecha: ['PP', 'VOX'], Otros: ['PNV']}, values: {PP: [30, 31.04], VOX: [10, 9.96], PNV: [2, 2]}, "
                  "colors: {PP: '#0000ff', VOX: '#00ff00', PNV: '#00aa00'}}}")


def test_series_tooltip_of_a_block_breaks_it_down_into_its_parties():
    """Al pasar por un día de la línea de un bloque, el tooltip da el bloque y debajo cada partido con su media de ese
    día, de mayor a menor; en Otros, lo que no suman sus partidos va como «Resto»."""
    tip = ("(() => { const o = s.seriesOption(%s); const i = o.series.findIndex((x) => x.name === '%s'); "
           "return o.tooltip.formatter({seriesIndex: i, seriesName: '%s', dataIndex: 1}); })()")
    lines = run_js(tip % (BREAKDOWN_ARGS, 'Derecha', 'Derecha')).split('<br>')
    assert lines[0].endswith('Derecha: 41,0% · 2 oct 2026')
    assert lines[1].endswith('PP 31,0') and '#0000ff' in lines[1]
    assert lines[2].endswith('VOX 10,0') and len(lines) == 3
    rest = run_js(tip % (BREAKDOWN_ARGS, 'Otros', 'Otros')).split('<br>')
    assert rest[1].endswith('PNV 2,0') and rest[2].endswith('Resto 10,0') and len(rest) == 3
    # a fitted block line can differ from the sum of its parties: that is not a missing party, no «Resto» outside Otros
    fitted = BREAKDOWN_ARGS.replace('mean: {Derecha: [40, 41]', 'mean: {Derecha: [40, 42.5]')
    lines = run_js(tip % (fitted, 'Derecha', 'Derecha')).split('<br>')
    assert len(lines) == 3 and not any('Resto' in line for line in lines)
    # without a breakdown the box is the line of the day alone
    plain = run_js(tip % (BREAKDOWN_ARGS.replace("breakdown: {", "nobreakdown: {"), 'Derecha', 'Derecha'))
    assert '<br>' not in plain


def test_series_draws_the_entries_as_dashed_marks_at_the_foot():
    """Cada entrada de un partido es una línea discontinua más de la serie de marcas, con su rótulo al pie para no
    pisar los de «Estimación» y «Elección»."""
    args = BREAKDOWN_ARGS.replace("breakdown: {", "marks: [{date: '2026-10-01', label: 'Entra SALF'}], breakdown: {")
    option = run_js('s.seriesOption(%s)' % args)
    marks = next(x for x in option['series'] if x['name'] == 'marks')['markLine']['data']
    entry = next(m for m in marks if m['label']['formatter'] == 'Entra SALF')
    # dentro del gráfico, en vertical junto a su línea: ni sobre las fechas del eje ni encima de otra entrada cercana
    assert entry['label']['position'] == 'insideEndTop' and len(marks) == 2      # «Estimación» y la entrada
    plain = run_js('s.seriesOption(%s)' % BREAKDOWN_ARGS)
    assert len(next(x for x in plain['series'] if x['name'] == 'marks')['markLine']['data']) == 1


def test_series_views_mark_the_entries_only_in_the_blocks_view():
    """La vista Bloques lleva las entradas de `first_polls` ordenadas por fecha; la de Partidos, ninguna."""
    initial = {'series': {'dates': ['2026-10-01'], 'parties': ['PP', 'PSOE'], 'mean': {'PP': [30], 'PSOE': [28]},
                          'lo': {}, 'hi': {}, 'first_polls': {'SALF': '2024-06-06', 'UP': '2023-12-15'}},
               'polls': {'parties': [], 'polls': []}, 'projection': None,
               'catalog': {'parties': [{'name': n, 'color': '#000000', 'fullname': n, 'block': None} for n in ('PP', 'PSOE')],
                           'bmaps': {'blocks': {'Derecha': ['PP'], 'Izquierda': ['PSOE']}}}}
    views = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(initial), json.dumps(initial)))
    assert views['bloques']['marks'] == [{'date': '2023-12-15', 'label': 'Entra UP'},
                                         {'date': '2024-06-06', 'label': 'Entra SALF'}]
    assert views['partidos']['marks'] == []
    bare = {**initial, 'series': {k: v for k, v in initial['series'].items() if k != 'first_polls'}}
    assert run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(bare), json.dumps(initial)))['bloques']['marks'] == []


def test_series_views_carry_the_key_dates_in_both_views():
    """Las fechas clave de la elección van en las dos vistas; las entradas de partidos, sólo en Bloques, detrás."""
    initial = {'series': {'dates': ['2026-10-01'], 'parties': ['PP', 'PSOE'], 'mean': {'PP': [30], 'PSOE': [28]},
                          'lo': {}, 'hi': {}, 'first_polls': {'SALF': '2024-06-06'}},
               'polls': {'parties': [], 'polls': []}, 'projection': None,
               'key_dates': [{'date': '2026-10-05', 'label': 'Convocatoria', 'kind': 'call'},
                             {'date': '2026-11-13', 'label': 'Campaña', 'kind': 'campaign'}],
               'catalog': {'parties': [{'name': n, 'color': '#000000', 'fullname': n, 'block': None} for n in ('PP', 'PSOE')],
                           'bmaps': {'blocks': {'Derecha': ['PP'], 'Izquierda': ['PSOE']}}}}
    views = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(initial), json.dumps(initial)))
    # a key date keeps its `kind`, which tells it from the entry of a party: a narrow chart takes the key dates off
    # with a long window (`seriesOption`), never the entries
    assert views['partidos']['marks'] == initial['key_dates']
    assert views['bloques']['marks'] == initial['key_dates'] + [{'date': '2024-06-06', 'label': 'Entra SALF'}]
    debate = {'date': '2026-11-20', 'label': 'Debate', 'kind': 'key'}
    three = dict(initial, key_dates=initial['key_dates'] + [debate])
    views = run_js('sw.seriesViews(%s, new c.Catalog(%s.catalog))' % (json.dumps(three), json.dumps(three)))
    assert [mark['kind'] for mark in views['partidos']['marks']] == ['call', 'campaign', 'key']


def test_series_marks_keep_their_shape_through_the_shared_builders():
    """`alongMark` y `marksSeries` dan lo mismo que `seriesOption` dibujaba: la etiqueta a lo largo de la línea."""
    mark = run_js("s.alongMark({date: '2026-10-05', label: 'Convocatoria'})")
    assert mark['label'] == {'formatter': 'Convocatoria', 'position': 'insideEndTop', 'color': '#555'}
    assert mark['xAxis'] == run_js("s.dayTime('2026-10-05')")
    # the label above the plot, on one side of its line
    above = run_js("s.markAt(s.dayTime('2026-10-05'), 'Convocatoria', 'left')")
    assert above == {'xAxis': run_js("s.dayTime('2026-10-05')"),
                     'label': {'formatter': 'Convocatoria', 'position': 'end', 'align': 'left', 'color': '#555'}}
    series = run_js("s.marksSeries([s.alongMark({date: '2026-10-05', label: 'Convocatoria'})])")
    assert series['name'] == 'marks' and series['data'] == [] and series['silent'] is True
    assert series['markLine']['lineStyle'] == {'type': 'dashed', 'color': '#555'} and len(series['markLine']['data']) == 1
    # the option of the average builds its marks with them: the entry of a party, as before
    args = BREAKDOWN_ARGS.replace("breakdown: {", "marks: [{date: '2026-10-01', label: 'Entra SALF'}], breakdown: {")
    drawn = next(x for x in run_js('s.seriesOption(%s)' % args)['series'] if x['name'] == 'marks')
    assert drawn['markLine']['data'][-1] == run_js("s.alongMark({date: '2026-10-01', label: 'Entra SALF'})")
    assert {k: v for k, v in drawn.items() if k != 'markLine'} == {k: v for k, v in series.items() if k != 'markLine'}


# A cycle of almost two years with the key dates of its election and, before them, the entry of a party
LONG_ARGS = ("{series: {dates: ['2025-01-01', '2026-06-01', '2026-11-23'], parties: ['PP'], mean: {PP: [30, 31, 32]}, "
             "lo: {}, hi: {}}, polls: {parties: [], polls: []}, projection: null, parties: ['PP'], selected: null, "
             "colors: {}, asOf: '2026-11-23', when: '2026-11-29', anchor: '2026-11-23', legend: 'hidden', "
             "marks: [{date: '2026-10-05', label: 'Convocatoria', kind: 'call'}, "
             "{date: '2026-11-13', label: 'Campaña', kind: 'campaign'}, {date: '2025-06-06', label: 'Entra SALF'}]}")
# Labels of the key dates an option draws (`key`; null without their series) and of its other marks (`marks`)
DRAWN_MARKS = ("((o) => { const labels = (name) => { const found = o.series.find((x) => x.name === name); "
               "return found ? found.markLine.data.map((m) => m.label.formatter) : null; }; "
               "return {key: labels('key-dates'), marks: labels('marks')}; })")


def test_series_draws_the_key_dates_on_their_own_series_left_of_their_line():
    """Las fechas clave van en su propia serie de marcas, cada etiqueta arriba y a la izquierda de su línea (Luis,
    2026-11-24), como la entrada de un partido, que sigue con las demás marcas. Sin fechas clave no hay serie."""
    option = run_js('s.seriesOption({...%s, window: "all"})' % LONG_ARGS)
    key = next(x for x in option['series'] if x['name'] == 'key-dates')
    assert key['id'] == 'key-dates' and key['markLine']['data'] == [
        run_js("s.alongMark({date: '2026-10-05', label: 'Convocatoria'})"),
        run_js("s.alongMark({date: '2026-11-13', label: 'Campaña'})")]
    marks = next(x for x in option['series'] if x['name'] == 'marks')
    assert marks['markLine']['data'][-1] == run_js("s.alongMark({date: '2025-06-06', label: 'Entra SALF'})")
    assert len(marks['markLine']['data']) == 2  # «Estimación» and the entry: the key dates are not drawn twice
    assert {k: v for k, v in key.items() if k not in ('id', 'name')} == {
        k: v for k, v in marks.items() if k != 'name'} | {'markLine': key['markLine']}
    assert key['markLine']['lineStyle'] == marks['markLine']['lineStyle']
    # a chart without key dates has no series for them
    entry = BREAKDOWN_ARGS.replace("breakdown: {", "marks: [{date: '2026-10-01', label: 'Entra SALF'}], breakdown: {")
    bare = run_js('%s(s.seriesOption(%s))' % (DRAWN_MARKS, entry))
    assert bare == {'key': None, 'marks': ['Estimación', 'Entra SALF']}
    # a chart is narrow under 600 px of container; one not laid out yet (no width) is taken as wide
    widths = run_js('[390, 599, 600, 1280, 0].map((clientWidth) => s.isNarrow({clientWidth}))')
    assert widths == [True, True, False, False, False]


def test_narrow_series_draws_its_key_dates_only_up_to_the_six_month_window():
    """En un gráfico estrecho (el móvil) las fechas clave sólo se dibujan con la ventana de 6 meses o menos (Luis,
    2026-11-24): con más ciclo a la vista, las líneas de la convocatoria y de la campaña casi se tocan. La entrada de
    un partido sigue en todas las ventanas; el gráfico ancho y la imagen dibujan siempre las fechas clave."""
    both = ['Convocatoria', 'Campaña']
    drawn = run_js(
        "Object.fromEntries(['all', '1a', '6m', '3m'].map((window) => "
        "[window, %s(s.seriesOption({...%s, window, narrow: true}))]))" % (DRAWN_MARKS, LONG_ARGS))
    assert {window: got['key'] for window, got in drawn.items()} == {'all': [], '1a': [], '6m': both, '3m': both}
    assert all(got['marks'] == ['Estimación', 'Entra SALF'] for got in drawn.values())
    wide = run_js("['all', '6m'].map((window) => %s(s.seriesOption({...%s, window})).key)" % (DRAWN_MARKS, LONG_ARGS))
    assert wide == [both, both]
    # the image is drawn wide whatever the screen it is downloaded from
    image = run_js('%s(s.seriesImageOption({...%s, window: "all", narrow: true}))' % (DRAWN_MARKS, LONG_ARGS))
    assert image['key'] == both
    # a cycle shorter than six months is whole in that window: its key dates are drawn with every choice
    short = ("{...%s, series: {dates: ['2026-09-20', '2026-10-20', '2026-11-23'], parties: ['PP'], "
             "mean: {PP: [30, 31, 32]}, lo: {}, hi: {}}, window: 'all', narrow: true}" % LONG_ARGS)
    assert run_js('%s(s.seriesOption(%s))' % (DRAWN_MARKS, short))['key'] == both


def test_key_dates_fit_a_window_up_to_the_six_month_one_of_the_chart():
    """El tope es la ventana de «6 meses» del propio gráfico (con la proyección o el resultado que cierran su eje),
    no 180 días justos; una ventana en pantalla cabe hasta ese largo, y sin ventana no cabe nada."""
    span = run_js('s.keyDatesSpan(%s)' % LONG_ARGS)
    assert span == run_js("s.dayTime('2026-11-23') - s.dayTime('2026-05-27')")
    closed = run_js("s.keyDatesSpan({...%s, result: {date: '2026-11-29', values: {}}})" % LONG_ARGS)
    assert closed == run_js("s.dayTime('2026-11-29') - s.dayTime('2026-05-27')")
    day = 24 * 3600 * 1000
    fits = run_js('[-30, 0, 1, 300].map((days) => s.keyDatesFit({startValue: 0, endValue: %d + days * %d}, %d))'
                  % (span, day, span))
    assert fits == [True, True, False, False]
    assert run_js('s.keyDatesFit(null, %d)' % span) is False


def test_narrow_chart_follows_its_window_with_the_key_dates():
    """Un gráfico estrecho sigue su ventana: al pasar a 6 meses dibuja las fechas clave y al abrir más, con el
    control o arrastrando el deslizador, las quita; si se redibuja ancho o sin fechas clave deja de seguirla."""
    script = (
        "(() => { const data = {...%s, window: 'all'}; "
        "const chart = window.echarts.init(null, null, {renderer: 'svg', ssr: true, width: 320, height: 400}); "
        "chart.setOption(s.seriesOption({...data, narrow: true})); s.followKeyDates(chart, data); "
        "const count = () => chart.getOption().series.find((x) => x.id === 'key-dates').markLine.data.length; "
        "const seen = [count()]; "
        "s.setWindow(chart, '6m', data); seen.push(count()); "
        "chart.dispatchAction({type: 'dataZoom', dataZoomIndex: 0, start: 0, end: 100}); seen.push(count()); "
        "chart.dispatchAction({type: 'dataZoom', dataZoomIndex: 0, start: 97, end: 100}); seen.push(count()); "
        "s.setWindow(chart, '1a', data); seen.push(count()); "
        "s.followKeyDates(chart, null); s.setWindow(chart, '6m', data); seen.push(count()); "
        "return seen; })()"
    )
    assert run_js(script % LONG_ARGS) == [0, 2, 0, 2, 0, 0]
    # a wide chart, or one without key dates, is left alone: its zoom is not listened to nor read
    idle = "(() => { s.followKeyDates({}, null); s.followKeyDates({}, {...%s, marks: []}); return 'idle'; })()"
    assert run_js(idle % LONG_ARGS) == 'idle'


def test_ridge_rows_are_taller_on_desktop():
    assert run_js('r.ridgeRowHeight(1440)') == 110 and run_js('r.ridgeRowHeight(720)') == 110
    assert run_js('r.ridgeRowHeight(719)') == 64 and run_js('r.ridgeRowHeight(390)') == 64


PATH_POINTS = [
    {'event_date': '2021-05-04', 'scopes': ['es-md'], 'label': '4 may 2021 · Madrid', 'kind': 'regional', 'n_polls': 7, 'rating': 71.0},
    {'event_date': '2023-07-23', 'scopes': ['es'], 'label': 'Generales 2023', 'kind': 'general', 'n_polls': 14, 'rating': 80.0},
    {'event_date': '2024-05-12', 'scopes': ['es-ct'], 'label': '12 may 2024 · Cataluña', 'kind': 'regional', 'n_polls': 4, 'rating': None},
]
PATH_TODAY = {'event_date': '2026-10-15', 'label': 'Hoy', 'kind': 'today', 'rating': 82.4}


def test_rating_path_runs_from_zero_to_a_hundred_with_coloured_points_and_a_dashed_tail_to_today():
    option = run_js('p.ratingPathOption(rows, {today: %s, colors: {general: "#1d4f86", regional: "#c0672e"}})'
                    % json.dumps(PATH_TODAY), rows=PATH_POINTS)
    assert option['xAxis']['type'] == 'time' and option['yAxis']['min'] == 0 and option['yAxis']['max'] == 100
    names = [s['name'] for s in option['series']]
    assert names == ['Rating', 'Generales', 'Autonómicas', 'Hoy']
    line, general, regional, tail = option['series']
    # la línea une los puntos con rating (el de Cataluña, sin rating, no está) y no lleva símbolos
    assert line['type'] == 'line' and line['showSymbol'] is False and line['data'] == [['2021-05-04', 71.0], ['2023-07-23', 80.0]]
    assert general['type'] == 'scatter' and general['color'] == '#1d4f86' and [p['row']['label'] for p in general['data']] == ['Generales 2023']
    assert regional['type'] == 'scatter' and regional['color'] == '#c0672e' and [p['value'] for p in regional['data']] == [['2021-05-04', 71.0]]
    # el tramo final: discontinuo desde la última elección hasta hoy, con un punto hueco sólo en hoy
    assert tail['type'] == 'line' and tail['lineStyle']['type'] == 'dashed'
    assert [p['value'] for p in tail['data']] == [['2023-07-23', 80.0], ['2026-10-15', 82.4]]
    assert tail['data'][0]['symbol'] == 'none' and tail['data'][1]['symbol'] == 'emptyCircle'
    assert option['legend']['data'] == ['Generales', 'Autonómicas', 'Hoy'] and option['tooltip']['trigger'] == 'item'


def test_rating_path_without_today_or_regional_points_keeps_only_what_it_has():
    option = run_js('p.ratingPathOption(rows, {colors: {general: "#1d4f86", regional: "#c0672e"}})', rows=PATH_POINTS[1:2])
    assert [s['name'] for s in option['series']] == ['Rating', 'Generales'] and option['legend']['data'] == ['Generales']


def test_rating_path_ticks_show_the_year_on_new_year_and_the_day_otherwise():
    # ECharts places the ticks of a time axis at local midnight: 1 January must read as the year, not "31 dic"
    labels = run_js('[p.tickLabel(new Date(2024, 0, 1).getTime()), p.tickLabel(new Date(2024, 4, 12).getTime())]')
    assert labels == ['2024', '12 may']


# --- Fase 9: el gráfico de los pesos (`charts/weights.js`) ---
EXAMPLE = {
    'name': 'PP', 'color': '#1d84ce', 'date': '2026-10-08',
    'stats': {'date': '2026-10-08', 'mean': 33.1, 'lo': 32.4, 'hi': 33.8, 'err': 0.35, 'nobs': 2, 'neff': 1.8, 'bandwidth': 42.0},
    'rows': [
        {'date': '2026-09-24', 'pollster': 'GAD3', 'sponsor': 'ABC', 'sample_size': 1200, 'pct': 32.4, 'pct_adj': 32.9,
         'weight': 0.5, 'weight_kernel': 0.64, 'weight_over': 1.0, 'weight_sample': 0.8, 'weight_rating': 1.0},
        {'date': '2026-10-05', 'pollster': 'Sigma Dos', 'sponsor': None, 'sample_size': None, 'pct': 33.1, 'pct_adj': 33.0,
         'weight': 1.0, 'weight_kernel': 0.98, 'weight_over': 1.0, 'weight_sample': 1.0, 'weight_rating': 1.0},
    ],
    'line': {'dates': ['2026-09-24', '2026-10-01', '2026-10-08'], 'mean': [32.8, 32.95, 33.1],
             'lo': [32.1, 32.25, 32.4], 'hi': [33.5, 33.65, 33.8]},
    'kernel': {'dates': ['2026-09-24', '2026-10-01', '2026-10-08'], 'values': [0.946, 0.986, 1.0]},
}


def test_weights_option_sizes_the_polls_by_weight_and_draws_the_line_the_band_the_kernel_and_the_guides():
    option = run_js('w.weightsOption(%s)' % json.dumps(EXAMPLE))
    assert [s['name'] for s in option['series']] == ['Recta del día', 'Banda 95 %', 'Banda 95 %', 'Sondeos', 'Kernel', 'marks']
    line, band, points, kernel, marks = option['series'][0], option['series'][2], option['series'][3], option['series'][4], option['series'][5]
    assert line['color'] == '#1d84ce' and line['lineStyle']['width'] == 2 and line['data'][2][1] == 33.1
    assert band['areaStyle'] == {'color': '#1d84ce', 'opacity': 0.15} and band['stack'] == 'band:weights'
    assert [p['symbolSize'] for p in points['data']] == [13, 20]
    assert [p['itemStyle']['opacity'] for p in points['data']] == [0.625, 1] and points['data'][1]['value'][1:] == [33.1, 1]
    assert kernel['yAxisIndex'] == 1 and kernel['lineStyle']['type'] == 'dashed' and kernel['data'][2][1] == 1.0
    assert option['yAxis'][1]['max'] == 1 and option['yAxis'][1]['show'] is False and option['yAxis'][0]['scale'] is True
    assert option['yAxis'][0]['position'] == 'right' and option['grid']['right'] == 48 and option['grid']['left'] == 16   # los ticks del % a la derecha
    day = run_js('s.dayTime("2026-10-08")')
    assert marks['markLine']['data'] == [{'xAxis': day}, {'yAxis': 33.1}] and marks['markLine']['label'] == {'show': False}
    assert option['xAxis']['min'] == run_js('s.dayTime("2026-09-24")') and option['xAxis']['max'] == day
    assert option['legend']['data'] == ['Sondeos', 'Recta del día', 'Banda 95 %', 'Kernel'] and option['tooltip']['trigger'] == 'item'


def test_weights_poll_lines_add_the_method_factor_of_a_discounted_poll():
    """Enmienda 2026-11-30: el tooltip de un sondeo con el peso descontado por su tipo de metodología nombra también
    ese factor; el de un sondeo sin descuento (factor 1 o sin la clave) no cambia."""
    row = EXAMPLE['rows'][0]
    plain = run_js('w.pollLines(%s, "PP")' % json.dumps(row))
    assert run_js('w.pollLines(%s, "PP")' % json.dumps({**row, 'weight_mtype': 1.0})) == plain
    lines = run_js('w.pollLines(%s, "PP")' % json.dumps({**row, 'weight_mtype': 0.13}))
    assert lines[:-1] == plain[:-1] and lines[-1] == plain[-1] + ' · F(método) 0,13'


def test_weights_poll_lines_name_the_sponsor_and_the_weight_factors():
    lines = run_js('w.pollLines(%s, "PP")' % json.dumps(EXAMPLE['rows'][0]))
    assert lines[0] == '<strong>GAD3 / ABC</strong>' and lines[1].endswith('· muestra 1200')   # es-ES: sin separador hasta 5 cifras
    assert lines[2:] == ['Publicada 32,4% · Corregida 32,9%', 'Peso 0,50', 'F(kernel) 0,64 · F(solape) 1,00 · F(muestra) 0,80 · F(rating) 1,00']
    lines = run_js('w.pollLines(%s, "PP")' % json.dumps(EXAMPLE['rows'][1]))
    assert lines[0] == '<strong>Sigma Dos</strong>' and lines[1].endswith('· muestra –')


def test_weights_option_gives_the_line_and_the_kernel_hover_symbols_for_their_tooltips():
    option = run_js('w.weightsOption(%s)' % json.dumps(EXAMPLE))
    for series in (option['series'][0], option['series'][4]):   # la recta y la campana
        assert series['showSymbol'] is True and series['symbol'] == 'circle' and series['symbolSize'] == 8
        assert series['itemStyle']['opacity'] == 0 and series['emphasis']['itemStyle']['opacity'] == 1


def test_weights_kernel_line_names_the_factor():
    assert run_js('w.kernelLine(0.946)') == 'F(kernel) 0,95'
    assert run_js('w.kernelLine(null)') == 'F(kernel) –'


def test_weights_option_can_draw_the_points_with_the_corrected_figure():
    # the Publicada/Corregida switch of the method page: the published figure by default, the one the line is fitted on
    option = run_js('w.weightsOption(%s)' % json.dumps(EXAMPLE))
    assert [p['value'][1] for p in option['series'][3]['data']] == [32.4, 33.1]
    option = run_js('w.weightsOption(%s, {field: "pct_adj"})' % json.dumps(EXAMPLE))
    assert [p['value'][1] for p in option['series'][3]['data']] == [32.9, 33.0]
    assert option['series'][3]['name'] == 'Sondeos' and [p['symbolSize'] for p in option['series'][3]['data']] == [13, 20]


def test_weights_value_axis_keeps_the_same_bounds_for_both_figures():
    # the union of both figures and the band (32.1 .. 33.8), half a point wider, rounded outwards: the axis stays still
    assert run_js('w.valueRange(%s, %s)' % (json.dumps(EXAMPLE['rows']), json.dumps(EXAMPLE['line']))) == {'min': 31, 'max': 35}
    for field in ('pct', 'pct_adj'):
        option = run_js('w.weightsOption(%s, {field: "%s"})' % (json.dumps(EXAMPLE), field))
        assert (option['yAxis'][0]['min'], option['yAxis'][0]['max']) == (31, 35), field
    # a corrected figure far from the published one widens the common range
    rows = [dict(EXAMPLE['rows'][0], pct_adj=38.2), EXAMPLE['rows'][1]]
    assert run_js('w.valueRange(%s, %s)' % (json.dumps(rows), json.dumps(EXAMPLE['line']))) == {'min': 31, 'max': 39}
    assert run_js('w.valueRange([], {mean: [], lo: [], hi: []})') == {}


# Gráficos del estudio CERA (`/analisis/voto-cera`)

def test_census_option_marks_every_date():
    marks = [{'date': '2022-10-21', 'label': 'Ley 20/2022'}, {'date': '2023-07-23', 'label': '23-J'},
             {'date': '2025-10-22', 'label': 'Fin del plazo'}, {'date': '2026-08-01', 'label': 'Censo 29-N'}]
    option = run_js('ce.censusOption(rows, %s)' % json.dumps(marks),
                    rows=[['2022-01-01', 2200000], ['2024-01-01', 2400000], ['2026-09-01', 2762829]])
    assert option['xAxis']['type'] == 'time' and 'axisLabel' in option['yAxis'] and option['yAxis']['scale'] is True
    [line] = option['series']
    assert line['type'] == 'line' and line['data'][2] == ['2026-09-01', 2762829] and line['smooth'] is True
    assert line['color'] == '#1d4f86' and 'areaStyle' in line and line['showSymbol'] is False
    # una línea vertical discontinua por marca, con su texto girado
    assert line['markLine']['data'] == [{'xAxis': m['date'], 'name': m['label']} for m in marks]
    assert line['markLine']['label']['rotate'] == 90 and line['markLine']['lineStyle']['type'] == 'dashed'
    assert run_js('ce.censusOption(rows, [], {color: "#123456"})', rows=[])['series'][0]['color'] == '#123456'
    assert run_js('ce.millions(2750000)') == '2,75 M'


def test_scatter_option_labels_only_the_named_provinces_and_draws_the_fit():
    rows = [{'name': 'Ourense', 'latam_share': 74.0, 'left_share': 29.7},
            {'name': 'Madrid', 'latam_share': 40.0, 'left_share': 50.0},
            {'name': 'Girona', 'latam_share': 23.0, 'left_share': 69.6}]
    option = run_js('sc.scatterOption(rows, {x: "latam_share", y: "left_share", name: "name", '
                    'labelled: ["Ourense", "Girona"], fit: [[20, 66], [80, 44]]})', rows=rows)
    points, fit = option['series']
    assert points['type'] == 'scatter' and points['color'] == '#1d4f86' and points['symbolSize'] == 9
    assert [item['value'] for item in points['data']] == [[74.0, 29.7], [40.0, 50.0], [23.0, 69.6]]
    assert [item['name'] for item in points['data']] == ['Ourense', 'Madrid', 'Girona']
    assert [item['label']['show'] for item in points['data']] == [True, False, True]
    assert fit['type'] == 'line' and fit['data'] == [[20, 66], [80, 44]] and fit['lineStyle']['type'] == 'dashed'
    assert fit['showSymbol'] is False and fit['silent'] is True
    # sin recta, sólo los puntos; sin `labelled`, ninguna etiqueta
    option = run_js('sc.scatterOption(rows, {x: "latam_share", y: "left_share", name: "name"})', rows=rows)
    assert len(option['series']) == 1 and not any(item['label']['show'] for item in option['series'][0]['data'])


def test_slope_option_one_line_per_row_with_zero_reference():
    rows = [{'name': 'Aragón', 'from': 10.8, 'to': 9.2, 'color': '#e8912b'},
            {'name': 'Castilla y León', 'from': 8.9, 'to': -0.9, 'color': '#1d4f86'},
            {'name': 'Andalucía', 'from': 7.3, 'to': 4.9, 'color': '#2e9e5b'}]
    option = run_js('sl.slopeOption(rows, {labels: ["Comicio anterior", "2026"]})', rows=rows)
    lines = [s for s in option['series'] if s['type'] == 'line']
    assert len(lines) == 3 and [s['name'] for s in lines] == ['Aragón', 'Castilla y León', 'Andalucía']
    assert option['xAxis']['type'] == 'category' and option['xAxis']['data'] == ['Comicio anterior', '2026']
    assert lines[1]['color'] == '#1d4f86' and lines[1]['data'][0] == 8.9 and lines[1]['data'][1]['value'] == -0.9
    # la etiqueta sólo en el valor final
    assert all(s['data'][1]['label']['show'] is True and not isinstance(s['data'][0], dict) for s in lines)
    marked = [s for s in lines if 'markLine' in s]
    assert len(marked) == 1 and marked[0]['markLine']['data'] == [{'yAxis': 0}]
    low = option['yAxis']['min']
    assert low < -0.9 and marked[0]['markArea']['data'] == [[{'yAxis': low}, {'yAxis': 0}]]
    assert option['legend']['data'] == ['Aragón', 'Castilla y León', 'Andalucía']
    assert run_js('sl.slopeOption(rows)', rows=rows)['xAxis']['data'] == ['Comicio anterior', '2026']


def test_grouped_option_one_bar_series_per_entry_over_the_categories():
    series = [{'name': 'PSOE', 'data': [6.2, 7.1], 'color': '#ce3b3b'},
              {'name': 'Otras izquierdas', 'data': [-8.3, None], 'color': '#7b3fa0'}]
    option = run_js('g.groupedOption(["Castilla y León", "Andalucía"], rows)', rows=series)
    assert option['xAxis']['type'] == 'category' and option['xAxis']['data'] == ['Castilla y León', 'Andalucía']
    assert option['yAxis']['type'] == 'value' and option['legend']['data'] == ['PSOE', 'Otras izquierdas']
    psoe, other = option['series']
    assert psoe['type'] == other['type'] == 'bar' and psoe['color'] == '#ce3b3b' and 'stack' not in psoe
    assert [item['value'] for item in psoe['data']] == [6.2, 7.1] and other['data'][1]['value'] is None
    # la etiqueta del valor fuera de la barra: encima si es positivo, debajo si es negativo
    assert [item['label']['position'] for item in psoe['data'] + other['data'][:1]] == ['top', 'top', 'bottom']
    # en horizontal, las categorías en el eje Y de arriba abajo; los colores por barra y la leyenda abajo
    series = [{'name': 'Brecha', 'data': [284, 403], 'color': '#c7cdd8'},
              {'name': 'Neto', 'data': [{'value': -15, 'color': '#ce3b3b'}, {'value': 206, 'color': '#1d4f86'}]}]
    option = run_js('g.groupedOption(["Girona", "Cantabria"], rows, {horizontal: true, legend: "bottom"})', rows=series)
    assert option['yAxis']['data'] == ['Girona', 'Cantabria'] and option['yAxis']['inverse'] is True
    assert option['xAxis']['type'] == 'value' and option['legend']['bottom'] == 0
    net = option['series'][1]
    assert [item['itemStyle']['color'] for item in net['data']] == ['#ce3b3b', '#1d4f86']
    assert [item['label']['position'] for item in net['data']] == ['left', 'right']
    # apiladas: la misma pila, las etiquetas dentro (el texto propio de cada barra si lo hay) y los totales encima
    series = [{'name': 'Latinoamérica', 'data': [62000, 250000], 'labels': ['33 %', '59 %']},
              {'name': 'Resto', 'data': [127000, 172000]}]
    option = run_js('g.groupedOption(["Antes", "Después"], rows, {stacked: true, max: 100, '
                    'totals: ["+189.000", "+422.000 ×2,2"]})', rows=series)
    latam, rest, totals = option['series']
    assert latam['stack'] == rest['stack'] == totals['stack'] and option['yAxis']['max'] == 100
    assert [item['label']['formatter'] for item in latam['data']] == ['33 %', '59 %']
    assert latam['data'][0]['label']['position'] == 'inside' and rest['data'][0]['label']['position'] == 'inside'
    assert [item['value'] for item in totals['data']] == [0, 0] and totals['silent'] is True
    assert [item['label']['formatter'] for item in totals['data']] == ['+189.000', '+422.000 ×2,2']
    assert totals['data'][0]['label']['position'] == 'top' and option['legend']['data'] == ['Latinoamérica', 'Resto']


def test_grouped_option_draws_the_reliability_bars_with_a_reference_line():
    """`references`: las diez barras del PIT de un grupo de horizontes y la línea de 0,10 (lo que espera una banda
    calibrada), colgada de una serie auxiliar sin datos y fuera de la leyenda, como en `renderLines`."""
    deciles = [f'{10 * k}-{10 * (k + 1)}' for k in range(10)]
    series = [{'name': '6-14 días', 'data': [0.2, 0.1, 0.05, 0.1, 0.1, 0.05, 0.1, 0.1, 0.05, 0.15], 'color': '#1f4e79',
               'labels': [''] * 10}]
    option = run_js(f'g.groupedOption({json.dumps(deciles)}, rows, {{references: [0.1], max: 0.4}})', rows=series)
    bars = [entry for entry in option['series'] if entry['type'] == 'bar']
    lines = [entry for entry in option['series'] if entry['type'] == 'line']
    assert len(bars) == 1 and len(bars[0]['data']) == 10 and bars[0]['data'][0]['value'] == 0.2
    assert len(lines) == 1 and lines[0]['data'] == [] and lines[0]['silent'] is True and lines[0]['name'] == ''
    assert lines[0]['markLine']['data'] == [{'yAxis': 0.1}] and lines[0]['markLine']['symbol'] == 'none'
    assert lines[0]['markLine']['lineStyle']['type'] == 'dashed'
    assert option['legend']['data'] == ['6-14 días'] and option['yAxis']['max'] == 0.4
    # sin `references`, ninguna serie auxiliar
    plain = run_js(f'g.groupedOption({json.dumps(deciles)}, rows)', rows=series)
    assert [entry['type'] for entry in plain['series']] == ['bar']


def test_bullseye_highlights_one_point_over_the_others():
    """`highlight`: un punto destacado (el modelo en el detalle de una elección), del tamaño de los demás y en su
    color, sin etiqueta, por encima de todos (también de los grupos destacados) y contado en la escala de los ejes;
    sin coordenadas, nada."""
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], color: "#1d4f86", '
                    'highlight: {row: {event: "Modelo (promedio)", Derecha: 14.0, Izquierda: -3.0}, color: "#c0672e"}})')
    [model] = [s for s in option['series'] if s.get('id') == 'highlight']
    assert model['type'] == 'scatter' and model['symbolSize'] == 8 and 'symbol' not in model
    assert model['z'] > 12 and model['color'] == '#c0672e'
    assert model['data'] == [{'value': [14.0, -3.0], 'row': {'event': 'Modelo (promedio)', 'Derecha': 14.0, 'Izquierda': -3.0}}]
    assert model['label'] == {'show': False}
    assert model['z'] > max(s.get('z', 0) for s in option['series'] if s.get('id') != 'highlight')
    assert option['xAxis']['max'] == 16  # 14 · 1,1 redondeado hacia arriba
    none = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], highlight: {row: {Derecha: null}}})')
    assert not [s for s in none['series'] if s.get('id') == 'highlight']


def test_series_time_axis_names_ticks_by_what_they_are():
    """El eje temporal del promedio no rotula siempre día y mes: cada marca dice lo que es (año, mes o día,
    `format.fmtAxisDate`), con el año en negrita y sin solaparse."""
    label = run_js('s.seriesOption(%s).xAxis.axisLabel' % (SERIES_ARGS % "'hidden'"))
    assert label['color'] == '#5a5f72' and label['fontSize'] == 10.5 and label['hideOverlap'] is True
    assert label['rich']['year'] == {'color': '#1a1c22', 'fontSize': 10.5, 'fontWeight': 700}
    assert run_js('base.timeAxisLabel().formatter(new Date("2025-01-01T00:00:00").getTime(), 2)') == '{year|2025}'


IMAGE_ARGS = ("{series: {dates: ['2026-07-01', '2026-08-01', '2026-09-01', '2026-10-01'], parties: ['PP', 'VOX'], "
              "mean: {PP: [30, 31, 32, 33], VOX: [12, 13, 14, 15]}, lo: {PP: [29, 30, 31, 32], VOX: [11, 12, 13, 14]}, "
              "hi: {PP: [31, 32, 33, 34], VOX: [13, 14, 15, 16]}}, polls: {parties: ['PP', 'VOX'], polls: []}, "
              "projection: null, parties: ['PP', 'VOX'], selected: %s, colors: {PP: '#1d84ce', VOX: '#63be21'}, "
              "asOf: '2026-10-01', when: '2026-10-01', window: '3m', anchor: '2026-10-01', legend: 'hidden'}")


def test_series_image_draws_a_static_legend_of_the_names_shown_and_no_slider():
    """La imagen descargable del promedio (Luis, 2026-10-21): la leyenda se dibuja (no hay pastillas en el PNG),
    estática y sólo con lo que se ve; sin deslizador, con un zoom invisible en la ventana de la pantalla."""
    option = run_js('s.seriesImageOption(%s)' % (IMAGE_ARGS % "['VOX']"))
    assert option['legend']['show'] is True and option['legend']['selectedMode'] is False
    assert option['legend']['type'] == 'plain' and option['legend']['data'] == ['VOX']
    assert option['legend']['selected'] == {'PP': False, 'VOX': True}
    assert option['grid']['top'] == 40 and option['grid']['bottom'] == 8
    screen = run_js('s.seriesOption(%s).dataZoom[0]' % (IMAGE_ARGS % "['VOX']"))
    assert option['dataZoom'] == [{'type': 'inside', 'filterMode': 'filter', 'disabled': True,
                                   'startValue': screen['startValue'], 'endValue': screen['endValue']}]
    assert run_js('s.seriesImageOption(%s).legend.data' % (IMAGE_ARGS % 'null')) == ['PP', 'VOX']
    # the zoom of the screen, when given, replaces the window
    zoomed = run_js('s.seriesImageOption(%s, {startValue: 5, endValue: 9}).dataZoom[0]' % (IMAGE_ARGS % 'null'))
    assert zoomed == {'type': 'inside', 'filterMode': 'filter', 'disabled': True, 'startValue': 5, 'endValue': 9}


def test_chart_zoom_reads_the_window_given_and_the_drag():
    """`chartZoom` lee los extremos de la ventana del gráfico en pantalla, también tras arrastrar el deslizador; la
    imagen hecha con ese zoom enseña el mismo tramo del eje."""
    script = (
        "(() => {{ const make = (option) => {{ const chart = window.echarts.init(null, null, {{renderer: 'svg', ssr: true, width: 600, height: 400}}); "
        "chart.setOption(option); return chart; }}; "
        "const live = make(s.seriesOption({args})); const first = s.chartZoom(live); "
        "live.dispatchAction({{type: 'dataZoom', dataZoomIndex: 0, start: 40, end: 90}}); const dragged = s.chartZoom(live); "
        "const extent = (chart) => chart.getModel().getComponent('xAxis', 0).axis.scale.getExtent(); "
        "const image = make(s.seriesImageOption({args}, dragged)); "
        "return {{first, dragged, live: extent(live), same: JSON.stringify(extent(live)) === JSON.stringify(extent(image))}}; }})()"
    ).format(args=IMAGE_ARGS % 'null')
    out = run_js(script)
    assert out['first']['endValue'] == run_js('s.dayTime("2026-10-01")')
    assert out['dragged'] != out['first'] and [out['dragged']['startValue'], out['dragged']['endValue']] == out['live']
    assert out['same'] is True


def test_bars_label_extra_writes_a_coloured_change_after_the_value():
    """Las barras de la tarjeta de un sondeo: tras la cifra, su cambio frente a la entrega anterior en negrita y en su
    color, también en el tooltip; el eje deja sitio y su final no lleva línea ni rótulo. Sin `labelExtra`, la opción de
    siempre (Luis, 2026-11-09)."""
    uri = pathlib.Path(DIST, 'js', 'charts', 'bars.js').as_uri()
    got = run_js('await (async () => { const bs = await import("%s"); '
                 'const rows = [{name: "PP", value: 31, change: -0.1}, {name: "VOX", value: 19.4, change: null}]; '
                 'const extra = (row) => (row.change === null ? null : {text: "▼ 0,1", color: "#d62728", tooltip: "▼ 0,1 frente a la entrega anterior"}); '
                 'const o = bs.barsOption(rows, {value: "value", formatter: (x) => x.toFixed(1), labelExtra: extra}); '
                 'const plain = bs.barsOption(rows, {value: "value", formatter: (x) => x.toFixed(1)}); '
                 'const api = (i) => ({value: (k) => o.series[1].data[i][k], coord: ([x, y]) => [x * 10, y * 30], size: () => [0, 30]}); '
                 'const text = (i) => o.series[1].renderItem({}, api(i)).children.find((c) => c.type === "text").style; '
                 'return {pp: [text(0).text, text(0).rich.d.fill, text(0).rich.d.fontWeight], vox: [text(1).text, text(1).rich === undefined], '
                 'max: [o.xAxis.max, plain.xAxis.max], end: [o.xAxis.splitLine.showMaxLine, o.xAxis.axisLabel.showMaxLabel, '
                 'plain.xAxis.splitLine.showMaxLine, plain.xAxis.axisLabel.showMaxLabel], '
                 'tip: o.tooltip.formatter([{dataIndex: 0}])}; })()' % uri)
    assert got['pp'] == ['{v|31.0}  {d|▼ 0,1}', '#d62728', 700] and got['vox'] == ['19.4', True]
    assert got['max'][0] > got['max'][1] and got['end'] == [False, False, None, None]
    assert got['tip'] == '<strong>PP</strong><br>31.0<br>▼ 0,1 frente a la entrega anterior'


def histogram_option(args):
    """Opción de `renderHistogram` con `args`, leída de un contenedor falso: `mountChart` reutiliza su `__chart`."""
    uri = pathlib.Path(DIST, 'js', 'charts', 'histogram.js').as_uri()
    return run_js('await (async () => { const hm = await import("%s"); let got = null; '
                  'hm.renderHistogram({__chart: {setOption: (o) => { got = o; }}}, [200, 201, 201, 202, 205], %s); '
                  'return got; })()' % (uri, args))


def test_histogram_caption_writes_its_lines_above_the_bars():
    """Las líneas junto al histograma de la calculadora de mayorías, como en los KDE: arriba a la izquierda, la cifra
    en negrita, en una franja propia sobre las barras (el margen superior crece 16 px por línea)."""
    option = histogram_option("{caption: [{label: 'Simulaciones', value: '1.000'}, {label: 'Mediana', value: '201'}]}")
    [text] = option['graphic']
    assert text['type'] == 'text' and (text['left'], text['top']) == (8, 4)
    assert text['style']['text'] == 'Simulaciones: {b|1.000}\nMediana: {b|201}' and text['style']['lineHeight'] == 16
    assert text['style']['rich']['b']['fontWeight'] == 600 and option['grid']['top'] == 24 + 2 * 16
    plain = histogram_option('{}')
    assert plain['graphic'] == [] and plain['grid']['top'] == 24


ROWS_JS = ('[{name: "PP", x0: 130, x1: 150, grid: [130, 140, 150], y: [0, 1, 0], median: 139.5, lo: 133, hi: 150, '
           'central: 141}, {name: "PSOE", x0: 95, x1: 115, grid: [95, 105, 115], y: [0, 1, 0], median: 105, lo: 100, '
           'hi: 112, central: null}, {name: "VOX", x0: 0, x1: 6, grid: [0, 3, 6], y: [0, 1, 0], median: 1, lo: 0, hi: 3, '
           'central: 0}]')


def ridge_option(rows_js, args):
    """Opción de `renderRidge` con `rows_js` y `args`, leída de un contenedor falso: `mountChart` reutiliza su
    `__chart`, y `renderRidge` fija `style.height` y lee `clientWidth`."""
    return run_js('(() => { let got = null; '
                  'r.renderRidge({__chart: {setOption: (o) => { got = o; }}, style: {}, clientWidth: 0}, %s, %s); '
                  'return got; })()' % (rows_js, args))


def test_ridge_marks_and_labels_the_central_seats_and_falls_back_to_the_median():
    """La marca gruesa y el rótulo de cada cresta dicen el reparto central; sin él, la mediana."""
    option = ridge_option(ROWS_JS, '{colors: {PP: "#1d4f86"}, majority: 176}')
    thick = [[m['xAxis'] for m in s['markLine']['data'] if m['lineStyle'].get('width') == 2] for s in option['series']]
    assert thick[2] == [0] and thick[:2] == [[141], [105]]
    texts = [g['style']['text'] for g in option['graphic'] if g['type'] == 'text']
    assert texts[0].startswith('{b|PP}\nReparto central: {b|141}') and texts[1].startswith('{b|PSOE}\nMediana: {b|105}')
    assert texts[2].startswith('{b|VOX}\nReparto central: {b|0}')


def test_matrix_option_colours_by_sign_and_bolds_the_general_elections():
    option = run_js('mx.matrixOption({events: [{short: "AN 18", label: "Andalucía 2018"}, {short: "GEN 23", label: "Generales 2023"}], houses: ["CIS", "GAD3"], cells: [[0, 0, 12.6], [1, 1, -4.0]]})')
    assert option['xAxis']['position'] == 'top' and option['yAxis']['inverse'] is True and option['series'][0]['type'] == 'heatmap'
    colours = [cell['itemStyle']['color'] for cell in option['series'][0]['data']]
    assert colours[0].startswith('rgba(214,39,40') and colours[1].startswith('rgba(29,79,134')


def test_matrix_option_bolds_the_columns_asked_for_and_can_keep_them_upright():
    """By default the general elections in bold and the names rotated, as in the CIS bias study; `bold` and `rotate`
    choose other columns and keep the short names upright."""
    events = '[{short: "2023", label: "2023", current: false}, {short: "2026", label: "2026", current: true}]'
    data = '{events: %s, houses: ["GAD3"], cells: [[0, 0, 0.5], [1, 0, 1.4]]}' % events
    labels = ('return {rotate: a.axisLabel.rotate, '
              'labels: a.data.map((text, i) => a.axisLabel.formatter(text, i))}; })()')
    axis = run_js('(() => { const a = mx.matrixOption(%s, {bold: (event) => event.current, rotate: 0})'
                  '.xAxis; ' % data + labels)
    assert axis == {'rotate': 0, 'labels': ['2023', '{g|2026}']}
    axis = run_js('(() => { const a = mx.matrixOption({events: [{short: "AN 18", label: "Andalucía 2018"}, '
                  '{short: "GEN 23", label: "Generales 2023"}], houses: ["CIS"], cells: [[0, 0, 1.0]]}).xAxis; '
                  + labels)
    assert axis == {'rotate': 90, 'labels': ['AN 18', '{g|GEN 23}']}


def weeks_data():
    """The `weeks` part by hand: four buckets, two past elections (2016 without a ratio far away) and 2026."""
    def row(event_date, label, current, bucket, pairs, ratio):
        lo, hi = bucket
        return {'event_date': event_date, 'label': label, 'current': current, 'lo': lo, 'hi': hi, 'pairs': pairs,
                'comparisons': 4 * pairs, 'ratio': ratio}

    buckets = [(27, 52), (5, 7), (3, 4), (0, 2)]
    ratios = {('2016-06-26', 'Generales 2016', False): [(1, None), (6, 1.39), (11, 0.82), (16, 0.7)],
              ('2023-07-23', 'Generales 2023', False): [(7, 1.16), (27, 1.36), (32, 1.12), (37, 1.28)],
              ('2026-11-29', 'Generales 2026', True): [(14, 1.01), (34, 1.11), (39, 1.06), (1, None)]}
    rows = [row(*key, bucket, pairs, ratio) for key, values in ratios.items()
            for bucket, (pairs, ratio) in zip(buckets, values)]
    mean = [{'lo': 27, 'hi': 52, 'k': 1, 'ratio': 1.16}, {'lo': 5, 'hi': 7, 'k': 2, 'ratio': 1.38},
            {'lo': 3, 'hi': 4, 'k': 2, 'ratio': 0.97}, {'lo': 0, 'hi': 2, 'k': 2, 'ratio': 0.99}]
    return {'buckets': [{'lo': lo, 'hi': hi, 'label': '%d-%d' % (lo, hi)} for lo, hi in buckets],
            'rows': rows, 'mean': mean}


def test_weeks_option_colours_each_election_and_marks_the_stretches():
    data = weeks_data()
    option = run_js('wk.weeksOption(%s)' % json.dumps(data))
    names = [s['name'] for s in option['series']]
    assert names == ['Generales 2016', 'Generales 2023', 'Media de las 2', 'Generales 2026']
    series = option['series']
    assert series[0]['lineStyle']['color'] == '#e07b39' and series[1]['lineStyle']['color'] == '#2a9d8f'
    assert option['series'][0]['connectNulls'] is True and option['series'][3]['lineStyle']['width'] == 3.5
    assert option['series'][0]['lineStyle']['width'] == 1.3 and option['series'][0]['data'] == [None, 1.39, 0.82, 0.7]
    # the past elections faint (whole when pointed at, and in the legend), the mean and the one in progress whole
    assert series[0]['lineStyle']['opacity'] == 0.45 and series[0]['emphasis']['lineStyle']['opacity'] == 1
    assert 'opacity' not in series[2]['lineStyle'] and 'opacity' not in series[3]['lineStyle']
    assert option['legend']['itemStyle']['opacity'] == 1 and option['legend']['lineStyle']['opacity'] == 1
    assert series[3]['lineStyle']['color'] == '#1d4f86' and series[3]['data'] == [1.01, 1.11, 1.06, None]
    assert option['series'][3]['endLabel']['show'] is True
    assert series[2]['lineStyle']['type'] == 'dashed' and series[2]['markLine']['data'][0]['yAxis'] == 1
    assert option['series'][2]['markLine']['label']['formatter'] == 'lo que cabría esperar sólo por el azar'
    areas = option['series'][2]['markArea']['data']
    assert [a[0]['xAxis'] for a in areas] == ['5-7', '0-2'] and 'markArea' not in option['series'][3]
    assert [(a[0]['name'], a[1]['xAxis']) for a in areas] == [('3-8 semanas', '3-4'), ('tres últimas', '0-2')]
    # no band below the line of chance: the only areas are the two stretches, whose whole buckets the axis shades
    assert all('yAxis' not in point for area in areas for point in area)
    shades = option['xAxis']['splitArea']['areaStyle']['color']
    assert shades[0] == 'rgba(0,0,0,0)' and shades[1] == shades[2] != shades[3] != shades[0]
    assert option['xAxis']['data'] == ['27-52', '5-7', '3-4', '0-2'] and option['yAxis']['interval'] == 0.25
    assert option['xAxis']['name'] == 'semanas antes de la elección'
    assert (option['yAxis']['min'], option['yAxis']['max']) == (0.5, 3)
    assert all(s['clip'] is False for s in series)
    # the colours cycle; a ratio a little over the top (3.03) is drawn over the edge, one farther raises the top to
    # the next half, and the bottom goes down to the quarter below a ratio under 0.5
    data['rows'][1]['ratio'] = 3.03
    data['rows'][3]['ratio'] = 0.4
    option = run_js('wk.weeksOption(%s, {palette: ["#111111"]})' % json.dumps(data))
    assert [s['lineStyle']['color'] for s in option['series'][:2]] == ['#111111', '#111111']
    assert (option['yAxis']['min'], option['yAxis']['max']) == (0.25, 3) and option['series'][0]['data'][1] == 3.03
    data['rows'][1]['ratio'] = 3.2
    assert run_js('wk.weeksOption(%s).yAxis.max' % json.dumps(data)) == 3.5
    # all seven labels show on a phone, and the palette has eight colours before it wraps
    assert option['xAxis']['axisLabel']['interval'] == 0 and option['xAxis']['axisLabel']['fontSize'] == 10
    colours = run_js('wk.PALETTE')
    assert len(colours) == 9 and colours[7:] == ['#0e7490', '#b5179e'] and len(set(colours)) == 9


def test_weeks_tooltip_gives_each_line_its_value_and_pairs():
    """The tooltip of a bucket: «{label}: {valor} ({pairs} parejas)» per line with a value, and the end label of the
    election in progress «{label} · {valor}»."""
    data = json.dumps(weeks_data())
    texts = run_js('(() => { const o = wk.weeksOption(%s); const at = (i) => o.series.map((s, j) => ({seriesName: '
                   's.name, seriesIndex: j, dataIndex: i, value: s.data[i], marker: "", axisValue: o.xAxis.data[i]}));'
                   ' return [o.tooltip.formatter(at(0)), o.tooltip.formatter(at(3)), '
                   'o.series[3].endLabel.formatter({value: 1.06})]; })()' % data)
    far, last, end = texts
    # the mean says how many elections it has where fewer than all of them have a ratio
    assert far.split('<br>') == ['27-52 semanas', 'Generales 2023: 1,16 (7 parejas)',
                                 'Media de las 2: 1,16 (1 general)', 'Generales 2026: 1,01 (14 parejas)']
    assert last.split('<br>') == ['0-2 semanas', 'Generales 2016: 0,70 (16 parejas)',
                                  'Generales 2023: 1,28 (37 parejas)', 'Media de las 2: 0,99']
    assert end == '2026 · 1,06'


def test_ranking_option_marks_the_centre_the_pack_and_the_pollster():
    rows = [{'x': 93, 'y': 8.0, 'name': 'CIS', 'k': 38, 'n': 41, 'cis': True}, {'x': 77, 'y': 1.6, 'name': 'Sigma Dos', 'k': 23, 'n': 30, 'cis': False}]
    option = run_js('rk.rankingOption(%s)' % json.dumps(rows))
    kinds = [s['type'] for s in option['series']]
    assert kinds == ['line', 'line', 'scatter', 'scatter', 'scatter'] and option['yAxis']['interval'] == 2 and option['xAxis']['max'] == 100
    assert option['series'][3]['markArea']['label']['show'] is False and option['series'][4]['data'][0]['value'][:2] == [93, 8.0]


def test_distance_option_colours_the_pollster_and_the_consensus():
    option = run_js('ds.distanceOption([{name: "Opinometre", dist: 0.5}, {name: "Consenso (20 casas)", dist: 3.3, consensus: true}, {name: "CIS", dist: 4.2, cis: true}])')
    colours = [d['itemStyle']['color'] for d in option['series'][0]['data']]
    assert colours[2] == '#ce3b3b' and colours[1] == '#1a1c22' and option['xAxis']['axisLabel']['show'] is False


def test_bullseye_interval_and_highlights():
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], interval: 5, highlights: [{row: rows[0], color: "#ce3b3b", label: "CIS"}, {row: rows[1], color: "#1a1c22", symbol: "diamond", label: "Consenso"}]})')
    assert option['xAxis']['interval'] == 5 and option['xAxis']['max'] % 5 == 0 and option['xAxis']['max'] > 10
    marked = [s for s in option['series'] if s.get('id', '').startswith('highlight')]
    assert len(marked) == 2 and marked[1]['symbol'] == 'diamond' and marked[0]['label']['show'] is True


def test_bullseye_draws_only_the_rings_asked_for():
    """Con `rings: [2, 5]` (la diana de 2023 del sesgo del CIS, spec D7) sólo se dibujan esos dos anillos y el mayor
    fija el alcance mínimo: con errores pequeños y paso 2 el extremo es ±6, no ±12 (revisión final)."""
    small = [{'event': '2023-23J', 'event_date': '2023-07-23', 'days': 7, 'Derecha': -3.9, 'Izquierda': 3.1},
             {'event': '2023-23J', 'event_date': '2023-07-23', 'days': 9, 'Derecha': 1.2, 'Izquierda': -0.8}]
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], rings: [2, 5], interval: 2})', small)
    rings = [s for s in option['series'] if s['type'] == 'line' and 'endLabel' in s]
    assert [r['endLabel']['formatter'] for r in rings] == ['±2', '±5']
    assert option['xAxis']['max'] <= 6 and option['xAxis']['max'] == 6 and option['yAxis']['min'] == -6
    # by default the three rings and the reach of ±10
    option = run_js('b.bullseyeOption(rows, {blocks: ["Derecha", "Izquierda"], interval: 2})', small)
    rings = [s for s in option['series'] if s['type'] == 'line' and 'endLabel' in s]
    assert [r['endLabel']['formatter'] for r in rings] == ['±2', '±5', '±10'] and option['xAxis']['max'] == 12


def test_scatter_diagonal_and_fixed_axes():
    option = run_js('sc.scatterOption([{x: 1, y: 2, name: "a"}], {x: "x", y: "y", name: "name", diagonal: true, axes: {xMin: -10, xMax: 15, yMin: -5, yMax: 15, interval: 5}})')
    assert option['xAxis']['min'] == -10 and option['yAxis']['interval'] == 5 and option['series'][-1]['data'] == [[-10, -10], [15, 15]]


def test_consensus_option_draws_the_gap_and_names_both_axes_over_symmetric_axes():
    """El gráfico «frente a las demás encuestadoras» del perfil (`bullseye-wire.js: consensusOption`): un punto por
    elección con `gap` (el error en la ventaja de la izquierda sobre la derecha, Luis 2026-11-06) y `others`, nombrado
    evento-ámbito, ejes simétricos al primer múltiplo de 5, la diagonal y los dos ejes nombrados con la ventaja (la
    imagen descargada se lee sola). Sin `gap` o sin `others` la elección no tiene punto."""
    rows = [dict(ROWS[0], gap=-1.4, others=-0.51), dict(ROWS[1], gap=3.5, others=7.2), dict(ROWS[2], gap=None, others=1.0),
            dict(ROWS[3], gap=-10.7, others=None)]
    option = run_js('bw.consensusOption(rows, "Izquierda", "Derecha", "GAD3")', rows=rows)
    points = option['series'][0]['data']
    assert [p['name'] for p in points] == ['2023-23J-es', '2019-10N-es'] and points[0]['value'] == [-0.51, -1.4]
    assert points[1]['itemStyle'] == {'color': '#1d4f86'} and all('borderColor' not in p.get('itemStyle', {}) for p in points)
    assert option['xAxis']['min'] == -10 and option['yAxis']['max'] == 10 and option['xAxis']['interval'] == 5
    assert option['xAxis']['name'] == 'Media de las demás casas, error en Izquierda − Derecha'
    assert option['yAxis']['name'] == 'GAD3, error en Izquierda − Derecha'
    assert option['series'][-1]['data'] == [[-10, -10], [10, 10]]


def test_scatter_with_fit_and_diagonal_draws_two_dashed_lines_over_fixed_axes():
    """The cloud of the rating check (/metodo/rating): the points, the fitted line and the diagonal of the axes."""
    rows = [{'pollster': 'GAD3', 'd_prev': -0.35, 'd_obs': -0.41}, {'pollster': 'CIS', 'd_prev': 1.2, 'd_obs': 2.5}]
    option = run_js('sc.scatterOption(rows, {x: "d_prev", y: "d_obs", name: "pollster", diagonal: true, '
                    'fit: [[-1.29, -0.53], [1.3, 0.61]], axes: {xMin: -5, xMax: 5, yMin: -5, yMax: 5, interval: 1}, '
                    'xName: "Diferencial previsto", symbolSize: 5})', rows=rows)
    points, fit, diagonal = option['series']
    assert points['type'] == 'scatter' and [item['name'] for item in points['data']] == ['GAD3', 'CIS']
    assert points['symbolSize'] == 5  # hundreds of points: smaller than the default
    assert fit['type'] == 'line' and fit['data'] == [[-1.29, -0.53], [1.3, 0.61]]
    assert fit['lineStyle']['type'] == 'dashed'
    assert diagonal['type'] == 'line' and diagonal['data'] == [[-5, -5], [5, 5]] and diagonal['silent'] is True
    assert option['xAxis']['min'] == -5 and option['yAxis']['max'] == 5
    assert option['xAxis']['name'] == 'Diferencial previsto'


def test_scatter_y_name_titles_the_vertical_axis_and_makes_room_for_it():
    """`yName` titles the y axis (rotated, beside the ticks) and widens the left margin; without it (the CERA
    study) the axis has no name and the margin stays as it was."""
    rows = [{'pollster': 'GAD3', 'd_prev': -0.35, 'd_obs': -0.41}]
    named = run_js('sc.scatterOption(rows, {x: "d_prev", y: "d_obs", name: "pollster", '
                   'xName: "Diferencial previsto", yName: "Diferencial observado"})', rows=rows)
    assert named['yAxis']['name'] == 'Diferencial observado' and named['yAxis']['nameLocation'] == 'middle'
    assert named['yAxis']['nameRotate'] == 90
    plain = run_js('sc.scatterOption(rows, {x: "d_prev", y: "d_obs", name: "pollster"})', rows=rows)
    assert plain['yAxis'].get('name', '') == '' and named['grid']['left'] > plain['grid']['left'] == 8


def test_catalog_orders_the_block_view_left_rest_right_and_paints_otros_grey():
    cat = 'new c.Catalog({parties: [{name: "PNV", color: "#00ff00"}], bmaps: {blocks: {Otros: ["PNV"]}}})'
    assert run_js('%s.orderBlocks(["Derecha", "Otros", "Izquierda", "Separatista"])' % cat) == [
        'Izquierda', 'Otros', 'Derecha', 'Separatista']
    assert run_js('%s.blockColor("Otros")' % cat) == '#9e9e9e'


BARS = [{'short': 'GEN 77', 'label': 'Generales 1977', 'value': -1.82, 'general': True}, {'short': 'MD 21', 'label': 'Madrid 2021', 'value': 3.99, 'general': False},
        {'short': 'AN 18', 'label': 'Andalucía 2018', 'value': 8.77, 'general': False}]


def test_error_bars_option_colors_by_sign_scales_the_axis_and_marks_the_mean():
    option = run_js('er.errorBarsOption(%s, {mean: 0.47, rotate: 90})' % json.dumps(BARS))
    data = option['series'][0]['data']
    assert option['xAxis']['data'] == ['GEN 77', 'MD 21', 'AN 18'] and option['xAxis']['axisLabel']['rotate'] == 90 and option['xAxis']['axisLabel']['fontSize'] == 9
    assert [d['itemStyle']['color'] for d in data] == ['#d62728', '#1d4f86', '#1d4f86'] and [d['itemStyle']['opacity'] for d in data] == [1, 0.55, 0.55]
    assert (option['yAxis']['min'], option['yAxis']['max'], option['yAxis']['interval']) == (-10, 10, 2)
    assert option['series'][0]['markLine']['data'][0]['yAxis'] == 0.47
    labels = run_js('(() => { const o = er.errorBarsOption(%s); const f = o.xAxis.axisLabel.formatter; return [f("GEN 77", 0), f("MD 21", 1)]; })()' % json.dumps(BARS))
    assert labels == ['{bold|GEN 77}', 'MD 21']
    small = run_js('er.errorBarsOption(%s, {yMin: 5, step: 2.5})' % json.dumps(BARS[:2]))
    assert (small['yAxis']['min'], small['yAxis']['max'], small['yAxis']['interval']) == (-5, 5, 2.5) and 'markLine' not in small['series'][0]


def test_error_strip_option_lists_the_parties_with_their_means():
    data = {'rows': [{'party': 'PSOE', 'label': 'Generales 2023', 'value': -3.42}, {'party': 'PP', 'label': 'Generales 2023', 'value': 1.15}, {'party': 'PP', 'label': 'Madrid 2021', 'value': -3.78}],
            'means': {'PSOE': -0.12, 'PP': 0.02}, 'order': ['PP', 'PSOE']}
    option = run_js('er.errorStripOption(%s)' % json.dumps(data))
    assert option['yAxis']['data'] == ['PP', 'PSOE'] and (option['xAxis']['min'], option['xAxis']['max'], option['xAxis']['interval']) == (-8, 8, 2)
    points = option['series'][0]['data']
    assert [p['value'] for p in points] == [[-3.42, 'PSOE'], [1.15, 'PP'], [-3.78, 'PP']] and points[0]['itemStyle']['color'] == '#d62728' and points[1]['itemStyle']['color'] == '#1d4f86'
    assert [m['value'] for m in option['series'][1]['data']] == [[0.02, 'PP'], [-0.12, 'PSOE']] and option['series'][1]['symbol'] == 'rect'
    assert option['series'][0]['markLine']['data'][0]['xAxis'] == 0


def test_error_strip_option_widens_the_axis_to_the_largest_error():
    """ECharts recorta los puntos fuera de la rejilla: un error de +8,77 (Andalucía 2018) abre el eje a ±10."""
    data = {'rows': [{'party': 'Izquierda', 'label': 'Andalucía 2018', 'value': 8.77},
                     {'party': 'Izquierda', 'label': 'Generales 2023', 'value': -1.2}],
            'means': {'Izquierda': 3.79}, 'order': ['Izquierda']}
    option = run_js('er.errorStripOption(%s)' % json.dumps(data))
    assert (option['xAxis']['min'], option['xAxis']['max'], option['xAxis']['interval']) == (-10, 10, 2)
    assert [p['value'] for p in option['series'][0]['data']] == [[8.77, 'Izquierda'], [-1.2, 'Izquierda']]


def test_dumbbell_draws_one_custom_series_with_a_colour_per_row():
    rows = [{'label': 'GESOP · 2015', 'error_legal': 2.71, 'error_ban': 1.57}, {'label': 'IMOP · 19 abr.', 'error_legal': 1.19, 'error_ban': 1.95}, {'label': 'X', 'error_legal': 1.0, 'error_ban': 1.0}]
    option = run_js('db.dumbbellOption(rows)', rows=rows)
    assert option['yAxis']['inverse'] is True and option['yAxis']['data'] == ['GESOP · 2015', 'IMOP · 19 abr.', 'X']
    assert option['xAxis']['min'] == 0 and option['xAxis']['max'] == 3.5 and option['xAxis']['name'] == 'error medio por partido (puntos)'
    series = option['series']
    assert len(series) == 1 and series[0]['type'] == 'custom'
    colours = [d['itemStyle']['color'] for d in series[0]['data']]
    assert colours[0] != colours[1] and colours[2] not in (colours[0], colours[1])


def test_dumbbell_axis_grows_with_the_errors():
    option = run_js('db.dumbbellOption(rows)', rows=[{'label': 'A', 'error_legal': 4.2, 'error_ban': 3.9}])
    assert option['xAxis']['max'] == 4.5


CHANCE = json.load(open(os.path.join(ROOT, 'tests', 'fixtures', 'bundle', 'rebano-chance.json'),
                        encoding='utf-8'))['data']['chance']


def test_chance_option_draws_the_null_histogram_and_marks_the_observed():
    option = run_js('ch.chanceOption(%s)' % json.dumps(CHANCE))
    bars = option['series'][0]
    assert len(bars['data']) == 28 and option['xAxis']['type'] == 'value'
    # the axis covers the bins and the observed value with a margin of two bins
    assert option['xAxis']['min'] <= -26.3 - 2 and option['xAxis']['max'] >= 16 + 2
    assert option['xAxis']['min'] >= -30 and option['xAxis']['max'] <= 20
    # every bar spans exactly its bin, in %
    assert [bar['value'][:3] for bar in bars['data'][:2]] == [[-12, -11, 2], [-11, -10, 8]]
    assert sum(bar['value'][2] for bar in bars['data']) == 20000
    marked = [series for series in option['series'] if 'markLine' in series]
    line = marked[0]['markLine']
    assert line['data'][0]['xAxis'] == pytest.approx(-26.3) and line['lineStyle']['color'] == '#1d4f86'
    assert 'observado −26 %' in json.dumps(option, ensure_ascii=False)
    assert option['xAxis']['name'] == 'cambio de la separación entre el resto del ciclo y las tres últimas semanas'
    assert option['yAxis']['name'] == 'barajas'


def test_chance_option_labels_the_axis_and_the_tooltip():
    texts = run_js('(() => { const o = ch.chanceOption(%s); return {axis: [-20, 0, 10].map((x) => '
                   'o.xAxis.axisLabel.formatter(x)), tip: o.tooltip.formatter({value: o.series[0].data[0].value}), '
                   'mark: o.series[0].markLine.label.formatter}; })()' % json.dumps(CHANCE))
    assert texts['axis'] == ['−20 %', '0 %', '+10 %']
    assert texts['tip'] == 'de −12 a −11 %: 2 barajas'
    assert texts['mark'] == 'observado −26 %'


def test_chance_option_keeps_an_observed_value_beyond_the_bins_in_sight():
    rise = dict(CHANCE, change=0.4)
    option = run_js('ch.chanceOption(%s)' % json.dumps(rise))
    assert option['xAxis']['max'] >= 42 and option['xAxis']['min'] <= -14
    assert run_js('ch.chanceOption({null: {bins: []}, change: null}).series.length') >= 1
    # over a phone the name of the axis goes in two lines (ECharts cuts a long axis name instead of wrapping it)
    narrow = run_js('ch.chanceOption(%s, {narrow: true}).xAxis.name' % json.dumps(CHANCE))
    assert narrow == 'cambio de la separación entre el resto del ciclo\ny las tres últimas semanas'



def test_bullseye_tooltips_take_the_decimals_asked_for():
    """La diana escribe el error de cada bloque con un decimal salvo que se le pidan más: la página de una elección
    pide dos (Luis, 2026-12-02); la ficha de una encuestadora y el análisis del CIS siguen con uno."""
    rows = [{'event': 'GAD3', 'event_date': '2026-11-29', 'days': 10, 'Derecha': -0.19, 'Izquierda': 1.56}]
    tip = ('(() => {{ const o = b.bullseyeOption(rows, {{blocks: ["Derecha", "Izquierda"]{}}}); '
           'return o.tooltip.formatter({{data: {{row: rows[0]}}}}); }})()')
    one, two = run_js(tip.format(''), rows), run_js(tip.format(', digits: 2'), rows)
    assert 'Derecha: -0,2' in one and 'Izquierda: 1,6' in one
    assert 'Derecha: -0,19' in two and 'Izquierda: 1,56' in two
