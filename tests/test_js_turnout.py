"""Vista de participación de «Resultado por territorio» en la página de una elección (`web/dist/js/turnout.js`),
comprobada con `node` (se salta sin él)."""
import json
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TURNOUT_JS = pathlib.Path(ROOT, 'web', 'dist', 'js', 'turnout.js').as_uri()

pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='node no disponible')

CYL = {'code': 7, 'name': 'Castilla y León'}
REGIONS = [
    {'id': 28, 'name': 'Madrid', 'community': {'code': 13, 'name': 'Comunidad de Madrid'},
     'participation': {'registered': 5000000, 'voters': 3500000, 'valid': 3460000, 'blank': 20000, 'invalid': 40000}},
    {'id': 42, 'name': 'Soria', 'community': CYL,
     'participation': {'registered': 70000, 'voters': 49000, 'valid': 48500, 'blank': 900, 'invalid': 500}},
    {'id': 47, 'name': 'Valladolid', 'community': CYL,
     'participation': {'registered': 430000, 'voters': 301000, 'valid': 298000, 'blank': 3000, 'invalid': 3000}},
]


def run_js(expr, regions=REGIONS):
    script = 'import * as t from "{}"; const r = {}; console.log(JSON.stringify({}));'.format(
        TURNOUT_JS, json.dumps(regions), expr)
    out = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_turnout_rows_by_district():
    rows = run_js('t.turnoutRows(r, "prov")')
    assert [row['name'] for row in rows] == ['Madrid', 'Soria', 'Valladolid'] and rows[0]['id'] == 28
    assert rows[0]['values'] == {'registered': 5000000, 'voters': 3500000, 'turnout': 70.0, 'blank_pct': 0.58,
                                 'invalid_pct': 1.14}


def test_turnout_rows_by_community_add_up_the_counts():
    rows = run_js('t.turnoutRows(r, "ccaa")')
    assert [row['name'] for row in rows] == ['Comunidad de Madrid', 'Castilla y León'] and rows[1]['id'] is None
    assert rows[1]['values'] == {'registered': 500000, 'voters': 350000, 'turnout': 70.0, 'blank_pct': 1.13,
                                 'invalid_pct': 1.0}


def test_a_community_with_a_district_without_counts_keeps_them_empty():
    regions = REGIONS[:2] + [dict(REGIONS[2], participation=None)]
    rows = run_js('t.turnoutRows(r, "ccaa")', regions)
    assert rows[1]['values'] == {'registered': None, 'voters': None, 'turnout': None, 'blank_pct': None,
                                 'invalid_pct': None}
    assert run_js('t.turnoutRows(r, "prov")', regions)[2]['values']['turnout'] is None


def test_turnout_values_of_the_whole_scope_and_the_columns():
    assert run_js('t.turnoutValues(null)') == {'registered': None, 'voters': None, 'turnout': None, 'blank_pct': None,
                                               'invalid_pct': None}
    assert [c['key'] for c in run_js('t.TURNOUT_COLUMNS')] == ['registered', 'voters', 'turnout', 'blank_pct', 'invalid_pct']
