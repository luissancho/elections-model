"""Tests de la síntesis del estudio `perfil-voto` (`mtpy/lib/studies/profile/data.py`)."""
import os

import pandas as pd
import pytest

from mtpy.core.io import FileSystem
from mtpy.lib.studies.profile.data import (
    MICRODATA_FILE, PARAMS_FILE, RESPONDENTS_FILE, MissingInput, load_params, read_microdata, read_respondents,
    write_respondents
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS_KEYS = ('study', 'fieldwork', 'scope', 'election', 'previous', 'columns', 'vote_codes', 'recall_codes',
               'prob_columns', 'cooking', 'variables', 'votes', 'alpha', 'correction', 'published')

# Microdatos en el formato del CIS: BOM, `;`, cabeceras «NOMBRE: descripción», coma decimal y columnas de sobra
RAW = ('﻿ESTU: Código del estudio;REGISTRO: Número de registro;SEXO: Sexo;OTRA: Columna que no sirve;'
       'PESO: Ponderación del cuestionario\n'
       '3584;1;1;7;1,25\n'
       '3584;2;2;8;0,5\n'
       '3584;3;1;9;2\n')


def tiny_params():
    return {'columns': ['REGISTRO', 'SEXO', 'PESO']}


def files_with(tmp_path, raw=RAW):
    path = tmp_path / 'files' / MICRODATA_FILE
    path.parent.mkdir(parents=True)
    path.write_text(raw, encoding='utf-8')
    return FileSystem(str(tmp_path / 'files'))


def test_read_microdata_keeps_the_params_columns_as_numbers(tmp_path):
    frame = read_microdata(files_with(tmp_path), tiny_params())
    assert list(frame.columns) == ['REGISTRO', 'SEXO', 'PESO']
    assert frame['PESO'].tolist() == [1.25, 0.5, 2.0]
    assert frame['REGISTRO'].tolist() == [1, 2, 3]


def test_write_then_read_respondents_round_trips(tmp_path):
    files = files_with(tmp_path)
    data = FileSystem(str(tmp_path / 'data'))
    assert write_respondents(files, data, tiny_params()) == 3
    out = read_respondents(data)
    expected = read_microdata(files, tiny_params())
    pd.testing.assert_frame_equal(out, expected)
    assert os.path.isfile(tmp_path / 'data' / RESPONDENTS_FILE)


def test_write_respondents_without_microdata_names_the_file(tmp_path):
    files = FileSystem(str(tmp_path / 'files'))
    with pytest.raises(MissingInput, match=r'cis/3584/csv/3584_num\.csv'):
        write_respondents(files, FileSystem(str(tmp_path / 'data')), tiny_params())


def test_read_microdata_names_a_missing_column(tmp_path):
    with pytest.raises(MissingInput, match='NOEXISTE'):
        read_microdata(files_with(tmp_path), {'columns': ['REGISTRO', 'NOEXISTE']})


def test_params_file_has_every_key_and_its_references_are_categories():
    params = load_params(FileSystem(os.path.join(REPO, 'data')))
    assert PARAMS_FILE == 'perfil-voto/params.json'
    for key in PARAMS_KEYS:
        assert key in params, key
    assert params['study'] == 3584 and params['scope'] == 'es' and params['correction'] == 'holm'
    assert params['cooking'] == {'turnout_min': 9, 'prob_min': 6, 'recall_min_n': 25, 'result_min_n': 15,
                                 'factor_bounds': [0.2, 5]}
    assert params['votes'] == ['PP', 'PSOE', 'VOX', 'FA', 'Izquierda', 'Derecha']
    assert len(params['variables']) == 10
    for name, spec in params['variables'].items():
        labels = spec['categories'].values() if isinstance(spec['categories'], dict) else spec['categories']
        assert spec['reference'] in labels, name
        assert spec['column'] in params['columns'], name
    assert params['variables']['edad']['reference'] == '45-54'
    assert len(params['variables']['edad']['categories']) == len(params['variables']['edad']['cuts']) + 1
    assert all(column in params['columns'] for column in params['prob_columns'])
    assert params['published']['n'] == 45074 and len(params['published']['candidatures']) == 18
