"""
Inputs of the study «Quién votó a quién el 29-N» (`data/perfil-voto/`).

The raw microdata of the CIS survey 3584 live in `files/cis/3584/` (git-ignored, laptop only). The synthesis is one CSV
with a row per respondent and the original CIS codes of the columns the study needs (`respondents.csv`), plus the
parameters of the study (`params.json`). Every function here only reads and writes those files.
"""
import json

import pandas as pd

from ....core.io import FileSystem

PARAMS_FILE = 'perfil-voto/params.json'
RESPONDENTS_FILE = 'perfil-voto/respondents.csv'
MICRODATA_FILE = 'cis/3584/csv/3584_num.csv'
STUDY_SCOPE = 'es'


class MissingInput(Exception):
    """An input file of the study is missing (or lacks a column): the message names it."""


def load_params(data: FileSystem) -> dict:
    """
    Read the parameters of the study.

    Parameters
    ----------
    data : FileSystem
        The file system rooted at `data/`.

    Returns
    -------
    dict
        The content of `perfil-voto/params.json`.

    Raises
    ------
    MissingInput
        If the file does not exist.
    """
    if not data.exists(PARAMS_FILE):
        raise MissingInput('missing {}'.format(data.get_path(PARAMS_FILE)))
    with open(data.get_path(PARAMS_FILE), encoding='utf-8') as fh:
        return json.load(fh)


def read_microdata(files: FileSystem, params: dict) -> pd.DataFrame:
    """
    Read the raw CIS microdata, restricted to the columns of the study.

    The file is UTF-8 with a byte-order mark, separated by `;`, with decimal comma and headers written as
    ``NAME: description``, which are cut at the colon.

    Parameters
    ----------
    files : FileSystem
        The file system rooted at `files/`.
    params : dict
        The parameters of the study; ``params['columns']`` are the columns kept, in that order.

    Returns
    -------
    pd.DataFrame
        One row per interview, numeric columns.

    Raises
    ------
    MissingInput
        If the microdata file does not exist or lacks any of the columns.
    """
    if not files.exists(MICRODATA_FILE):
        raise MissingInput('missing {} (looked in {})'.format(MICRODATA_FILE, files.get_path(MICRODATA_FILE)))
    frame = pd.read_csv(files.get_path(MICRODATA_FILE), sep=';', encoding='utf-8-sig', decimal=',',
                        low_memory=False)
    frame.columns = [str(name).split(':', 1)[0].strip() for name in frame.columns]
    missing = [name for name in params['columns'] if name not in frame.columns]
    if missing:
        raise MissingInput('{} has no column {}'.format(MICRODATA_FILE, ', '.join(missing)))
    return frame[list(params['columns'])].reset_index(drop=True)


def write_respondents(files: FileSystem, data: FileSystem, params: dict) -> int:
    """
    Write the synthesis `perfil-voto/respondents.csv` from the raw microdata.

    The file is a plain CSV (`,` separator, decimal point) with the original CIS codes.

    Parameters
    ----------
    files : FileSystem
        The file system rooted at `files/`, where the microdata are.
    data : FileSystem
        The file system rooted at `data/`, where the file is written.
    params : dict
        The parameters of the study.

    Returns
    -------
    int
        The number of rows written.

    Raises
    ------
    MissingInput
        If the microdata are missing (see `read_microdata`).
    """
    frame = read_microdata(files, params)
    frame.to_csv(data.get_path(RESPONDENTS_FILE, force=True), index=False)
    return len(frame)


def read_respondents(data: FileSystem) -> pd.DataFrame:
    """
    Read the synthesis written by `write_respondents`.

    Parameters
    ----------
    data : FileSystem
        The file system rooted at `data/`.

    Returns
    -------
    pd.DataFrame
        One row per respondent, numeric columns.

    Raises
    ------
    MissingInput
        If the file does not exist.
    """
    if not data.exists(RESPONDENTS_FILE):
        raise MissingInput('missing {}'.format(data.get_path(RESPONDENTS_FILE)))
    return pd.read_csv(data.get_path(RESPONDENTS_FILE))
