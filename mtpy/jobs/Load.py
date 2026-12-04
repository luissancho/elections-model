from ..core.worker import SequenceJob
from ..lib.load import YEARS_WITH_OVERWRITE
from ..lib.publish.common import resolve_scopes


class Load(SequenceJob):
    """
    Load the Wikipedia polls of an election into the database (the sequence of
    ``notebooks/data-load/PollsLoadWikipedia.ipynb``), scope by scope: read the article, check that every name is
    mapped, build and select the series, save them and compute their weights (`load.load_polls`).

    The load stops, without saving anything, when a party, pollster or sponsor of the article has no mapping; the
    result line names them. With ``force`` the unmapped pollsters and sponsors are added to the catalogues (with a
    warning to review their type) and the article is read again; parties are never added. By default the new polls
    are saved and those that changed in the article are written again (see below); with ``overwrite`` the whole
    cycle is replaced. With ``dry_run`` the article is read and
    checked but nothing is written (the line says what would be added). ``years`` cannot be combined with
    ``overwrite``, which would delete the other years of the cycle. The event is the ``event_date`` given or, by
    default, the next election of each scope. With ``scopes`` ``'all'``, a scope without an upcoming event or whose
    event has no polls article is skipped; named explicitly, it fails. Scopes are isolated: one that fails never
    stops the others (unless ``stop_on_error``), and the job exits with an error at the end if any failed.

    The action ``params`` rewrites, for every election of each scope, the ``parties`` (``event``, ``polls``) and
    the ``bmaps`` (``main``, ``blocks``, ``vs``) of ``data/params.json`` from the polls, the results and the block
    of each party (`load.load_params`); the other keys of each election (``smap``, ``threshold``, ``max``,
    ``min``...) are kept as they are and an election without polls nor results is left untouched. With ``dry_run``
    nothing is written and every key that would change is reported at level 1. ``event_date``, ``overwrite``,
    ``force`` and ``years`` do not apply to it.

    The action ``majority`` takes the frozen snapshot of the published run of the scope for the study of the CERA
    vote and writes ``data/cera/majority.json`` (`mtpy.lib.studies.cera.snapshot.take_snapshot`): it rebuilds the run
    (``run_id``, the latest by default), refuses unless the rebuilt run equals the published one, and refuses to
    replace an existing file unless ``overwrite``. With ``dry_run`` it does all the checks and writes nothing. It
    writes a file of the repository, so it runs on the laptop only (the ECS launcher refuses it). Its result line
    says ``saved`` (the file was written), ``checked`` (a dry run that passed every check), ``refused`` (a check
    failed, with the reason; nothing written) or ``failed`` (any other error). ``overwrite`` applies to every action
    of ``what`` that takes it: ``what: ["polls", "majority"]`` with ``overwrite`` replaces both the cycle of polls
    and the snapshot.

    The action ``respondents`` writes ``data/perfil-voto/respondents.csv``, the synthesis of the CIS survey 3584 for
    the study ``perfil-voto`` (`mtpy.lib.studies.profile.data.write_respondents`), from the raw microdata in
    ``files/cis/3584/csv/``; it fails with a message naming the file when they are not there. With ``dry_run`` it
    reads and counts the microdata and writes nothing. The study is national, so a scope other than ``es`` is
    skipped. It reads the local ``files/`` and writes a file of the repository: laptop only (the ECS launcher
    refuses it).

    The console output has the four levels of ``publish``: 0, the header and the final summary; 1, also
    ``[i/n] scope: empezando``, the names block, the warnings and the result line of each scope; 2, also one line
    per phase with its seconds and the skipped names; 3, also the own output of the loader and the ``Computer``
    (which receive ``verbose - 2``). Below the result line of a scope comes one line per poll that the database did
    not have (``es: + 40dB / El País, 2026-11-10 → 2026-11-12``: pollster, sponsor and fieldwork), also in the
    final summary and the alert, and so in ``update``; in a dry run they are the polls that would be saved.

    Every load also compares what the article says with the polls already in the database (`load.poll_changes`:
    first day of fieldwork, sample, context type and, party by party, share and seats) and lists below the new
    polls: one line per poll that the article gives differently, with each
    difference (``es: ~ 40dB / Prisa, 2026-11-10 → 2026-11-14: muestra — → 2000; + SALF 1,8; PP escaños — →
    125–136``); a new poll that takes the place of one no longer in the article, because its sponsor or its last
    day changed, says so (``es: + SW Demoscopia / La Séptima, 2026-10-26 → 2026-11-13 (sustituye a 2026-10-26 →
    2026-11-06)``); and one line per poll of the database that the article no longer has (``es: - Hamalgama /
    OKdiario, 2026-10-20 → 2026-10-22``; not with ``years``, which reads the article in part). A load without
    ``overwrite`` then updates the database on its own: the polls that changed are deleted and saved again with
    the new ones, and a poll that a new one replaces is deleted; the result line says ``1 updated`` and
    ``update`` computes and publishes again. A poll the article no longer has is only reported, never deleted
    (``overwrite`` does that). With more than 10 changed and replaced polls in one load, or more than half of the cycle
    (`load.update_limit`), none is touched: a
    warning says so and the line says ``changed`` (as in a dry run), since so many changes point to a problem
    with the article or its reading. With ``overwrite`` the lines are the changes the rewrite has made. A line
    gives at most 6 differences and a scope lists at most 10 changed and 10 removed polls (``… y 3 más``, ``es: ~ …
    y 3 sondeos más``); the result line always has the full counts.

    Examples
    --------
    From the command line::

        python job.py load '{"scopes":["es"],"overwrite":true}'
        python job.py load '{"scopes":["es"],"force":true}'
        python job.py load '{"scopes":["es"],"event_date":"2023-07-23","overwrite":true}'
        python job.py load '{"scopes":"all","dry_run":true,"verbose":2}'
        python job.py load '{"what":"params","scopes":"all"}'
        python job.py load '{"what":"params","scopes":"all","dry_run":true}'
        python job.py load '{"what":"majority","dry_run":true}'
        python job.py load '{"what":"majority"}'
        python job.py load '{"what":"majority","run_id":"<run>","overwrite":true}'
        python job.py load '{"what":"respondents"}'
        python job.py load '{"what":"respondents","dry_run":true}'

    In Docker (JSON without spaces)::

        RUN_JOB='load {"scopes":["es"],"overwrite":true}'
    """

    sequence = {'load': ['polls', 'params', 'majority', 'respondents']}
    default_action = 'update'
    stop_on_error = False
    chunk_noun = 'scopes'
    WHAT = ('polls', 'params', 'majority', 'respondents')

    def run(self, what=('polls',), scopes=('es',), event_date=None, overwrite=False, force=False, years=None,
            dry_run=False, verbose=1, loader=None, computer=None, catalogues=None, params_loader=None,
            run_id=None, snapshotter=None, writer=None, stop_on_error=None, **kwargs):
        """
        Run the requested loads.

        Parameters
        ----------
        what : str or list of str, default ('polls',)
            Actions to run, in order: ``polls`` (the Wikipedia polls of the next election), ``params`` (the
            ``parties`` and ``bmaps`` of every election of the scope in ``data/params.json``, `load.load_params`)
            ``majority`` (the snapshot ``data/cera/majority.json`` of the published run, laptop only) and
            ``respondents`` (the synthesis ``data/perfil-voto/respondents.csv`` of the CIS microdata, laptop only).
        scopes : str or list of str, default ('es',)
            Scopes to load, or ``'all'`` (see ``publish.resolve_scopes``).
        event_date : str, optional
            Election day (``YYYY-MM-DD``) to load; the next election of each scope by default. Only ``polls``.
        overwrite : bool, default False
            With ``polls``, replace the whole cycle instead of saving only the new polls; with ``majority``, replace
            an existing snapshot. ``params`` ignores it.
        force : bool, default False
            Add the unmapped pollsters and sponsors to the catalogues and go on. Only ``polls``.
        years : list of str, optional
            Years of the article to read (as ``'2026'``; numbers are converted), all by default. Not allowed
            together with ``overwrite``. Only ``polls``.
        dry_run : bool, default False
            Read and check without writing anything; ``params`` reports every key that would change.
        verbose : int, default 1
            Verbosity of the console output: 0 to 3, see the class docstring.
        loader, computer, catalogues : callable, optional
            Factories and helper passed to `load.load_polls`; the real ones by default (for tests).
        params_loader : callable, optional
            Replacement of `load.load_params` (for tests).
        run_id : str, optional
            Published run to freeze; the latest one by default. Only ``majority``.
        snapshotter : callable, optional
            Replacement of `take_snapshot` (for tests). Only ``majority``.
        writer : callable, optional
            Replacement of the write of the synthesis (for tests). Only ``respondents``.
        stop_on_error : bool, optional
            Stop at the first failed scope instead of going on with the others; ``False`` by default.
        **kwargs
            Ignored extra job arguments.

        Returns
        -------
        dict
            With one action, ``{scope: result}``: the figures of `load.load_polls` or `load.load_params`
            (``status`` ``loaded`` or ``checked``) or of `take_snapshot` (``saved`` or ``checked``; ``refused``
            with the ``reason`` when a check fails), or ``status`` ``failed`` (``skipped`` with ``'all'``, see the
            class docstring) with the ``reason``; always the ``warnings`` raised. With several actions,
            ``{scope: {action: result}}``.

        Raises
        ------
        ValueError
            If ``what`` holds an unknown action, ``years`` comes with ``overwrite``, there are no scopes to run
            (``load: no scopes to run``) or ``stop_on_error`` is not true or false (``stop_on_error must be true or
            false``).
        RuntimeError
            If any scope failed (raised after the summary and the alert).
        """
        whats = [what] if isinstance(what, str) else list(what)
        for item in whats:
            if item not in self.WHAT:
                raise ValueError('load: unknown what "{}" (expected one of {})'.format(item, ', '.join(self.WHAT)))
        if years and overwrite:
            raise ValueError(YEARS_WITH_OVERWRITE)
        if years is not None:
            years = [str(year) for year in years]

        targets = resolve_scopes(scopes)
        if not targets:
            raise ValueError('load: no scopes to run')

        super().run(select=['load.' + item for item in whats], action='rebulk' if overwrite else 'update',
                    chunks=targets, stop_on_error=stop_on_error, event_date=event_date, force=force, years=years,
                    dry_run=dry_run, verbose=verbose, loader=loader, computer=computer, catalogues=catalogues,
                    params_loader=params_loader, run_id=run_id, snapshotter=snapshotter, writer=writer,
                    skip_missing=scopes == 'all')

        results = {}
        for (key, scope), result in self.results.items():
            results.setdefault(scope, {})[key.split('.', 1)[1]] = result

        if len(whats) == 1:
            return {scope: by_action[whats[0]] for scope, by_action in results.items()}
        return results
