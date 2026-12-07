import time

from ...core.app import App
from ...jobs.progress import counted, notes_suffix
from ..base import ScopePipeline
from .Polls import STEPS


class Respondents(ScopePipeline):
    """
    Write the synthesis of the CIS survey for the study ``perfil-voto`` (``data/perfil-voto/respondents.csv``,
    `mtpy.lib.studies.profile.data.write_respondents`) from the raw microdata in ``files/cis/3584/``.

    The chunk is the scope; the study is national, so any other scope than `STUDY_SCOPE` is skipped. Every outcome is
    a result dict: a missing input or any other exception is a ``failed`` result, so nothing raises. The write
    replaces the file each time; with ``dry_run`` the microdata are read and counted and nothing is written.
    """

    label = 'respondents'
    steps = STEPS
    pipes = {'update': {'Setup': ['prepare'], 'Load': ['write']},
             'rebulk': {'Setup': ['prepare'], 'Load': ['write']}}

    def start(self, dry_run=False, **kwargs) -> None:
        """Set the run and print the header ``load respondents: n ámbitos[ · dry run]``."""
        super().start(**kwargs)
        self._say('load respondents: {}{}'.format(counted(self.total, 'ámbito', 'ámbitos'),
                                                  ' · dry run' if dry_run else ''))

    def prepare_task(self, chunk=None, position=(1, 1), **kwargs):
        """Create and start the progress of the scope."""
        self.start_progress(chunk, position)

    def write_task(self, chunk=None, dry_run=False, writer=None, **kwargs):
        """
        Write the synthesis for one scope, converting every outcome into a result dict (``self.result``).

        Parameters
        ----------
        chunk : str
            Scope to load.
        dry_run : bool
            Read the microdata without writing the file.
        writer : callable, optional
            Replacement of the real write, called as ``writer(save=...)`` and returning the number of rows (for
            tests); by default the microdata are read from ``App.get_().fspath`` (the local ``files/``) and the file
            is written under ``App.get_().data``.

        Notes
        -----
        The result is ``{'status': 'saved' | 'checked', 'action': 'respondents', 'rows', 'seconds'}``,
        ``{'status': 'skipped', 'reason'}`` for a scope other than the study's, or the ``failed`` result of
        `collect` for any exception (a missing microdata file included).
        """
        from ...core.io import FileSystem
        from ...lib.studies.profile.data import STUDY_SCOPE, load_params, read_microdata, write_respondents

        def real(save):
            """Read the microdata and, when saving, write the respondents file; the number of rows."""
            app = App.get_()
            params = load_params(app.data)
            files = FileSystem(app.fspath)
            return write_respondents(files, app.data, params) if save else len(read_microdata(files, params))

        def work():
            """Run the action for the scope, or skip a scope other than the study's."""
            if chunk != STUDY_SCOPE:
                return {'status': 'skipped', 'action': 'respondents',
                        'reason': 'the study is national ({})'.format(STUDY_SCOPE)}
            started = time.time()
            rows = (writer or real)(save=not dry_run)
            return {'status': 'checked' if dry_run else 'saved', 'action': 'respondents', 'rows': rows,
                    'seconds': {'total': time.time() - started}}

        self.result = self.collect(chunk, work, action='respondents')

    def line_of(self, chunk, result, **kwargs):
        """Format the summary line of one scope result."""
        if result['status'] in ('failed', 'skipped'):
            return '{}: respondents {} ({})'.format(chunk, result['status'], result['reason']) + notes_suffix(result)

        return '{}: respondents {} ({} rows{}) in {:.0f} s'.format(
            chunk, result['status'], result['rows'], ', dry run' if result['status'] == 'checked' else '',
            result['seconds']['total']) + notes_suffix(result)
