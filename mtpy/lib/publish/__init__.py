"""Publication of the model results into the web bundle.

Two layers live here:

- Pure exporters. Every ``export_*`` function takes an already executed ``Simulator`` (or its
  ``Forecaster``) and returns ``(data, frame)``: ``data`` follows the bundle schema of the same name
  and ``frame`` is its tabular twin for the CSV. They keep no state and touch no storage. The
  ``export_analysis_*``, ``export_poll_errors``, ``export_error_data`` and ``export_rating_check`` exporters take the
  summaries of a ``Computer`` instead (``export_analysis_herding`` returns two frames, ``export_rating_check`` a dict
  of them).
  ``export_backtest_table`` and ``export_backtest_meta`` convert the tables of ``backtest/results``.
- Orchestration. ``publish_forecast`` runs the model of a scope and writes an immutable run through a
  ``BundleWriter``; ``publish_analysis`` computes the houses analysis of a scope and overwrites it;
  ``publish_backtest`` converts the CSV tables of the model backtest of a scope and overwrites them;
  ``publish_parties`` writes the party catalogue of the database next to the manifest and overwrites it;
  ``publish_study`` computes a study (``export_study_*`` exporters) and overwrites it, registering its prediction
  only when asked;
  ``rebuild_history``, ``update_manifest``, ``point`` and ``unpublish`` move the
  pointers; ``loreg_guard`` and ``resolve_scopes`` decide what may be published. This layer reads and
  writes the bundle, queries the database (``db_stats``, ``next_event_date``, ``resolve_scopes``) and
  runs git for the provenance of each run (``provenance``).

The package has eight submodules: ``common`` (constants, provenance, the publication guards and the scope helpers),
``forecast`` (the exporters of a run and ``publish_forecast``), ``analysis``, ``backtest``, ``events``, ``parties``
(the party catalogue of the bundle, ``publish_parties``), ``pointers`` (manifest and run pointers) and ``studies``
(the studies of the bundle, ``publish_study``). The public names are re-exported here.
"""
from .analysis import (
    ANALYSIS_EVENTS_COLUMNS, ANALYSIS_HE_COLUMNS, ANALYSIS_HERDING_COLUMNS, ERROR_DATA_COLUMNS,
    export_analysis_herding, export_analysis_house_effects, export_analysis_meta, export_error_data,
    export_poll_errors, export_rating_check, NATIONAL_SCOPE, POLL_ERRORS_COLUMNS, POLL_ERRORS_PARAMS, publish_analysis,
    RATING_CHECK_COLUMNS, RATING_CHECK_ELECTIONS_COLUMNS
)
from .backtest import (
    BACKTEST_BOOL_COLS, BACKTEST_FILES, BACKTEST_RUN_EXCLUDED, backtest_source, export_backtest_meta,
    export_backtest_table, PROB_PREFIXES, publish_backtest
)
from .common import (
    ATTRIBUTION, db_stats, ISO_DAY_RE, latest_entry, loreg_guard, next_event_date, NothingToPublish, PCT_DECIMALS,
    PROB_DECIMALS, provenance, PROVENANCE_PACKAGES, PublishRefused, records, REPO_ROOT, resolve_scopes, round_cols,
    SEATS_DECIMALS
)
from .events import (
    BAN_COLUMNS, event_dates_to_publish, EVENT_BAN_FILE, EVENT_MODEL_PARTS, EVENT_POLLSTER_COLUMNS, EVENT_PROVINCES_FILE,
    event_summary, export_event_ban, export_event_cycle, export_event_districts, export_event_meta, export_event_model,
    export_event_model_districts, export_event_polls, export_event_pollsters, export_event_results, export_event_series,
    export_participation, event_entries, MODEL_DISTRICT_COLUMNS, publish_event
)
from .forecast import (
    backfill_days, backfill_run_at, backfill_run_id, DEFAULT_CORRECTORS, DISP_COLUMNS, WEIGHTS_COLUMNS, export_dispersion, export_weights,
    export_dist, export_districts, export_fan, export_headline, export_house_effects, export_meta, export_poll_rows,
    export_polls, fitted_simulator, overlap_overrides, poll_seats, run_mode,
    export_projection, export_scenario, export_seat_odds, export_series, export_summary, export_vote, HE_COLUMNS,
    headline_mode,
    MODE_EXPORTERS, n_polls, PCT_COLS, POLL_COLUMNS, PROB_COLS, publish_forecast, publish_mode, RUN_POLL_COLUMNS,
    SEATS_COLS,
    SUMMARY_COLS
)
from .parties import export_parties, PARTIES_COLUMNS, publish_parties
from .pointers import point, read_manifest, rebuild_history, unpublish, update_manifest
from .studies import (
    export_study_census, export_study_check, export_study_majority, export_study_meta, export_study_participation, export_study_placement,
    export_study_prediction, export_study_sensitivity, export_study_vote, publish_study, registered_claim,
    compute_for_publish, export_lean_election, export_lean_elections, export_lean_houses, export_lean_matrix,
    export_lean_meta, export_lean_summary, export_herd_current, export_herd_elections, export_herd_meta,
    export_herd_summary, export_herd_weeks, export_herd_chance, compute_shy_for_publish, export_shy_elections,
    export_shy_groups, export_shy_meta, export_shy_summary, export_ban_cells, export_ban_elections, export_ban_houses,
    export_ban_latest, export_ban_meta, export_ban_pairs, export_ban_summary, compute_profile_for_publish,
    export_profile_estimate, export_profile_ideology, export_profile_meta, export_profile_profiles,
    export_profile_sample, export_profile_summary,
    STUDY_EXPORTERS, STUDY_META, STUDY_RUNNERS, STUDY_TITLES, study_sources
)
