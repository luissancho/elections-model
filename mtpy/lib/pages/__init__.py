"""
Server-rendered web pages: routes, the Jinja2 environment, formatting filters and page contexts.

The package has one module per page (``inicio``, ``promedios``, ``escanos``, ``casas``, ``elecciones``, ``metodo``,
``backtest``, ``analisis``, ``sondeos``, ``privacidad``, with the view models of the CERA study in ``cera`` and those of
the studies in ``lean``, ``herd``, ``shy``, ``ban`` and ``profile``, the card «Escaños que
bailan» of the event page in ``seat_odds`` and the layout of its drawings in ``seat_charts``),
plus ``common`` (routes, messages, environment and shared context), ``filters`` (formatting filters), ``crawlers``
(``/robots.txt`` and ``/sitemap.xml``, the files for the crawlers), ``structured`` (the schema.org blocks of the
pages, used as ``pages.structured.<name>``), ``previews`` (the rules the link previews of a poll and of a past
election share) and ``images`` (the images the server draws for the link previews, used as
``pages.images.<name>``). This facade
re-exports every public name, so callers use ``pages.<name>``.

The pages are rendered by the controllers of ``mtpy/controllers`` (``Page`` and its subclasses)
from the templates of ``web/templates``. Every context is built from the published bundle through
``webapi.site()``, reading all the parts of a page with the same run, so a page never mixes runs;
the houses page adds the live tables of the database (``webapi.query_*``) and the houses analysis
of the scope, which is not tied to a run and is read as published.
The formatting filters follow the rules of ``web/dist/js/format.js``. Like ``webapi``, this module
does not import the model nor ``publish``, so the web workers stay light.
"""
from .analisis import (ARTICLE, CSV_LABELS, QUESTIONS, STUDIES, VERDICTS, analisis_context, ban_context, cera_context,
                       herd_context, lean_context, profile_context, shy_context, study_cards, study_context, study_part,
                       study_published_at, verdict_rows)
from .backtest import backtest_context, backtest_part, model_record, project
from .casas import (ANALYSIS_CSV, HERDING_KEYS, MTYPE_DEFAULT, MTYPE_LABELS, PATH_COLUMNS, RANKING_COLUMNS, RANKING_KEYS,
                    RANKING_SHOWN, analysis_part, block_bar_colors, casa_context, table_columns,
                    casas_context, effects_table, herding_rows, house_effects_grid, last_poll_records, mtype_label, poll_date,
                    profile_rows, quality_card, ranking_rows, rating_path)
from .common import (EVENT_SECTIONS, FORECAST_HORIZON, MESSAGES, NOT_FOUND, OG_IMAGE, OTHERS_COLOR, PAGES, REPO_ROOT,
                     ROUTES, SITE_TAGLINE, SITE_TITLE, TABBAR, TEMPLATES_DIR, Catalog, api_url, block_color, catalog,
                     chamber_text, common_context, days_left, days_text, default_mode, environment, event_info,
                     event_phrase, event_query, event_title, hemicycle_order, ink_color, key_dates, og_image_url,
                     og_image_version, parse_state, part, parties_catalogue, published_scopes, resolve_event_scope,
                     resolve_scope, run_horizon, run_key_dates, scope_query,
                     subpage_event_bar, tabbar, title_of)
from . import images, previews, structured
from .crawlers import CRAWLERS_TTL, robots_txt, sitemap_entries, sitemap_xml
from .elecciones import (EVENT_CSV, HISTORY_COLUMNS, LAST_KEYS, LEFT_BLOCK, REST_PARTY, RESULTS_SHOWN, SUMMARY_KEYS,
                         bias_colors, event_preview, latest_event_preview, previous_result, result_preview,
                         chart_parties, curve_block_colors, error_blocks, event_block_rows, history_events, history_rows,
                         history_scopes,
                         eleccion_context, elecciones_context, error_rows, event_part, final_stretch_rows, fixed_rows,
                         last_poll_rows,
                         last_results, horizon_tables, majority_of, mark_shown, model_last, MODEL_ROW, party_blocks,
                         poll_error_parts, published_events, resolve_event, run_less_colours, shown_parties, split_sides,
                         table_blocks, with_abs, with_model_row, year_range)
from .seat_odds import (LIKELY_SHARE, PLAY_SHARE, SAFE_SHARE, default_district, district_sentence, district_views,
                        districts_are_provinces, drawn_row, drawn_token, option_title, options_sentence,
                        published_seat_odds, scope_options, scope_totals, seat_odds_card, seat_state, seat_tokens,
                        state_text, threshold_label, tint, token_alpha, token_label, tokens_note, tokens_reading)
from .seat_charts import STATES, column_ticks, map_tiles, party_columns
from .escanos import (CSV_PARTS, csv_links, default_coalition, district_table, has_communities, region_rows, resolve_region,
                      seats_context)
from .filters import (DASH, MONTHS, bar_sides, bar_width, delta_badge, delta_text, fmt_date, fmt_date_short, fmt_datetime,
                      fmt_int, fmt_num, fmt_pct, fmt_prob, fmt_range, gradient, rng_cell, shade, shade_around,
                      shade_scale, snippet)
from .inicio import INTRO, card_headline, event_cards, inicio_context
from . import ban, herd, lean, profile, shy
from .metodo import (METODO_SECTIONS, NATIONAL_SCOPE, SECTIONS, method_href, metodo_context, metodo_section_context,
                     national_figures, quality_rubric, subpages, thresholds_rows)
from .privacidad import CONSENT_MONTHS, analytics_config, privacidad_context
from .slugs import (NATIONAL_SLUG, event_href, event_segment, poll_detail_href, pollster_href, pollster_slugs,
                    resolve_event_path, resolve_pollster, scope_paths, scope_slug, slugify)
from .previews import PREVIEW_DESIGN, PREVIEW_ROWS, preview_change, preview_version, with_figures
from .sondeos import (HOUSE_CHANGES_DAYS, fieldwork_compact, fieldwork_overlaps,
                      fieldwork_text, find_poll, house_changes, latest_poll_preview, poll_kpis, poll_preview,
                      poll_title, preview_of, previous_poll, rating_badge, sample_text, seats_text, sheet_rows,
                      sondeo_context, vote_rows, weight_card)
from .promedios import (BLOCK_ORDER, PAGE_SIZE, RATING_COLORS, block_result_rows, chart_polls, fieldwork_label, inherited_results,
                        lineage_blocks, party_cards,
                        poll_href, poll_months, poll_name, polls_table, pollster_options, promedios_context, result_rows,
                        round_series, seat_deltas)
