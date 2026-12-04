# Análisis «Quién votó a quién el 29-N» Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the study `perfil-voto` (`/analisis/perfil-voto`): an own estimate of the 29-N general election cooked from the CIS 3584 microdata, and the profile of the vote to each party and bloc, variable by variable and adjusted.

**Architecture:** A laptop-only load action writes a per-respondent synthesis to `data/perfil-voto/`. A study package `mtpy/lib/studies/profile/` computes weights, estimate and profiles from that synthesis, the 2023 Infoelectoral results and the published 29-N result; `mtpy/lib/publish/profile.py` exports it as bundle parts through the existing `publish_study`; the page follows the `voto-oculto` pattern (context builder, view models, template, JS module).

**Tech Stack:** Python, pandas, numpy, statsmodels 0.14.6, scipy 1.17.0 (already in `requirements.txt`), Jinja2 templates, the project's ECharts page modules. Tests with `pytest -q` (`pytest.ini` turns `FutureWarning` into an error).

**Spec:** `docs/superpowers/specs/2026-12-04-web-analisis-perfil-voto-design.md`. Read it first: decisions M1–M17 and sections D1–D4 are binding and are not repeated here.

## Global Constraints

- Branch `analisis-perfil-voto` from `dev`, in a worktree. Luis commits to `dev` in parallel: re-check `git status`/`git log` before each commit, never rewrite his commits.
- Identifiers in neutral English; public texts in Spanish. PEP8, docstrings on every function (numpy style, as in `mtpy/lib/studies/shy/`).
- Web and jobs live inside `mtpy` (controllers, `lib`, jobs, pipelines): no standalone scripts.
- Raw microdata stay in `files/cis/3584/` (gitignored); never touch `.gitignore`; only the synthesis goes to `data/perfil-voto/`.
- Public wording: «sólo» with tilde, «encuestadora» or «casa» (never «empresa»), first person plural with signature, associations never causal, nothing about the CIS method beyond spec «Hechos del contexto». Every page test calls `assert_public_wording` (`tests/test_pages.py:4185`).
- Source line on the page and in `data/README.md`: «Origen de los datos: Centro de Investigaciones Sociológicas».
- The study package is imported lazily from `publish` (enforced by `tests/test_publish_studies.py:183`).
- Never run tests with `out=None` against `backtest/results`; do not publish to S3 or deploy without Luis's go-ahead (Task 9).

## Review Focus

1. A province where the sample has no interview in a cell that has a target (Ceuta 88 interviews, Melilla 93; a party of the 29-N result with no respondent): the cell's target folds into «otros» and the weights still sum to the province total. → test in Task 2.
2. A category of a variable with zero (or all) voters of a party, which separates the logistic regression: the row is published with its percentage and `None` for ratio, error and p-value, and the fit does not raise. → test in Task 4.
3. A respondent with every `PROBPARTIDOS_n` missing, or a tie at the top: no party from that step and no pandas `FutureWarning` (it is an error under `pytest.ini`). → test in Task 2.
4. `PROBVOTO` 98/99 (no sabe / no contesta): counted as not voting under M5, not as a crash or a NaN weight. → test in Task 2.
5. Missing inputs: no `files/cis/3584/csv/3584_num.csv` on load, or no published `results`/`districts` part for `es` 2026-11-29 on compute, raise a clear `MissingInput` naming the path, not a `KeyError`. → tests in Tasks 1 and 5.

---

### Task 1: The synthesis and its load action

**Files:**
- Create: `mtpy/lib/studies/profile/__init__.py` (docstring only), `mtpy/lib/studies/profile/data.py`, `mtpy/pipelines/load/Respondents.py`, `data/perfil-voto/params.json`
- Modify: `mtpy/jobs/Load.py` (`WHAT`, L88, and its checks L149-152), `deploy/ecs/job.py` (laptop guard, L113-120), `data/README.md` (rows after L37)
- Test: `tests/test_profile_data.py`

**Interfaces:**
- Produces:
  - `PARAMS_FILE = 'perfil-voto/params.json'`, `RESPONDENTS_FILE = 'perfil-voto/respondents.csv'`, `MICRODATA_FILE = 'cis/3584/csv/3584_num.csv'` (relative to `files/`), `class MissingInput(Exception)`.
  - `load_params(data: FileSystem) -> dict`
  - `read_microdata(files: FileSystem, params: dict) -> pd.DataFrame`: the raw CSV (`;`, UTF-8 with BOM, decimal comma, headers «`NAME: description`» cut at the colon) restricted to `params['columns']`, numeric.
  - `write_respondents(files: FileSystem, data: FileSystem, params: dict) -> int`: writes `RESPONDENTS_FILE` (plain CSV, `,` separator, decimal point) and returns the number of rows.
  - `read_respondents(data: FileSystem) -> pd.DataFrame`
- `params.json` keys (values from the spec): `study` (`3584`), `fieldwork` (`["2026-10-07","2026-10-30"]`), `scope` (`es`), `election` (`2026-11-29`), `previous` (`2023-07-23`), `columns` (the D1 list), `vote_codes` (CIS code → sigla: `1 PSOE, 2 PP, 3 VOX, 8 UP, 28 SALF, 30 FA, 404 FA, 508 FA, 1004 FA, 101 AA, 507 CC, 901 ERC, 902 JxCat, 1201 BNG, 1501 PP, 1601 PNV, 1602 EHB`; `8996` blank, `9977` null, `9997` abstention, `9998`/`9999` undecided, anything else other), `recall_codes` (`1 PSOE, 2 PP, 3 VOX, 21 SUMAR, 503 CC, 901 ERC, 902 JxCat, 1201 BNG, 1501 PP, 1601 PNV, 1602 EHB`; `9997` abstention; `9995`/`9996` new; `9998`/`9999` unknown; anything else other), `prob_columns` (`PROBPARTIDOS_n` → sigla for 1 PP, 2 PSOE, 3 VOX, 4 FA, 5 UP, 6 SALF, 7 AA, 12 CC, 18 ERC, 19 JxCat, 21 FA, 22 BNG, 23 EHB, 24 PP, 26 PNV), `cooking` (`turnout_min: 9`, `prob_min: 6`, `recall_min_n: 25`, `result_min_n: 15`, `factor_bounds: [0.2, 5]`), `variables` (M9: for each, source column, code → category label, reference category; age cut points `[24,34,44,54,64,74]`, reference `45-54`), `votes` (`PP, PSOE, VOX, FA, Izquierda, Derecha`), `alpha` (`0.05`), `correction` (`holm`), `published` (the CIS table of the estimation note: vote per candidature and seat ranges, with `fa_sum: ["Frente Amplio","Compromís: Front Valencià","UPC","Ara Més-Front Ampli"]`).

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_data.py`: (a) `read_microdata` on a three-row CSV in the CIS format (BOM, `;`, header `PESO: Ponderación…`, value `1,25`) returns `PESO == 1.25` and only the columns of `params['columns']`; (b) `write_respondents` then `read_respondents` round-trips the frame; (c) `write_respondents` with no microdata file raises `MissingInput` whose message contains `cis/3584/csv/3584_num.csv`; (d) `load_params` on the real `data/perfil-voto/params.json` has every key above and every `variables[*].reference` is one of its own categories.
- [ ] **Step 2: Run** `pytest -q tests/test_profile_data.py`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `data.py` and write `params.json`. Category labels come from `files/cis/3584/csv/3584_etiq.csv` (same rows as `_num`), grouped as in spec M9 (studies: sin estudios + primaria together; laboral: the two «jubilado/pensionista» together and the two «en paro» together).
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Add the load action** `respondents`: `WHAT = ('polls','params','majority','respondents')` in `Load.py`; pipeline `Respondents(ScopePipeline)` in `mtpy/pipelines/load/Respondents.py` modelled on `mtpy/pipelines/load/Majority.py`, whose task calls `write_respondents` (lazy import) and skips the write on `dry_run`; in `deploy/ecs/job.py` the same refusal `load majority` has, with the message `load respondents runs on the laptop (it reads files/cis/3584)`. Add to the existing Load job tests one case per behaviour, next to those of `majority`.
- [ ] **Step 6: Run it for real** on the laptop: `python job.py load '{"what":"respondents"}'`. Expected: `data/perfil-voto/respondents.csv` with 45,074 rows and under 5 MB.
- [ ] **Step 7: Document** both files in `data/README.md` (after L37), with the origin line of the Global Constraints, and commit (`respondents.csv` included).

### Task 2: The weights (`weights.py`)

**Files:**
- Create: `mtpy/lib/studies/profile/weights.py`
- Test: `tests/test_profile_weights.py`

**Interfaces:**
- Consumes: the respondents frame and `params` of Task 1.
- Produces (all pure functions on frames, no I/O):
  - `label_votes(codes: pd.Series, mapping: dict) -> pd.Series`: sigla, `OTHER`, `BLANK`, `NULL`, `ABST` or `UND`.
  - `label_recall(codes: pd.Series, mapping: dict) -> pd.Series`: sigla, `OTHER`, `ABST`, `NEW` or `UNK`.
  - `calibrate(weights: pd.Series, groups: pd.Series, cells: pd.Series, targets: pd.DataFrame, min_n: int, bounds: tuple[float, float] | None, fixed: tuple[str, ...] = ()) -> tuple[pd.Series, pd.DataFrame]`: post-stratifies within each group (province) so the weighted share of each cell matches `targets` (index group, one column per cell, any positive scale). Cells with fewer than `min_n` rows or a non-positive target fold into `OTHER`, and so does the target of a cell with no rows. Rows whose cell is in `fixed` keep their weight and the others share the rest of the group's weight. With `bounds`, a factor that leaves them is clamped and the remaining cells are re-scaled until the group total holds. Returns the new weights and a report (one row per group × cell: `n`, `target`, `factor`, `folded`, `clamped`).
  - `turnout(prob: pd.Series, minimum: int) -> pd.Series`: 1.0 where `prob` is between `minimum` and 10, else 0.0 (98/99 and NaN are 0.0).
  - `assign_votes(frame: pd.DataFrame, params: dict) -> tuple[pd.Series, pd.Series]`: the vote label after M6 and the step that gave it (`direct`, `sympathy`, `probability`, `closeness`, `none`).
- The same `calibrate` serves M7 (`cells` = recall label, `fixed=('NEW','UNK')`, `bounds=(0.2, 5)`, `min_n=25`) and M8 (`cells` = vote label, no `fixed`, `bounds=None`, `min_n=15`).

- [ ] **Step 1: Write the failing tests**: (a) `calibrate` on a synthetic two-province sample with known targets and no small cells reproduces the target shares to 1e-9 and keeps each province's total weight; (b) a cell with 3 rows and `min_n=25` is reported `folded` and its target is added to `OTHER`; (c) a target cell with no rows (Review Focus 1) folds too and the shares of the remaining cells sum to 1; (d) with `bounds=(0.2, 5)` and a target that needs a factor of 8, that cell's factor is exactly 5, it is reported `clamped`, and the province total still holds; (e) rows in `fixed` keep their weight exactly; (f) `turnout` of `[10, 9, 8, 98, 99, nan]` with `minimum=9` is `[1, 1, 0, 0, 0, 0]` (Review Focus 4); (g) `assign_votes`: a decided respondent keeps the vote (`direct`); an undecided with `VOTOSIMG` = PSOE gets PSOE (`sympathy`); one without sympathy whose only top `PROBPARTIDOS` is 7 for VOX gets VOX (`probability`); a top of 5, a tie at the top, and a row with every probability missing get nothing from that step (Review Focus 3) and fall to `CERCANIAR` (`closeness`) or stay `UND` (`none`); values 98/99 in a probability column are missing.
- [ ] **Step 2: Run** `pytest -q tests/test_profile_weights.py`. Expected: FAIL.
- [ ] **Step 3: Implement `weights.py`.** The clamp loop: clamp the factors outside the bounds, fix those cells, re-scale the free cells to the remaining weight, repeat until no free factor leaves the bounds (at most as many rounds as cells).
- [ ] **Step 4: Run the tests.** Expected: PASS, with no warnings.
- [ ] **Step 5: Commit.**

### Task 3: The estimate (`estimate.py`)

**Files:**
- Create: `mtpy/lib/studies/profile/estimate.py`
- Test: `tests/test_profile_estimate.py`

**Interfaces:**
- Consumes: `weights.py`; `mtpy.lib.studies.cera.data.Results` / `read_results` (2023); `mtpy.lib.studies.cera.seats.allocate_results(results, votes)` and its `THRESHOLD = 3.0`.
- Produces:
  - `recall_targets(results: Results, mapping: dict) -> pd.DataFrame`: index `region_id`, columns sigla…, `OTHER` (other candidatures + blank + invalid) and `ABST`, in electors of the resident census (`registered − registered_cera` and the matching votes).
  - `sample_vs_country(frame, recall: pd.Series, targets: pd.DataFrame) -> list[dict]`: national rows `{cell, sample, country}` in percent, the sample with `PESO`.
  - `shares(votes: pd.Series, weights: pd.Series) -> pd.Series`: percent of valid vote (candidatures + `BLANK`), by label.
  - `block_margin(shares: pd.Series, blocks: dict[str, list[str]]) -> float`: Izquierda − Derecha.
  - `cook(frame, params, targets) -> Cooked`, a dataclass with `weights` (after M7), `turnout`, `votes`, `steps_of_votes`, `report` (calibration report) and `versions: dict[str, pd.Series]` for `raw` (PESO, M5 and M6 applied), `recall`, `recall_turnout`, `cooked` (the cumulative steps, for «cuánto mueve cada paso») and `direct` (PESO, decided only).
  - `seats(frame, weights, votes, results_2026_totals: pd.DataFrame) -> pd.Series`: national seats per sigla, D'Hondt by province with the 3 % threshold over the province's estimated valid vote, using the number of seats of each province.
  - `errors(versions: dict[str, pd.Series], published: pd.Series, result: pd.Series, blocks: dict) -> list[dict]`: per version and party the estimate, the result and the error; plus `psoe_pp` and `block_margin` with their errors.
  - `province_errors(frame, weights, votes, result_by_province: pd.DataFrame, parties=('PP','PSOE','VOX')) -> list[dict]`: mean signed error and mean absolute error per party over provinces.

- [ ] **Step 1: Write the failing tests**: (a) `recall_targets` on a hand-made `Results` of two provinces gives `ABST = registered − registered_cera − counted + counted_cera` and `OTHER` including blank and invalid; (b) `shares` excludes `UND`, `ABST` and `NULL` from the base and includes `BLANK`; (c) `cook` on a synthetic sample built so that recall is biased 2:1 towards one party returns `versions['recall']` with that party's share lower than in `versions['raw']`, and the five version keys; (d) `block_margin` with `{'Izquierda': ['PSOE','SUMAR','FA','FV','UP'], 'Derecha': ['PP','VOX','SALF']}` ignores AA and the missing siglas; (e) `seats` on one province with 4 seats and shares 50/30/15/2.9 gives `2/1/1/0` (the fourth is under 3 %); (f) `errors` returns `error == estimate − result` for each party and for `psoe_pp`.
- [ ] **Step 2: Run** `pytest -q tests/test_profile_estimate.py`. Expected: FAIL.
- [ ] **Step 3: Implement `estimate.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: The profiles (`stats.py`)

**Files:**
- Create: `mtpy/lib/studies/profile/stats.py`
- Test: `tests/test_profile_stats.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (pure statistics on a frame with a 0/1 outcome, categorical columns and weights).
- Produces:
  - `category_shares(outcome, categories, weights) -> pd.DataFrame`: per category `n`, `pct`, `se`, `lo`, `hi` (weighted proportion, linearisation standard error, 95 % interval).
  - `independence_test(outcome, categories, weights) -> dict`: `{statistic, df, p}`, Rao-Scott first-order corrected chi-square.
  - `fit_logit(frame, outcome: str, terms: dict[str, str], weights: str, controls: tuple[str, ...] = ()) -> pd.DataFrame | None`: weighted binomial GLM with robust (HC0) covariance; `terms` maps each variable to its reference category; returns one row per variable × non-reference category with `odds_ratio`, `se` (of the log odds), `lo`, `hi`, `p`; rows of the `controls` are left out. Returns the rows it can and `None` values for a category with no variation in the outcome; `None` as a whole when the fit fails.
  - `relative_risk(shares: pd.DataFrame, reference: str) -> pd.Series`: `pct` of each category over that of the reference.
  - `holm(p: pd.Series) -> pd.Series`: adjusted p-values, NaN-preserving.
  - `profile(frame, votes: pd.Series, weights, params, blocks) -> list[dict]`: one row per vote × variable × category with `n`, `pct`, `se`, `lo`, `hi`, `relative_risk`, `reference` (bool), `alone` and `adjusted` (`{odds_ratio, se, lo, hi, p, p_holm}` each), `test` (the independence test of the variable, repeated on its rows), and `fades` (bool: `alone.p_holm < alpha` and `adjusted.p >= alpha`). Holm families as in M11. The adjusted model has every M9 variable plus `CCAA` as control and uses the complete cases; the alone model uses the respondents who answer that variable. Also returns, per vote, the counts of respondents used.
  - `ideology(frame, votes, weights) -> list[dict]`: `pct` of each vote by position 1–10 of `ESCIDEOL`.

- [ ] **Step 1: Write the failing tests** on synthetic data with a fixed seed: (a) `category_shares` with equal weights equals the plain proportion and its binomial standard error to 1e-6; (b) `independence_test` on independent columns gives `p > 0.05` and on a strong association `p < 0.001`; (c) a confounded design: `z` drives both `x` and the outcome and `x` has no effect of its own; `fit_logit` alone gives `x` an odds ratio above 1.5 with `p < 0.001`, and with `z` in the model an odds ratio between 0.85 and 1.18 with `p > 0.05`; `profile` marks that row `fades == True`; (d) a category with zero positives (Review Focus 2): `fit_logit` does not raise and that row has `odds_ratio is None`, while `category_shares` still reports `pct == 0`; (e) `holm([0.01, 0.04, 0.03])` is `[0.03, 0.06, 0.06]`; (f) `relative_risk` of the reference is 1.0; (g) the control variable never appears in the rows.
- [ ] **Step 2: Run** `pytest -q tests/test_profile_stats.py`. Expected: FAIL.
- [ ] **Step 3: Implement `stats.py`.** Use `statsmodels.formula.api.glm` with `family=Binomial()`, `freq_weights` normalised to the number of rows, `fit(cov_type='HC0')`; catch `PerfectSeparationError`/`LinAlgError` and non-finite coefficients. Drop from the formula, before fitting, the categories without variation in the outcome.
- [ ] **Step 4: Run the tests.** Expected: PASS with no warnings.
- [ ] **Step 5: Commit.**

### Task 5: The study (`study.py`)

**Files:**
- Create: `mtpy/lib/studies/profile/study.py`
- Modify: `tests/fakes.py` (new `write_profile_bundle(fs)` next to `write_shy_bundle`, L863)
- Test: `tests/test_profile_study.py`

**Interfaces:**
- Consumes: Tasks 1–4; `BundleReader` for the published parts `results` and `districts` of event `es` / `2026-11-29` and its `meta` (`bmaps.vs`, `scrutiny`), read the way `mtpy/lib/studies/shy/data.py::read_elections` reads event parts.
- Produces:
  - `@dataclass ProfileStudy`: `params: dict`, `election: dict` (date, `provisional: bool`), `sample: list[dict]`, `estimate: dict` (`versions`, `steps`, `errors`, `seats`, `province_errors`, `calibration` — counts of folded and clamped cells —, `undecided` — counts by M6 step), `profiles: list[dict]`, `ideology: list[dict]`, `summary: dict` (the figures the page's texts and verdicts need: recall of PSOE in sample and country, the four `psoe_pp` and block-margin values, PP and VOX errors of the cooked version, effective sample sizes, number of coefficients, of those passing Holm and of `fades`), `inputs: dict` (rows, files, dates).
  - `compute_profile(reader: BundleReader, data: FileSystem, params: Optional[dict] = None) -> ProfileStudy`
- `write_profile_bundle(fs) -> dict`: writes a synthetic bundle (event `es` 2026-11-29 with `meta`, `results`, `districts` for 3 provinces) and a `profile-data/` folder with `perfil-voto/params.json` (a reduced copy), `perfil-voto/respondents.csv` (about 600 synthetic rows with a fixed seed) and the 2023 Infoelectoral file the reader needs; returns `{'data', 'date'}`.

- [ ] **Step 1: Write the failing tests** over `write_profile_bundle`: (a) `compute_profile` returns the five `estimate['versions']` keys and `summary` has every key listed; (b) the profile weights reproduce the published result: the weighted share of each party with at least 15 interviews in a province equals that province's result to 1e-6; (c) `election['provisional']` follows `scrutiny`; (d) without the `districts` part it raises `MissingInput` naming the part and the event (Review Focus 5); (e) without `respondents.csv` it raises `MissingInput` naming the file; (f) two runs give identical output (no randomness).
- [ ] **Step 2: Run** `pytest -q tests/test_profile_study.py`. Expected: FAIL.
- [ ] **Step 3: Implement `study.py`**: read inputs → `cook` → errors and seats → `calibrate` to the 29-N result by province over the voters with a party (M8) → `profile` and `ideology` → `summary`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run it on the real data** in a Python shell against the published bundle (read-only) and compare with the spec's table: PSOE 28–29, PP 26–27, VOX 21–22, FA 6–7, block-margin error under 1.5 points; profile weights reproduce PP 33.0 / PSOE 28.9 / VOX 16.1. If a figure is far off, stop and report before going on.
- [ ] **Step 6: Commit.**

### Task 6: Registration and publication

**Files:**
- Create: `mtpy/lib/publish/profile.py`, `tests/fixtures/bundle/perfil-voto-{meta,summary,sample,estimate,profiles,ideology}.json`
- Modify: `mtpy/lib/bundle.py` (L87 `STUDIES` + `'perfil-voto'` last; `STUDY_PARTS['perfil-voto'] = ('meta','summary','sample','estimate','profiles','ideology')`; `STUDY_SCHEMAS`; `STUDY_CSV['perfil-voto'] = ('estimate','profiles')`; `STUDY_CSV_OF`; one `SCHEMAS` entry per part, L217-226 as model), `mtpy/lib/publish/studies.py` (`STUDY_TITLES`, imports L679-682, `STUDY_EXPORTERS`, `STUDY_META`, `STUDY_RUNNERS['perfil-voto'] = {'compute': compute_profile_for_publish, 'registrable': False, 'live': False}`), `mtpy/lib/publish/__init__.py` (re-exports, L61-70), `mtpy/jobs/Publish.py` (docstring L44)
- Modify (hard-coded lists): `tests/test_bundle_unit.py:87`, `tests/test_publish_herd.py:134`, `tests/test_publish_unit.py:1979`, `tests/test_publish_studies.py:183`
- Test: `tests/test_publish_profile.py`

**Interfaces:**
- Consumes: `compute_profile` and `ProfileStudy` (Task 5); `publish_study` (`mtpy/lib/publish/studies.py:718`) and the exporter contract of `mtpy/lib/publish/shy.py` (each exporter returns `(json, {csv_name: frame})`).
- Produces: `compute_for_publish(data, writer) -> ProfileStudy` (lazy import of the package); `export_profile_summary`, `export_profile_sample`, `export_profile_estimate` (CSV `estimate`: one row per version × party), `export_profile_profiles` (CSV `profiles`: one flat row per vote × variable × category, with every statistic), `export_profile_ideology`; `export_profile_meta(study, study_id='perfil-voto', registration=None, checked_at=None, prov=None, seconds=None)`, whose `sources` carry the origin line and whose `inputs` say whether the result is provisional. `STUDY_TITLES['perfil-voto'] = ('Quién votó a quién el 29-N', None)`; the subtitle is written from the summary, like `herd._subtitle`.

- [ ] **Step 1: Write the failing tests**: (a) `publish_study('perfil-voto', writer, data=...)` over `write_profile_bundle` writes the six parts and the two CSV, each JSON valid against its schema; (b) the `profiles` CSV has one row per vote × variable × category and the columns `pct, se, relative_risk, or_alone, p_alone, p_alone_holm, or_adjusted, se_adjusted, lo_adjusted, hi_adjusted, p_adjusted, p_adjusted_holm, fades`; (c) the study is not republished by the live `Studies` pipeline (`STUDY_RUNNERS['perfil-voto']['live'] is False`); (d) importing `mtpy.lib.publish` does not import `mtpy.lib.studies.profile`; and update the four hard-coded lists.
- [ ] **Step 2: Run** `pytest -q tests/test_publish_profile.py tests/test_bundle_unit.py tests/test_publish_herd.py tests/test_publish_unit.py tests/test_publish_studies.py`. Expected: FAIL.
- [ ] **Step 3: Implement** the registration and `publish/profile.py`; generate the six fixtures from a `publish_study` run over `write_profile_bundle`.
- [ ] **Step 4: Run the same tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 7: The mock-up (gate: Luis approves before Task 8)

**Files:**
- Create: `docs/superpowers/specs/2026-12-04-web-analisis-perfil-voto-mockup.html`

- [ ] **Step 1:** Build a static HTML mock-up of the page of spec D4 with the real figures of Task 5 Step 5 and the site's own styles and chart modules (as the mock-ups of the earlier studies): the three questions with their verdicts and lead, the sample-versus-country chart, the four-version table with seats, the step-by-step table, the note of question 2, the selector of the six votes with the bars per variable and the alone-versus-adjusted points with intervals, «Lo que parece y no es», «Cómo lo hemos hecho» and «Ver los datos».
- [ ] **Step 2:** Check it in the browser at desktop and mobile widths, with no console errors.
- [ ] **Step 3:** Show it to Luis and stop. His corrections go into the spec (new «Maqueta» section) before Task 8; texts are his to approve.

### Task 8: The page

**Files:**
- Create: `mtpy/lib/pages/profile.py` (view models), `web/templates/analisis_perfil_voto.html`, `web/dist/js/pages/analisis-perfil-voto.js`
- Modify: `mtpy/lib/pages/analisis.py` (L23 `STUDIES['perfil-voto'] = {'template': 'analisis_perfil_voto.html'}`, L71 `CSV_LABELS`, a `profile_context(state)` next to `shy_context` L707, `CONTEXTS` L830), `mtpy/lib/pages/__init__.py` (exports, L22 and L59), `web/templates/analisis_sesgo_cis.html` (link to the new study)
- Modify (hard-coded lists): `tests/test_pages.py:2246`, `:4257`, `:7398`
- Test: `tests/test_pages.py` (new tests next to those of `voto-oculto`, ~L7004-7160), `tests/test_web_api.py` (next to L120)

**Interfaces:**
- Consumes: the six published parts (fixtures of Task 6), the helpers `publish_study(fs, meta, parts, study=...)` (`tests/test_pages.py:6192`) and `assert_public_wording`; the approved mock-up of Task 7.
- Produces: `profile_context(state) -> dict`; in `pages/profile.py`: `PROFILE = 'perfil-voto'`, `verdicts(summary) -> dict`, `versions_table(estimate) -> list[dict]`, `steps_table(estimate) -> list[dict]`, `island(profiles, ideology) -> dict` (the data the JS module draws, keyed by vote).

- [ ] **Step 1: Write the failing tests**: (a) `GET /analisis/perfil-voto` over the fixtures returns 200 with the `<h1>` «Quién votó a quién el 29-N», the three question headings of spec D4, the origin line, and `assert_public_wording(page, 'perfil-voto')` passes; (b) with `provisional: true` in `meta` the page says the result is provisional, and with `false` it does not; (c) the verdict texts follow the figures: with a fixture where the cooked block-margin error is larger in absolute value than the published one, the text of question 2 does not claim the cooking is closer; (d) the note of question 2 names PP and VOX with their errors; (e) the page lists only associations with `fades` under «Lo que parece y no es», and none when there are none (no empty heading); (f) the Análisis index and the sitemap include the study; `/analisis/sesgo-cis` links to it; (g) the CSV links of `estimate` and `profiles` are present; (h) without the study published the route returns 404.
- [ ] **Step 2: Run** `pytest -q tests/test_pages.py -k "perfil or profile"`. Expected: FAIL.
- [ ] **Step 3: Implement** the context, view models, template and JS module after the mock-up, reusing the chart helpers the mock-up used. Each chart gets the «Descargar» button of the other studies (`share.js`).
- [ ] **Step 4: Run** `pytest -q`. Expected: everything passes except the known date-dependent failure `test_shy_page_structure_and_wording`.
- [ ] **Step 5: Check in the browser** against a local bundle with the real study (`python job.py publish '{"what":["study"],"study":"perfil-voto"}'` to a local `files/` bundle, never S3): the six votes, desktop and mobile, downloads, no console errors.
- [ ] **Step 6: Commit.**

### Task 9: Close (needs Luis's go-ahead for anything outward)

- [ ] **Step 1:** Save a copy of the CIS estimation note and technical report in `files/cis/3584/` (`3584_estimacion.pdf`, `3584_informetecnico_estimacion.pdf`); confirm with Luis before downloading.
- [ ] **Step 2:** Add the «Cierre» section to the spec (what exists, decisions taken while building, what was not verified, Luis's list: review texts, publish to S3, deploy the image, redo with the final scrutiny).
- [ ] **Step 3:** Update the memory file `project-analisis-perfil-voto.md`.
- [ ] **Step 4:** Ask Luis whether to merge the branch into `dev` and whether to publish; do neither without his answer.
