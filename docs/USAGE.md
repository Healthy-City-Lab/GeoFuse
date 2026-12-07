# GeoFuse usage guide

## 1. Web dashboard

```bash
conda activate geofuse
streamlit run ui/app.py
```

| Tab | Purpose |
| --- | --- |
| NDVI | Upload study areas, set dates, run Earth Engine downloads, inspect on a map |
| GVI | Upload study areas, generate sampling grids, run Street View segmentation |
| Fusion | Upload an outcome plus your GVI/NDVI files, discover the composite index, read the results |
| Jobs | Follow and control command-line jobs on this computer and on linked remote machines |

Jobs survive a browser refresh and are tracked in the sidebar job monitor from
every tab. Each engine runs in its own process, so the interface stays
responsive and several study areas can run at once.

### Typical workflow

1. **NDVI tab.** Upload a study area, set a date range, run. Both ends of a
   range are included, so a range can be a single day. For year-by-year
   data choose the per-year mode, pick the year column and the growing-season
   months, and each year becomes its own aligned raster covering those months
   in full (May to September runs to 30 September). Each date mode has a
   **Temporal statistic** picker: median (default), mean, maximum, or any
   combination, each written as its own file. **Aggregation chains**, under
   the picker, replace the statistics with chains, one `name: operation, ...`
   per line (see *NDVI aggregation chains* below). The download settings hold
   **Satellite**, **Reflectance**, **Cloud handling** (drop cloudy scenes,
   mask cloudy pixels, or both), **Coverage rescue**, **Mask water** and
   **Fill 2012 with 2013**. The defaults reproduce the plain composite: water
   kept, both cloud steps on, surface reflectance. Turn rescue off when
   composites must cover exactly the dates you asked for, such as year-matched
   series.
2. **GVI tab.** Upload the same area, set grid resolution and buffer, run. To
   match a past year, target a capture year and optionally cap the year gap.
   **Limit capture months** keeps panoramas to a season, for example May to
   October so trees are in leaf. The per-year mode works as it does for NDVI.
   **Download & GPU Throughput**, collapsed under the settings, sizes the
   download pool and the GPU batches (see *Performance* below).
3. **Fusion tab.** Upload the outcome layer plus the files from steps 1 and 2,
   set the run mode and objective, and run.
4. Read the results panel and export.

### Presets

The NDVI and GVI settings boxes open with a **Preset** row. Choosing a preset
applies it: the download settings, the output formats, and the method settings
of every dataset (temporal statistics, season months and window for NDVI;
capture mode, year limit and month window for GVI). Dates and files are never
part of a preset. The row shows **Custom** once a setting has been changed.
**Save** stores the current settings under a name in `presets/<tab>/` (and
offers the JSON for download); **Load** imports a preset file, checks that it
belongs to this tab and holds valid values, and adds it to your presets. API
keys are never written, and a file containing one is refused. Built-in presets
cover the defaults, a Landsat top-of-atmosphere set with water masking, a
Sentinel-2 10 m set, and historical Street View captures within two years.
A job records the preset it came from in its sidecar.

### Combining files

Both metric tabs run one job per uploaded file by default. Set file handling to
merge into groups and drag files together to concatenate them into a single job.
This is how you get one output for a year that is split across files, such as a
survey wave boundary falling mid-year.

### Re-running and resuming

Click the re-run icon on a completed job and the setup form comes up filled in
from that job. Nothing is submitted until you press run, so any setting can be
changed on the way. Settings that did not exist when the job was recorded keep
their defaults.

If the app or machine restarts mid-job, affected jobs reload as interrupted.
Re-upload the same study area and choose resume; the file is hash-verified, so a
mismatched file is refused, and processed points are skipped.

### The Fusion form, in order

1. **Target configuration.** Upload the outcome, pick the outcome columns, and
   optionally name **negative-control outcomes**: columns expected to share the
   outcome's confounders but not to be caused by greenery, such as grip
   strength for a cognitive outcome. They are never tuned on, and are scored
   for cross-sectional runs, year-matched ones included, but not for panels.
   **Comparator exposures** are existing exposure columns to benchmark the
   composite against, such as a published buffer mean. They are never tuned:
   each is scored on the composite's own held-out entities, covariates and
   objective, with a paired composite-vs-comparator test. **Primary
   comparators** are the pre-specified ones the Holm correction runs over
   (empty = all). In a run file: `comparators = [...]`,
   `comparators_primary = [...]`; on the command line `--comparator` and
   `--comparator-primary`. With controls picked, **Specificity contrast**
   tests whether the composite is more specific than each primary comparator
   and the comparison channel (`specificity_contrast = true`,
   `--specificity-contrast`).
2. **Optimization setup.** Choose cross-sectional or mixed-effects
   (longitudinal). Longitudinal requires a date column. Cross-sectional can
   optionally use one to route each entity to a year-matched greenery file.
   The years then also enter as fixed effects, which absorb differences
   between the yearly files; with one row per entity the run is otherwise
   cross-sectional, with no per-entity terms.
3. **Metric file assignment.** Per channel, set the buffer ladder and assign
   files. A ladder is a min and max in metres plus either a step (linear) or a
   number of rungs (log-spaced); the radii it produces are listed under the
   inputs. When years are in play each year points at exactly one file.
   Anything unassigned blocks submission.
4. **Study details.** Covariates, objective metric (Incremental R² by default;
   choose it by the association you expect, see FEATURES), optional
   spatial-confounding adjustment (a coordinate smooth in the held-out scores,
   paired tests, slopes, negative controls and specificity contrast; the tuning
   does not use it; its settings are under **Spatial adjustment — advanced**,
   see below), test-set size and split seed, the discovery block (channel
   set, index form, sweep splits, radius prior, minimum GVI coverage) with
   validation settings behind an expander (including "Held-out splits", which
   repeats the whole tuning on that many test splits), the CGI grid pixel size (for every target type, rasters
   included), the exposure buffer, composite scaling, and whether to run each
   channel on its own. Choose the range-based radius prior when the distance of
   influence should not depend on the ladder's spacing.
   Longitudinal runs add wave fixed effects, on by default, and an optional
   neighbourhood column. There is no formula selector: the channel set names the
   modalities and the sweep picks the functional form.
5. **Run.**

Covariates listed as categorical are one-hot encoded and counted as covariates
automatically; there is no need to list them twice. **Missing categorical
values**, beside that list, decides what an empty category does: **Drop the
row** (default, as for a missing numeric covariate) or **Keep as a level of its
own** (a `<column>=missing` dummy). In a run file it is
`categorical_missing = "drop"` or `"indicator"`.

### Spatial smooth and spline settings

The spatial smooth compares a list of candidate sizes and keeps the one its
criterion prefers, or none. A size is the number of radial functions per
spatial cluster, on top of each cluster's level and linear trend (`0`). When
the largest candidate wins, the log warns and the results record `at_cap`: a
larger smooth might fit better, so add larger values (and raise the knots) to
let the criterion decide. Every selection's criterion values are kept in
`results_summary.json` (see OUTPUTS).

| Setting (form label) | Default | What it does |
| --- | --- | --- |
| `spatial_adjust_method` (**Spatial-confounding adjustment**) | `none` | `basis`: an unpenalized thin-plate basis in the outcome model (Keller & Szpiro 2020); `spatial_plus`: Spatial+ with penalized smooths per site (Dupont et al. 2022), see below. Runs and run files from before the rename say `ks_aic` (read as `basis` + `df_outcome_ic`) |
| `spatial_adjust_select` (**Basis size**) | `df_outcome_ic` | How a `basis` sets its size: `df_outcome_ic` (df by AIC/BIC of the outcome model without the exposure), `df_exposure_ic` (df by AIC/BIC of the exposure model, "df-Spatial+"; unpenalized, so the same adjustment with another size), `fixed_scale` (the pattern scales below), `scale_ic` (a scale chosen by AIC/BIC, see below) |
| `spatial_select_scales_m` (**Candidate scales (m)**) | `[50000, 30000, 20000, 15000, 10000, 7000, 5000, 4000, 3000]` | Pattern scales the scale selection compares, besides no smooth |
| `spatial_select_criterion` (**Scale criterion**) | `bic` | AIC-NE or BIC-NE picks the scale; both are always saved |
| `spatial_select_controls` (**Controls' scale**) | `target` | Negative controls use the target's selected scale, or (`own`) select their own |
| `spatial_tune_select` (**Tuning scale**) | `fixed_scale` | `scale_ic` chooses the tuning scale per split by the same rule, on that split's train+val rows |
| `spatial_tune_method` (**Residualize the search inputs**) | `basis` | `spatial_plus_inputs` (with `spatial_plus`, linear form only): tune on every input's Spatial+ residual, see below |
| `spatial_plus_groups_column` (**Spatial+ groups column**) | unset | A target column whose values are the Spatial+ groups (a site); unset = clusters split at `spatial_adjust_eps_m` (default 10 km for Spatial+), smaller than `spatial_adjust_min_component` (default 30) merged |
| `spatial_plus_k` (**Basis size per group**) | 300 | Knots of each group's penalized thin-plate spline, at most its rows − 4 (mgcv's `k`) |
| `spatial_plus_criterion` (**Penalty criterion**) | `gcv` | Picks every group's smoothing parameter: `gcv` (as published) or `reml` |
| `spatial_plus_checks` (**Check criteria**) | `[]` | Criteria also run; their rows are marked `check` |
| `spatial_plus_step1_covariates` (**Exposure step adjusts for the covariates**) | `false` | The published first step removes only the exposure's spatial part; `true` adjusts it for the covariates too |
| `spatial_adjust_df` (**Spatial df candidates**) | `[0, 1, 2, 3, 4, 6, 8, 11, 15, 20]` | Sizes compared, besides no smooth; a list in a run file, `0, 2, 5` in the form, `--spatial-adjust-df 0 2 5` on the command line |
| `spatial_adjust_criterion` (**Spatial df criterion**) | `aic` | `bic` penalises size more, so it picks a smaller or equal smooth |
| `spatial_adjust_eps_m` (**Cluster gap eps**) | 0 (automatic) | Entities farther apart than this fall into different clusters |
| `spatial_adjust_neighbours` (**Cluster neighbours**) | 10 | With eps automatic, entities linked through this many nearest neighbours form one cluster |
| `spatial_adjust_knots_min` / `_max` (**Fewest / Most knots per cluster**) | 35 / 150 | Knots of each cluster's smooth; a cluster holds at most `knots_max` radial functions |
| `spatial_paired_smooth` (**Paired-test smooth**) | `own` | `df_exposure_ic` only: the smooth each exposure of a paired CGI-vs-exposure test is scored with, see below |
| `spatial_adjust_scale_m` (**Spatial pattern scales (m)**) | unset | Define the smooth by a distance instead of a size, see below; a list in a run file, `5000, 20000, 10000` in the form, `--spatial-adjust-scale-m 5000 20000` on the command line |
| `spatial_adjust_min_component` (**Smallest cluster**) | 0 (30 with scales, none without) | A smaller cluster shares its nearest larger cluster's level instead of having its own |
| `spatial_tune_scale_m` (**Tune within areas of (m)**) | unset (0) | Tune the composite on variation within areas of about this size, see below |
| `residualize_spline_df` (**Covariate spline df**) | 4 | Spline size of each continuous covariate when **Covariate residualization** is Spline |
| `residualize_spline_min_unique` (**Distinct values for a spline**) | 7 | A covariate with fewer distinct values (a code, a dummy) enters linearly |
| `exposure_response_spline_df` (**Exposure-response spline df**) | 4 | Spline size of the exposure-response curve and its linearity test |

A run file that sets `spatial_plus` together with `spatial_adjust_df`,
`spatial_adjust_scale_m` or `spatial_paired_smooth` is refused at plan time
with the spelling to use instead (`basis` with `df_exposure_ic` or
`fixed_scale`), since those settings do not act on Spatial+.

When the exposure model picks the df (`df_exposure_ic`) the smooth is
selected on the exposure, so the CGI and the
exposure it is compared with (a channel or a comparator) can each have their
own. `spatial_paired_smooth` decides what a paired test uses: `own` (each
exposure's own smooth, as when it is scored alone, so the paired difference is
the difference of the two printed held-out scores), `cgi` (the CGI's smooth for
both, the behaviour before this setting existed), `outcome` (one smooth
selected on the outcome given the covariates, the `df_outcome_ic` rule) or
`max` (the larger of the two exposures' sizes for both). When the outcome model
picks the df the smooth is selected on the outcome already, so every value behaves as `outcome`, and the
paired rows record it so.

**Scale selection.** `spatial_adjust_select = "scale_ic"` (with `basis`)
chooses the pattern scale on each held-out split the way Keller & Szpiro
(2020, §4) choose the amount of adjustment: the outcome model without the
exposure (covariates, then the basis at each candidate scale) is fitted on the
split's train+val rows, and the scale with the smallest BIC (BIC-NE, the
default) or AIC (AIC-NE) wins; no smooth is a candidate too. Every candidate
is built on one set of clusters (gap `spatial_adjust_eps_m`, default 10 km), so
only the smooth changes. The test rows never enter the choice; the chosen
scale's basis is then built on the held-out rows. Negative controls use the
target's scale unless `spatial_select_controls = "own"`. The slopes are also
reported at every candidate and unadjusted, so the chosen scale sits on the
scale curve. Keller & Szpiro found AIC-NE best in most settings and BIC-NE
better under bias amplification, and more adjustment can amplify bias, so a
falling estimate alone does not show confounding. With
`spatial_tune_select = "scale_ic"` the same rule picks the tuning scale per
split. Every basis run saves the AIC-NE / BIC-NE profile of the target and
each control on every split, and the effective bandwidth of every candidate
(see OUTPUTS), whatever its select setting.

**Spatial+.** `spatial_adjust_method = "spatial_plus" reports Spatial+
(Dupont, Wood & Augustin 2022) beside the unadjusted results, on every
held-out split. The model is y = β x + covariates + f(t) + ε with f a
penalized thin-plate spline. Spatial+ first fits the exposure on location,
r_x = x − f̂_x, then the outcome on that residual, y = β r_x + covariates +
f⁺(t) + ε, so β̂⁺ = r_xᵀ(I − S)y / r_xᵀ(I − S)r_x with S the outcome model's
smoother. Unpenalized, both steps give the basis adjustment (Dupont §4); the
bias Spatial+ removes is the one the smoothing penalty brings. Here each
group (a site) gets its own intercept, linear trend and penalized smooth with
its own smoothing parameter, the analogue of mgcv's `y ~ group + s(x, y, by =
group, bs = "tp", k = K)`, a site-specific extension of the published method.
The exposure's penalties are chosen on each group alone (no covariates, as in
the paper); the outcome model's jointly, with the exposure in it, by GCV or
REML. The penalty is chosen for fit, not for bias (Paciorek 2010;
Papadogeorgou 2021), so read Spatial+ as a sensitivity analysis. It covers the
held-out slopes of the CGI, every standalone channel and comparator on the
target and each negative control (per SD0, IQR and p5–p95 range), D and ΔD per
control, and the paired ΔR²; the slope's interval uses the Bayesian
covariance mgcv reports, and the bootstraps refit both steps on every
replicate with the penalties fixed. A two-valued target is skipped (Gaussian
outcomes only), and sampling weights do not enter it (the run warns). A group
whose smooth uses over 90 % of its functions logs a warning: raise
`spatial_plus_k`.

**Spatial+ on the search inputs.** With `spatial_adjust_method =
"spatial_plus"`, `spatial_tune_method = "spatial_plus_inputs"` tunes the
composite on "local" greenery, a geofuse extension of Spatial+ (not the
published method). On each split's train+val rows every search column
(channel × radius × statistic) is residualized on its own penalized smooth per
group, the outcome smoother is fitted on the outcome, the covariates and the
groups' smooths without any exposure, and the outcome and every residual are
multiplied by (I − H)^½, H that smoother's hat matrix. A least-squares slope
of the transformed outcome on any mix of transformed residuals is then
Spatial+'s second-step slope of that mix with the outcome smoother's
penalties held at the outcome-only fit, so the sweep, posterior and null
calibration all work on Spatial+ residuals (choosing the penalties jointly
for each of the many candidate composites is not feasible). The covariates
are absorbed by the transform. The penalties are kept per split, so the
standalone searches and the null outcomes of the repeated-split calibration
use the real outcome's smoother. Synergy terms need positive inputs, which
residuals are not, so the linear form only. The tuned composite is reported
on the raw inputs by Spatial+ itself, and the search's own posterior β is the
composite of residualized inputs scored by the transform. The run records,
per channel, the median edf and absorbed share of its columns, the outcome
smoother's λ and edf, and its effective bandwidth (`spatial_tuning` in the
results).

**Pattern scales.** A size per cluster removes patterns of different lengths
in different places: 20 functions in a cluster 800 km across remove regional
gradients, in a cluster 10 km across neighbourhood ones. `spatial_adjust_scale_m`
defines the smooth by a distance instead, so it means the same everywhere:
exposure variation coarser than about that scale is treated as confounded and
removed. Each cluster gets as many knots as its occupied area needs at that
scale, every radial function is used and no criterion runs. The scale is an
assumption about where confounding acts, so choose it from the study's
hypothesis rather than from a criterion (a criterion on the exposure keeps
preferring the smallest scale offered), and keep it above the error in the
entities' locations. With a scale set:

- clusters split where entities are more than `spatial_adjust_eps_m` apart,
  by default twice the first scale, and a cluster smaller than
  `spatial_adjust_min_component` (default 30) joins the nearest larger one;
- the smooth depends on the locations only, so the CGI, every channel,
  comparator and negative control share it, and paired tests use it on both
  sides;
- with several scales, as in `[5000, 20000, 10000, 3000]`, the first is the
  primary one (scores, paired tests, verdicts) and every slope is also reported
  at the others and without a smooth, on every held-out split (one split when
  **Held-out splits** is 1), so one run gives the curve of the slope across
  scales. The extra scales cost one more set of slopes and bootstraps each;
- a cluster needing more than 400 radial functions, or a smooth above 2,000 in
  all, is logged as a warning: a larger scale or a smaller cluster gap keeps it
  smaller.

Without a scale, the run warns when one cluster is more than five times as
wide as the typical one, or holds over a quarter of the entities while twice
as wide: the neighbour rule has then chained distant places into one cluster,
and a cluster gap or a scale separates them.

**Tuning within areas.** The smooth normally enters the reporting only: the
composite is tuned on all variation the covariates leave, then scored within
areas. That answers whether a choice made on the whole map survives within
areas. `spatial_tune_scale_m` asks the other question, which layer, radius,
statistic and weights carry the association among entities in the same area:
the smooth at that scale, built as above on the rows each search uses (every
held-out split builds its own), joins the covariates of the whole search, so
the sweep, the posterior, the null calibration, the standalone studies and the
negative-control re-tune all work on variation within areas. With it:

- the scores and slopes use the same scale unless `spatial_adjust_scale_m` is
  set; a first scale different from the tuning scale is allowed but logged as
  a warning, since the primary results then answer a different question than
  the search did;
- the composite's weights on the raw scale refer to the spread within areas,
  and the record gives, per channel, the share of its variance the smooth
  absorbs: a channel that is mostly regional has little left to tune on;
- one tuning scale per run: compare scales with one run each;
- a smooth with more columns than a quarter of the rows, or a cluster with
  nearly one knot per entity, is logged as a warning, since the search could
  then fit noise.

### Posterior warm starts

A synergy posterior sums its likelihood over the rows, and most of a cold fit's
time goes into tuning the sampler during warm-up. Two warm starts shorten that
without changing what the posterior targets:

| Setting (form label) | Default | What it does |
| --- | --- | --- |
| `synergy_warm_start` (**Start synergy from a linear fit**) | on | A short linear fit of the same columns starts the synergy sampler: its step size, its scales for the shared parameters and its mean as the starting point, the interaction weights starting small. The synergy warm-up is then 250 iterations |
| `outer_warm_start` (**Warm-start later splits**) | on | Each held-out split after the first starts every posterior from the latest fit of the same channel and form: its starting point and its scales for every parameter, with a 150-iteration warm-up that tunes only the step size |
| `outer_posterior_draws` (**Draws on later splits**) | unset (as the first) | Draws per chain on the later splits only; their warm-up follows unless `outer_posterior_warmup` is set |
| `outer_posterior_warmup` / `outer_posterior_chains` | unset (as the first) | Warm-up and chains on the later splits only (run file and command line) |

### Posterior priors

`posterior_priors` (run file and command line; the Fusion tab uses the
defaults) sets any prior of the index posterior for every fit of the study: the
composite, each single channel, the null refits, re-tunes and repeated splits.
Keys left out keep their defaults; per-channel keys take one number for every
channel or a table by channel name, and a channel the table leaves out keeps
its default.

| Key | Default | Prior |
| --- | --- | --- |
| `mu_center`, `mu_scale` | the ladder's log rungs (or range) | Normal location of the radius kernel, in log metres (`log(500)` = 6.21); per channel |
| `kw_loc`, `kw_scale` | `log(mu_scale default)`, 0.75 | LogNormal width of the radius kernel; per channel |
| `radius_concentration` | 1 (range prior: the log-width shares) | Dirichlet over the rungs, for `radius_kernel = "dirichlet"` |
| `aggregator_concentration` | 1 | Dirichlet over the statistics; per channel |
| `weight_concentration`, `interaction_concentration` | 1 | Dirichlet over the channel weights (per channel) and the synergy terms |
| `beta_scale`, `sigma_scale`, `sigma_u_scale` | 1, 2, 1 | Normal effect, HalfNormal residual SD and panel entity-intercept SD |

```toml
[defaults.fusion.posterior_priors]
mu_center = { ndvi = 6.9 }      # kernel location near 1 km for NDVI
mu_scale = 0.5
weight_concentration = { ndvi = 2, gvi = 1 }
```

On the command line: `--posterior-priors '{"mu_center": {"ndvi": 6.9}}'`.

A warm-started fit is checked against the fit it started from: when its
largest R-hat is above 1.01, or its effective sample size is below both 80 % of
the source's (per draw) and 100 per chain, it is refitted cold with a warning. Every fit records
where it started, its warm-up and any fallback (see OUTPUTS). Turning a warm
start off gives the earlier draws exactly.

### Raw-unit effect sizes

Every run reports the held-out change in the outcome, in its own units,
per interquartile range and per 5th–95th percentile range of the CGI, each
channel and each comparator (results panel "Raw-unit effect sizes",
`raw_effects.csv`, and on every held-out split in `outer_splits.csv`). The
ranges are each exposure's on the split's train+val rows. To report per a
published increment instead, give it per exposure in a run file or on the
command line:

```toml
[defaults.fusion]
fixed_iqr = { ndvi = 0.1, ndvi_500m = 0.1 }
```

```bash
geofuse fusion ... --fixed-iqr "ndvi=0.1, ndvi_500m=0.1"
```

The names are `cgi`, a channel (`ndvi`, `gvi`, `veg`, `terrain`) or a
comparator column. The same increment is used for that exposure in
`exposure_response.csv`; `exposure_iqr` remains the increment for the
exposures `fixed_iqr` does not name.

### Sampling weights

Name the target column holding each entity's sampling (or analytic) weight:

```toml
[defaults.fusion]
weight_column = "weight"
```

The run then reports, on every held-out split, weighted versions of the
score, the slopes, the negative controls, the paired differences, the
specificity contrast and the raw-unit effects next to the unweighted ones
(`weighted.csv`, weighted rows of `outer_splits.csv`, "(w)" lines in
`geofuse results`). The search itself stays unweighted, so the weights
change what is reported about the chosen composite, not how it is chosen.

| Setting | Default | What it does |
| --- | --- | --- |
| `weight_column` | unset | Target column of weights; rows with a missing or non-positive weight are left out of the weighted results only |
| `weight_search` | off | Also weight the search (residualising, sweep, posterior, its null refits): a weighted likelihood. Needs `index_form = "linear"`; the run warns that the posterior and the null calibration refer to the weighted likelihood |

Turn `weight_search` on only when the question is explicitly about the
population the weights describe, or when selection is believed to change
which exposure is chosen, and say so in the methods; it then needs its own
null calibration. The dashboard sets the weight column in the target
section (**Sampling weight column**); `weight_search` has no dashboard
field: set it in a run file or with `--weight-search`, and a study re-run
from the dashboard keeps it.

### Null calibration of the held-out decision

With **Held-out splits** at 2 or more, a repeated study decides on the
corrected test of each result across its splits. These settings measure how
often that decision fires on outcomes unrelated to greenery, inside the same
job; the preparation, the exposure tensor and the caches are the real run's.

| Setting (form label) | Default | What it does |
| --- | --- | --- |
| `outer_report` (**Later splits report**) | `full` | `decision` keeps only the estimates the corrected tests read on the later splits (no bootstrap intervals or permutation p-values); the tests themselves are unchanged |
| `outer_null_runs` (**Null outcomes**) | 0 | Null outcomes, each run through the same search and held-out splits and seeds in the decision report |
| `outer_null_kind` (**Null outcome kind**) | `spatial` | `spatial`: area means permuted across areas, variogram-matched surrogates within them; `free`: the outcome permuted over entities (within waves); `both`: each, as two rates |
| `outer_null_group` (**Null areas column**) | unset | Any target column of areas (a site or city; text or a numeric code, a covariate or not) whose area means the spatial null permutes; entities without a value form one area. A run file naming a column the target lacks is refused when planned. Unset = clusters split at gaps of `spatial_adjust_eps_m` (also in a study without spatial adjustment), else twice the first pattern scale, else the 10-nearest-neighbour components; `spatial_adjust_min_component` joins smaller clusters to their nearest |
| `outer_null_stop_after`, `_low`, `_high` (**Decide after nulls**, **Stop at or below**, **Stop at or above**) | unset | A sequential rule fixed in advance: after that many nulls, stop as not inflated at or below `_low` rejections, as inflated at or above `_high`, else run all |
| `outer_null_workers` (**Nulls at once**) | automatic | Nulls run in parallel, each worker holding one copy of the study and its own sampler (about 2–3 GB each); automatic uses up to 4 workers, fewer when cores or memory are short |

```toml
[defaults.fusion]
outer_splits = 10
outer_report = "decision"
outer_null_runs = 100
outer_null_kind = "spatial"
outer_null_group = "site"
outer_null_stop_after = 50
outer_null_stop_low = 1
outer_null_stop_high = 7
```

The results record how the spatial null was grouped, the number of areas,
the smallest and the largest area's share; fewer than 5 areas, or one
holding more than a quarter of the entities, logs a warning, because
permuting the area means then changes little.

Each null costs about one repeated study in the decision report. A cancelled
or repeated job keeps its finished nulls and continues from the next one. The
results list, per null kind, the rejections with their exact interval and the
real outcome's corrected p ranked among the nulls' (see OUTPUTS for
`null_summary.csv` and the variogram table). Panels are refused: their rows
are not exchangeable entities.

### Reading the results panel

- **Headline.** Held-out test score with its 95 % interval, the significance
  test that actually applies (permutation for cross-sectional, Wald for
  mixed-effects), the direction of the relationship, and the verdict against the
  channel that scores best on train+val: "CGI vs standalone — objective
  (held-out)" is the paired held-out test, and "CGI vs standalone — AIC/BIC
  (in-sample)" beside it is a secondary statistic. Under it, the covariates
  some rows were missing, with how each was handled and how many rows with an
  outcome were dropped.
- **Study detail.** Per study: the discovered radii, aggregators and weights,
  per-subset scores, and the discovery diagnostics, which cover what the sweep
  picked and how contested it was, the posterior weights with credible
  intervals, whether the discovery reproduced across reshuffles, the composite's
  gain over each channel alone, and the false-positive rate on permuted
  outcomes with its exact 95 % interval. The default of 16 null refits is a
  quick check, and the panel says so; set **Null calibration fits** to at least
  100 before claiming calibration, and to 200 for a final, reported run.
  With negative controls, each study also shows the frozen composite's slope on
  the target and on every control, the paired difference, and a warning when a
  control's association cannot be told apart from the target's.
- **GVI coverage.** Which GVI radii were searched, each radius's entity
  coverage, and how many cells and entities the coverage gate left out.
- **CGI vs comparator exposures.** Each comparator's held-out score, interval,
  p-value, n and β next to the composite's, with the paired difference and its
  Holm p-value (descriptive for non-primary comparators).
- **Specificity contrast** (when on). Per control and exposure: the four
  slopes, each exposure's |β target| − |β control|, and their difference with
  its paired interval, p and Holm p; positive means the composite is the more
  specific.
- **Across held-out splits** (with several splits). Each result's spread,
  share of splits holding and corrected p, the specificity contrast per
  control included; **Posterior across held-out splits** gives the range of
  β, each term's weight and R50 / R90, the share of splits in which a term
  has the largest weight, and the forms chosen.
- In a spatially adjusted run the negative-control, comparator and
  specificity tables add a **Spatial smooth** column with the df of the smooth
  each slope adjusts for, and the captions say what was adjusted.
- **Covariate impact**, **channel collinearity**, **composite maps** (when
  "Write composite map" / `write_composite_map` was on; off by default),
  **mixed-effects metrics**, and an index of every file written.
- **Generate CGI Map**, under the map viewer, maps this study's CGI (or a
  formula file's) over an area of interest as a background job: pick the
  area, the map resolution (the study's CGI grid by default), the scaling,
  optional map years, and the NDVI and GVI files (one, or one per year with
  the year in its name). "Download Missing NDVI and GVI" fetches the files a
  year lacks. The maps this study made are listed under the button, each with
  a preview and its coverage (see [CGI maps](#cgi-maps)).

See [OUTPUTS.md](OUTPUTS.md) for the folder layout.

### Performance

Every run logs a stage-by-stage wall-clock breakdown with the peak memory the
job's processes held during each stage (the commit charge on Windows), and
parallel phases log how many workers were actually busy and what limited the
pool. The same breakdown is in `results_summary.json` (`stage_timing`,
`peak_memory_gb`).

A fusion job runs its own numpy / BLAS on 4 threads (`limits.job_threads`,
`geofuse config set limits.job_threads 8`): the engine gains little beyond
four, and each thread's buffers count against the machine's memory. Its process
pools run one thread per worker and cap GDAL's raster cache at 128 MB per worker
(set `GDAL_CACHEMAX` to change it). The command's own processes (the
supervisor, `watch`, `status`, the remote agent) compute nothing heavy and run
on one thread, a few tens of MB each.

How many fusion studies to run at once (`limits.fusion`) depends on memory:
each holds about 7 GB at its peak while it pre-aggregates the greenery. On a
32 GB machine three at once is the measured limit; see
[PERFORMANCE.md](PERFORMANCE.md) for the figures.

Thread pools take about a third of the cores, because each task is already
multi-threaded inside numpy. Process pools take 80 % by default and are also
bounded by free memory, since every worker is a fresh interpreter. A log line
saying `limited by free memory` means closing other applications would widen the
pool; `limited by cores` means the machine is fully used.

The posterior logs its own time, and the null calibration logs a progress line
about every tenth of its refits with the time left.

The posterior's chains (**Chains**, 4 by default) run in parallel, one CPU core
each. A log line saying the chains `run one after another` means the process
had already started JAX with fewer CPU devices than chains; the result is valid,
only slower.

```bash
GEOFUSE_CPU_SHARE=0.5 streamlit run ui/app.py   # halve the process-pool share
GEOFUSE_WORKERS=8 streamlit run ui/app.py       # cap every pool at 8 workers
```

GVI runs end with a `Throughput:` log line: points searched, panoramas
downloaded and segmented, each per second, how busy the GPU was, and throttle
events. These settings size the stages and set the model's precision, in the
GVI tab's **Download & GPU Throughput** box or as run-file keys and
command-line flags:

| Setting | Default | What it does |
| --- | --- | --- |
| `download_concurrency` (**Concurrent Downloads**) | 16 | Panoramas downloaded at once |
| `batch_size` (**GPU Batch Size**) | 1 | Images per GPU forward |
| `batch_wait_ms` (**Batch Wait (ms)**) | 20 | Longest wait for a batch to fill |
| `precision` (**GPU Precision**) | `fp16` | `fp32` repeats the masks of runs made before FP16 was the default |

If the GPU is busy well below 90 % and there are no throttle events, raise
`download_concurrency`; if throttle events climb, lower it, since Google limits
requests per address whatever the pool size. Keep `batch_size` at 1 unless a
larger batch is measurably faster on your GPU: batched forwards change a few
pixels' labels. On one RTX 4060 Ti against Google, FP16 segments about 50
panoramas per second and FP32 about 28 to 31; at those rates the GPU, not
Google, is the limit, so a pool above 16 gains nothing there.

Keep one precision within a study: values differ by about 0.00005 GVI between
the two, far below anything a model of the outcome can see, but a series is
cleaner made one way.

```bash
geofuse gvi city.gpkg --download-concurrency 24
geofuse gvi city.gpkg --precision fp32
```

While a GVI run works, its log gets a summary line at most every 30 seconds:
points done; how many were sampled, had no panorama, had no capture in the
year or month window, or failed; cache hits, downloads, the rate and throttle
events. Warnings and errors appear as they happen. `log_points`
(**Log Every Point** under Download & GPU Throughput, `--log-points`, or `log_points = true` in a run file) adds a line for every
point and panorama, for debugging; the log then grows with the number of
points.

`sampling = "area"` (**Sampling**: **Every panorama in the area**, `--sampling
area`) lists every panorama inside the study area (polygons, or points with a
buffer) and samples each one where it was taken; the grid resolution is then
unused and the samples always sit at panorama positions. It takes the recent
and specific-year capture modes, the package download and no shards.

`sample_at_panorama` (**Save at Panorama Positions**, `--sample-at-panorama`)
writes each sample where its panorama was taken instead of at the grid point
that found it, one row per panorama. A historical capture's position costs one
more request; without the option it takes the position of the panorama that
listed it.

`include_user_panoramas` (**Include User Panoramas**,
`--include-user-panoramas`) also samples Google's user-uploaded panoramas: a
grid point with no Street View panorama within the search radius takes a user
panorama there, and area sampling adds those found by a search every 50 m over
the area. The samples get a `pano_source` column (`official` / `user`) and the
sidecar counts both. Off, runs are unchanged.

`pano_metadata` (`--pano-metadata heading tilt ...`, or a list in a run file;
presets leave it out like the other run options) records panorama metadata of the
capture each sample used: `heading`, `tilt`, `roll` (degrees; tilt 90 is
level), `elevation` (Google's two values, meaning unverified) and `country`.
`capture_position` takes a historical capture's own position from the same
answer instead of the listing panorama's, so `sample_at_panorama` costs no
extra request. None chosen (the default) writes today's columns. In the GVI
tab it is **Panorama Metadata**.

Per-job logs are written in full to `logs/jobs/<job_id>.log`; the in-app view
keeps only the last 100 lines.

---

## 2. Command line

Every engine also runs from the `geofuse` command, installed with the
environment (`python -m geofuse` does the same). It uses the dashboard's
settings and defaults, so a run started here writes the files a run started in
a tab would. Jobs run in a background supervisor: one terminal starts them,
another follows them, and closing either leaves them running.

### First steps

```bash
conda activate geofuse
geofuse doctor                                   # is this machine ready?
geofuse auth earthengine                         # sign in once (NDVI)
geofuse config set earthengine.project my-cloud-project
geofuse credentials set streetview-key           # optional: GVI scrapes without one
```

**Street View API key (optional).** The scraper needs no key. To download
through Google's documented API instead, create a key in a Google Cloud
project with the **Map Tiles API** enabled and billing on, store it with
`geofuse credentials set streetview-key`, and set `download_mode = "api"` on
the GVI step (or choose **API (Street View)** in the GVI tab, which also takes
a key typed there). `geofuse doctor` then runs one search through the API and
shows Google's reason if it refuses the key. Google bills each tile and search
request; the API sees only the most recent capture at each place.

### One engine, no run file

```bash
geofuse ndvi city.gpkg --range 2019-05-01:2019-09-30 --cloud-max 20
geofuse gvi city.gpkg --capture-mode column --year-column year
geofuse fusion --target cohort.gpkg --outcome cesd --covariate age \
    --ndvi city_ndvi.tif --gvi city_gvi.gpkg
geofuse cgi-map area.gpkg --study JOB --year 2015 --year 2018 \
    --ndvi ndvi_2015.tif ndvi_2018.tif --gvi city_gvi.gpkg
```

Each submits its jobs and returns. `--foreground` runs them in this terminal
instead, `--plan` only lists them, and `--save run.toml` writes the run file the
command stands for. `--ndvi` / `--gvi` take one file, several files matched to
years by name, or `YEAR=FILE` pairs.

### Run files

A run file (TOML) holds a whole analysis: the downloads and the fit that uses
them.

```toml
format = "geofuse-run"
version = 1
output_dir = "results"

[[ndvi]]
name = "city"
study_area = "data/city.gpkg"
year_column = "year"
cloud_max = 20

[[gvi]]
name = "city"
study_area = "data/city.gpkg"
capture_mode = "column"
year_column = "year"

[[fusion]]
name = "cesd"
target = "data/cohort.gpkg"
outcomes = ["cesd"]
covariates = ["age"]
mode = "year-aware"
date_column = "interview_date"
ndvi = "@ndvi.city"        # the files the ndvi step writes ("@ndvi.city[max]" for one statistic or chain)
gvi = "@gvi.city"
```

`geofuse config template pipeline -o run.toml` writes a commented example with
every setting at its default (`ndvi`, `gvi` and `fusion` templates too). A
step's settings resolve in this order, later winning: the default, the step's
`preset`, the file's `[defaults.<engine>]`, the step, the command line. Unknown
keys and out-of-range values are refused with the key named, and so is anything
that looks like a credential. Relative paths are read from the run file's
folder.

```bash
geofuse plan run.toml                       # the jobs, numbered, with settings that differ from the defaults
geofuse submit run.toml                     # start them in the background
geofuse run run.toml                        # or run them here until they end
geofuse submit run.toml --cloud-max 30      # a setting for every step that has it
geofuse submit run.toml --set ndvi.city.cloud_max=30   # one step
geofuse submit run.toml --only gvi.city     # one step; the steps it needs are taken as done
```

A step starts when the steps it references finish; independent steps run side
by side within the limits below.

### Exposure through several locations

A person's exposure can come from several places, each weighted by the time
spent there: a GPS trace, a list of stops, home and work. Each location reads
the statistics of its own CGI cell's discs, exactly as a single location does,
and the person's value is the time-weighted mean over the locations, per wave.

```toml
[[fusion]]
name = "cesd_mobility"
target = "data/cohort.gpkg"           # one outcome row per person
outcomes = ["cesd"]
mode = "year-aware"
date_column = "interview_date"
ndvi = {2015 = "ndvi_2015.tif", "2015-07" = "ndvi_2015_07.tif"}
gvi = {2015 = "gvi_2015.gpkg", "2015-07" = "gvi_2015_07.gpkg"}
locations = "data/gps_stops.gpkg"     # one row per location
location_id_column = "pid"            # joins a location to its person
location_weight_column = "minutes"    # time spent there (1 each when unset)
location_period_column = "period"     # optional: the greenery a location reads
location_category_column = "mode"     # optional, with:
location_categories = ["stationary", "walking"]
```

- Without `locations`, the target itself holds the locations: several rows per
  `location_id_column`, the first row giving the person's outcome and
  covariates. This works for cross-sectional and year-aware runs; a panel takes
  its locations as a separate file.
- `location_period_column` lets one person sample several seasons or years. A
  location reads the greenery labelled with its period (`2015`, `2015-07`), so
  each period needs its NDVI and GVI files under that label; locations without
  a period read their wave's files. Periods need a year-aware or longitudinal
  run.
- `location_wave_column` ties each location of a panel to one wave; without it
  every wave of a person uses all of their locations.
- Each location's cells are scaled to its time weight, so a location's share is
  its share of the time whatever its shape (a point on a cell edge, a line, a
  polygon). Locations are read at the CGI grid (10 m by default).

### NDVI aggregation chains

By default each date mode writes one composite per temporal statistic. A
reference product may instead summarise each scene's neighbourhood before the
temporal statistic, or mask water on the finished composite only. An
aggregation chain states the order:

```toml
[[ndvi]]
name = "city"
study_area = "data/city.gpkg"
year_column = "year"
chains = [
  {name = "mean", steps = ["temporal:mean"]},
  {name = "f500", steps = ["focal:mean:500", "temporal:mean", "water_mask"]},
]
```

Each chain has exactly one temporal step. Steps before it act on every scene,
steps after it on the composite:

| Step | What it does |
| --- | --- |
| `focal:<stat>:<radius_m>` | The mean, max, min or median over a circle of that radius (above 0, at most 5,000 m) around each pixel, as Earth Engine's `reduceNeighborhood` computes it; a masked pixel stays masked |
| `temporal:<stat>` | The median, mean or max over the window's scenes |
| `water_mask` | Masks pixels open water covers at least half the time |

A chain named `f500` writes `city_2018_f500_ndvi.*` and records its steps in
the sidecar. Names use letters, digits and `_`, and must differ ignoring case.
`chains` replaces the statistics of every date mode the step uses;
`chains_ranges`, `chains_specific` and `chains_column` set one date mode. With
a neighbourhood step, scenes are fetched over the study area grown by the
largest radius, so pixels at its edge get whole neighbourhoods. **Mask water**
(`water_mask = true`) still masks every scene first, before each chain. A
fusion step names one chain's files with `@ndvi.city[f500]`. A chain that is
only a temporal step, with or without a leading `water_mask`, shares that
statistic's cached tiles. In the NDVI tab the same chains go into
**Aggregation chains** under each date mode's **Temporal statistic** picker;
a chain that does not check is named under the picker and blocks the run. On
the command line, chains are text:
`--chains-column "f500: focal:mean:500, temporal:mean, water_mask"`.

### Reusing NDVI tiles from a larger area

Every tiled NDVI download records its tile cache: the settings that shape the
values (dates, clouds, sensors, reflectance, resolution, statistic or chain)
and its study area. A later download with the same settings over a smaller
area, such as a narrower buffer or fewer features, takes each tile from that
cache wherever the earlier run covers every pixel the tile needs, and asks
Earth Engine only for the rest. The values are those a fresh download
computes; the sidecar counts the tiles taken (`tiles_salvaged`).

Caches written before these records existed are recorded from the jobs that
wrote them:

```bash
geofuse cache adopt JOB...    # finished, cancelled or interrupted NDVI jobs
```

Downloads small enough for a single tile keep no cache, so there is nothing to
reuse for them.

### Following and managing jobs

```bash
geofuse watch                       # full-screen monitor
geofuse status                      # one table (--json for scripts)
geofuse logs JOB -f                 # a job's log, followed
geofuse pause | resume | cancel JOB...   # or --all
geofuse wait JOB...                 # returns 0 when all completed
geofuse rerun JOB                   # the same job again; caches make it resume
geofuse rm --finished               # tidy the list
```

`geofuse watch` shows every job with its progress and time left, the selected
job's stages, settings and outputs, and its log as it grows. Keys: `p` pause,
`r` resume, `c` cancel (asks first), `a` all / unfinished, `/` filter, `l` wide
log, `s` next source (this computer, then each remote), `q` quit. Quitting
leaves the jobs running.

The dashboard's **Jobs** tab shows the same jobs: choose a **Source**, filter
the table, and pick a **Job** to see its stages, changed settings, outputs and
log, refreshed every two seconds. **Pause** / **Resume**, **Cancel** (confirmed),
**Re-run**, and for a finished fusion run **Load results**, which opens it in
the Fusion tab's results view.

Job ids can be shortened to any unique prefix. The supervisor starts with the
first `submit` and stops after ten idle minutes; `geofuse supervisor --stop`
stops it now. Exit codes: 0 done, 1 a job failed or was cancelled, 2 invalid
settings or inputs, 3 an environment problem. Should the supervisor itself stop
on an error, its jobs show as interrupted, never cancelled, and `geofuse rerun`
continues them from their caches.

### Limits shared with the dashboard

GPU, Street View, Earth Engine and fusion jobs each hold a slot while they run,
whether the dashboard or the command line started them:

```bash
geofuse config show
geofuse config set limits.gpu 2              # two GVI jobs at once
geofuse config set limits.earthengine 3
geofuse config set limits.max_parallel 6     # jobs the supervisor runs at once
geofuse config set limits.job_threads 8      # BLAS threads of each fusion job
```

### Results

```bash
geofuse results JOB                         # held-out score, direction, spatial adjustment, each channel alone, specificity, splits, null calibration, weights, radii
geofuse results output_results/fusion/<run>/    # any run, dashboard runs included
geofuse export JOB -o cgi.csv               # the per-entity CGI table (.gpkg, .csv or .geojson)
```

### CGI maps

A CGI map applies a finished study's formula (or one written by hand) to a grid
over an area of interest, so the index can be mapped where no target sits:

```bash
geofuse cgi-map area.gpkg --study JOB --ndvi ndvi.tif --gvi gvi.gpkg
geofuse cgi-map area.gpkg --study output_results/fusion/<run>/ --outcome cesd ...
geofuse cgi-map area.gpkg --formula formula.toml --map-resolution-m 25 ...
geofuse cgi-map area.gpkg --study JOB --year 2015 --year 2018 --download
```

- **Grid.** Square cells of `map_resolution_m` (the study's CGI grid by
  default), anchored at the origin of a planar CRS chosen for the area. Only
  cells whose centre lies inside the area are computed.
- **Values.** Each channel is reduced over a disc around every cell centre at
  the formula's radius and statistic, by the pre-aggregation the study itself
  ran (worker processes, the same rounding), so a cell holds the values the
  study would score there; the formula then combines them with its weights.
- **Years.** With years, each year gets its own map from its own NDVI and GVI
  files: one file for every year, files matched to years by name, or a
  `{year = file}` table. With `download = true` (`--download`), a year
  without a file gets one, over the area grown by the formula's radius: NDVI
  over the season months (`ndvi_season_start_month`..`ndvi_season_end_month`)
  at `ndvi_resolution_m` under `ndvi_cloud_max`, and GVI sampled every
  `gvi_grid_m` metres from captures within `gvi_max_year_difference` years.
  The GVI comes from the scraper, or from the Street View API with
  `gvi_download_mode = "api"` and a key stored with `geofuse credentials set
  streetview-key` (the panel also takes one typed in).
- **Scaling.** `scaling = "study"` (default) scales as the study's own map
  did, `"raw"` writes the formula's values, `"minmax"` rescales to [0, 1] over
  the map's cells.
- **Coverage.** The sidecar and the log report, per channel, the share of
  cells with data within its radius, the share of the area grown by the NDVI
  radius inside the NDVI raster, and the street-view samples within reach;
  anything under 95 % is a warning.

A formula file names a registered formula and its parameters:

```toml
formula = "weighted_average_gvi"   # or synergy_gm_gvi, weighted_average, synergy_gm
grid_spacing_m = 50                # optional: the default map resolution
whole_grid_scaling = false         # optional: what scaling "study" means

[parameters]
ndvi_radius = 200
ndvi_stat = "mean"                 # mean, median or percentile
gvi_radius = 300
gvi_stat = "percentile"
gvi_percentile = 75                # 10, 25, 50, 75 or 90
ndvi_weight = 60
gvi_weight = 40
```

`geofuse config template cgi_map -o map.toml` writes a commented run file for
one. In a run file the step is `[[cgi_map]]` with `area`, `study` (and `outcome`)
or `formula` (a file or an inline table), optional `years`, and `ndvi` / `gvi`
as a fusion step takes them, references to `[[ndvi]]` / `[[gvi]]` steps
included. `study = "@fusion.STEP"` maps a `[[fusion]]` step of the same file:
the map waits for it and, when it starts, reads the newest finished run of
that step in its output folder (a multi-outcome step needs `outcome`).

```toml
[[fusion]]
name = "cohort"
# ...
[[cgi_map]]
name = "city"
area = "data/city.gpkg"
study = "@fusion.cohort"
years = [2015, 2018]
download = true
gvi_grid_m = 25
```

### Presets, caches and credentials

```bash
geofuse preset list
geofuse preset show ndvi "Sentinel-2 10 m"           # as run-file lines
geofuse preset save ndvi "Lenient" --cloud-max 60    # or --from run.toml --step city
geofuse preset import shared.json
geofuse cache list
geofuse cache purge ndvi                # asks first; pano | ndvi | fusion | all
geofuse credentials show                # what is stored, never the values
```

Credentials go to the operating system's keyring (Windows Credential Manager,
macOS Keychain, Secret Service), or, where there is no keyring, to a file in
your configuration folder that only you can read. They never go to run files,
job records, logs or environment variables.

**Earth Engine sign-in without a browser** (a cluster login node): connect with
`ssh -L 8085:localhost:8085 HOST`, run `geofuse auth earthengine` there and open
the address it prints on your own computer. `geofuse auth earthengine
--no-browser` shows a code to paste instead (Google expires those sign-ins after
about a week), and `geofuse credentials set earthengine-service-account
KEY.json` uses a service account, which does not expire.

### On a cluster

The same commands run on any SLURM cluster; nothing is specific to one site.

1. Install the environment and sign in (above). Put the panorama and NDVI tile
   caches on a disk local to the nodes, or on scratch, since they are SQLite
   files and unsafe on a shared home directory:
   `geofuse config set paths.caches /scratch/$USER/geofuse-caches`.
2. Split large GVI steps with `shards = N` in the run file: N jobs over spatial
   blocks of the grid, then a merge that writes the usual outputs.
3. Write the job scripts, submit them, and follow them from the login node:

```bash
geofuse hpc script run.toml --account my-account --gpu-partition gpu \
    --setup "module load cuda; conda activate geofuse"
bash hpc-run/submit.sh
geofuse watch
```

`hpc script` writes one job array per dependency level and resource group (GVI
on a GPU, fusion with `--fusion-cpus` / `--fusion-mem`, the rest small) and a
`submit.sh` that makes each level wait for the one before. Each array task runs
one job, `geofuse run run.toml --level K --group G --array-task N`, which can
also be run by hand; `geofuse plan` shows every job's number, level and group.

### Following a remote machine from this one

A remote link shows another machine's jobs here, in `geofuse watch` and the
Jobs tab, over one SSH login. It needs `ssh` on this computer and GeoFuse on
the other machine; nothing is specific to one cluster or scheduler.

```bash
geofuse remote add cluster login.cluster.example.org --user me \
    --command "conda run -n geofuse geofuse" \
    --remote-state-dir /scratch/me/geofuse-state      # optional
geofuse remote attach cluster       # keep this terminal open
geofuse watch --remote cluster      # or the Jobs tab, Source "cluster"
geofuse remote fetch cluster JOB -o results/   # copy a job's outputs
```

`attach` logs in once (answer the password or second-factor prompt in that
terminal), starts `geofuse agent --stdio` there, and copies the remote jobs and
their logs into this computer's state folder every two seconds. Pause, resume,
cancel and re-run from the monitor or the Jobs tab travel back over the same
login. If the connection drops it reconnects by itself, with growing pauses;
meanwhile both views say the link is down and when the jobs were last read,
and send nothing. `--ssh-option "-i ~/.ssh/key"` adds options for `ssh` and
`scp`; `geofuse remote list` shows each remote and its link.

**Fetch outputs** in the Jobs tab copies a finished remote job's files over the
link into the state folder's `remotes/<name>/outputs/<job>/`. `geofuse remote
fetch` does the same with its own login and sends files over 16 MB through
`scp`.
