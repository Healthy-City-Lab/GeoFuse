# GeoFuse feature reference

GeoFuse measures two complementary views of urban greenery and fuses them into
a single composite index tuned against a health or environmental outcome. This
page says what each part does and what it expects. For how anything works
internally, read the code.

**Abbreviations.** GVI = Green View Index (eye-level greenery). NDVI =
Normalized Difference Vegetation Index (overhead greenery). CGI = Composite
Greenery Index (the fused index this toolbox produces). CRS = coordinate
reference system. CrI = credible interval.

---

## 1. Eye-level greenery: GVI

The share of a street-level view that is vegetation.

**Input.** A study area as GeoJSON, Shapefile or GeoPackage.
**Output.** A GeoPackage point layer (canonical), optionally per-cluster GeoTIFF
tiles, GeoJSON, and the raw panoramas and segmentation masks.

- Sources Google Street View panoramas over the study area and labels each with
  a DeepLabV3+ model trained on the Cityscapes classes. GVI is the share of
  pixels classed vegetation plus terrain.
- Each grid point takes the nearest panorama within half its cell's diagonal
  (14 m on a 20 m grid, 35 m on the default 50 m): far enough to reach every
  corner of the point's own cell, and no further, so a panorama that belongs
  to a neighbouring point is not taken twice.
- Samples sit at their grid points by default; **Save at Panorama Positions**
  writes each where its panorama was taken, one row per panorama.
- **Sampling: Every panorama in the area** skips the grid: every panorama
  Google lists inside the study area is sampled where it was taken, with its
  capture for the chosen year or season. On three 1 km² Calgary neighbourhoods
  this gave about twice the samples of a 20 m grid on the same streets.
  Places with only past imagery (no current panorama) are out of reach of both
  methods. If Google's listing changes form, the job stops and says the area
  method needs a fix.
- Two download modes, giving the same equirectangular images. **Package**
  (the default) needs no key: it reads Google Maps' own coverage and panorama
  endpoints, sees every historical capture, and is free. **API** uses Google's
  documented Map Tiles API with your key: it is billed per request and sees
  only the most recent capture at each place, so a specific-year run keeps a
  point only when that capture is within the year limit. Both skip indoor
  imagery and user photospheres. A key Google refuses stops the run with
  Google's reason.
- **Include User Panoramas** (off by default) also samples the 360° photos
  people upload to Google Maps, often the only imagery in parks and on
  trails. A grid point with no Street View panorama takes a user panorama
  within the search radius; area sampling adds the user panoramas a search
  every 50 m across the area finds (one per search, so dense clusters are
  thinned). Google's coverage listing does not hold them, so they are found
  through the keyless search Google Maps' web pages use, in either download
  mode, and fetched at the same width as Street View images. Each sample
  records its source.
- **Panorama metadata** per run (`pano_metadata`, none by default): the
  heading, tilt and roll of the image, Google's two elevation values and the
  country code, as Google gives them, for the capture each sample used.
  `capture_position` places a historical capture at its own position, which
  the metadata already holds, so saving at panorama positions needs no extra
  request per capture.
- Can target a historical capture year rather than the latest imagery, with an
  optional maximum year gap. The capture date lands in a `pano_date` column, so
  year-matched runs are usable for longitudinal analysis. A specific-year run
  carries its year in the file names, so one layer can be run for several
  years into one folder.
- Can limit captures to a range of months, such as May to October for leaf-on
  panoramas, either excluding the rest or using them only when nothing in the
  window exists. It applies in every capture mode; within a year the capture
  nearest the middle of the window wins. Off by default.
- The sidecar records the capture rule and what was sampled: points with a
  value, points with no capture in the window, and the capture years and months
  used.
- Can split a layer by a year or date column and produce one output per year.
- Files can be merged into groups before running, so a year split across several
  files yields a single output.
- Projects each study area to the most accurate planar CRS for its extent, so
  grid cells are true squares in metres. Distortion above 2 % is warned about.
- Panoramas are cached across runs. Interrupted jobs resume after the study area
  is re-uploaded and hash-verified.
- Search, download and segmentation run as separate stages: a pool of downloads
  (16 at once by default) prepares images for the GPU, which labels them one at
  a time unless a batch size is set. On a single desktop GPU the model already
  keeps the card busy, so batching seldom helps, and a batched forward labels
  roughly one pixel in 10,000 differently; the default keeps results identical
  to labelling each image alone. Google's throttle applies whatever the pool
  size, and the run slows itself down when Google pushes back.
- On an NVIDIA GPU the model runs in half precision (FP16) and is replayed as
  one recorded CUDA graph rather than launched layer by layer, about 1.8x the
  panoramas per second of full precision. FP16 moves a point's GVI by 0.00005
  on average (at most a few ten-thousandths; correlation with FP32 0.9999998).
  **GPU Precision** / `precision = "fp32"` repeats the masks of runs made
  before FP16 was the default. Other devices always run FP32. Panorama values
  already in the cache are reused whatever the precision.
- Each run logs and records its stage counts and rates: points searched,
  panoramas downloaded and segmented, how busy the GPU was, the precision the
  model ran at, and throttle events. It also counts what became of every grid
  point (sampled, no panorama, no capture in the window, failed), and its log
  gets a summary of those counts at most every 30 seconds rather than a line
  per point (`log_points` brings the per-point lines back).

---

## 2. Overhead greenery: NDVI

Vegetation greenness from satellite imagery, via Google Earth Engine.

**Input.** A study area, plus dates.
**Output.** A single-band GeoTIFF (default), optionally GeoPackage, GeoJSON,
per-cluster tiles, and a metadata sidecar.

- Fetches cloud-masked Sentinel-2 or Landsat imagery. `auto` picks Sentinel-2
  from 2017 onward and Landsat before that, harmonising the older TM/ETM+
  sensors to the Landsat-8 scale so values stay comparable across years. Pick
  one sensor instead to keep a multi-year series on one instrument, or a
  Landsat set without Landsat 7's striped scenes (after its 2003 scan-line
  failure) and without Landsat 9.
- NDVI is the normalized difference of near-infrared and red reflectance. A
  pixel where either band reads negative (top-of-atmosphere artefacts, surface
  reflectance over water or deep shadow) is masked, as Earth Engine's
  `normalizedDifference` does, so every value lies in [−1, 1].
- Acquisition is configurable, and every option defaults to the behaviour
  above: surface or top-of-atmosphere reflectance; cloudy scenes dropped,
  cloudy pixels masked, or both (the default); an optional water mask that
  removes pixels open water covers at least half the time; and an optional
  fill of a 2012 window with the same days of 2013, a year no Landsat sensor
  imaged without scan-line gaps.
- Dates can be given as ranges, as specific dates with a window, or as a year
  column that splits the layer and composites each year over the growing-season
  months you choose. End dates are included: a range ending 30 September keeps
  that day's scenes, and a season covers its months in full.
- Each pixel's value is a temporal statistic of the window's cloud-free images:
  the median (default), the mean, or the maximum. Each date mode takes any
  combination; every statistic writes its own files, and one download per tile
  serves all of them. When Earth Engine refuses that download as too large, the
  statistics are split across requests before the tile itself is subdivided.
- Aggregation chains replace the statistics when the order of operations
  matters: a neighbourhood statistic on every scene before the temporal
  statistic, a water mask on the composite only, or a neighbourhood statistic
  of the composite, in the order you give. Each chain writes its own files, so
  a reference product can be reproduced exactly next to the plain composites.
- Downloaded tiles are cached per statistic, compactly and without changing any
  output, so a re-run, or a run that adds a statistic, fetches only what is
  missing. A run over a smaller area with the same settings (a narrower
  buffer, fewer features) takes its tiles from a cached run over a larger
  one wherever that run covers them, and downloads only the rest.
- Tiles export on a shared snap grid and are mosaicked without a second
  reprojection, so output pixels are exactly what Earth Engine produced.
- Distinguishes "no images in range" from "all images too cloudy", widens a
  sparse window once and records that it did (turn this off for year-matched
  composites), and lists any missing tiles in the sidecar.
- Can optionally sample values onto your own features, exactly or as a zonal
  statistic over a buffer.

**Presets (NDVI and GVI).** Both tabs keep named presets of their settings:
built-ins ship with the toolbox, your own are saved as JSON files that can be
shared, and a loaded file is checked against the tab's own settings before it
is used. Presets never hold dates, files or credentials.

---

## 3. Fusion: discovering the composite index

The analytical core. It discovers how to combine the greenery channels into one
CGI that best tracks an outcome you supply, and reports that relationship with
held-out statistics.

**Input.** Your outcome layer (points, lines, polygons or raster), the GVI and
NDVI files from the tabs above, and the covariates to control for.
**Output.** Composite rasters plus a results folder of tidy CSVs and a JSON
manifest. See [OUTPUTS.md](OUTPUTS.md).

### What you choose

- **Channel set.** `ndvi + gvi` (default) merges the street-view components into
  one green-view channel. `ndvi + veg + terrain` keeps vegetation and terrain
  apart. The cache stores whichever a job needs and extends rather than rebuilds
  if you switch later.
- **Objective metric.** What the search maximises, and what decides which
  configuration wins. Choose it by the association the study expects.
  Incremental R² is the default: a linear association, which matches the
  linear search, the posterior and the per-SD effect, and runs at any sample
  size. Partial rank correlation (Spearman) suits a monotone association or a
  skewed outcome. Partial distance correlation detects any dependence and
  conditions on covariates nonlinearly, but its memory grows with the square of
  the rows: above 6,000 entities a run is warned about, and one whose estimate
  exceeds the machine's RAM is refused unless `allow_large_objective` is set
  (the GUI's "Run even beyond the memory estimate"). Also available: distance
  correlation, normalized RMSE, mutual information, quartile contrast, logistic
  and GEE-logistic terms for binary outcomes, and four mixed-effects terms for
  longitudinal studies.
- **Quartile contrast** deserves a note. It cuts the composite at its own
  quartiles, enters them as indicators against the lowest quarter, and scores
  the magnitude of the top-versus-bottom difference adjusted for covariates.
  This is the shape the greenspace literature reports a greenness gradient in
  (Villeneuve et al. 2022; Irvin et al. 2024). Because it is a magnitude, a
  protective and a harmful gradient of the same size score alike, and the
  search maximises separation either way.
- **Covariates.** Numeric or categorical columns to control for. Categorical
  ones are one-hot encoded automatically. A row missing a covariate is left
  out (complete cases), whether the covariate is numeric or categorical. For
  categorical covariates **Missing categorical values** can instead keep such
  rows under a `<column>=missing` level of their own, so they are never counted
  in the reference level. The log and the results list how many rows each
  covariate was missing and how many rows with an outcome were dropped.
- **Exposure on the CGI grid.** Every target is exposed to the cells of one
  regular grid (**CGI grid pixel size (m)**, 10 m by default) that its geometry
  touches, whatever its type: a point counts in every cell whose closed square
  holds it (two on an edge, four on a corner), a line once per pass through a
  cell, a polygon once per part in every cell it shares area with. Points and
  parts add up, so a cell touched twice counts twice. A raster target's pixels
  are points at their centres on that grid; the raster's own pixel size is not
  reused. The composite is computed per cell first and then averaged over the
  entity's cells. Overlapping targets each keep every cell they touch.
- **Exposure buffer.** Optional: the cells within a radius of the geometry
  (100 m by default) join its exposure, weighted by their distance to it:
  uniformly, falling linearly to 0 after a full-weight distance, or as a
  Gaussian with a chosen SD (35 m by default) cut at the radius. The default is
  no buffer, the touched cells alone.
- **Exposure through several locations.** A person's exposure can be the
  time-weighted mean over several locations (a GPS trace, stops, home and
  work), from a locations file or from several rows per person in the target.
  Each location reads its own cell's statistics; locations can read the
  greenery of their own period (a season or a year), and a category column can
  keep only some kinds of location.
- **Minimum GVI coverage.** Street-view points are sparse, so small GVI radii
  leave many cells without data. The searched GVI ladder starts at the first
  radius at which this share of entities (95 % by default) keeps a cell with
  street-view data, and a cell is kept only when every channel has data at its
  smallest searched radius, so every candidate is compared on the same cells.
  Each entity's kept share of exposure weight is reported.
- **Test-set size** and, optionally, spatial block validation. Whole blocks go
  to the test set. Left at 0 (automatic), the block edge follows where the
  entities are: it divides their occupied extent into about one block per 15
  entities (9 to 200 blocks), so a sample of a few cities across a country gets
  city-scale blocks rather than a few regions. A split whose test share misses
  **Test-set size** by more than 5 points, or that has fewer than 20 occupied
  blocks, says so in the log.

### What the toolbox discovers from the data

Nothing below is pre-specified.

- **Spatial scale.** A posterior blend over the buffer ladder you set, per
  channel. Because every buffer is a whole disc, any blend weights the entity
  most and decays outward, so the scale is reported as R50 and R90: the
  distances holding half and 90 % of the implied weight, on the raw exposure
  scale, with credible intervals. The kernel's peak is shown too, labelled as a
  position in buffer space rather than a distance of influence. Ladders can be
  linear (a fixed step) or log-spaced (a number of rungs placed geometrically).
  The range-based radius prior covers the range the ladder spans and weighs
  each rung by the distance it covers, so the prior on the scale does not
  depend on how densely the ladder was sampled; the rung-based prior, the
  default, follows the listed rungs.
- **Priors you can set.** Every prior of the posterior (the kernel's location
  and width per channel, the aggregator and weight concentrations, the scales
  of the effect, the residual and a panel's entity intercept) can be set for a
  study; unset ones keep their defaults, and a study without priors draws
  exactly what it drew before the option existed. The posterior records the
  priors it used, and every prior interval and width ratio is read from them.
  A narrower prior is only as good as the finding behind it: take one from a
  result that passed a negative-control check and held on independent data.
- **Aggregation statistic.** Mean, median or a percentile of the values inside
  that buffer.
- **Functional form.** A weighted average of the raw channel values, or a
  synergy form that adds the geometric mean of every channel pair and, with
  three channels, of the triple: √(NDVI⁺ · GVI), ∛(NDVI⁺ · Veg · Ter), with
  NDVI⁺ = max(NDVI, 0) inside the interactions only, so water and bare surfaces
  add no synergy but still enter their own term. It follows the idea of Wang et
  al. 2026 ([doi:10.3390/rs18010009](https://doi.org/10.3390/rs18010009))
  without powers or rescaling: every term stays on its channels' physical
  scale, so a cell's CGI does not depend on the study area it was fitted in,
  and the linear form is the synergy form with its interaction weights at 0.
  Both forms are computed per CGI cell and then averaged over the entity's
  cells. The sweep tries synergy on the 50 best candidates of the linear grid
  and keeps the form that scores better on fresh splits.
- **Channel weights**, reported twice. The posterior estimates each term's
  weight on its covariate-adjusted, standardised scale: these are the
  **influence shares**, with credible intervals, which compare channels on a
  common footing whatever their units. The composite carries each share onto
  raw units by dividing it by that term's SD, so the map is the fitted index up
  to a shift and a positive scale; these **composite weights** are what
  `parameters.csv` records. A channel with a small spread gets a large composite
  weight for the same influence.
- **Composite map.** A run writes `composite_greenery_params.json`, the
  discovered params with their provenance, which is all a composite needs to
  be rebuilt. The composite GeoTIFF itself is opt-in ("Write composite map",
  `write_composite_map`, off by default): it covers only the cells the
  entities are exposed to, so for point entities it maps their locations.
- **CGI maps of an area.** `geofuse cgi-map`, a `[[cgi_map]]` run-file step or
  "Generate CGI Map" under the Fusion results applies a study's formula (or a
  formula file) to every cell of an area of interest, one map per year when
  years are given, from that year's NDVI and GVI files or ones it downloads
  (GVI by the scraper or the Street View API, at a chosen sampling grid). A
  run file can map one of its own fusion steps (`study = "@fusion.STEP"`).
  Only cells whose centre lies inside the area are computed; each cell's
  channels come from the study's own per-pixel aggregation, so the map matches
  the study's values cell for cell. A sidecar reports each channel's coverage
  of the area at its radius.
- **Composite scaling.** "Scale composite map to [0, 1]" rescales the written
  map only; scores, the entity table and every reported effect use the raw
  composite.

### Why the result is defensible

- **Exhaustive held-out sweep.** Every radius-by-aggregator combination is
  enumerated and scored on repeated held-out splits of the training pool, not
  sampled. A one-standard-error rule prefers the smaller radius among
  statistically indistinguishable configurations. A Bayesian fit over the whole
  grid then estimates the radius profile, the aggregator blend, the weights and
  the effect together, so the effect's interval carries the uncertainty about
  scale and aggregation instead of conditioning on a pick. Inner splits hold
  out whole spatial blocks when the test set is spatially blocked, and whole
  entities on a panel, so no block's neighbours and no person's other waves sit
  on both sides of a split.
- **A held-out test set is the headline.** A fraction of the data, 25 % by
  default, is never touched during tuning. The winning configuration is scored
  on it once, with a percentile bootstrap interval and a permutation p-value
  (Freedman-Lane when covariates are controlled). Whole-data figures are shown
  only as descriptive and carry no p-value. The split seed is a setting.
  Spatial test blocks are striped evenly across the extent by default, which
  leaves a seed only a few test sets to choose from, or drawn at random, so
  each seed holds out other blocks.
- **One split need not decide.** A weak association can look strong on one
  equally valid test set and vanish on another. With several held-out splits,
  split, tuning and held-out scoring are repeated on each, and every headline
  result — held-out score and slope, composite minus channel, composite minus
  comparator, negative-control slopes — is reported as its spread across the
  splits, the share of splits where it holds, and a corrected resampled t-test
  across them (the splits share data, so their p-values are not combined).
  Each split's posterior is reported too: the effect, every term's weight,
  R50 / R90 per channel and the chosen form, with their range across the
  splits and the share of splits in which each term carries the largest
  weight, so a distance of influence or a dominant layer read from one split
  can be checked against the others.
- **Effects are estimated on all rows and tested on held-out ones.** The
  per-IQR effect, quantile gradient, spline curve, moderation slopes, decline
  terms and covariate table report their estimates from every row, as
  descriptive figures, and their standard errors, intervals and p-values from
  the held-out rows, which never chose the composite. Each row also carries the
  held-out estimate and the minimum detectable effect, 2.8 held-out standard
  errors (80 % power at a two-sided 5 % level), so a null held-out result can
  be read against the effect size the test split could have detected.
- **Effects in the units readers compare.** A slope per SD of a composite or
  of a compressed statistic says little about how much greener a place must
  be. Every split therefore also reports, for the composite, every channel
  and every comparator, the held-out change in the outcome in its own units
  per interquartile range and per 5th–95th percentile range of the exposure,
  on the target and on each negative control, with the same covariates and
  smooth as the per-SD slope. The ranges are set on the split's train+val
  rows, never on the rows that judge them, and a fixed increment per
  exposure (such as 0.1 NDVI) can replace them. The composite's IQR is also
  given in each layer's units at the cell it reads, so a per-IQR contrast of
  the composite can be stated as so much NDVI or street-view greenery.
- **Sampling weights.** A cohort sampled with unequal probabilities is
  reported both ways. With a weight column, every held-out result (score,
  slopes, negative-control slopes and D, paired differences, specificity
  contrasts, raw-unit effects) gets a weighted twin on every split: weighted
  least squares with the weights normalised to mean 1 on the rows used,
  design-based (robust) standard errors, and bootstraps whose resample counts
  are multiplied by the weights. Each weighted row carries Kish's effective
  sample size and the rows left out for a missing weight. The search stays
  unweighted unless the weighted search is asked for, a deliberate choice for
  an explicitly population-level question; its posterior and null
  calibration then refer to the weighted likelihood.
- **The composite is judged against one channel on held-out rows.** The
  comparison channel is the standalone that scores best on the train+val rows,
  so the test rows never choose the channel they then judge. The verdict is the
  paired bootstrap difference CGI − channel on the held-out rows, with both
  scores, its interval and its p-value from those same rows, Holm-corrected
  across the channels: CGI better, standalone better or no difference.
  Whole-data differences are kept as descriptive figures, and the AIC / BIC
  comparison of all channels against that one channel is reported as a
  secondary, in-sample statistic.
- **Reproducibility is measured, not assumed.** The whole discovery is repeated
  on independent reshuffles and the report says how often it landed on the same
  configuration. A low share means the surface is flat, not that the pick is
  wrong.
- **The form is chosen without the rows that score it.** Once the columns are
  picked, every requested form is scored on a fresh set of splits, so the
  linear grid's best-of-many score never competes against a form scored once.
  Inside the reproducibility and gain checks, each split chooses its form on
  inner splits of its own training rows.
- **Fusion has to earn itself.** The composite is compared against each channel
  alone under the identical sweep, on the same held-out rows of every split.
  Both sides make their choices on training rows. The gain is tested with the
  corrected resampled t-test (Nadeau & Bengio 2003): the splits share most of
  their training rows, so the variance of the per-split gains is inflated by
  1/S + n_test/n_train before a one-sided t on S − 1 degrees of freedom.
- **Calibration is checked.** The procedure is re-run on permuted outcomes; the
  reported false-positive rate should sit near 5 %, and the panel says so when
  it does not. The rate carries an exact (Clopper-Pearson) interval, and fewer
  than 100 refits is flagged as too imprecise for a calibration claim: 0 of 16
  is still compatible with a true rate of 20 %. An engine option re-chooses the
  form on every permuted outcome, so the rate covers that choice too. On a
  panel, each permutation swaps whole entity histories between entities with
  the same pattern of waves, so the null keeps the within-person correlation.
  Each refit starts from the main fit's tuned sampler and needs a shorter
  warm-up. The linear form (and every standalone) is fitted from the exposure
  columns' cross-products, the identical likelihood at a cost that does not
  grow with the number of entities, so large samples and many refits stay
  affordable; synergy and panels sum over the rows.
- **The decision itself is calibrated.** The permutation refits above check
  one split's posterior; the decision a repeated study reports is the
  corrected resampled t of the held-out slope across its splits. With null
  outcomes set, each null runs through the same search and the same held-out
  splits and seeds as the real outcome, inside the same job, and the share
  whose corrected p falls below 5 % is that decision's false-positive rate,
  with an exact interval and the real outcome's p ranked among the nulls'.
  Spatially structured nulls keep the outcome's spatial pattern at two scales
  and randomise its alignment with greenery: the area means are permuted across
  areas (a named column, or the spatial smooth's clusters), and within areas
  the deviations are replaced by variogram-matched surrogates (Viladomat et al.
  2014), so the rate shows whether spatial structure alone produces "findings".
  Freely permuted nulls are the classical check. A sequential rule set in
  advance can stop after a first batch when the rejections are clearly few or
  clearly many. The later splits can report only the estimates the decisions
  read, which skips their bootstraps and permutations and leaves every
  corrected test unchanged; the nulls always run that way.
- **Warm starts.** A synergy posterior starts from a short linear fit of the
  same columns, and each repeated held-out split starts its posteriors from
  the previous split's, so most of the sampler's tuning is not redone. A warm
  fit that mixes worse than its source (R-hat above 1.01, or a lower effective
  sample size per draw) is refitted from scratch, and every fit records how it
  started.
- **Repeated measures count once.** On a panel the posterior carries a random
  intercept per entity, integrated out exactly, so one person's waves do not
  narrow the interval on the effect as if they were independent people; the
  exposure-response and moderation fits use entity-clustered standard errors.
  A panel is a run where some entity has several rows. A year-aware
  cross-sectional run, which only picks each row's greenery by its measurement
  year, has one row per entity and keeps the cross-sectional posterior, nulls,
  splits and bootstraps: an intercept per entity cannot be estimated from one
  row each.
- **Convergence is checked.** A posterior whose largest R-hat exceeds 1.05 is
  logged as a warning and marked `converged = false` in the results. Each fit
  also records how hard the sampler worked (`sampler`: leapfrog steps per draw,
  the share of draws at the tree-depth cap, the adapted step size), so a slow
  fit shows whether its draws are long or its gradients are.
- **Recovery is measured on your own data.** A plasmode module
  (`geofuse.validation`, or `MetricFusionEngine.plasmode_recovery`) keeps the
  real exposure tensor and covariates, plants a known index into a simulated
  outcome under five truths (none; one channel; two weighted channels; synergy;
  a scale between rungs), reruns the sweep and posterior many times, and
  reports false positives and power with exact intervals, effect bias and
  coverage, R50 error and coverage, aggregator error, weight coverage and form
  recovery. It runs from Python, not the dashboard.
- **Provenance is recorded.** Every run stores a hash of its configuration and
  counts how many distinct configurations were scored on the held-out set, so a
  spent test set is visible rather than inferred.

### Controlling for confounding

- Covariate-adjusted objectives, so a dominant covariate cannot crowd out the
  greenery signal. Mutual information ignores covariates by design.
- Before the search, covariates and an intercept are projected out of the
  outcome and out of every candidate exposure column (Frisch-Waugh). The
  projection is rank-safe: a redundant design, such as an empty category or a
  full set of dummies, removes only its real span, and the job log reports how
  many directions were redundant.
- Optional spatial-confounding adjustment and spatial block cross-validation,
  so geographic autocorrelation cannot inflate scores. The **basis**
  adjustment (`spatial_adjust_method = "basis"`) adds an unpenalized
  thin-plate basis of the coordinates to the outcome model, the adjustment of
  Keller & Szpiro (2020); its coordinate smooth enters the scores, the
  direction, the paired tests, the slopes, the negative controls and the
  specificity contrast, on every held-out split, but not the tuning.
  `spatial_adjust_select` says how its size is set: the df by AIC/BIC of the
  outcome model without the exposure (`df_outcome_ic`, Keller & Szpiro), the
  df by AIC/BIC of the exposure model (`df_exposure_ic`, the "df-Spatial+" of
  Rainey et al. 2025), a fixed pattern scale (`fixed_scale`) or a scale chosen
  by AIC/BIC of the outcome model (`scale_ic`). Once chosen, the basis joins
  the covariates on both the outcome and the exposure side under every rule:
  an unpenalized exposure residual leaves the slope equal to the plain basis
  adjustment (Frisch–Waugh–Lovell; Dupont, Wood & Augustin 2022, §4), so the
  rules differ only in the basis size. **Spatial+** with penalized smooths is
  a method of its own (`spatial_adjust_method = "spatial_plus"`): the
  exposure's spatial part, a penalized thin-plate fit per site, is removed
  first, then the outcome is fitted on that residual with its own penalized
  smooth per site, the penalties chosen by GCV (or REML) (Dupont, Wood &
  Augustin 2022, with site-specific smooths). Its slopes, negative controls,
  specificity contrasts and paired ΔR² are reported beside the unadjusted
  results on every held-out split, with mgcv's Bayesian intervals and
  bootstraps that refit both steps at the chosen penalties
  (`spatial_plus.csv`). The basis scale can also be chosen per split by
  Keller & Szpiro's rule (`spatial_adjust_select = "scale_ic"`): the outcome
  model without the exposure, on the split's train+val rows, picks the
  candidate scale with the smallest BIC (or AIC), separately for the reported
  slopes and, optionally, the tuning. Every basis run saves that AIC-NE /
  BIC-NE profile (`scale_selection.csv`) and the effective bandwidth of every
  smooth it uses (`effective_bandwidth.csv`, by the Keller & Szpiro and the
  Rainey & Keller rules). Under Spatial+ the search itself can run on
  Spatial+ residuals (`spatial_tune_method = "spatial_plus_inputs"`, a geofuse
  extension): every input column loses its own penalized spatial fit and the
  outcome and inputs are transformed by the outcome smoother, so the layers,
  radii and weights are chosen on local greenery (linear form only). Every adjusted
  slope records the method and the smooth's degrees of freedom. The smooth is
  a thin-plate spline per cluster: an intercept, a linear trend and radial
  functions constrained to carry no trend of their own (Wood 2003), so K
  knots give K − 3 radial functions; spatially adjusted results differ
  slightly from versions whose radial functions lacked the constraint. The
  size of the smooth is chosen by AIC (or BIC) among candidate sizes, by
  default 0, 1, 2, 3, 4, 6, 8, 11, 15 and 20 radial functions per spatial
  cluster; the run keeps the criterion of every
  candidate and warns when the largest wins, since a larger smooth might then
  fit better. The knots and the neighbour graph that splits entities into
  clusters are settings too. In a paired CGI-vs-exposure test when the
  exposure model picks the df, each exposure is scored with the smooth selected on itself by default, as
  when it is scored alone, so the paired difference is the difference of the
  two printed scores; the CGI's smooth for both, one selected on the outcome,
  or the larger of the two are the alternatives. The smooth can instead be
  defined by a pattern scale in metres: every cluster then gets the knots its
  area needs at that scale and all of its radial functions, so the smooth
  removes exposure variation coarser than about that scale everywhere, and
  one smooth serves every exposure. Clusters split at a gap of twice the
  scale, and clusters too small to stand alone share a neighbour's level.
  Given several scales, the first decides the scores and verdicts and every
  slope is also reported at the others and unadjusted, so one run shows how
  the estimate moves with the scale assumed. Next to the per-SD slopes, whose
  unit (an SD of what the smooth leaves) shrinks with the scale, each rung
  reports the change per SD0, the exposure's SD after the covariates alone,
  and per IQR and p5–p95 range, so a curve against the scale compares one
  unit; each rung also records the share of the exposure the smooth
  absorbs, with and without the covariates, and the share a smooth of that
  size would absorb from noise. Optionally the search itself
  is tuned within areas: the smooth at a given scale joins the covariates of
  every search stage, so the layer, radius, statistic and weights are chosen
  on variation within areas of that size rather than on the whole map. The
  exposure-response, moderation, covariate-impact and AIC / BIC tables
  control for the covariates only, and say so in an adjusted run.
- Optional collinearity check on the study's own channels (GVI as the sum of
  its components) that reports the channels above a VIF threshold, and
  optionally leaves them out of the search.
- **Negative-control outcomes.** Held-out scoring guards against chance, not
  confounding. Name an outcome that shares the target's confounders but has no
  causal path from greenery, and the finished composite, frozen as tuned, is
  scored against it: slopes for the target and the control, their paired
  difference with a bootstrap interval, and a flag when the two cannot be told
  apart (Lipsitch, Tchetgen Tchetgen & Cohen 2010). The control never enters
  the search, and standalone studies get the same check for comparison. An
  optional re-tune runs the whole discovery with each control as the target
  and reports how closely its radius, aggregator and weights match the
  target's. In a panel (several rows per entity) each outcome gets the job's
  mixed-effects model of the scored term (level or greenery × time) on the
  frozen composite, and the paired difference takes an interval clustered on
  entities, or on areas, from the two fits; no model is refitted. The re-tune
  needs one row per entity, and a binary panel target is not scored.
- **Specificity contrast.** An optional, paired test of whether the composite
  is less non-specific than another exposure. For each exposure, D = |β target|
  − |β control|, and the contrast is D(composite) − D(exposure), positive when
  the composite is the more specific. It is computed per control on the
  held-out entities, against each primary comparator and the comparison
  channel. All four slopes are refitted on each paired bootstrap resample,
  because two exposures' slopes on the same rows move together: their
  separate intervals overlap even when the difference is clear. The result is
  an interval and a one-sided p, Holm-corrected over the primary comparators.
  It is repeated on every held-out split and tested across them with the
  corrected t. Off by default.
- **Comparator exposures.** "Does mixing beat the best single channel?" is the
  standalones' question; "does the tuned composite beat the exposure the
  literature already uses?" is a different one. Name existing exposure columns
  of the target as comparators and each is scored untuned, as a frozen
  composite, through the composite's own code: the same held-out entities,
  coverage, covariates, year fixed effects, spatial adjustment, objective,
  bootstrap and permutation test. Each gets its effects and exposure-response
  table, the negative-control transfer test, and a paired composite-minus-
  comparator difference on the held-out rows, Holm-corrected over the
  pre-specified primary comparators; the rest are descriptive. An entity missing
  a comparator is left out of that comparator alone. Panels skip comparators.
- Longitudinal runs add wave fixed effects, on by default, and an optional
  neighbourhood or site column.

### Reporting

- Effects per interquartile-range increase, with odds ratios for binary
  outcomes; quantile gradients against the lowest group with a test for trend;
  and a spline test for departure from linearity.
- Effect modification by any column you nominate, with simple slopes per group.
- For longitudinal studies, greenspace-by-time slopes, decomposed into
  between-person and within-person components on request.

---

## 4. Running it

- **Dashboard.** A Streamlit app with a tab per engine. Jobs run in their own
  process, so the interface stays responsive and a running job is not throttled
  by the browser tab.
- **Command line.** `geofuse` runs every engine with the dashboard's settings
  and defaults, from TOML run files that chain downloads and the fit (or one
  engine from flags). A background supervisor runs the jobs, `geofuse watch`
  follows and controls them, and the dashboard's jobs share the same GPU, Street
  View, Earth Engine and fusion limits. On a cluster, GVI steps split into
  shards and `geofuse hpc script` writes SLURM job arrays.
- **Jobs on other machines.** `geofuse remote attach` holds one SSH login to a
  cluster or workstation and mirrors its jobs here; the dashboard's **Jobs**
  tab and `geofuse watch` show and control local and remote jobs alike, and
  fetch remote outputs. A dropped connection reopens on its own.
- **Sized to the machine.** Thread pools take about a third of the cores;
  process pools take 80 % by default. Override with `GEOFUSE_WORKERS` and
  `GEOFUSE_CPU_SHARE`. A fusion job runs its own numeric libraries on 4
  threads (`limits.job_threads`) and its pool workers on one, which bounds what
  each process reserves. Every run logs a stage-by-stage breakdown of wall
  clock and peak memory. [PERFORMANCE.md](PERFORMANCE.md) lists every fast
  path, its speed-up and how closely it reproduces the original result.
- **Everything on disk, per run.** Each run writes to its own timestamped folder
  so reruns never overwrite earlier results.
