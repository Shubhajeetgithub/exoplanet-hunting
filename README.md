# Exoplanet Hunting with Kepler Light Curves

An end-to-end lakehouse pipeline that detects transiting exoplanet candidates in
NASA Kepler light curves: stars dim slightly when a planet passes in front of
them, and this project ingests brightness readings, cleans them, extracts
transit features (dip depth, duration, repeat period), and classifies candidates
as planet vs. false positive using Spark ML, trained on NASA's KOI catalogue.

## Pipeline overview

```bash
MAST light curves + KOI catalogue (uploaded Parquet/CSV)
        │
        ▼
bronze.light_curves / bronze.koi_catalog  (raw Delta tables)
        │
        ▼  exoplanet-sdp (Lakeflow Spark Declarative Pipeline)
silver.clean_light_curves                 (quality filter, rolling-median detrending, normalisation)
        │
        ▼
gold.transit_features                     (per-star BLS-style periodogram in a pandas UDF)
        │
        ▼
gold.candidates                           (Random Forest scores, trained on KOI labels)
```

## Repository structure

```bash
exoplanet-hunting/
├── ingest_mast_light_curves.ipynb     # Ingestion: download/load KOI catalogue + light curves → bronze
├── train_planet_classifier.ipynb      # Feature/label join, Spark ML training, MLflow, scoring → gold.candidates
├── transformations/
│   ├── silver/
│   │   └── clean_light_curves.py    # Silver dataset: detrended, cleaned light curves
│   └── gold/
│       └── transit_features.py      # Gold dataset: BLS transit features per star
├── data/
│   ├── bronze_light_curves.parquet    # Checked-in 10-star demo light curves
│   └── koi_catalog.parquet            # Checked-in KOI catalogue
├── exports/
│   ├── bronze/         # Bronze table exports (CSV)
│   ├── silver/         # Clean-light-curves export (CSV)
│   └── gold/           # Feature and candidate exports (CSV)
└── README.md
```

## Data

* **Light curves**: NASA Kepler long-cadence light curves from the
  [MAST archive](https://archive.stsci.edu/pub/kepler/lightcurves/tarfiles/)
* **Labels**: the [KOI catalogue](https://exoplanetarchive.ipac.caltech.edu/)
  (`koi_disposition` = CONFIRMED / FALSE POSITIVE / CANDIDATE)

## Reproducing on Databricks

1. **Unity Catalog setup** — create a catalog `exoplanet` with schemas
   `bronze`, `silver`, and `gold`.

2. **Ingest** — run `ingest_mast_light_curves.ipynb`. The notebook parameters
   default to 5 confirmed stars and 5 false-positive stars, with no unlabelled
   stars. It produces `koi_catalog.parquet` and `bronze_light_curves.parquet`
   (columns: `kepid, quarter, time, sap_flux, pdcsap_flux, quality`).
   Upload those files to the tables `exoplanet.bronze.koi_catalog` and
   `exoplanet.bronze.light_curves`, or load the checked-in files from `data/`.

3. **Pipeline** — create a Lakeflow Spark Declarative Pipeline
   (serverless, publishing to catalog `exoplanet`) with library glob
   `transformations/**`, then run a full update. It materialises:
   * `exoplanet.silver.clean_light_curves` — drops flagged/null cadences,
     divides out a rolling-median baseline (~2-day window) per star
   * `exoplanet.gold.transit_features` — per star: best period, dip depth,
     duration, depth S/N, transit count, in-transit fraction, noise

4. **Train and score** — run `train_planet_classifier.ipynb`. It joins features
   with KOI labels (CONFIRMED=1, FALSE POSITIVE=0, CANDIDATE excluded), trains
   a Random Forest, logs to MLflow, registers
   `exoplanet.gold.exoplanet_classifier`, and writes
   `exoplanet.gold.candidates` with planet probabilities.

## Method details

* **Cleaning (silver)**: one pandas UDF batch per star; Kepler quality flags
  dropped, rolling-median detrending removes starspots/systematic drift,
  flux normalised to ~1.0.
* **Feature extraction (gold)**: a Box-Least-Squares-style periodogram in
  pure numpy — folds the light curve at each trial period (0.5–45 days), finds
  the deepest contiguous phase bin run, and scores it by depth vs.
  out-of-transit scatter. Validated on synthetic injected transits
  (recovered P=5.69 d from injected 5.70 d).
* **Classification**: Random Forest over 9 features (depth, duration, period,
  depth S/N, n_transits, in-transit fraction, noise, time span, n_points).

## Current results (demo run)

The committed data and exports come from a 10-star demo run:

* 17,999 bronze cadences → 15,848 silver cadences (9 stars with enough data)
* 9 stars appear in the feature table; 7 have complete features
  (4 confirmed hosts, 3 false positives)
* Top candidates: KIC 6422155 (P=21.0 d, p=0.94), KIC 10426656 (P=11.0 d,
  p=0.86), KIC 5358241 (P=14.0 d, p=0.82)

**Limitations**: the classifier was trained on only 7 stars (no viable
cross-validation at that size), so the reported run has not established
generalisation performance, and all scored stars are already KOI-labelled.
The demo parameters set `UNLABELLED_N = 0`, so it produced no genuinely new
candidates. Scaling to hundreds of stars is the next step.

## References

* [MAST Kepler data products](https://archive.stsci.edu/kepler/data_products.html)
* [NASA Exoplanet Archive KOI table](https://exoplanetarchive.ipac.caltech.edu/)
* Kovács et al. 2002 — the Box Least Squares transit search algorithm
