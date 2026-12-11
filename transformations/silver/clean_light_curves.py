import pandas as pd
from pyspark import pipelines as dp

# Silver layer: quality-filter, null-drop, and detrend each star's light curve.
# One pandas batch per star (grouped by kepid): sort by time, drop flagged
# cadences, then divide out a rolling-median baseline to remove long-term
# drift (starspots, pointing systematics) so the flux is normalised to ~1.0.

ROLLING_WINDOW_POINTS = 101  # ~2 days of Kepler long-cadence (29.4 min) data
MIN_CADENCES_PER_STAR = 200

SILVER_SCHEMA = 'kepid BIGINT, quarter INT, time DOUBLE, flux DOUBLE'


def _detrend_star(pdf: pd.DataFrame) -> pd.DataFrame:
    """Clean one star's light curve; runs inside a pandas UDF on executors."""
    pdf = pdf.dropna(subset=['time', 'pdcsap_flux'])
    pdf = pdf[pdf['quality'] == 0]  # drop cadences flagged by the Kepler pipeline
    if len(pdf) < MIN_CADENCES_PER_STAR:
        return pd.DataFrame(columns=['kepid', 'quarter', 'time', 'flux'])
    pdf = pdf.sort_values('time')
    baseline = (
        pdf['pdcsap_flux']
        .rolling(ROLLING_WINDOW_POINTS, center=True, min_periods=25)
        .median()
    )
    out = pdf[['kepid', 'quarter', 'time']].copy()
    out['flux'] = (pdf['pdcsap_flux'] / baseline).to_numpy()
    return out.dropna(subset=['flux'])


@dp.materialized_view(
    name='exoplanet.silver.clean_light_curves',
    comment='Quality-filtered, detrended, normalised Kepler light curves (one row per cadence).',
    schema=SILVER_SCHEMA,
    cluster_by=['kepid'],
)
@dp.expect_or_drop('valid_cadence', 'flux IS NOT NULL AND time IS NOT NULL')
def clean_light_curves():
    bronze = spark.read.table('exoplanet.bronze.light_curves')
    return (
        bronze.groupBy('kepid').applyInPandas(_detrend_star, schema=SILVER_SCHEMA)
    )