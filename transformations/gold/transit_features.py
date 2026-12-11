import numpy as np
import pandas as pd
from pyspark import pipelines as dp

# Gold layer: for each star, run a Box-Least-Squares-style periodogram over a
# grid of trial periods, phase-fold the light curve at each period, and keep
# the transit-like dip that maximises the detection S/N. Implemented in pure
# numpy so the pipeline needs no extra libraries.

N_BINS = 200                 # phase bins for folding
MIN_PERIOD, MAX_PERIOD = 0.5, 45.0  # days; single-quarter Kepler baselines
N_PERIODS = 1200             # log-spaced trial periods
MIN_POINTS_PER_STAR = 500

FEATURE_SCHEMA = (
    'kepid BIGINT, n_points INT, time_span DOUBLE, noise DOUBLE, '
    'best_period DOUBLE, depth DOUBLE, duration DOUBLE, depth_snr DOUBLE, '
    'n_transits DOUBLE, in_transit_fraction DOUBLE'
)


def _bls_star(pdf: pd.DataFrame) -> pd.DataFrame:
    """Extract transit features for one star; runs inside a pandas UDF."""
    kepid = int(pdf['kepid'].iloc[0])
    t = pdf['time'].to_numpy(dtype=float)
    f = pdf['flux'].to_numpy(dtype=float)
    order = np.argsort(t)
    t, f = t[order], f[order]
    n_points = len(t)
    span = float(t[-1] - t[0]) if n_points > 1 else 0.0

    def row(**kw):
        base = dict(kepid=kepid, n_points=int(n_points), time_span=span, noise=None,
                    best_period=None, depth=None, duration=None, depth_snr=None,
                    n_transits=None, in_transit_fraction=None)
        base.update(kw)
        return pd.DataFrame([base])

    if n_points < MIN_POINTS_PER_STAR or span < 3 * MIN_PERIOD:
        return row()

    # Point-to-point scatter: robust white-noise floor of the light curve
    noise = float(np.std(np.diff(f)) / np.sqrt(2.0))

    periods = np.geomspace(MIN_PERIOD, min(MAX_PERIOD, span / 1.5), N_PERIODS)
    best = None
    for p in periods:
        # Fold time into phase bins and take the mean flux per bin
        phase = np.mod(t, p) / p
        idx = np.minimum((phase * N_BINS).astype(int), N_BINS - 1)
        sums = np.bincount(idx, weights=f, minlength=N_BINS)
        counts = np.bincount(idx, weights=np.ones_like(f), minlength=N_BINS)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        if counts.min() == 0:
            continue

        k = int(means.argmin())           # deepest phase bin
        depth = float(1.0 - means[k])     # relative to normalised baseline 1.0
        if depth <= 0:
            continue
        # Grow the in-transit run: bins at least half as deep as the minimum
        thr = 1.0 - 0.5 * depth
        lo = k
        while lo > 0 and means[lo - 1] < thr:
            lo -= 1
        hi = k
        while hi < N_BINS - 1 and means[hi + 1] < thr:
            hi += 1
        duration = (hi - lo + 1) * (p / N_BINS)

        out_of_transit = np.delete(means, np.s_[lo:hi + 1])
        scatter = float(np.std(out_of_transit))
        depth_snr = depth / max(scatter, 1e-12)

        if best is None or depth_snr > best['depth_snr']:
            best = dict(period=float(p), depth=depth, duration=float(duration),
                        depth_snr=float(depth_snr))

    if best is None:
        return row(noise=noise)
    return row(noise=noise, best_period=best['period'], depth=best['depth'],
               duration=best['duration'], depth_snr=best['depth_snr'],
               n_transits=span / best['period'],
               in_transit_fraction=best['duration'] / best['period'])


@dp.materialized_view(
    name='exoplanet.gold.transit_features',
    comment='One row per star: best BLS-like transit candidate features (period, depth, duration, S/N).',
    schema=FEATURE_SCHEMA,
    cluster_by=['kepid'],
)
def transit_features():
    silver = spark.read.table('exoplanet.silver.clean_light_curves')
    return silver.groupBy('kepid').applyInPandas(_bls_star, schema=FEATURE_SCHEMA)