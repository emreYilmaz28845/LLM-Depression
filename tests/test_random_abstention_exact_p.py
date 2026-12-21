from itertools import combinations

import pytest

from experiments.kimi_v3 import analyze_reject_band_baselines as baselines
from experiments.kimi_v3 import analyze_reject_band_own as own


@pytest.mark.parametrize("mod", [own, baselines])
def test_matches_brute_force(mod):
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    p = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    keep = [0, 1, 2, 4, 5, 6, 7]
    obs = own.binary_metrics([y[i] for i in keep], [p[i] for i in keep])
    vals = [own.binary_metrics([y[i] for i in s], [p[i] for i in s]) for s in combinations(range(10), 7)]
    p_mf1, p_risk = mod.random_abstention_exact_p(y, p, keep)
    assert p_mf1 == pytest.approx(sum(v[0] >= obs[0] - 1e-12 for v in vals) / len(vals))
    assert p_risk == pytest.approx(sum(v[3] <= obs[3] + 1e-12 for v in vals) / len(vals))


@pytest.mark.parametrize("mod", [own, baselines])
def test_ties_counted_when_rounding_goes_up(mod):
    """Observed macro-F1 .775956 rounds up to .7760; ties must still count."""
    full, kept = (7, 3, 7, 30), (7, 3, 4, 27)
    y, p, keep = [], [], []
    for (yi, pi), n, k in zip([(1, 1), (0, 1), (1, 0), (0, 0)], full, kept):
        keep += range(len(y), len(y) + k)
        y += [yi] * n
        p += [pi] * n
    assert mod.random_abstention_exact_p(y, p, keep)[0] == pytest.approx(0.0589, abs=1e-4)
