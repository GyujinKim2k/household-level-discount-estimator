"""RESULTS 75: a posterior's trade-offs between beta, delta and rho.

Correlations, partial correlations, the first direction's share and the sds
along the widest and narrowest directions must be the textbook ones; the
weighted covariance must treat a log weight as a count; and the pool must be
the same theta draws in every design.
"""

import numpy as np

from scripts import parameter_tradeoffs as pt


def _cov(r, sd):
    r, sd = np.asarray(r, float), np.asarray(sd, float)
    return r * np.outer(sd, sd)


def test_shape_gives_correlations_partials_and_directions():
    r = np.array([[1.0, -0.86, -0.99], [-0.86, 1.0, 0.84], [-0.99, 0.84, 1.0]])
    s = pt.shape(_cov(r, [0.14, 0.005, 0.7]), prior_sd=[1.0, 1.0, 1.0])
    assert np.isclose(s["corr"]["beta-rho"], -0.99) and np.isclose(s["corr"]["delta-rho"], 0.84)

    def partial(a, b, c):
        return (r[a, b] - r[a, c] * r[b, c]) / np.sqrt((1 - r[a, c] ** 2) * (1 - r[b, c] ** 2))

    assert np.isclose(s["partial"]["beta-delta"], partial(0, 1, 2))
    assert np.isclose(s["partial"]["delta-rho"], partial(1, 2, 0))
    assert np.isclose(s["first_share"], np.linalg.eigvalsh(r)[-1] / 3)
    assert s["first_direction"][0] > 0                    # sign fixed: beta up
    ev = np.linalg.eigvalsh(_cov(r, [0.14, 0.005, 0.7]))
    assert np.isclose(s["sd_widest_prior_units"], np.sqrt(ev[-1]))
    assert np.isclose(s["sd_narrowest_prior_units"], np.sqrt(ev[0]))
    flat = pt.shape(np.diag([1.0, 4.0, 9.0]), prior_sd=[1.0, 2.0, 3.0])
    assert np.isclose(flat["first_share"], 1 / 3)          # no trade-off at all
    assert np.isclose(flat["sd_widest_prior_units"], 1.0)


def test_weighted_cov_treats_a_log_weight_as_a_count():
    rng = np.random.default_rng(0)
    d = rng.standard_normal((50, 4))
    assert np.allclose(pt.weighted_cov(d), np.cov(d[:, :3].T, ddof=0))
    twice = np.vstack([d, d[:10]])
    lw = np.zeros(50)
    lw[:10] = np.log(2.0)
    assert np.allclose(pt.weighted_cov(d, lw), pt.weighted_cov(twice))


def test_the_pool_is_the_same_draws_in_every_design():
    pids = {"w07": np.array([5, 5, 7, 9, 9, 11]), "a20": np.array([7, 9, 11, 11, 5, 3])}
    rows = {"w07": np.array([0, 2, 3, 5]), "a20": np.array([0, 1, 2, 4, 5])}
    p = pt.common_draws(pids, rows, 2, seed=0)
    assert len(p["draws"]) == 2 and set(p["draws"]) <= {5, 7, 9, 11}
    for a in rows:
        assert (pids[a][p[a]] == p["draws"]).all()
    assert (pt.common_draws(pids, rows, 2, seed=0)["draws"] == p["draws"]).all()


def test_summary_quartiles():
    s = pt.summary([1, 2, 3, 4, 5, np.nan])
    assert (s["p25"], s["median"], s["p75"], s["n"]) == (2.0, 3.0, 4.0, 5)
