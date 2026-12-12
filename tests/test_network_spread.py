"""RESULTS 74: the spread of the population theta between training runs.

The members' linearised thetas must be exact for linear statistics and average
to the ensemble's; the stencil must be found by theta and a missing point must
stop the run; the rule for sd_net and se_total must be the one set before the
run; the reruns may differ from the reference only in the floor and stop; and
the fit must list RESULTS 69's arms first, in its order.
"""

import json
import re

import numpy as np
import pytest

from scripts import laibson_comparison as lc
from scripts import network_spread as ns

SH = ns.Path("scripts/run_network_spread.sh")
SH69 = ns.Path("scripts/run_lr_plateau.sh")


def test_member_thetas_are_exact_for_linear_statistics_and_average_to_the_ensembles():
    rng = np.random.default_rng(0)
    J = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    u0, u_last = np.array([0.4, -5.0, 1.7, 1.04]), np.array([0.45, -4.9, 1.8, 1.05])
    offsets = 0.01 * rng.standard_normal((5, 4))       # each member's statistic, shifted
    targets = J @ u0 + offsets.mean(0) + 0.002 * rng.standard_normal((5, 4))
    thetas = []
    for m in range(5):
        at_last = J @ u_last + offsets[m]
        u = ns.member_theta(u_last, J, targets[m], at_last)
        assert np.allclose(J @ u + offsets[m], targets[m])      # exact: hits its target
        thetas.append(u)
    ens = ns.member_theta(u_last, J, targets.mean(0), J @ u_last + offsets.mean(0))
    assert np.allclose(np.mean(thetas, 0), ens)


def test_the_stencil_is_found_by_theta_and_a_missing_point_stops(tmp_path):
    th_l = np.array([0.5305, 0.9891, 1.9355, 1.05])
    arm = {"refined": {"jacobian_centre": [0.43, 0.9925, 1.75, 1.0456], "path": []},
           "last_simulated_theta": [0.43, 0.9925, 1.75, 1.0456]}
    last, pts = ns.stencil_points(arm, th_l)
    assert np.allclose(lc.to_u(pts["plus0"]) - lc.to_u(last), [lc.STEP[0], 0, 0, 0])
    assert np.allclose(lc.to_u(pts["minus1"]) - lc.to_u(last), [0, -lc.STEP[1], 0, 0])
    # without a refresh the Jacobian is their theta's
    _, fixed = ns.stencil_points({"last_simulated_theta": list(last)}, th_l)
    assert np.allclose(lc.to_u(fixed["plus2"]) - lc.to_u(th_l), [0, 0, lc.STEP[2], 0])
    for tag, th in (("ii_x_3", last), ("other_at_same", last), ("ii_x_j0_plus0", pts["plus0"])):
        np.savez(tmp_path / f"sim_{tag}.npz", theta=th)
    np.savez(tmp_path / "post_x_ii_x_3.npz", mean=np.zeros(1))
    idx = ns.sim_index(tmp_path)
    assert ns.find_sim(idx, last, tmp_path, "x") == "ii_x_3"     # the arm's own scoring
    assert ns.find_sim(idx, pts["plus0"], tmp_path, "x") == "ii_x_j0_plus0"
    with pytest.raises(SystemExit):
        ns.find_sim(idx, pts["minus0"], tmp_path, "x")


def test_last_stat_is_the_last_accepted_step():
    arm = {"newton_path": [{"stat": [1, 1, 1, 1]}, {"stat": [2, 2, 2, 2]}],
           "refined": {"path": [{"stat": [3, 3, 3, 3], "accepted": True},
                                {"stat": [4, 4, 4, 4], "accepted": False}]}}
    assert ns.last_stat(arm).tolist() == [3, 3, 3, 3]
    arm["refined"]["path"] = []
    assert ns.last_stat(arm).tolist() == [2, 2, 2, 2]


def test_the_rule_for_the_network_sd_and_the_total_se():
    sd_a, sd_b = np.array([0.02, 0.0005, 0.05, 0.001]), np.array([0.01, 0.0008, 0.08, 0.0002])
    assert np.allclose(ns.network_sd(sd_a, sd_b, True), [0.02, 0.0008, 0.08, 0.001])
    assert np.allclose(ns.network_sd(sd_a, sd_b, False), sd_a)
    assert np.allclose(ns.total_se([0.027, 0.0009, 0.093, 0.0015], [0.036, 0.0012, 0, 0.002]),
                       [0.045, 0.0015, 0.093, 0.0025])
    g = [np.array([[1.0], [3.0]]), np.array([[10.0], [14.0]])]
    assert np.allclose(ns.pooled_sd(g), np.sqrt((1 + 1 + 4 + 4) / 2))


def test_the_parts_are_matched_with_theirs_and_the_runs_give_a_range():
    lai = {"sampling only": [0.05, 0.002, 0.2], "simulation": [0.054, 0.0022, 0.22],
           "reported": [0.11, 0.005, 0.43]}
    ours = {"psid": [0.025, 0.00085, 0.088], "psid + simulation": [0.027, 0.0009, 0.093, 0.0015],
            "psid + simulation + training": [0.035, 0.0012, 0.144, 0.0017]}
    m = ns.matched([0.43, 0.9926, 1.75, 1.05], [0.53, 0.989, 1.94], ours, lai)
    assert [(p, c["theirs"]) for p, c in m.items()] == list(ns.MATCHED)
    # their simulation part matches our simulated households; training has no match
    assert dict(ns.MATCHED) == {"psid": "sampling only", "psid + simulation": "simulation",
                                "psid + simulation + training": "simulation"}
    assert np.allclose(m["psid"]["their_se_over_ours"], [0.05 / 0.025, 0.002 / 0.00085,
                                                         0.2 / 0.088])
    assert np.allclose(m["psid + simulation + training"]["their_se_over_ours"],
                       [0.054 / 0.035, 0.0022 / 0.0012, 0.22 / 0.144])
    assert np.isclose(m["psid + simulation + training"]["z"][0], -0.1 / np.hypot(0.035, 0.054))
    assert all(c["ours_smaller"] for c in m.values())
    r = ns.runs_range({"a": [0.43, 0.99, 1.7, 1.04], "b": [0.40, 0.995, 1.9, 1.05]},
                      {"a": [0.03, 0.001, 0.1, 0.002], "b": [0.02, 0.001, 0.12, 0.002]},
                      [0.53, 0.989, 1.94], lai["sampling only"])
    assert np.allclose(r["range"]["theta"], [[0.40, 0.99, 1.7], [0.43, 0.995, 1.9]])
    assert np.allclose(r["range"]["their_se_over_ours"], [[0.05 / 0.03, 2.0, 0.2 / 0.12],
                                                          [0.05 / 0.02, 2.0, 2.0]])
    assert np.isclose(r["per_run"]["b"]["z"][0], -0.13 / np.hypot(0.02, 0.05))


def test_the_bootstrap_split_isolates_each_part():
    rng = np.random.default_rng(1)
    card = np.repeat([0, 1], 50)
    u = lc.to_u(np.array([0.43, 0.9925, 1.75, 1.0456]))
    J = np.diag([1.0, 2.0, 0.5, 3.0])

    def post(shift, spread):
        return {"mean": u @ J.T + shift + spread * rng.standard_normal((100, 4))}

    for sim_spread, psid_spread in ((0.0, 0.05), (0.05, 0.0)):
        fd = {"plus": [post(lc.STEP[k] * J[:, k], sim_spread) for k in range(4)],
              "minus": [post(-lc.STEP[k] * J[:, k], sim_spread) for k in range(4)]}
        last = post(0.0, sim_spread)
        pm = u @ J.T + psid_spread * rng.standard_normal((80, 4))
        s = ns.boot_split(u, fd, last, pm, card, np.random.default_rng(0), n_boot=50)
        zero, other = (("simulated_only", "psid_only") if sim_spread == 0
                       else ("psid_only", "simulated_only"))
        assert np.allclose(s[zero], 0, atol=1e-12)       # nothing varies in that part
        assert np.all(np.array(s[other]) > 0) and np.allclose(s["both"], s[other], rtol=0.5)


def test_the_members_check():
    fit = {"arms": {"a": {"psid_se": [0.01] * 4, "representative_theta": [0.4, 0.99, 1.7, 1.04],
                          "representative_se": [0.02, 0.001, 0.1, 0.002]}}}
    mem = {"a": {"ensemble_stat_at_last": [0.5, 0.98, 2.0, 1.04],
                 "members": {"s0": {"stat_at_last": [0.501, 0.98, 2.0, 1.04],
                                    "theta": [0.405, 0.99, 1.72, 1.04]},
                             "s1": {"stat_at_last": [0.501, 0.98, 2.0, 1.04],
                                    "theta": [0.399, 0.99, 1.70, 1.04]}}}}
    assert ns.member_check(mem, fit, ["a"])["a"]["ok"]
    mem["a"]["members"]["s1"]["theta"][2] = 1.9     # mean rho 0.11 off: 1.1 bootstrap se
    assert not ns.member_check(mem, fit, ["a"])["a"]["ok"]
    mem["a"]["members"]["s1"]["theta"][2] = 1.70
    mem["a"]["members"]["s1"]["stat_at_last"][3] = 1.2   # R_gamma is reported, not checked
    assert ns.member_check(mem, fit, ["a"])["a"]["ok"]


def test_reruns_may_differ_only_in_the_floor_and_the_stop(tmp_path):
    base = {"lr_plateau": {"min_lr": 1e-5, "factor": 0.5}, "stop_after_epochs": 60,
            "fresh_noise": True, "window": {"n_waves": 7}}

    def write(run, cfg):
        for s in ("s0", "s1"):
            (tmp_path / run / s).mkdir(parents=True)
            (tmp_path / run / s / "results.json").write_text(json.dumps({"_config": cfg}))

    write("ref", base)
    write("ok", {**base, "lr_plateau": {"min_lr": 1e-7, "factor": 0.5}, "stop_after_epochs": None})
    write("bad", {**base, "window": {"n_waves": 10}})
    ens = {ns.REFERENCE: (tmp_path / "ref", None), "ok": (tmp_path / "ok", None)}
    assert ns.check_configs(ens) == {"ok": ["lr_plateau.min_lr", "stop_after_epochs"]}
    with pytest.raises(SystemExit):
        ns.check_configs({**ens, "bad": (tmp_path / "bad", None)})


def _fit_arms(path):
    """The population fit's --arm NAME RUN PSID triples, variables expanded."""
    text = path.read_text()
    # the real run's values: the else branch sets them after the smoke's
    var = dict(re.findall(r"(?:^|;|\s)([A-Z_0-9]+)=([^\s;]+)", text))

    def expand(s):
        for _ in range(3):
            s = re.sub(r"\$\{?([A-Z_0-9]+)\}?", lambda m: var.get(m.group(1), m.group(0)), s)
        return s.strip('"')

    stage = text[text.index("laibson_comparison.py"):]
    return [(n, expand(r), expand(p)) for n, r, p in
            re.findall(r'--arm (\S+) ("[^"]+"|\S+) ("[^"]+"|\S+)', stage)]


def test_the_fit_lists_results_69s_arms_first_in_its_order():
    ours, theirs = _fit_arms(SH), _fit_arms(SH69)
    assert len(theirs) == 13
    assert ours[:13] == theirs
    assert [n for n, *_ in ours[13:]] == ["low_floor_w07", "low_floor_p60_w07"]
    assert list(ns.ENSEMBLES) == [ns.REFERENCE, "low_floor_w07", "low_floor_p60_w07"]
    assert ns.ENSEMBLES[ns.REFERENCE][0] == ours[10][1]       # v2_fresh_rop's members
