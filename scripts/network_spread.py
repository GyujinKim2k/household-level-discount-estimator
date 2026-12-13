"""RESULTS 74: how much the headline population theta moves between training runs.

The comparison with Laibson et al. (§1, 70.5) uses v2_fresh_rop's bootstrap
se, which resamples households with the networks held fixed. The user
(2026-12-05) made the member check a requirement for comparisons between
ensembles; this applies it to the population estimate. Two existing ensembles
are near-reruns of v2_fresh_rop's recipe on its window, data, noise and box,
differing in their configs only in the learning-rate floor and the stop:
RESULTS 72's w07 (floor 1e-7, stop after 20) and RESULTS 73's (floor 1e-7).

A. Ensemble level: each gets v2_fresh_rop's procedure (PSID couples scored,
   ``laibson_comparison.py --refresh 4``). sd_A is the sd of the three
   representative thetas (2 df).
B. Member level: the statistic is a mean of posterior means, so it is linear
   in them. Each member scores PSID couples (its target) and the households
   simulated at its ensemble's last simulated point and that point's stencil
   (cached; nothing new is simulated), and takes one Newton step from there.
   sd_B is the within-ensemble sd of the members' thetas, pooled over the three
   ensembles (12 df), over sqrt(5): how far an ensemble of five moves from seed
   to seed.

The rule, set before the run (RESULTS 74.0): sd_net = max(sd_A, sd_B), sd_B
only if B's check passes; se_total = sqrt(se_boot(v2_fresh_rop)^2 + sd_net^2);
the comparison with Laibson et al. is restated with se_total.

Beside the rule (the user, 2026-12-12; RESULTS 74.8, corrected the same day):
the parts are kept apart and matched with theirs. The bootstrap resamples PSID
couples and the fit's simulated households; the simulated part matches their
simulation se. So PSID couples alone go against their sampling-only se, the
bootstrap against their sampling and simulation se, and the bootstrap with the
training runs (which their method does not have) against the same: all
against all. The spread between training runs is also shown as the three
runs' range.

Usage (after ``scripts/run_network_spread.sh``'s population fit)::

    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py check
    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py members
    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import household_resolution as hr
from scripts import laibson_comparison as lc

ROOT = Path("outputs/network_spread")
CACHE = Path("outputs/laibson_comparison")
FIG = Path("figures/185_network_spread.png")
REFERENCE = "v2_fresh_rop"
#: arm: (members' directory, PSID couples' posteriors or None: under ROOT)
ENSEMBLES = {
    REFERENCE: ("outputs/lr_plateau/v2_fresh_rop/w07",
                "outputs/lr_plateau/v2_fresh_rop/psid_w07_couples"),
    "low_floor_w07": ("outputs/low_floor/w07", None),
    "low_floor_p60_w07": ("outputs/low_floor_p60/w07", None),
}
LABEL = {REFERENCE: "v2_fresh_rop (§1's reference)",
         "low_floor_w07": "RESULTS 72's w07 (floor 1e-7, stop after 20)",
         "low_floor_p60_w07": "RESULTS 73's w07 (floor 1e-7, stop after 60)"}
COLOR = {REFERENCE: "#C9A100", "low_floor_w07": "#1f5fa8", "low_floor_p60_w07": "#c0392b"}
#: the only config keys a rerun may differ in from the reference
ALLOWED = frozenset({"lr_plateau.min_lr", "stop_after_epochs"})
#: RESULTS 69.8's five 7-wave v2-noise ensembles (different recipes; beside)
FIVE_RECIPES = ("w07", "v2_k8", "v2_fresh", "v2_k8_rop", "v2_fresh_rop")
GATED = (0, 1, 2)          # beta, delta, rho; R_gamma is a nuisance (reported)
CHECK_STAT = 0.25          # B's check: members' mean statistic, in PSID se
CHECK_THETA = 0.5          # B's check: members' mean theta, in bootstrap se
Z90 = 1.6448536269514722


# ------------------------------------------------------------------ helpers

def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_diff(cfg: dict, ref: dict) -> set[str]:
    """The flattened config keys whose values differ."""
    a, b = flat(cfg), flat(ref)
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def members_of(run) -> list[Path]:
    return sorted(Path(run).glob("s[0-9]*"))


def ensembles(root: Path) -> dict[str, tuple[Path, Path]]:
    """Each arm's members and PSID couples' posteriors (the reruns' under ``root``)."""
    return {a: (Path(run), Path(psid) if psid else root / a / "psid_w07_couples")
            for a, (run, psid) in ENSEMBLES.items()}


def member_psid(root: Path, arm: str, member: Path) -> Path:
    return root / arm / f"psid_w07_couples_{member.name}"


def check_configs(ens: dict) -> dict[str, list[str]]:
    """Each rerun member's config differs from the reference member with its
    seed only in ``ALLOWED``; returns the keys that do differ, per arm."""
    def cfg(m):
        return json.loads((m / "results.json").read_text())["_config"]

    ref = {m.name: cfg(m) for m in members_of(ens[REFERENCE][0])}
    out = {}
    for arm, (run, _p) in ens.items():
        if arm == REFERENCE:
            continue
        ms = members_of(run)
        if [m.name for m in ms] != sorted(ref):
            raise SystemExit(f"{arm}: members {[m.name for m in ms]}, not {sorted(ref)}")
        keys = set()
        for m in ms:
            d = config_diff(cfg(m), ref[m.name])
            if d - ALLOWED:
                raise SystemExit(f"{arm} {m.name}: config differs from {REFERENCE}'s in "
                                 f"{sorted(d - ALLOWED)}")
            keys |= d
        out[arm] = sorted(keys)
    return out


def stencil_points(arm_res: dict, theta_laibson) -> tuple[np.ndarray, dict]:
    """The last simulated point of an arm's fit and its Jacobian's stencil:
    the refreshed stencil's centre, or their theta's when the fit used the
    fixed Jacobian (``--refresh 0``), as ``laibson_comparison.run`` takes it."""
    centre = arm_res["refined"]["jacobian_centre"] if "refined" in arm_res else theta_laibson
    c = lc.to_u(np.asarray(centre, float))
    pts = {f"{sign}{k}": lc.from_u(c + f * lc.STEP[k] * np.eye(4)[k])
           for sign, f in (("plus", 1), ("minus", -1)) for k in range(4)}
    return np.asarray(arm_res["last_simulated_theta"], float), pts


def last_stat(arm_res: dict) -> np.ndarray:
    """The fit's statistic at its last simulated point: the last accepted
    refreshed step, else the last fixed-Jacobian step."""
    acc = [q for q in arm_res.get("refined", {}).get("path", []) if q["accepted"]]
    return np.asarray((acc[-1] if acc else arm_res["newton_path"][-1])["stat"], float)


def sim_index(cache: Path) -> dict[str, np.ndarray]:
    """Every cached simulation's theta, by tag (``sim_<tag>.npz``)."""
    out = {}
    for f in sorted(cache.glob("sim_*.npz")):
        with np.load(f) as z:
            out[f.stem.removeprefix("sim_")] = np.asarray(z["theta"], float)
    return out


def find_sim(index: dict, theta, cache: Path, arm: str) -> str:
    """The tag of a cached simulation at ``theta``; among several, one the
    arm's ensemble scored (so its own scoring can be checked)."""
    tags = [t for t, th in index.items() if np.allclose(th, theta, rtol=1e-9, atol=1e-12)]
    if not tags:
        raise SystemExit(f"no cached simulation at {np.round(theta, 6).tolist()}")
    own = [t for t in tags if (cache / f"post_{arm}_{t}.npz").exists()]
    return (own or tags)[0]


def member_theta(u_last, J, target, at_last) -> np.ndarray:
    """One Newton step in (beta, log(1 - delta), rho, R_gamma) from the last
    simulated point, as the ensemble's own unsimulated last step."""
    return lc.newton(np.asarray(u_last, float), np.asarray(J, float), np.asarray(target, float),
                     np.asarray(at_last, float))


def pooled_sd(groups: list[np.ndarray]) -> np.ndarray:
    """Within-group sd pooled over groups (rows are members)."""
    dev = np.concatenate([g - g.mean(0) for g in groups])
    return np.sqrt((dev ** 2).sum(0) / (len(dev) - len(groups)))


def pooled_corr(groups: list[np.ndarray]) -> np.ndarray:
    dev = np.concatenate([g - g.mean(0) for g in groups])
    return np.corrcoef(dev.T)


def network_sd(sd_a, sd_b, b_ok: bool) -> np.ndarray:
    """The rule: the larger of the two measures, sd_B only if its check passed."""
    sd_a = np.asarray(sd_a, float)
    return np.maximum(sd_a, np.asarray(sd_b, float)) if b_ok else sd_a


def total_se(se_boot, sd_net) -> np.ndarray:
    return np.hypot(np.asarray(se_boot, float), np.asarray(sd_net, float))


#: our parts -> their matching part (the user, 2026-12-12; RESULTS 74.8, as
#: corrected the same day). Their simulation se is the chance from a finite
#: simulated population (10,000), as ours from the fit's 4,096 simulated
#: households, which the bootstrap resamples with PSID couples. Their method
#: trains no network, so our training runs are set against their whole se
#: (all against all). Neither side counts the first stage, which ours holds fixed.
MATCHED = (("psid", "sampling only"), ("psid + simulation", "simulation"),
           ("psid + simulation + training", "simulation"))
SPLIT_SEED = 748            # the bootstrap's split (RESULTS 74.8)
SPLIT_TOL = 0.05            # the split's rerun of both parts against the fit's se


def boot_split(u, fd: dict, post_last: dict, psid_means, card, rng,
               n_boot: int = lc.N_BOOT) -> dict:
    """``laibson_comparison.boot_theta`` three ways: PSID couples and simulated
    households both resampled (as in the fit), PSID couples alone, simulated
    households alone (the same linearised Newton step); each one's se in theta."""
    by_card = [np.flatnonzero(card == c) for c in (0, 1)]
    psid_means = np.asarray(psid_means, float)
    n_psid = len(psid_means)

    def run(psid: bool, sim: bool) -> list:
        out = np.empty((n_boot, 4))
        for b in range(n_boot):
            idx = np.concatenate([rng.choice(i, len(i)) for i in by_card]) if sim else None
            ip = rng.integers(0, n_psid, n_psid) if psid else slice(None)
            J = lc.jacobian(
                np.array([lc.stat(p["mean"], card, lc.CARD_SHARE, idx) for p in fd["plus"]]),
                np.array([lc.stat(p["mean"], card, lc.CARD_SHARE, idx) for p in fd["minus"]]),
                lc.STEP)
            out[b] = lc.newton(u, J, psid_means[ip].mean(0),
                               lc.stat(post_last["mean"], card, lc.CARD_SHARE, idx))
        return lc.from_u(out).std(0, ddof=1).tolist()

    return {"both": run(True, True), "psid_only": run(True, False),
            "simulated_only": run(False, True)}


def reference_stencil(arm_res: dict, theta_laibson, cache: Path, arm: str):
    """The fit's last simulated point (u), its stencil's and its own scorings,
    found by theta and checked against the fit's Jacobian and statistic."""
    last, pts = stencil_points(arm_res, theta_laibson)
    index = sim_index(cache)
    tags = {"last": find_sim(index, last, cache, arm)}
    tags |= {k: find_sim(index, t, cache, arm) for k, t in pts.items()}
    post = {k: dict(np.load(cache / f"post_{arm}_{t}.npz")) for k, t in tags.items()}
    card = post["last"]["card"]
    if any(not np.array_equal(p["card"], card) for p in post.values()):
        raise SystemExit("simulated households are not aligned across points")
    fd = {s: [post[f"{s}{k}"] for k in range(4)] for s in ("plus", "minus")}
    J = lc.jacobian(np.array([lc.stat(p["mean"], card, lc.CARD_SHARE) for p in fd["plus"]]),
                    np.array([lc.stat(p["mean"], card, lc.CARD_SHARE) for p in fd["minus"]]),
                    lc.STEP)
    if not np.allclose(J, arm_res["jacobian"], rtol=1e-6, atol=1e-9):
        raise SystemExit(f"{arm}: the stencil found does not give the fit's Jacobian")
    if not np.allclose(lc.stat(post["last"]["mean"], card, lc.CARD_SHARE), last_stat(arm_res),
                       rtol=1e-6, atol=1e-9):
        raise SystemExit(f"{arm}: the last point's statistic is not the fit's")
    return lc.to_u(last), fd, post["last"], card


def matched(est, th_l, ours: dict, lai) -> dict:
    """Each of our parts (``ours``: part -> se) against its match in theirs
    (:data:`MATCHED`): se ratio and z against their estimate."""
    gap = np.asarray(est, float)[:3] - np.asarray(th_l, float)[:3]
    out = {}
    for part, theirs in MATCHED:
        s, m = np.asarray(lai[theirs], float)[:3], np.asarray(ours[part], float)[:3]
        out[part] = {"theirs": theirs, "our_se": m.tolist(), "their_se": s.tolist(),
                     "their_se_over_ours": (s / m).tolist(),
                     "z": (gap / np.hypot(m, s)).tolist(),
                     "ours_smaller": bool((m < s).all())}
    return out


def runs_range(thetas: dict, ses: dict, th_l, their_se) -> dict:
    """The spread between training runs shown as a range: each run's estimate
    and bootstrap se against ``their_se`` (their sampling + simulation se, the
    bootstrap's match), and the range over runs."""
    s, th_l = np.asarray(their_se, float)[:3], np.asarray(th_l, float)[:3]
    per = {}
    for a in thetas:
        t, b = np.asarray(thetas[a], float)[:3], np.asarray(ses[a], float)[:3]
        per[a] = {"theta": t.tolist(), "se_bootstrap": b.tolist(),
                  "their_se_over_ours": (s / b).tolist(),
                  "z": ((t - th_l) / np.hypot(b, s)).tolist()}
    keys = ("theta", "se_bootstrap", "their_se_over_ours", "z")
    return {"per_run": per,
            "range": {k: [np.min([per[a][k] for a in per], 0).tolist(),
                          np.max([per[a][k] for a in per], 0).tolist()] for k in keys}}


def member_check(mem: dict, fit: dict, names) -> dict:
    """B's check, per arm: the members' mean statistic at the last simulated
    point against the ensemble's (PSID se), and the members' mean theta against
    the ensemble's representative theta (bootstrap se)."""
    out = {}
    for a in names:
        rows = mem[a]["members"].values()
        stat_gap = ((np.mean([r["stat_at_last"] for r in rows], 0)
                     - np.array(mem[a]["ensemble_stat_at_last"]))
                    / np.array(fit["arms"][a]["psid_se"]))
        theta_gap = ((np.mean([r["theta"] for r in rows], 0)
                      - np.array(fit["arms"][a]["representative_theta"]))
                     / np.array(fit["arms"][a]["representative_se"]))
        out[a] = {"stat_gap_over_psid_se": stat_gap.tolist(),
                  "theta_gap_over_boot_se": theta_gap.tolist(),
                  "ok": bool((np.abs(stat_gap[list(GATED)]) < CHECK_STAT).all()
                             and (np.abs(theta_gap[list(GATED)]) < CHECK_THETA).all())}
    return out


def couples_agreement(dirs: dict[str, Path]) -> dict:
    """Couple by couple under the three ensembles: medians, correlations of
    posterior means, and the median absolute difference over the reference's
    posterior sd. Rows are aligned (one x file) and kept where all are finite."""
    z = {a: np.load(d / "posterior_uncorrected.npz") for a, d in dirs.items()}
    for a, v in z.items():
        if tuple(v["names"]) != hr.NAMES:
            raise SystemExit(f"{a}: parameters {tuple(v['names'])}")
    n = {len(v["mean"]) for v in z.values()}
    if len(n) != 1:
        raise SystemExit(f"PSID couples' posteriors differ in length: {n}")
    ok = np.logical_and.reduce([np.isfinite(v["mean"]).all(1) for v in z.values()])
    mean = {a: v["mean"][ok] for a, v in z.items()}
    sd_ref = z[REFERENCE]["sd"][ok]
    names = list(dirs)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    return {"n": int(ok.sum()),
            "median_posterior_mean": {a: np.median(m, 0).tolist() for a, m in mean.items()},
            "median_posterior_sd": {a: np.median(z[a]["sd"][ok], 0).tolist() for a in names},
            "corr": {f"{a} / {b}": [float(np.corrcoef(mean[a][:, k], mean[b][:, k])[0, 1])
                                    for k in range(4)] for a, b in pairs},
            "median_abs_diff_over_sd": {
                f"{a} / {b}": np.median(np.abs(mean[a] - mean[b]) / sd_ref, 0).tolist()
                for a, b in pairs}}


# ---------------------------------------------------------------- members

class MemberArm(lc.Arm):
    """One member alone, scoring simulated windows exactly as ``lc.Arm`` does
    (the same noise seed and transform)."""

    def __init__(self, name: str, member: Path, device, n_draws: int):
        from scripts import optionA as oa
        from scripts.sbc_optionA2 import Members

        self.name = name
        self.members = Members([member], device)
        self.spec = oa.spec_of(self.members.cfg)
        self.n_draws = n_draws
        lag = self.members.cfg.get("window", {}).get("flow_lag", 0)
        if lag != json.loads((lc.MAIN / "solver_config.json").read_text())["flow_lag"]:
            raise SystemExit(f"{name} {member.name}: trained with flow_lag {lag}")

    def score(self, sim: dict) -> dict:
        import torch

        from scripts import optionA as oa
        from scripts.sbc_optionA2 import posterior

        x = oa.add_obs_noise(torch.from_numpy(sim["x"]), self.spec.obs_noise, seed=lc.SEED + 77)
        x, _f = oa.transform(x, masked=self.spec.masked)
        r = posterior(self.members, x, None, self.spec, self.n_draws)
        return {"mean": r["mean"], "sd": r["sd"]}


def cached_member_post(out: Path, arm: MemberArm, member: str, cache: Path, tag: str) -> dict:
    f = out / f"post_{arm.name}_{member}_{tag}.npz"
    if f.exists():
        return dict(np.load(f))
    sim = dict(np.load(cache / f"sim_{tag}.npz"))
    r = arm.score(sim) | {"ids": sim["ids"], "card": sim["card"]}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(f, **r)
    print(f"scored {tag} with {arm.name} {member}", flush=True)
    return r


def members(args) -> None:
    """Each member's linearised representative theta (members.json)."""
    fit = json.loads(args.fit.read_text())
    th_l = np.array(fit["theta_laibson"])
    index = sim_index(args.cache)
    res = {}
    for a, (run, _psid) in ensembles(args.root).items():
        arm_res = fit["arms"][a]
        last, pts = stencil_points(arm_res, th_l)
        tags = {"last": find_sim(index, last, args.cache, a)}
        tags |= {k: find_sim(index, t, args.cache, a) for k, t in pts.items()}
        ens = {k: dict(np.load(args.cache / f"post_{a}_{t}.npz")) for k, t in tags.items()}
        card = ens["last"]["card"]

        def st(p, card=card):
            if not np.array_equal(p["card"], card):
                raise SystemExit("simulated households are not aligned across points")
            return lc.stat(p["mean"], card, lc.CARD_SHARE)

        def jac(s):
            return lc.jacobian(np.array([s[f"plus{k}"] for k in range(4)]),
                               np.array([s[f"minus{k}"] for k in range(4)]), lc.STEP)

        ens_stat = {k: st(p) for k, p in ens.items()}
        # the stencil found by theta must be the one the fit used
        if not np.allclose(jac(ens_stat), arm_res["jacobian"], rtol=1e-6, atol=1e-9):
            raise SystemExit(f"{a}: the stencil found does not give the fit's Jacobian")
        if not np.allclose(ens_stat["last"], last_stat(arm_res), rtol=1e-6, atol=1e-9):
            raise SystemExit(f"{a}: the last point's statistic is not the fit's")
        rows = {}
        for m in members_of(run):
            if args.members and m.name not in args.members:
                continue
            arm = MemberArm(a, m, args.device, args.n_draws)
            s = {k: st(cached_member_post(args.root / "members", arm, m.name, args.cache, t))
                 for k, t in tags.items()}
            J = jac(s)
            target = hr.psid(str(member_psid(args.root, a, m)))["mean"].mean(0)
            u = member_theta(lc.to_u(last), J, target, s["last"])
            rows[m.name] = {"theta": lc.from_u(u).tolist(), "target": target.tolist(),
                            "stat_at_last": s["last"].tolist(), "jacobian": J.tolist()}
            print(f"{a} {m.name}: theta {np.round(lc.from_u(u), 4).tolist()}", flush=True)
        res[a] = {"last_simulated_theta": last.tolist(), "sims": tags,
                  "ensemble_stat_at_last": ens_stat["last"].tolist(),
                  "n_members_in_ensemble": len(members_of(run)), "members": rows}
    out = args.root / "members.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


# --------------------------------------------------------------- measures

def measures(args) -> None:
    fit = json.loads(args.fit.read_text())
    mem = json.loads((args.root / "members.json").read_text())
    ens = ensembles(args.root)
    names = list(ens)
    arms = fit["arms"]
    rep = np.array([arms[a]["representative_theta"] for a in names])
    se_boot = np.array(arms[REFERENCE]["representative_se"])
    sd_a = rep.std(0, ddof=1)
    groups = [np.array([r["theta"] for r in mem[a]["members"].values()]) for a in names]
    k = mem[REFERENCE]["n_members_in_ensemble"]
    sd_w = pooled_sd(groups)
    sd_b = sd_w / np.sqrt(k)
    check = member_check(mem, fit, names)
    b_ok = all(c["ok"] for c in check.values())
    sd_net = network_sd(sd_a, sd_b, b_ok)
    se_tot = total_se(se_boot, sd_net)
    est = np.array(arms[REFERENCE]["representative_theta"])
    th_l = np.array(fit["theta_laibson"])
    lai = {k2: np.array(v) for k2, v in fit["laibson_se"].items()}
    five = np.array([arms[a]["representative_theta"] for a in FIVE_RECIPES if a in arms])
    res = {
        "arms": names,
        "config_differences": check_configs(ens),
        "representative_theta": {a: arms[a]["representative_theta"] for a in names},
        "representative_se": {a: arms[a]["representative_se"] for a in names},
        "converged": {a: arms[a]["converged"] for a in names},
        "misfit_over_psid_se": {a: arms[a]["last_simulated_misfit_over_psid_se"] for a in names},
        "boot_share_beyond_box": {a: arms[a]["boot_share_beyond_box"] for a in names},
        "mean_of_three": rep.mean(0).tolist(),
        "sd_A": sd_a.tolist(),
        "members_theta": {a: {m: r["theta"] for m, r in mem[a]["members"].items()} for a in names},
        "member_sd_pooled": sd_w.tolist(),
        "member_df": int(sum(len(g) for g in groups) - len(groups)),
        "member_corr_pooled": pooled_corr(groups).tolist(),
        "sd_B": sd_b.tolist(),
        "member_check": check,
        "member_check_ok": b_ok,
        "sd_net": sd_net.tolist(),
        "sd_net_from": ["B" if b_ok and b > a else "A" for a, b in zip(sd_a, sd_b, strict=True)],
        "se_boot": se_boot.tolist(),
        "se_total": se_tot.tolist(),
        "estimate": est.tolist(),
        "ci90_total": np.array([est - Z90 * se_tot, est + Z90 * se_tot]).T.tolist(),
        "five_recipes": {"arms": [a for a in FIVE_RECIPES if a in arms],
                         "sd": five.std(0, ddof=1).tolist() if len(five) > 1 else None},
        "laibson": {"theta": th_l[:3].tolist(),
                    "se": {k2: v.tolist() for k2, v in lai.items()}},
    }
    cmp = {}
    for k2 in ("sampling only", "reported"):
        s = lai[k2][:3]
        cmp[k2] = {"their_se_over_boot": (s / se_boot[:3]).tolist(),
                   "their_se_over_total": (s / se_tot[:3]).tolist(),
                   "z_boot": ((est[:3] - th_l[:3]) / np.hypot(se_boot[:3], s)).tolist(),
                   "z_total": ((est[:3] - th_l[:3]) / np.hypot(se_tot[:3], s)).tolist()}
    res["against_laibson"] = cmp
    res["claim_3_holds"] = bool((se_tot[:3] < lai["sampling only"][:3]).all())
    # beside the rule (the user, 2026-12-12; RESULTS 74.8): the bootstrap split
    # into PSID couples and simulated households, the parts matched with
    # theirs, and the spread between training runs as a range
    if any(arms[REFERENCE]["boot_share_beyond_box"]):
        raise SystemExit(f"{REFERENCE}'s bootstrap reaches the box: the split would need clipping")
    u, fd, post_last, card = reference_stencil(arms[REFERENCE], th_l, args.cache, REFERENCE)
    pm = hr.psid(str(ens[REFERENCE][1]))["mean"]
    if not np.allclose(pm.mean(0), arms[REFERENCE]["psid_mean_of_means"]):
        raise SystemExit(f"{ens[REFERENCE][1]} is not the fit's PSID couples")
    split = boot_split(u, fd, post_last, pm, card, np.random.default_rng(SPLIT_SEED))
    gap = np.abs(np.array(split["both"][:3]) / se_boot[:3] - 1)
    if (gap > SPLIT_TOL).any():
        raise SystemExit(f"the split's rerun misses the fit's se by {gap.round(3).tolist()}")
    res["boot_split"] = split | {"n_psid": len(pm), "n_simulated": len(card),
                                 "rerun_gap_over_fit_se": gap.tolist()}
    res["matched"] = matched(est, th_l, {"psid": split["psid_only"],
                                         "psid + simulation": se_boot,
                                         "psid + simulation + training": se_tot}, lai)
    res["runs"] = runs_range(res["representative_theta"], res["representative_se"], th_l,
                             lai["simulation"])
    res["couples"] = couples_agreement({a: p for a, (_r, p) in ens.items()})
    out = args.root / "network_spread.json"
    out.write_text(json.dumps(res, indent=2))
    report(res)
    print(f"\nwrote {out}")


def report(r: dict) -> None:
    def f(v, d=4):
        return "  ".join(f"{x:.{d}g}" for x in v)

    print("representative theta (beta, delta, rho, R_gamma), bootstrap se")
    for a in r["arms"]:
        print(f"  {a:20s} {f(r['representative_theta'][a])}   se {f(r['representative_se'][a], 3)}"
              f"   converged {r['converged'][a]}, misfit {f(r['misfit_over_psid_se'][a], 2)}")
    print(f"  mean of the three    {f(r['mean_of_three'])}")
    print(f"config differences from {REFERENCE}: {r['config_differences']}")
    print(f"sd_A (three ensembles, 2 df)      {f(r['sd_A'], 3)}")
    for a in r["arms"]:
        for m, th in r["members_theta"][a].items():
            print(f"  member {a} {m}: {f(th)}")
    print(f"member sd, pooled ({r['member_df']} df)   {f(r['member_sd_pooled'], 3)}")
    print(f"sd_B (member sd / sqrt 5)         {f(r['sd_B'], 3)}")
    for a, c in r["member_check"].items():
        verdict = "ok" if c["ok"] else "FAILS"
        print(f"  B's check {a}: stat gap {f(c['stat_gap_over_psid_se'], 2)} PSID se, "
              f"theta gap {f(c['theta_gap_over_boot_se'], 2)} boot se -> {verdict}")
    print(f"sd_net (the rule; from {r['sd_net_from']})  {f(r['sd_net'], 3)}")
    if r["five_recipes"]["sd"]:
        print(f"five recipes' sd (beside)         {f(r['five_recipes']['sd'], 3)}")
    print(f"se: bootstrap {f(r['se_boot'], 3)}; total {f(r['se_total'], 3)}")
    print(f"90% interval with se_total: {r['ci90_total']}")
    for k, c in r["against_laibson"].items():
        print(f"their {k} se / ours: bootstrap {f(c['their_se_over_boot'], 3)}; "
              f"total {f(c['their_se_over_total'], 3)}; "
              f"z {f(c['z_boot'], 2)} -> {f(c['z_total'], 2)}")
    print(f"claim 3 (se_total below their sampling-only se for beta, delta, rho): "
          f"{r['claim_3_holds']}")
    sp = r["boot_split"]
    print(f"bootstrap split ({sp['n_psid']} PSID couples, {sp['n_simulated']} simulated): "
          f"both {f(sp['both'], 3)}; PSID only {f(sp['psid_only'], 3)}; simulated only "
          f"{f(sp['simulated_only'], 3)}; rerun gap {f(sp['rerun_gap_over_fit_se'], 2)}")
    for part, c in r["matched"].items():
        print(f"matched: ours ({part}) against their {c['theirs']}: their se / ours "
              f"{f(c['their_se_over_ours'], 3)}; z {f(c['z'], 2)}; ours smaller "
              f"{c['ours_smaller']}")
    for k, (lo, hi) in r["runs"]["range"].items():
        print(f"three runs, {k}: {f(lo, 4)}  to  {f(hi, 4)}")
    c = r["couples"]
    print(f"couples ({c['n']}): median posterior means {c['median_posterior_mean']}")
    for p, v in c["corr"].items():
        print(f"  {p}: corr {f(v, 3)}; median |diff| / sd {f(c['median_abs_diff_over_sd'][p], 2)}")


# ---------------------------------------------------------------- figures

def figures(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hh_npe.evaluation.plots import _hpd_levels, _kde_grid

    fit = json.loads(args.fit.read_text())
    r = json.loads((args.root / "network_spread.json").read_text())
    th = np.array(fit["theta_laibson"])
    lim = {0: (0.25, 0.85), 1: (0.975, 1.0), 2: (0.8, 3.2)}
    t = np.linspace(0, 2 * np.pi, 200)

    def ellipse(a, centre, cov, i, j, color, ls95, ls68, lw=1.0):
        w, v = np.linalg.eigh(cov[np.ix_([i, j], [i, j])])
        for q, ls in ((2.30, ls68), (5.99, ls95)):
            e = centre[[i, j]][:, None] + v @ (np.sqrt(w * q)[:, None]
                                               * np.vstack([np.cos(t), np.sin(t)]))
            a.plot(e[0], e[1], color=color, ls=ls, lw=lw)

    est = np.array(r["estimate"])
    boot = np.array(fit["arms"][REFERENCE]["boot"])
    sd_net = np.array(r["sd_net"])
    corr = np.array(r["member_corr_pooled"]) if r["member_check_ok"] else np.eye(4)
    cov_tot = np.cov(boot.T) + np.outer(sd_net, sd_net) * corr
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    for a, (i, j) in zip(ax.ravel()[:3], ((0, 1), (0, 2), (1, 2)), strict=True):
        for k, ls, lab in (("reported", "-", "reported"), ("sampling only", ":", "sampling only")):
            ellipse(a, th, np.array(fit["laibson_cov"][k]), i, j, "k",
                    "--" if ls == "-" else ":", ls)
            a.plot([], [], color="k", ls=ls, label=f"Laibson et al., {lab}")
        a.plot(*th[[i, j]], "k*", ms=12)
        for name in r["arms"]:
            arm = fit["arms"][name]
            b = np.array(arm["boot"])
            lo, hi = (lim[i][0], lim[j][0]), (lim[i][1], lim[j][1])
            X, Y, Z = _kde_grid(b[:, i], b[:, j], lo, hi)
            a.contour(X, Y, Z, levels=_hpd_levels(Z), colors=COLOR[name], linestyles=["--", "-"],
                      linewidths=1.0)
            a.plot(*np.array(arm["representative_theta"])[[i, j]], "o", color=COLOR[name], ms=5)
            m = np.array(list(r["members_theta"][name].values()))
            a.plot(m[:, i], m[:, j], ".", color=COLOR[name], ms=6, alpha=0.8)
            a.plot([], [], color=COLOR[name], label=f"{LABEL[name]}: bootstrap; dots: members")
        ellipse(a, est, cov_tot, i, j, "0.35", (0, (2, 2)), (0, (5, 2)), lw=1.6)
        a.plot([], [], color="0.35", ls=(0, (5, 2)), lw=1.6,
               label="v2_fresh_rop with se_total (households + networks)")
        a.set(xlabel=hr.LABEL[hr.NAMES[i]], ylabel=hr.LABEL[hr.NAMES[j]], xlim=lim[i], ylim=lim[j])
        a.grid(ls=":", lw=0.5)
    ax[0, 0].legend(fontsize=7, loc="upper right")
    ax[0, 0].set_title("68% (solid) / 95% (dashed)", fontsize=10)
    a = ax[1, 1]
    se = r["laibson"]["se"]
    bars = [("Laibson et al., reported", se["reported"][:3], "0.3"),
            ("Laibson et al., sampling + simulation", se["simulation"][:3], "0.5"),
            ("Laibson et al., sampling only", se["sampling only"][:3], "0.7"),
            ("ours: PSID couples only", r["boot_split"]["psid_only"][:3], "#e8cf66"),
            ("ours: bootstrap (PSID couples + simulated)", r["se_boot"][:3], COLOR[REFERENCE]),
            ("ours: se_total (households + networks)", r["se_total"][:3], "#7a5c00"),
            ("networks: sd_A (three ensembles)", r["sd_A"][:3], "#1f5fa8"),
            ("networks: sd_B (members / √5)", r["sd_B"][:3], "#c0392b")]
    xs = np.arange(3)
    width = 0.8 / len(bars)
    for g, (lab, v, color) in enumerate(bars):
        a.bar(xs - 0.4 + (g + 0.5) * width, np.array(v) / np.array(se["reported"][:3]), width,
              color=color, label=lab)
    a.axhline(1, color="k", lw=0.6)
    a.set_yscale("log")
    a.set_xticks(xs, [hr.LABEL[n] for n in hr.NAMES[:3]])
    a.set(ylabel="standard error ÷ Laibson et al.'s reported", ylim=(0.01, 20))
    a.legend(fontsize=7, loc="upper center", ncol=2)
    a.grid(ls=":", lw=0.5, axis="y")
    def ratios(part):
        return ", ".join(f"{hr.LABEL[n]} {x:.2f}" for n, x in
                         zip(hr.NAMES[:3], r["matched"][part]["their_se_over_ours"], strict=True))

    a.set_title("their sampling + simulation se ÷ ours (74.8): with training runs "
                f"{ratios('psid + simulation + training')}\nwithout (our bootstrap) "
                f"{ratios('psid + simulation')}", fontsize=9)
    fig.suptitle("RESULTS 74: PSID couples' representative θ under three runs of the reference "
                 "recipe (seven biennial waves),\nwith the spread between training runs added to "
                 "the bootstrap se, against Laibson et al.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=130)
    plt.close(fig)
    print(f"wrote {args.fig}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "members", "measures", "figures"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--fit", type=Path, default=None,
                    help="the population fit's json (default ROOT/laibson_comparison.json)")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--fig", type=Path, default=FIG)
    ap.add_argument("--members", nargs="*", default=None,
                    help="members to score (the smoke's subset); default all")
    ap.add_argument("--n_draws", type=int, default=lc.N_DRAWS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    args.fit = args.fit or args.root / "laibson_comparison.json"
    if args.cmd == "check":
        print(json.dumps(check_configs(ensembles(args.root))))
        return
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else None
    {"members": members, "measures": measures, "figures": figures}[args.cmd](args)


if __name__ == "__main__":
    main()
