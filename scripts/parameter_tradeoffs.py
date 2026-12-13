"""RESULTS 75: β, δ and ρ trade off in the data; more data narrow a household's
posterior across that trade-off much more than along it.

The user (2026-12-12), on figure 184's household: "the linear relation appeared
on 20 annual waves" limits estimation, and each relation has an economic
reading. Different (β, δ, ρ) produce nearly the same saving and borrowing, so
a posterior concentrates near a line: the data pin down a combination better
than each parameter. The prior draws β, δ and ρ independently, so this is a
property of what the data identify, not of the parameters.

Measures (no training; posteriors of the existing networks):

* one household: figure 181/183's (7 biennial waves under v2_fresh_rop, 20
  annual under RESULTS 71's a20; cached draws), and the waves experiment's
  household under all eight designs (``outputs/waves_default/one_household.npz``);
* a pool: the same 300 held-out θ draws (simulated households, one per draw,
  held-out noise seed, as figure 147's pool) under 7 biennial (w07), 20 biennial
  (w20) and 20 annual (a20) waves, each sampled by its own ensemble;
* the population: our representative θ's bootstrap (v2_fresh_rop) and Laibson
  et al.'s covariance.

Per posterior: pairwise correlations of (β, δ, ρ); partial correlations (each
pair holding the third fixed); the share of the standardised spread on the
first principal direction; and the posterior sd along the widest and the
narrowest direction in prior-sd units (a scale common to all designs).

Usage::

    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py pool      # samples
    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/parameter_tradeoffs")
FIG = Path("figures/186_parameter_tradeoffs.png")
DESIGNS = {"w07": Path("outputs/waves_default/w07"), "w20": Path("outputs/waves_default/w20"),
           "a20": Path("outputs/waves_default/a20")}
LABEL = {"w07": "7 biennial (PSID's design)", "w20": "20 biennial", "a20": "20 annual"}
COLOR = {"w07": "#1f5fa8", "w20": "#6a9a3a", "a20": "#e07b00"}
SHARDS = [Path("data/processed/couples_v2_dataset_shards"),
          Path("data/processed/couples_v2_strip_dataset_shards"),
          Path("data/processed/couples_v2_betastrip_dataset_shards")]
#: figure 181's household under 7 biennial waves, figure 183's under 20 annual
ONE = {"w07": Path("figures/147_simulated_household_lr_plateau_v2_fresh_rop.npz"),
       "a20": Path("outputs/advisor/annual20_household.npz")}
SECOND = Path("outputs/waves_default/one_household.npz")
SPREAD = Path("outputs/lr_plateau/laibson_comparison.json")
REFERENCE = "v2_fresh_rop"
POOL, POOL_SEED, N_RAW = 300, 75, 4000
PAIRS = {"beta-delta": (0, 1), "beta-rho": (0, 2), "delta-rho": (1, 2)}
#: the prior box of every design here (RESULTS 63): beta, delta, rho
BOX_LO, BOX_HI = np.array([0.10, 0.85, 0.50]), np.array([1.00, 1.00, 5.00])
PRIOR_SD = (BOX_HI - BOX_LO) / np.sqrt(12)


# ------------------------------------------------------------------ helpers

def weighted_cov(draws, log_w=None) -> np.ndarray:
    """Covariance of (beta, delta, rho) draws, importance-weighted."""
    d = np.asarray(draws, float)[:, :3]
    w = np.ones(len(d)) if log_w is None else np.exp(np.asarray(log_w) - np.max(log_w))
    w = w / w.sum()
    x = d - w @ d
    return (w[:, None] * x).T @ x


def shape(cov, prior_sd=PRIOR_SD) -> dict:
    """A posterior's trade-offs: correlations, partial correlations, the share
    of the standardised spread on the first principal direction (and that
    direction), and the sd along the widest and narrowest directions in
    prior-sd units."""
    cov = np.asarray(cov, float)
    sd = np.sqrt(np.diag(cov))
    r = cov / np.outer(sd, sd)
    p = np.linalg.inv(r)
    pc = -p / np.sqrt(np.outer(np.diag(p), np.diag(p)))
    ev, vec = np.linalg.eigh(r)
    first = vec[:, -1] * np.sign(vec[0, -1])
    ps = np.asarray(prior_sd, float)
    ev_p = np.linalg.eigvalsh(cov / np.outer(ps, ps))
    return {"corr": {k: float(r[i, j]) for k, (i, j) in PAIRS.items()},
            "partial": {k: float(pc[i, j]) for k, (i, j) in PAIRS.items()},
            "first_share": float(ev[-1] / ev.sum()),
            "first_direction": first.tolist(),
            "sd": sd.tolist(),
            "sd_widest_prior_units": float(np.sqrt(max(ev_p[-1], 0))),
            "sd_narrowest_prior_units": float(np.sqrt(max(ev_p[0], 0)))}


def interval_width(draws, log_w=None, n=20000) -> np.ndarray:
    """90% interval widths of beta, delta, rho (resampled as figure 184 does)."""
    from hh_npe.evaluation.weighted import resample
    d = (resample(draws, log_w, n, seed=0) if log_w is not None else np.asarray(draws))[:, :3]
    lo, hi = np.percentile(d, [5, 95], axis=0)
    return hi - lo


def common_draws(pids: dict, rows: dict, n: int, seed: int) -> dict:
    """The same ``n`` theta draws in every design: each design's row for each
    draw id present in all (rows from ``one_per_draw``), sampled once."""
    by = {a: dict(zip(np.asarray(pids[a])[rows[a]].tolist(), rows[a].tolist(), strict=True))
          for a in rows}
    common = sorted(set.intersection(*(set(b) for b in by.values())))
    pick = np.sort(np.random.default_rng(seed).choice(common, min(n, len(common)),
                                                      replace=False))
    return {a: np.array([by[a][int(i)] for i in pick]) for a in rows} | {"draws": pick}


def summary(values) -> dict:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    q = np.percentile(v, [25, 50, 75])
    return {"p25": float(q[0]), "median": float(q[1]), "p75": float(q[2]), "n": int(len(v))}


# --------------------------------------------------------------------- pool

def pool(args) -> None:
    """Each design's posterior for the same held-out theta draws (CPU or GPU)."""
    import torch

    from scripts import optionA as oa
    from scripts import waves_experiment as we
    from scripts.plot_optionA2_households import weighted_draws
    from scripts.sbc_optionA2 import Members

    theta_all, _c, _t, held_f, _p, sh_cfg = oa.load_shards(list(args.shards))
    runs = {a: Members(we.members_of(DESIGNS[a]), args.device) for a in args.designs}
    specs, win = {}, {}
    th, x_raw, pid, rows = {}, {}, {}, {}
    for a, m in runs.items():
        specs[a] = oa.spec_of(m.cfg)
        if oa.box_of(sh_cfg) != specs[a].box:
            raise SystemExit(f"{a}: the shards' box is not the ensemble's")
        if not (np.allclose(specs[a].box.low[:3], BOX_LO) and np.allclose(specs[a].box.high[:3],
                                                                            BOX_HI)):
            raise SystemExit(f"{a}: box {specs[a].box} is not RESULTS 63's")
        win[a] = m.window
        th[a], x_raw[a], pid[a] = oa.windows_raw(held_f, theta_all, seed=oa.HELD_SEED,
                                                 noise=specs[a].obs_noise,
                                                 mask=specs[a].mask_patterns(), window=win[a])
        rows[a] = oa.one_per_draw(pid[a], seed=0)
    pick = common_draws({a: pid[a].numpy() for a in runs}, rows, args.n, POOL_SEED)
    args.root.mkdir(parents=True, exist_ok=True)
    for a, m in runs.items():
        r = pick[a]
        if not np.allclose(th[a][r].numpy(), np.asarray(theta_all)[pick["draws"]], atol=1e-6):
            raise SystemExit(f"{a}: the pooled rows are not the common draws")
        x, _f = oa.transform(x_raw[a][r], masked=specs[a].masked)
        inv, lw = oa._weighting(m.proposal, specs[a])
        fb = specs[a].flow_box()
        torch.manual_seed(0)
        cov, mean, ess = np.empty((len(r), 3, 3)), np.empty((len(r), 3)), np.empty(len(r))
        for i in range(len(r)):
            d, w = weighted_draws(m.nets, x[i:i + 1], args.n_raw, fb, inv, lw)
            cov[i] = weighted_cov(d, w)
            ww = np.exp(w - w.max())
            mean[i] = (ww / ww.sum()) @ d[:, :3]
            ess[i] = ww.sum() ** 2 / (ww ** 2).sum()
            if (i + 1) % 50 == 0:
                print(f"{a}: {i + 1}/{len(r)}", flush=True)
        out = args.root / f"pool_{a}.npz"
        np.savez(out, truth=th[a][r].numpy(), draw=pick["draws"], cov=cov, mean=mean, ess=ess,
                 window=json.dumps(win[a]), n_raw=args.n_raw)
        print(f"wrote {out} ({len(r)} households, window {win[a]})", flush=True)


# ----------------------------------------------------------------- measures

def measures(args) -> None:
    res = {"pairs": list(PAIRS), "prior_sd": PRIOR_SD.tolist()}
    one = {a: dict(np.load(f)) for a, f in ONE.items()}
    if not np.allclose(one["w07"]["truth"], one["a20"]["truth"]):
        raise SystemExit("figure 181's and 183's households differ")
    res["one_household"] = {
        "truth": one["w07"]["truth"][:3].tolist(),
        **{a: shape(weighted_cov(z["draws"], z["log_w"])) for a, z in one.items()},
        "interval_narrowing_w07_to_a20": (
            1 - interval_width(one["a20"]["draws"], one["a20"]["log_w"])
            / interval_width(one["w07"]["draws"], one["w07"]["log_w"])).tolist()}
    s = dict(np.load(SECOND))
    res["second_household"] = {"truth": s["truth"][:3].tolist(),
                               **{k.removeprefix("draws_"): shape(weighted_cov(v))
                                  for k, v in s.items() if k.startswith("draws_")}}
    pools = {a: dict(np.load(args.root / f"pool_{a}.npz")) for a in DESIGNS
             if (args.root / f"pool_{a}.npz").exists()}
    draws = {a: p["draw"].tolist() for a, p in pools.items()}
    if len({tuple(v) for v in draws.values()}) > 1:
        raise SystemExit("the pools are not the same theta draws")
    res["pool"] = {}
    for a, p in pools.items():
        sh = [shape(c) for c in p["cov"]]
        t = p["truth"][:, :3]
        span = BOX_HI - BOX_LO
        interior = ((t > BOX_LO + 0.1 * span) & (t < BOX_HI - 0.1 * span)).all(1)

        def agg(idx, sh=sh):
            pick = [sh[i] for i in np.flatnonzero(idx)]
            return {"corr": {k: summary([q["corr"][k] for q in pick]) for k in PAIRS},
                    "partial": {k: summary([q["partial"][k] for q in pick]) for k in PAIRS},
                    "first_share": summary([q["first_share"] for q in pick]),
                    "share_first_above_0.8": float(np.mean([q["first_share"] > 0.8
                                                            for q in pick])),
                    "sd_widest_prior_units": summary([q["sd_widest_prior_units"]
                                                      for q in pick]),
                    "sd_narrowest_prior_units": summary([q["sd_narrowest_prior_units"]
                                                         for q in pick]),
                    "sd": {n: summary([q["sd"][j] for q in pick])
                           for j, n in enumerate(("beta", "delta", "rho"))}}

        res["pool"][a] = {"n": len(sh), "window": json.loads(str(p["window"])),
                          "median_ess": float(np.median(p["ess"])),
                          "all": agg(np.ones(len(sh), bool)), "interior": agg(interior),
                          "n_interior": int(interior.sum())}
    if "w07" in pools:
        base = pools["w07"]["cov"]
        res["pool_vs_w07"] = {}
        for a, p in pools.items():
            if a == "w07":
                continue
            wid = [shape(c)["sd_widest_prior_units"] / shape(b)["sd_widest_prior_units"]
                   for c, b in zip(p["cov"], base, strict=True)]
            nar = [shape(c)["sd_narrowest_prior_units"] / shape(b)["sd_narrowest_prior_units"]
                   for c, b in zip(p["cov"], base, strict=True)]
            sdr = np.sqrt(np.diagonal(p["cov"], axis1=1, axis2=2)
                          / np.diagonal(base, axis1=1, axis2=2))
            res["pool_vs_w07"][a] = {
                "sd_widest_ratio": summary(wid), "sd_narrowest_ratio": summary(nar),
                "sd_ratio": {n: summary(sdr[:, j]) for j, n in enumerate(("beta", "delta",
                                                                           "rho"))}}
    fit = json.loads(args.spread.read_text())
    boot = np.array(fit["arms"][REFERENCE]["boot"])[:, :3]
    res["population"] = {"ours_bootstrap": shape(np.cov(boot.T)),
                         **{f"laibson_{k.replace(' ', '_')}":
                            shape(np.array(fit["laibson_cov"][k]))
                            for k in ("sampling only", "reported")}}
    out = args.root / "tradeoffs.json"
    out.write_text(json.dumps(res, indent=2))
    report(res)
    print(f"\nwrote {out}")


def report(r: dict) -> None:
    def c(sh):
        return ("corr " + "  ".join(f"{k} {sh['corr'][k]:+.2f}" for k in PAIRS)
                + " | partial " + "  ".join(f"{k} {sh['partial'][k]:+.2f}" for k in PAIRS)
                + f" | first share {sh['first_share']:.2f}")

    o = r["one_household"]
    print(f"figure 181/183's household, truth {np.round(o['truth'], 3).tolist()}")
    for a in ONE:
        print(f"  {a}: {c(o[a])}")
    print(f"  90% interval narrowing w07 -> a20: {np.round(o['interval_narrowing_w07_to_a20'], 3)}")
    s = r["second_household"]
    print(f"waves experiment's household, truth {np.round(s['truth'], 3).tolist()}")
    for k, v in s.items():
        if k != "truth":
            print(f"  {k}: {c(v)}")
    for a, p in r["pool"].items():
        al = p["all"]
        print(f"pool {a} ({p['n']} households, {p['n_interior']} interior; median ESS "
              f"{p['median_ess']:.0f})")
        for k in PAIRS:
            q, pp = al["corr"][k], al["partial"][k]
            print(f"  {k}: corr median {q['median']:+.2f} [{q['p25']:+.2f}, {q['p75']:+.2f}]"
                  f"; partial {pp['median']:+.2f} [{pp['p25']:+.2f}, {pp['p75']:+.2f}]"
                  f"; interior corr {p['interior']['corr'][k]['median']:+.2f}")
        f1 = al["first_share"]
        print(f"  first share median {f1['median']:.2f} [{f1['p25']:.2f}, {f1['p75']:.2f}]; "
              f"above 0.8: {al['share_first_above_0.8']:.2f}; widest sd "
              f"{al['sd_widest_prior_units']['median']:.3f}, narrowest "
              f"{al['sd_narrowest_prior_units']['median']:.3f} (prior-sd units)")
    for a, v in r.get("pool_vs_w07", {}).items():
        print(f"{a} / w07, per household (median): widest sd {v['sd_widest_ratio']['median']:.2f}"
              f", narrowest {v['sd_narrowest_ratio']['median']:.2f}; sd beta "
              f"{v['sd_ratio']['beta']['median']:.2f}, delta {v['sd_ratio']['delta']['median']:.2f}"
              f", rho {v['sd_ratio']['rho']['median']:.2f}")
    for k, v in r["population"].items():
        print(f"population, {k}: {c(v)}")


# ----------------------------------------------------------------- figures

def figures(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = json.loads((args.root / "tradeoffs.json").read_text())
    pools = {a: dict(np.load(args.root / f"pool_{a}.npz")) for a in r["pool"]}
    sh = {a: [shape(c) for c in p["cov"]] for a, p in pools.items()}
    names = {"beta-delta": "β–δ", "beta-rho": "β–ρ", "delta-rho": "δ–ρ"}
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))
    width = 0.8 / len(sh)
    for col, key in ((0, "corr"), (1, "partial")):
        a_ = ax[0, col]
        for g, (a, s) in enumerate(sh.items()):
            data = [[q[key][k] for q in s] for k in PAIRS]
            pos = np.arange(3) - 0.4 + (g + 0.5) * width
            b = a_.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True,
                           showfliers=False, medianprops={"color": "k"})
            for patch in b["boxes"]:
                patch.set(facecolor=COLOR[a], alpha=0.55)
            a_.plot([], [], color=COLOR[a], lw=6, alpha=0.55, label=LABEL[a])
        a_.axhline(0, color="k", lw=0.6)
        a_.set_xticks(range(3), [names[k] for k in PAIRS])
        a_.set(ylim=(-1.05, 1.05), ylabel="correlation" if key == "corr"
               else "partial correlation (third held fixed)")
        a_.set_title("A. Each household's posterior correlation" if key == "corr"
                     else "B. The same, holding the third parameter fixed", fontsize=11)
        a_.grid(ls=":", lw=0.5, axis="y")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(sh), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.935), frameon=False)
    a_ = ax[1, 0]
    a_.boxplot([[q["first_share"] for q in s] for s in sh.values()], patch_artist=True,
               showfliers=False, medianprops={"color": "k"},
               boxprops={"facecolor": "0.85"})
    a_.set_xticks(range(1, len(sh) + 1), [LABEL[a] for a in sh])
    a_.axhline(1 / 3, color="k", lw=0.6, ls=":")
    a_.text(0.55, 1 / 3 + 0.01, "no trade-off (1/3)", fontsize=8)
    a_.set(ylim=(0.25, 1.0), ylabel="share of the standardised spread on one direction")
    a_.set_title("C. How close each posterior is to a single line", fontsize=11)
    a_.grid(ls=":", lw=0.5, axis="y")
    a_ = ax[1, 1]
    for g, (a, s) in enumerate(sh.items()):
        for k, (key, mk) in enumerate((("sd_widest_prior_units", "o"),
                                       ("sd_narrowest_prior_units", "s"))):
            v = np.array([q[key] for q in s])
            q25, q50, q75 = np.percentile(v, [25, 50, 75])
            x = g + (k - 0.5) * 0.25
            a_.errorbar(x, q50, yerr=[[q50 - q25], [q75 - q50]], fmt=mk, color=COLOR[a],
                        ms=7, capsize=3)
    a_.plot([], [], "ko", label="widest direction (along the line)")
    a_.plot([], [], "ks", label="narrowest direction (across it)")
    a_.set_yscale("log")
    a_.set_xticks(range(len(sh)), [LABEL[a] for a in sh])
    a_.set(ylabel="posterior sd, prior-sd units (median, IQR)")
    a_.set_title("D. More data narrow across the line far more than along it", fontsize=11)
    a_.legend(fontsize=8.5)
    a_.grid(ls=":", lw=0.5, axis="y")
    n = next(iter(r["pool"].values()))["n"]
    fig.suptitle(f"RESULTS 75: β, δ and ρ trade off. The same {n} held-out simulated households "
                 "under three designs; each posterior's\nshape (importance-weighted draws of each "
                 "design's 5-network ensemble, trained with the default recipe)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=130)
    plt.close(fig)
    print(f"wrote {args.fig}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pool", "measures", "figures"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--fig", type=Path, default=FIG)
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    ap.add_argument("--shards", type=Path, nargs="+", default=SHARDS)
    ap.add_argument("--spread", type=Path, default=SPREAD)
    ap.add_argument("--n", type=int, default=POOL)
    ap.add_argument("--n_raw", type=int, default=N_RAW)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "pool" and args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    {"pool": pool, "measures": measures, "figures": figures}[args.cmd](args)


if __name__ == "__main__":
    main()
