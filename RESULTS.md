# Phase 4 — PSID empirical results

**Status:** the reference configuration is **v2** (§55–56), adopted 2026-10-24
(user). It is option A2n's model and training (§43.7–43.9) on data regenerated
with the simulation audit's fixes (§54). A2n (§43.8) is its record on the v1
data. The §29 headline that stood here until then is kept at the end of §1.
Since 2026-11-05 (user) §1 is v2 on the prior box extended to β 0.10 (§63).
Since 2026-11-14 (user) §1 is v2_fresh_rop (§69–70): the same model, data,
noise model and box, on w07's window, trained with a new noise draw every
epoch and the plateau schedule. Since 2026-11-14 (user) that recipe, with
patience 20, is the default for new runs (`optionA.py train --recipe
plateau_fresh`, §71.0), and R_γ is treated as a nuisance parameter.
**Last updated:** 2026-12-12 (§75, the user's request: β, δ and ρ trade off in what the data identify; across 300 held-out simulated households, holding the third fixed every pair moves against the other (median partial correlations −0.83 to −0.95 at 20 annual waves), and from 7 biennial to 20 annual waves a household's posterior narrows 61% across the trade-off but only 17% along it; figure 186; Laibson et al. already call β and δ partial substitutes (§6.1) and their Table E1 shows β falling as ρ is fixed higher, so §75 adds the per-household measure, β–ρ as the strongest trade-off and the limited narrowing; the economic reading corrected to their mechanism; §74.8, the user's decisions: the spread between training runs is shown as its own part and as the three runs' range (β 0.403–0.446), and each part of our se is set against its match in Laibson et al.'s. Their simulation se matches the fit's simulated households, which our bootstrap already resamples, not our training runs; that was corrected the same day. Counting all the chance in both estimates, ours is 1.5–1.8 times smaller; part for part before our training runs, which their method does not have, 2.0–2.4; the rule's 1.4–1.7 is kept beside it; no estimate changes; §1, ADVISOR_SUMMARY, CONCLUSION_DIRECTION and figures 179 and 185 restated); 2026-12-05 (§74's results: three runs of the reference recipe put couples' representative β at 0.428, 0.403 and 0.446 (sd 0.022), and 15 networks one at a time spread it with an sd of 0.038 (0.017 over five); counted by the rule set before the run, our se is β 0.035, δ 0.0012, ρ 0.144, 1.3–1.55 times the bootstrap's, and still 1.4–1.7 times smaller than Laibson et al.'s sampling-only se (1.9–2.2 from households alone); §1, ADVISOR_SUMMARY, CONCLUSION_DIRECTION and figure 179 restated; §74 set up: PSID couples' representative θ under two near-reruns of v2_fresh_rop's recipe (§72's and §73's w07) and member by member, to add the spread between training runs to the bootstrap se and restate the comparison with Laibson et al., the user's request; the user's decision: from now on a gain between ensembles counts only when the member check agrees with the paired interval; applied to earlier calls, §69.5's v2_k8_rop no longer counts, and v2_fresh_rop ties two later runs of nearly its recipe on w07 (73.8); 2026-11-23, §73's results: a stop after 60 passes instead of 20 at floor 1e-7 buys nothing; in 16 of 20 members a stop after 20 would have kept the same weights, and the other four gained at most 0.0003 in validation loss; by the 95% rule w07 gains (+0.024) and a20 loses (−0.030), but both are the spread between training runs, which the paired household interval leaves out, so differences under about 0.03 between ensembles need the member check beside it; all four calibrated; information, pairs ordered and the population se within 3.2%; in about the same years annual waves still carry 1.92–1.99 times biennial's information on β, an upper bound; the default recipe stays (floor 1e-5, patience 20); 2026-11-21, §73 set up: a stop after 60 passes instead of 20 at floor 1e-7, on §72's four models, against §72's networks and §71's default, the user's request; §72's results: a learning-rate floor of 1e-7 instead of 1e-5 adds nothing in any of the four arms (held-out log q −0.024 to −0.001, every interval spans 0; information, pairs ordered and the population se within 2.3%), though where 1e-5 bound the networks trained on below it, gaining no more than §71's did at 1e-5; all four calibrated; in about the same years annual waves still carry 1.94–1.98 times biennial's information on β (1.95–1.99 at 1e-5), an upper bound; the default recipe keeps its floor of 1e-5; 2026-11-18, §72 launched: a learning-rate floor of 1e-7 instead of 1e-5 on four models, the two same-years pairs w07/a14 and w10/a20, against §71's networks, and annual against biennial in the same years only, the user's request; §71's results: under the default recipe every arm, biennial 7–20 and annual 7–20 waves, is calibrated for β, δ and ρ; the recipe beats §64/65's at all six lengths (+0.18 to +0.40 held-out log q, more for longer windows); one household's information grows 2.2–2.4 times from 7 to 20 biennial waves; at the same number of waves annual and biennial tell one household about as much (seven annual waves ≈ PSID's seven biennial), in about the same years annual carries about twice the information on β (an upper bound), and for the population's β and δ biennial's longer span wins; the learning-rate floor binds for the long and annual windows; 2026-11-15, §71 launched: the waves experiment rerun under the default recipe, biennial 10, 14 and 20 waves and annual 7, 10, 14 and 20, five members each, w07 being v2_fresh_rop; the user's decisions of 2026-11-14 recorded there: the default recipe for new runs is `train --recipe plateau_fresh`, and R_γ is a nuisance parameter whose SBC rank-test failure is accepted, so gates now cover β, δ and ρ; 2026-11-14 (§70: v2_fresh_rop becomes §1's reference, the user's decision; PSID couples move by about a quarter of a posterior sd, couples' representative β is 0.428 (se 0.027); under it R_γ's SBC rank test fails, as for every noisy network on w07's window, and all 889's spread in δ and ρ just exceeds the second null; v2_b010's values are kept beside the new ones; 2026-11-12, §69's results: reduce-on-plateau raises held-out log q by 0.03–0.05 for three of the four arms (not fresh draws under the methodology file's noise); the harder stop bought nothing, since a stop after 20 passes would have kept the same weights in every member; under the schedule v2's networks lose more on the file's noise; both v2-noise schedule arms put couples' representative β at 0.428, so §1's ensemble caveat now cites five ensembles; 2026-11-11, §69 launched: reduce-on-plateau and a harder early stop (patience 60 passes, cap 600) for 8 fixed copies and fresh noise under v2's and the methodology file's noise, four arms of five members against RESULTS 67/68's; 2026-11-10, §68's results: a new noise draw on the training windows every epoch does not beat 8 fixed copies under v2's noise (+0.014 log q, interval spans 0) and gains +0.027 under the methodology file's noise, where the copies gained nothing; nothing downstream moves; a third v2-noise ensemble puts couples' representative β at 0.444, beside v2_k8's 0.453, so §1's ensemble caveat now cites three ensembles; 2026-11-09, §67's results: 8 fixed noisy copies of every clean training window raise held-out log q by 0.115 under v2's noise and nothing under the noise model of "psid noise methodology.md"; that model puts couples' representative β at 0.15–0.18, with the PSID-level arms; two ensembles of the same design differ by about two bootstrap se in the representative θ, a caveat in §1; per-epoch training CSVs under training_metrics/; 2026-11-08, §66: noise-free arms' results; measured exactly, seven waves tell as much as 20 noisy ones; part of §65's annual advantage was the noise; on PSID the noise-free network reads consumption noise as ρ near the floor and no noise-free population fits; 2026-11-07, §65: annual waves, 14 and 20 one-year waves against the biennial arms; in about the same years they carry 1.9 times the information on one household's β, an upper bound; for the population at the same number of waves the longer biennial span wins for β and δ; §64.12: β below 0.3 is resolved like the rest of the box at seven waves and gains less with more waves, correcting §63.4 and §64.6; 2026-11-06, §64: the waves experiment's results, 7 to 20 waves on simulated households; earlier, 2026-11-05: §1 switched to v2 on the wider box, the β floor stays at 0.10, §63.10).

Per-household posteriors over (β, δ, ρ, R_gamma) for 889 PSID households,
409 of them couples, observed in seven biennial waves, 2011–2023, against
Laibson, Lee, Maxted, Repetto & Tobacman's single population MSM estimate.

---

## 1. Headline

**Reference: v2_fresh_rop** (§69–70; `outputs/lr_plateau/v2_fresh_rop/`, `scripts/run_lr_plateau.sh`).
- It is v2 on the box extended to β 0.10 (§63), on w07's window (§64), trained with a new noise draw every epoch (§68) and the plateau schedule (§69).
- The user decided on 2026-11-14: "make v2_fresh_rop as a reference. I think it's the best." Of the ten 7-wave ensembles of §67–69 it has the highest held-out log q under v2's noise (3.828, §69.5).
- **v2_b010** (§63; `outputs/optionA2v2_b010/`, `scripts/run_beta_strip.sh`) was §1's reference from 2026-11-05 to 2026-11-14. Its values are kept beside the new ones below, and §70 sets the two side by side.
- **The β floor stays at 0.10** (user, 2026-11-05: "keep the floor at 0.10"), although the typical-noise arm's population interval reaches it (§63.10).
- The old box's tables are in §56.

The model and training:
- the two-asset model with card-access types; the network never sees the type and marginalises over it (§26, §35);
- initial states from a seed pool of PSID couples (§43.1);
- the prior box β 0.10–1, with a strip of draws below 0.3 (§63.0);
- R_gamma estimated as a fourth parameter (§32), over 1.021–1.075, with a strip of draws below 1.025 (§43.5);
- logit β and R_gamma targets, and log(1 − δ) (§29, §39, §43.5);
- anchor + level inputs (§28–29);
- seven biennial waves, starting at ages 24–51 (w07's window, §64; v2_b010's started at 24–45);
- observation noise per feature, calibrated from PSID couples (§43.9) and recalibrated on v2: consumption 0–0.15, liquid 0–0.10, illiquid 0.175–0.47, income 0;
- a new noise draw on the training windows every epoch (§68);
- the learning rate halved at the 5th pass without a gain in validation loss (floor 1e-5), a stop after 60 passes without one, and a cap of 600 (§69);
- a 5-member ensemble.

The data carry the audit's fixes (§55.1):
- Laibson et al.'s income rounding (H7);
- their payoff at zero and at impossible choices, and their tie order;
- PSID's flow timing (H1);
- R_gamma independent of the other parameters (H8).

**PSID couples (409),** uncorrected arm (`compare_regen_v2.py --labels v2_b010 v2_fresh_rop`, `outputs/lr_plateau/v2_fresh_rop/comparison.json`):

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| median of means | 0.4727 | 0.9889 | 2.6881 | 1.0574 |
| mean of means | 0.4912 | 0.9794 | 2.6230 | 1.0552 |
| sd across households | 0.1812 | 0.0229 | 0.6824 | 0.0126 |
| median posterior sd | 0.1780 | 0.0105 | 0.9431 | 0.0095 |
| Laibson et al. MSM | 0.5305 | 0.9891 | 1.9355 | 1.05, calibrated |
| their std error | 0.1140 | 0.0051 | 0.4350 | |
| share whose 90% interval covers their value | 0.856 | 0.714 | 0.907 | 0.687 |
| v2_b010 (§63), median of means | 0.4801 | 0.9867 | 2.5387 | 1.0571 |

**All 889:**

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| median of means | 0.5987 | 0.9878 | 2.4395 | 1.0543 |
| mean of means | 0.5854 | 0.9780 | 2.4636 | 1.0529 |
| sd across households | 0.1927 | 0.0232 | 0.7594 | 0.0120 |
| median posterior sd | 0.1854 | 0.0124 | 0.9545 | 0.0110 |
| share whose 90% interval covers Laibson et al.'s value | 0.862 | 0.756 | 0.921 | 0.774 |
| v2_b010 (§63), median of means | 0.6010 | 0.9856 | 2.4349 | 1.0563 |

- **Against v2_b010,** couples' medians barely move: β 0.007 lower, ρ 0.15 higher (a sixth of a posterior sd; w07's window gave the same shift, §64.7). Couple by couple the two networks' means correlate 0.94 (β), 0.94 (δ), 0.91 (ρ) and 0.95 (R_gamma), and move by a median of a fifth to a quarter of a posterior sd (§70.2).
- **δ's and R_gamma's posteriors are 6–8% narrower** for couples, so fewer intervals cover Laibson et al.'s δ and R_gamma = 1.05 (0.71 and 0.69, against 0.76 and 0.75).
- Against the old box (§56), v2_b010 had lowered couples' β by a median of 0.079, most for couples near the old floor (§63.5).

**Calibrated on simulated households:** held-out 90% coverage 0.898–0.905 and SBC 0.882–0.901, per parameter (§69.3; v2_b010 0.903–0.913 and 0.889–0.908, §63.3).
- **R_gamma's SBC rank test fails** (KS p 0.004, against v2_b010's 0.14), on the same 82 values of R_gamma on which all ten noisy networks on w07's window fail it; R_gamma's coverage passes (§70.3). **Accepted by the user (2026-11-14, §71.0):** "fails on R_gamma is okay because we estimate it just for the tool. that's not the target." R_gamma is a nuisance parameter, estimated so the model can fit, not a result; §66.3's open point is closed, and from §71 the calibration gate covers β, δ and ρ, with R_gamma reported.

**Reading** (location corrected 2026-10-31, §61):
- **Household by household, Laibson et al.'s estimate is not excluded.** Their β, δ and ρ are inside 86%, 71% and 91% of couples' 90% intervals; R_gamma = 1.05 is inside 69%.
- **The medians above are not population values and cannot be set against their point.**
  - Posterior means are pulled toward the prior box's centre and carry other biases.
  - Simulated households that truly have their θ come out at β 0.553, δ 0.978, ρ 2.86 and R_gamma 1.058 (§70.5; v2_b010 0.558, 0.977, 2.85 and 1.058, §63.6; old box β 0.591, §61.3).
- **The like-for-like comparison is a representative θ** (§61.4): the single θ whose simulated households the network estimates as it estimates PSID couples.

  | | β | δ | ρ | R_gamma |
  |---|---|---|---|---|
  | Laibson et al. (se: reported; sampling + simulation; sampling only) | 0.5305 (0.114; 0.054; 0.050) | 0.9891 (0.0051; 0.0022; 0.0020) | 1.94 (0.435; 0.219; 0.204) | 1.05, calibrated |
  | **PSID couples, v2_fresh_rop (bootstrap se: PSID couples and our 4,096 simulated households; §69.8, §70.5)** | **0.428** (0.027) | **0.9926** (0.0009) | **1.75** (0.093) | **1.046** (0.0015) |
  | the same, se from PSID couples alone (§74.8) | (0.025) | (0.00087) | (0.088) | (0.0014) |
  | the same, three training runs of the recipe: range (sd; §74) | 0.403–0.446 (0.022) | 0.9919–0.9934 (0.00075) | 1.65–1.87 (0.11) | 1.045–1.046 (0.0008) |
  | **the same, se adding the training runs (§74)** | (0.035) | (0.0012) | (0.144) | (0.0017) |
  | PSID couples, v2_b010 (§63.10; §1's reference until 2026-11-14) | 0.437 (0.027) | 0.9928 (0.0009) | 1.58 (0.085) | 1.042 (0.0014) |
  | PSID couples, the methodology file's noise, v2_fresh_rop's training (file_fresh_rop, §69.8) | 0.191 (0.036; 1.1% of the bootstrap past the floor) | 0.9984 (0.0007) | 2.34 (0.34) | 1.050 (0.0036) |
  | PSID couples, typical noise, v2_b010's design (§63.10) | 0.132 (0.019; 7% of the bootstrap below the floor of 0.10) | 0.9991 (0.0003) | 1.95 (0.34) | 1.038 (0.0017) |
  | PSID couples, gross noise, v2_b010's design (§63.10) | 0.157 (0.011) | 0.9986 (0.0002) | 1.11 (0.079) | 1.036 (0.0009) |
  | PSID couples, v2, old box (superseded) | 0.531 (0.022) | 0.9901 (0.0009) | 1.44 (0.098) | 1.043 (0.0016) |

  - **Under v2_fresh_rop, couples' representative β is 0.102 below theirs,** δ 0.0035 above and ρ 0.18 below.
    - Each is within their reported error (|z| ≤ 0.87).
    - The fit misses PSID by at most 0.15 standard errors.
    - **Counting all the chance in both estimates, our standard errors are 1.5–1.8 times smaller than theirs** (β 0.035, δ 0.0012, ρ 0.144; §74, §74.8, the user's decisions, 2026-12-12). That is our bootstrap plus the training runs against their sampling and simulation se. Neither side counts the first stage, which our errors hold fixed. β is 1.6 combined se below theirs, δ 1.4 above and ρ 0.7 below.
    - **Part for part, before our training runs, ours are 2.0–2.4 times smaller** (§74.8).
      - Both estimators count the chance from a finite simulation: theirs from 10,000 simulated households, by formula; ours from the fit's 4,096, which our bootstrap resamples with PSID couples.
      - PSID couples alone against their sampling-only se: 2.0–2.4 times smaller, 1.8, 1.6 and 0.8 combined se away.
      - Our bootstrap against their sampling and simulation se: 2.0–2.3 times smaller (§70.5, with the Jacobian at the estimate). v2_b010's bootstrap was 1.9–2.4 times smaller than their sampling-only se, 1.6–1.7 combined se away (§63.10).
      - Our training runs have no counterpart: their method trains no network.
    - **By the rule set before §74** (se_total against their sampling-only se, a mismatched and stricter pairing): 1.4–1.7 times smaller (§74.5). Against their reported se, which adds the first stage: 3.0–4.3 times.
    - **The spread between training runs, as a range:** three runs of the recipe give β 0.403–0.446, δ 0.9919–0.9934 and ρ 1.65–1.87 (§74.8).
      - Each run's bootstrap se is 1.8–2.4 times smaller than their sampling and simulation se.
      - Each run on its own puts β 1.4–2.1 combined se below theirs (§72's run beyond 2), δ 1.2–1.8 above and ρ 0.3–1.2 below.
      - A range of three runs is not a bound: a fourth would fall outside it half the time.
  - *Withdrawn (§63.6):* "under v2, couples' representative β and δ are theirs, to within 0.001". The old box's floor at 0.3 had held up the estimates of couples near it.
  - **ρ is lower than theirs under v2's noise** (1.75; v2_b010 1.58) and gross (1.11), theirs under typical (1.95), and theirs or higher under the methodology file's noise (1.94–2.53 across its five ensembles, 2.34 under v2_fresh_rop's training; §69.8). *Corrected 2026-11-14:* "ρ is not higher than theirs in any arm" stood here from before the methodology file's arms.
  - **R_gamma is below their calibrated 1.05 under v2's noise** (1.046) and PSID-level noise (1.036–1.038), and at it under the file's noise (1.047–1.051). *Corrected 2026-11-14:* "lower in every converged fit" predates the file's arms.
  - **The noise assumption moves β by about 0.24–0.30:** v2_fresh_rop's 0.428 against 0.191 under the file's noise with the same training, and 0.13–0.16 under PSID-level noise with v2_b010's design. That is 7–9 of v2_fresh_rop's standard errors with the training runs (9–11 of the bootstrap's): the error model, not sampling or training, is the main uncertainty.
    - Typical (0.132) and gross (0.157) converge, with the Jacobian recomputed at each point (§63.10).
    - Noise-unknown stops at 0.143, because no income noise in the box matches couples.
    - Typical's 90% interval reaches the new floor of 0.10.
    - **The noise model of "psid noise methodology.md" (§67),** written from the literature independently of our calibration, gives 0.15–0.19 at seven waves across five ensembles (§67–69; 0.191 under v2_fresh_rop's training), with typical and gross.
    - On the old box, no θ fitted under these arms: β had to fall below 0.3.
    - **With no noise at all (§66),** the 7-wave network breaks on noisy data and reads PSID couples' consumption noise as ρ near the floor (median 0.76, 69% of couples below 1, against 2.5–2.7 under every noisy arm). Simulated couples given PSID-level consumption noise come out the same, and no noise-free population in the box fits couples. The noise model is needed.
  - **The bootstrap se resamples PSID couples and the fit's simulated households, but leaves out the network's own error (§67.8, §68.8, §69.8). §74 measures that error.** It is reported as its own part, with the three runs' range. Combined with the bootstrap it gives the total se, which is set against their sampling and simulation se: all against all (§74.8).
    - Three runs of the reference recipe (v2_fresh_rop, §72's and §73's w07) give β 0.428, 0.403 and 0.446: an sd of 0.022 (δ 0.00075, ρ 0.11).
    - Their 15 networks one at a time spread with an sd of 0.038 in β; over five, 0.017. The larger measure is the training part, by the rule set before the run.
    - The reference is one of five 7-wave ensembles trained for v2's noise on the same window and draws. They give representative β 0.384 (w07), 0.453 (v2_k8), 0.444 (v2_fresh), 0.428 (v2_k8_rop) and 0.428 (v2_fresh_rop), and ρ 1.60–1.84: an sd of 0.027 in β, about one bootstrap se.
    - The four better-trained ones give 0.428–0.453, beside v2_b010's 0.437, with no trend in held-out log q. Choosing the best by held-out log q does not pick an end of that range: the second best, v2_k8_rop, also gives 0.428.
    - The noise model's 0.24–0.30 in β is still about four times the whole range.
  - **The reference is the least robust v2-noise network to the methodology file's noise:** held-out log q 1.192 there, against 1.45–1.51 for the constant-rate networks, with coverage as low as theirs (0.81–0.88; §69.7). The more closely a network fits v2's noise, the more its PSID reading depends on v2's noise model being right.
- **The old headline is reversed.** There, β was 0.852, inside the experimental meta-analyses' band [0.66, 0.94], and their estimate was the outlier (§14). On the wider box, 20% of couples' means are inside that band, and 39% of all 889's (v2_b010 22% and 40%; old box 28% and 50%).
- **β is weakly identified per couple:** the held-out share of prior variance removed is 0.53 (§69.6; v2_b010 0.52, §63.3). That is not comparable with the old box's 0.40, because β's prior is now wider.
  - On the old box, couples' β piled at the floor of 0.3 (§47.3). On the wider box, 15% of couples' means and 78% of their 5th percentiles are below 0.3 (v2_b010 14% and 75%; §70.2), but no couple's or simulated household's 95th percentile is. That is because one household's 90% interval for β is 0.5–0.6 wide anywhere in the box at seven waves, not because β below 0.3 is worse resolved: it is resolved as well as any band 0.2 wide (§64.12, correcting §63.4 and §64.6).
  - Households whose posterior mean β is below 0.3 are covered 0.893. Simulated households at true β 0.1–0.2 are covered 0.76, and their posterior means average 0.35 (§70.3; v2_b010 0.900, 0.78 and 0.35, §63.3–63.4).
- **More waves, on simulated households (§71, under the reference's training; §64 under the old one):** from 7 to 20 biennial waves inside ages 24–64, one household's data carry 2.2–2.4 times the information (§64: 2.1–2.3), and 47% of household pairs can be ordered on β instead of 29%; every arm is calibrated for β, δ and ρ. The reference's training adds 11–17% information on β at every length (§71.5).
  - β below 0.3 gains less than the rest of the box: by 20 waves its 90% interval narrows 17%, against 36% at the top, because those households spend most years at the borrowing limit (§71.6, §64.12).
  - PSID couples' population se for β would fall from 0.027 to between 0.007 and 0.022, depending on how much of it is couples differing, which more waves do not narrow (§71.8).
  - The reference is on the 7-wave arm's window (w07). That arm, trained as v2_b010 was, gave v2_b010's PSID results (§64.7).
  - **Without observation noise (§66):** seven waves would carry 2.1–2.4 times the information on β, δ and ρ, as much as 20 noisy waves. β below 0.3 stays the weakest band: its limit is behaviour, not measurement.
  - **Annual waves (§71.7; §65 under the old training):** every annual window, 7 to 20 waves, is calibrated. In about the same years, every year instead of every other carries about twice the information on one household's β (1.95–1.99; §65 1.9). That is an upper bound, because the simulated noise is fresh every wave.
    - At the same number of waves, spacing matters little for one household: seven annual waves (8 years) carry about what PSID's seven biennial waves (14 years) do (β 1.06, δ and ρ 0.96). At 14 and 20 waves annual beats biennial for β and ρ (1.08–1.16 times) and loses for R_γ (0.77–0.78). Without noise biennial wins every parameter (§66.5): that win came from separating fresh noise. In about the same years annual waves still carry 1.53 times the information on β without noise.
    - For the population at θ₀, at the same number of waves the longer biennial span gives the smaller se for β and δ (annual 1.23–1.68 times).
    - PSID couples' population β se stays at 0.022–0.023 under §64.8's case (b) at 20 waves of either spacing.
- **ρ's posteriors are wide** (median sd 0.94). It is the parameter v2 moved most: −0.17 from A2n (§56.3).
- **Between §29 and v2 the model changed in several steps:** card-access types (§36), R_gamma estimated (§32), the couples' seed pool (§43.1–43.4), observation noise (§43.7–43.8) and the audit's fixes (§56); then the β strip (§63), w07's window (§64) and the training of §68–69. Each step's effect is recorded in its own section and is not re-attributed here.

**Heterogeneity and resolution** (§60's method, `household_resolution.py --arms v2_b010 v2_fresh_rop`; corrected 2026-10-31; v2_fresh_rop's since 2026-11-14, §70.4).

The test that stood here, `Var(true θ) = Var(means) − E[posterior var]` (§11.3), is withdrawn (§60.4). Posterior means are pulled toward the prior, so it subtracts what should be added. On simulated households whose true β spans the whole prior box, it reads β −0.009: "none detectable", although the true variance is 0.041.

In its place, couples' posterior means are compared with those of simulated households. One null shares θ; the other shares one parameter and lets the other three vary over the box.

| v2_fresh_rop, PSID couples | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| sd of posterior means | 0.181 | 0.0229 | 0.683 | 0.0126 |
| simulated households sharing θ | 0.095 | 0.0160 | 0.462 | 0.0064 |
| sharing only that parameter, the other three over the box | 0.146 | 0.0216 | 0.704 | 0.0087 |
| share of couples' spread that is real, between the two nulls | 0.35–0.73 | 0.11–0.51 | none–0.54 | 0.52–0.74 |
| one couple's 90% interval ÷ the 5–95% range of couples' means | 0.97 | 0.40 | 1.38 | 0.76 |
| couple pairs ordered with posterior probability ≥ 0.9 | 0.23 | 0.21 | 0.10 | 0.33 |
| v2_b010 (§63): share real | 0.30–0.74 | none–0.47 | none–0.52 | 0.45–0.72 |
| v2_b010: interval ÷ range / pairs ordered | 1.07 / 0.21 | 0.53 / 0.18 | 1.44 / 0.08 | 0.84 / 0.27 |

- **Couples are not alike.**
  - Their means spread 1.4–2.0 times as much as those of households sharing θ, in every parameter.
  - **β's spread exceeds both nulls,** for couples and for all 889 (90% bootstrap of the lower bound 0.28–0.41 and 0.37–0.46). So does R_gamma's.
  - **δ's and ρ's do not exceed the second null for couples** (−0.09–0.25 and −0.20–0.05).
  - **For all 889 they now just do** (0.03–0.23 and 0.08–0.22), where under v2_b010 both bootstraps reached 0 (−0.02–0.20 and −0.19–0.01). The two networks disagree on it, so it is unsettled (§70.4). The second null is wide on the wider box: the other three include β down to 0.10.
  - The population layer found ρ indistinguishable from one common value (§47.2).
- **One couple cannot be placed against another in ρ, and barely in β.**
  - Its 90% interval is 1.38 times the spread of all couples' means in ρ, and about as wide as it in β (0.97; v2_b010 1.44 and 1.07).
  - Only 10–23% of couple pairs can be ordered in them. Simulated households sharing θ are falsely ordered 1.5–2% of the time (v2_b010 1–1.5%): the sharper posteriors cost a little at the pair level (§70.4).
  - δ and R_gamma do better.
- **The β and ρ estimates are confounded.** On simulated households, a β estimate correlates 0.73 with the true β and 0.39 with the true ρ. The data mostly fix a combination of the two: both raise saving.
- **Withdrawn:** "β heterogeneity is not demonstrated" (§11.3, §20.2, and the superseded §29 headline below) and the table that stood here. Each rested on the invalid test.

**Figures** (v2_fresh_rop, 68/95% contours):
- 148, the PSID couple nearest couples' median;
- 147, a held-out simulated household;
- 142, SBC;
- 149, household resolution: one couple's posterior against the spread of couples' means and of households sharing θ (§70.4);
- 146, Laibson et al.'s point and covariance against PSID couples' representative θ under every arm of §67–69, v2_b010, typical and gross (§69.8).

v2_b010's (2026-11-05 to 11-14): 89, 88, 90, 103 and 101–102 (§63). Old box: 66–69 and 80–81 (§56, §60, §61).

**Reproduce.**

    nohup setsid ./scripts/run_regen_v2.sh >> logs/regen_v2.log 2>&1 &     # v2's data, members, PSID (§55)
    nohup setsid ./scripts/run_beta_strip.sh >> logs/beta_strip.log 2>&1 & # the β strip, v2_b010's members, PSID, SBC (§63)
    nohup setsid ./scripts/run_lr_plateau.sh >> logs/lr_plateau.log 2>&1 & # v2_fresh_rop's members, PSID, held-out, SBC, figures 142, 146-148 (§69)
    PYTHONPATH=.:src .venv/bin/python scripts/compare_regen_v2.py --labels v2_b010 v2_fresh_rop \
        --pair couples outputs/psid_optionA2v2_b010_couples outputs/lr_plateau/v2_fresh_rop/psid_w07_couples \
        --pair all outputs/psid_optionA2v2_b010_all outputs/lr_plateau/v2_fresh_rop/psid_w07_all \
        --out outputs/lr_plateau/v2_fresh_rop/comparison.json            # the estimate tables above
    PYTHONPATH=.:src .venv/bin/python scripts/reference_summary.py       # low-β shares; the representative θ against theirs
    # heterogeneity and resolution, figure 149: §70's household_resolution.py command

### The previous headline: §29's configuration (superseded 2026-10-24)

Kept as it stood on 2026-09-28. Its model had three parameters (R_gamma fixed
at 1.05) and no card-access types. Its data came from before the simulation
audit (§54).

**Headline as of 2026-09-28** (§29 configuration: `M=8`, corrected window, wider embedder,
`log(1 - δ)` target, anchor + level inputs, 5-member ensemble, 889 comphs
households).

```
                          beta       delta        crra
median of means         0.8518      0.9919      4.4978
mean of means           0.8234      0.9816      4.2935
sd across households    0.0999      0.0233      0.6706
median posterior sd     0.1395      0.0099      0.1030

Laibson et al. MSM      0.5305      0.9891      1.9355
  their std error       0.1140      0.0051      0.4350

share of households whose 90% CI covers their estimate:
  beta 0.431    delta 0.623    crra 0.169
```

**δ replicates** — 0.9919 against their 0.9891. **β and ρ are both
substantially higher**, and β's gap is not explained by education composition:
it is 0.81 / 0.79 / 0.79 across comphs / somehs / compco (§10.13, on the Phase 4
arm).

Their estimate is not *excluded*: 43.1% of households' 90% intervals cover their
β and 16.9% cover their ρ, and in `figures/05_phase4_per_group.png` their point
sits outside every group's 68% contour but inside the 95% ones.

The between/within ratio this table used to carry has been removed on purpose —
§20.2 shows it is not a stable summary of heterogeneity. See "Is the
heterogeneity real?" below.

#### β agrees with the experimental literature; their estimate is the outlier

Laibson et al.'s number is a **representative-agent fit to population moments**,
which is a different object from a distribution over households. Benchmarked
instead against published ranges (§14, `figures/07_literature_comparison.png`):

```
param   our median    meta-analytic band   inside    Laibson 95% CI   inside
beta        0.8518          [0.66, 0.94]    89.5%    [0.307, 0.754]    21.6%
delta       0.9919          [0.95, 1.00]    89.5%    [0.979, 0.999]    68.4%
crra        4.4978             [1, 7]       99.7%    [1.083, 2.788]     5.4%

all three jointly inside the meta-analytic band: 81.2%
```

**Our β of 0.852 sits close to Imai, Rutter & Camerer's pooled estimate of
0.82** (95% CI [0.74, 0.90]; 220 estimates from 28 convex-time-budget studies).
The project's recurring finding — "β is 0.81 against their 0.53" — has been read
throughout as a discrepancy needing explanation. Against the wider literature it
reads the other way: **our estimate matches the experimental consensus, and
0.5305 is the outlier**, below even the non-monetary lower bound of both CTB
meta-analyses.

**ρ is now the parameter that needs explaining.** At 4.50 it is far above the
consumption-Euler consensus of roughly 1 and only inside the band because
finance-context estimates reach 7. §7.1's account — high ρ as the only channel
this model has for precautionary saving — remains the live hypothesis.

#### Is the heterogeneity real?

> **§60 (2026-10-31):** the decomposition below is invalid for these posteriors and is withdrawn. A Bayesian posterior mean is pulled toward the prior, so the identity that holds is `Var(θ) = Var(means) + E[posterior var]`, not the difference. The difference reads "none detectable" for β even when households span the whole prior box.

Answered by decomposing `Var(posterior means) = Var(true θ) + E[posterior
variance]`, so `Var(true θ) = Var(means) - E[posterior var]`. A **negative**
value means households differ by *less* than estimation error alone would
produce: no heterogeneity detectable, and one population estimate would serve.
Bootstrapped over households by `scripts/heterogeneity_test.py`; `P` is the
share of replicates at or below zero.

```
          Var(true)              95% CI      P<=0   implied between-hh sd
beta       -0.01113  [-0.01234, -0.00986]   1.000   none detectable
delta      +0.00019  [+0.00012, +0.00027]   0.000   0.0138
crra       +0.09655  [+0.01290, +0.18510]   0.012   (NOT identified)
```

- **β heterogeneity is not demonstrated, and that is now well established.**
  `Var(true β)` is negative in every run, every education group and every
  configuration tried — the Phase 3 baseline, Phase 4, the §20 arms and every
  input representation of §27–§29 — at `P = 1.000` throughout. It survives correcting for β's known over-coverage
  (§11.2) and replicates in all three education groups (§10.13). **This is a
  finding about the project's own premise and belongs in any writeup.**
- **δ heterogeneity is real and small.** `Var(true δ)` is positive at
  `P = 0.000` in every configuration that uses dollar levels or the income
  level (§20, §28, §29), with an implied
  between-household sd of about **0.0138** — 1.4 percentage points in the annual
  discount factor. The censoring that qualified this before is **gone**: under
  the `log(1 - δ)` target 0.0–0.4% of comphs households have a δ interval at
  the 1.0 bound, against 24.6% without it (§20.1, §29).
- **ρ heterogeneity is NOT identified.** §20.2, §28, §29: its estimate moves
  from -0.07 to +0.31 across configurations that are all defensible and all at
  least as good as the baseline on simulated data, often with non-overlapping
  confidence intervals. It
  tracks whatever ρ's posterior width happens to be, which is a modelling
  artefact. The "ρ heterogeneity is real (5.4×)" this section previously
  reported does not survive.

**The ratio is not a safe summary.** Earlier versions of this section reported a
between/within ratio built on the median posterior sd. That statistic is what
made ρ look like the strongest finding: it reads 5.41, 0.94 and 6.66 across the
three §20 arms while the variance decomposition reads +0.417, -0.069 and +0.306.
The decomposition is the one tied to an actual identity, and it is what the
bullets above use.

Within households the parameters are close to orthogonal — re-measured on the
Phase 4 posteriors (60 households, 1,500 draws each): median
`corr(β,ρ) = −0.012`, `corr(β,δ) = −0.164`, `corr(δ,ρ) = −0.010`. Essentially
unchanged from the baseline's `+0.017 / −0.166 / −0.076`. There is no strong
β–ρ ridge, so the estimates are not trading off against each other.

The *median* hides real spread, though: `corr(δ,ρ)` runs from −0.35 at p10 to
+0.61 at p90. Orthogonality is a statement about the typical household, not
about every one of them.

Figures in `figures/`.

---

## 2. Sample

```
rows in the extract                 15044
interviewed in all 7 waves           8472
+ head/reference throughout          4470
+ aged 25-46 at 2011                 2149
+ age progresses 11-13 years         2119
+ non-missing on all features        2021
--- then Laibson et al.'s own filter ---
+ comphs education (12-15 yrs)       1117
+ not self-employed                  1012
+ no business or farm income          889
```

Headship, not attrition, is where the sample goes: requiring the *same person*
as head throughout halves it. Their education restriction removes another 47%.

**Matched to `3_scfanalysis_withCondMoments_bs.do:301–323`**, which is not
optional: their entire first stage — income profile, credit limits, initial
wealth — is estimated on `comphs` households only.

---

## 3. Feature construction

`(N, 7, 5)` = income, consumption, liquid, illiquid, age, in **2010 USD**
(their `cpibaseyear`). Flows deflated at the income reference year, stocks at
the interview year.

| feature | construction |
|---|---|
| income | after-tax **non-asset** income. `nasry = total family income − asset income`, then TAXSIM federal + state + employee FICA, **pro-rated by the non-asset share** exactly as `2_builddata.do:96` |
| consumption | `TOTAL EXPENDITURE − mortgage − property tax − home insurance − vehicle principal` **+ imputed rent for owners** (§5) |
| liquid | checking/saving + CD/bonds − credit-card debt |
| illiquid | stocks + IRA + vehicles + other + other real estate + farm/business + home equity, **net of all debts**, floored at 0 |
| age | head's age |

**Independent validation:** TAXSIM after-tax non-asset income for tax year 2010
has median 40,593 against a simulated 40,000 at age 30, and 51,000 vs 50,838 at
ages 35–44. Nothing was tuned to make that hold.

---

## 4. The consumption investigation

PSID consumption initially sat ~34% below simulated, with a gradient: c/y ran
1.68 in the bottom income decile to 0.40 in the top, against a flat ~0.99 in
simulation, **in every age band**. Five candidates were tested.

| candidate | verdict | slope gap closed |
|---|---|---|
| Differential measurement error | Engel: PSID's food elasticity is 0.575, inside the literature's 0.50–0.60, bounding differential under-reporting at 1.06–1.20× against the 2.2× observed | ~0 |
| Sample mismatch | applied their filter, 2119 → 889 | 3% |
| Household composition | typical-household adjustment (§6) | 2% |
| Calibration vintage | **refuted** — re-estimated their income process on 2011–2023 their way (`xtreg … , fe`): growth over ages 25–55 is 1.53× in 1982–91 and 2.03× now (steeper, not flatter), and `nhead` (0.319 → 0.356) and `kids` (0.013 → 0.021) replicate | ~0 |
| **Owner-occupied housing services** | **confirmed and fixed** (§5) | **42%** |

```
ages 35-44, all 7 waves    slope   med cons     c/y
matched, net               0.368      29660   0.684
+ rental value             0.554      35621   0.822
simulated                  0.807      51276   1.046
```

**A residual gap remains** (0.554 vs 0.807). It is no longer attributable to any
data-handling defect we have been able to find, and is most plausibly the
model's structural limits (§7.1).

---

## 5. Rental equivalence — the largest single correction

PSID reports owners' housing as mortgage + property tax + insurance. We strip
those as saving and transfers — correctly, and identically to PSID's own
`TOTAL CONSUMPTION WITH RENTAL VALUE`, which is
`TOTEXP − (mortgage + property tax + home insurance) + rental value`
(correlation 0.9936 with that formula, median absolute difference 0). That
leaves **owners with no housing consumption at all**, while renters keep their
rent. Owners are 42% of the sample in 2011 rising to 56% by 2023.

PSID began collecting `VALUE OF HOME IF RENTED` in **2019**. For 2011–2017 it is
imputed by **anchoring each household on its own later observed value** and
carrying it back in real terms at 2.49%/yr, self-calibrated from the 2019→2023
waves.

**A cross-sectional model `rent = f(income, wealth, size, age)` was deliberately
rejected.** It would make imputed consumption a function of income and illiquid
wealth — two other features — so the consumption channel would carry no
independent information and the posterior would read a mechanical identity as
behaviour. It would likely *improve* the apparent fit while invalidating it.

Validation and coverage:

```
out-of-sample (2023 -> 2019): median |error| 0.187, median error +0.000
imputed rent = 26.7% of owner consumption -> 5.0% consumption error
early owners with unusable anchor: 5.7% (fall back to the wave median,
  a constant, which adds noise but no spurious correlation)
error propagation, 20 draws: median consumption 35053 +- 56  (0.16%)
```

Effect on model fit:

```
in-box posterior mass: median 0.858 -> 0.986,  p10 0.523 -> 0.645
households the model cannot represent: 0 of 889
```

**This is the number that changed most.** The boundary pinning that made the
earlier estimates artifacts — 92% of δ intervals reaching 1.0 — largely
dissolved, because it was substantially caused by a missing consumption
component rather than by the model.

---

## 6. Matched methodology

Implemented from their code:

- **Typical-household adjustment** (`3_scfanalysis:52–56`). Each moment is
  regressed on `nhead, ndepad, und18, unemprate` plus cohort and age dummies,
  then re-centred on the **model's own** demographic profile
  (`b0·exp(b1·AGE − b2·AGE²)` from `laibson_calibration`). Necessary because the
  model has composition as a deterministic function of age and `grids.py:38`
  sets `spouse = 2.0` for every household — unmarried PSID households are
  otherwise not comparable to anything it generates. Worth 2%.
- **Pro-rated taxes** (`2_builddata.do:96`), removing 3.5% of federal liability
  attributable to asset income.
- **State unemployment**, with 2016+ imputed as the state's 2015 position scaled
  to the national level (the shipped BLS file stops in 2015; BLS blocks scripted
  download).

### Known deviations that cannot be closed

1. **`hasVisa` is not in PSID.** Their sample is conditional on *holding* a
   credit card; PSID only asks about card *debt*. Using debt as a possession
   proxy would select on the outcome that identifies β and bias it downward —
   toward their number, for the wrong reason. "Ever borrowed in 7 waves" gives
   66.6% against a true US holding rate of ~70% and is the best available bound
   (585 households), but it is a bound, not a fix.
2. **α = 2.02 is assumed, not estimated.** `generateAlphaBootstrap.m` is
   literally `2 + 0.5*randn(2000,1)`; the bootstrap only propagates uncertainty
   about the assumed value. Their parameters were fitted against doubled card
   debt, so not applying it is a units mismatch on the margin β rides on;
   applying it assumes PSID's under-reporting matches SCF's.
3. **Cross-section vs panel.** They match four age-band moments from repeated
   cross-sections; we condition on seven-wave trajectories. This is the
   contribution, not a defect, but "same information set" is never literally
   true.

---

## 7. Open issues *(as of Phase 3 — superseded; see §10–§11)*

> **This section records the state that motivated the regeneration.** §7.1 was
> the case for spending nine GPU-days; §10.13 reports what that bought and §11
> corrects two claims made here and in §10. Read §1 for current numbers.
> Specifically: the ρ figure below is a mean-proximity statistic that §11.1
> retires in favour of credible-interval truncation, and §7.1's "ρ ratio of 7.0"
> is a single-household estimate that §10.13 shows to be unstable.

### 7.1 The simulator has almost no heterogeneity

The forward pass has **two** stochastic elements: a 3-state persistent income
Markov chain and a transitory income shock. Everything else is deterministic and
**identical across households**:

```python
xind = np.full(N, ix0, dtype=np.int64)   # every household: same initial liquid
zind = np.full(N, iz,  dtype=np.int64)   # every household: same initial illiquid
```

No unemployment spells, health or medical shocks, divorce or marriage, births
beyond the age profile, inheritances, or return heterogeneity. All
cross-sectional dispersion at any age comes from accumulated income shocks
starting from one common initial condition — the SCF median.

Measured income volatility is roughly right in the middle and thin in the tails:
the model implies var 0.2043 for the 2-year change in log income against an
actual 0.2632 (1.29×), but the robust IQR-based sd is 0.275 against the model's
0.452, so the typical household moves *less* than assumed and the excess is
tail events the model has no mechanism for.

**This is the leading explanation for ρ ≈ 4.5.** High ρ is the only channel this
model has for generating precautionary saving, so missing precautionary motives
are routed through it. The ρ between/within ratio of 7.0 says households
genuinely differ — but possibly in exposure to shocks the model cannot see
rather than in risk aversion.

### 7.2 Other

- Consumption slope still 0.554 against 0.807 simulated. **Still open.**
- 9.3% of households have posterior-mean ρ within 5% of the 5.0 ceiling. Down
  sharply from before the rental fix; widening the prior is **no longer the
  obvious next step**, and would move along a ridge the data do not resolve.
  **Now 2.5% on this metric, and 0.1% by the truncation measure §11.1 argues
  for. Effectively closed.**
- β heterogeneity remains within estimation noise (§1). **Still true, and Phase
  4 strengthened it: the ratio fell 0.80 → 0.62 and replicates in all three
  education groups.**
- `SIMULATOR_SPEC` §7's Phase 1 gate — reproducing HARK/Carroll buffer-stock
  profiles — still has no test. **Still open.**

**Added since, and now the largest open items:**

- **The credit-card margin over-predicts by ~1.3× at ages 31–40** (§12.2,
  retracting §9.5's 1.5–3.6×). The model reproduces its own SCF `%Visa` target
  within 5% and is exact at ages 41–50; what remains is that SCF and PSID
  disagree on the *age gradient* of card debt and the model inherits SCF's.
  No fix exists inside the model — PSID records balances, not limits.
- **δ is censored at 1.0 for ~24% of comphs and 52% of compco households**
  (§11.1, §12.6). **Resolved as a reporting question, not a defect**: δ ≤ 1 is
  an economic restriction, the induced bias is 0.0015, and β and ρ are
  uncontaminated. Report those households as at the constraint.
- ~~compco's wealth range exceeds what the model can represent~~ —
  **retracted (§12.3)**. The affected households are compco's *poorest*, and
  the cause is the income process having no left tail (§12.4), which affects
  every group.

---

## 8. Reproducing

```bash
uv run python scripts/taxsim_run.py                       # after-tax income
uv run python scripts/build_psid_tensor.py --match_laibson \
    --out data/processed/psid_x_matched_net.pt            # x tensor, net wealth
uv run python scripts/impute_rental_value.py --n_draws 20 # + imputed rent
uv run python scripts/psid_posterior.py \
    --x data/processed/psid_x_rental.pt --out outputs/psid_rental
uv run python scripts/plot_psid_population.py \
    --posterior_npz outputs/psid_rental/posterior_uncorrected.npz \
    --x data/processed/psid_x_rental.pt --out outputs/psid_rental
```

PSID microdata is not in the repository — see `PSID_DATA.md` for the variable
codes needed to re-pull it. Six Data Center extracts are used: `J364786` (IND
linkage), `J364817` (FAM superset), `J364913` (education), `J364914` (rental
value). `J364812`, `J364814` and `J364816` are strict subsets of `J364817`.

---

## 9. Regeneration gates

Before spending ~9.5 GPU-days regenerating the training set with household
heterogeneity, four candidate sources were priced at a **single fixed θ** =
(0.8465, 0.9898, 4.5002), the posterior median. Holding θ fixed is the point:
an earlier comparison used *pooled* simulated dispersion, which mixes in the
whole uniform prior over θ and cannot answer whether `p(x|θ)` is too narrow.

Each source is one GPU solve (~15 s via `twoasset_gpu.solve_batch`, against
~28 min on one CPU core), so all of this cost minutes rather than days.

```
source                                widening   acts at
education group (4 calib. blocks)       1.79x     every age, GROWS 1.04 -> 3.18
income process (10-param bootstrap)     1.23x     every age
returns (R_gamma +-2pp)                 1.08x     every age
randomised initial wealth               1.00x     forgotten by age 35
```

### 9.1 Initial wealth is a dead end — the plan's §2 fails its own gate

`scripts/gate_within_theta.py`. Widening from randomising the age-20 seed,
by age band:

```
band     illiquid   liquid
25-30      1.38      1.04
31-34      1.05      1.02
35-44      1.00      1.01
45-55      1.00      1.00
```

The model is a buffer-stock model: it converges to its ergodic distribution and
**forgets its initial condition** well before the ages the PSID sample covers.
The gate's stated criterion — *"if `B/A ≈ 1`, regeneration cannot help and must
not run"* — is met at exactly the ages that matter.

**A sign bug was found and fixed before this verdict was accepted.**
`grids.credit_limit` returns the borrowing limit as a *positive magnitude*; the
first version of the clamp read it as a signed floor, so every drawn household
was forced to at least +5,000 liquid and the liquid dimension was never actually
randomised. Re-running after the fix (`logs/gate2_fixed.log`) changes the numbers
in the third decimal and none of the conclusions — PSID's liquid ratios are ~0
for most households (p25 = p50 = 0.000), so a correct draw adds almost nothing
on that axis either. The verdict stands, but it stands on the re-run.

This does not generalise to the other sources, and that distinction is the
substantive finding: **transient heterogeneity decays, persistent heterogeneity
compounds.** Randomised initial wealth is still worth keeping as a free rider on
a regeneration justified by something else (it costs no extra solve and gives
1.38x for the youngest households), but it cannot justify one.

Two wealth problems surfaced alongside, neither of them about dispersion.
**A first pass described the illiquid one as a 16x level gap in medians; that
was wrong** -- 41.8% of PSID household-waves at ages 25-30 sit at exactly zero
illiquid, so the PSID median rests on a mass point created partly by our own
non-negativity floor, and comparing medians across it measures the floor. By
quantile the two distributions **cross**:

```
ages 25-30 illiquid        p10       p25       p50       p75       p90
PSID                         0         0      1939     13106     44600
model                    10000     24000     32000     40000     44000

ages 35-44 illiquid
PSID                         0         0     12882     70352    165611
model                     4000     14000     40000     56000     84000
```

- **Illiquid: the model is far too compressed, not uniformly too high.** At
  ages 25-30 its p90 nearly matches PSID's (44,000 vs 44,600) while its p10 is
  10,000 against PSID's 0 — the model generates **no poor households at all**.
  By 35-44 the error reverses at the top: PSID's p90 is 165,611 against the
  model's 84,000. Both tails are missing, which is the same
  cannot-generate-dispersion story as section 9.2, seen in levels.
- **Liquid: the model puts most households in credit-card debt and PSID does
  not.** At ages 35-44 the simulated p75 is still -1,000, so over 75% of
  simulated households are borrowing, against 21.3% of PSID household-waves.
  Simulated median liquid is negative at every age (-3,000 to -13,000) where
  PSID's is 0. See §9.5 — this one is not about heterogeneity at all.

The age-20 seed itself is correctly ported: their `4_initialwealth.do:63` takes
`r(p50)` of the typical-household-adjusted ratio for `AGE <= 24`. But it is
computed on **credit-card holders only** (`drop if hasVisa != 1`), and our PSID
sample is not card-restricted — deviation 1 in section 6 — so the seed describes
a richer population than the one we apply it to.

### 9.2 Education group is the source that works

`scripts/gate_edu_mixture.py`. All three groups' first-stage estimates are in the
replication package and differ far more than any within-group dispersion:

```
group      auto   vareps   varnu  agecoef    cons  C0_cred  med_liq
comphs   0.8400   0.0571  0.0451   0.1350   7.563  0.16721  +0.0549
somehs   0.8104   0.0588  0.0686   0.0794   8.209  0.00057  -0.0371
compco   0.7624   0.0448  0.0303   0.2467   5.817  0.42195  +0.1923
```

Mixing the three uniformly widens `p(x|θ)` by **1.79x**, and the widening
**grows with age** (1.04 at 25-30 to 3.18 at 45-55) rather than decaying,
because education moves the income profile, AR(1), credit limit and initial
wealth together at every age.

It also moves the simulated spread toward PSID's on the features that were too
narrow — illiquid at 35-44 goes from 0.54x PSID to 1.19x, income from 0.81x to
1.09x.

**Two caveats, stated rather than buried:**

1. The mixture **over-widens liquid assets by 10-22x**. PSID's liquid IQR is
   tiny (776-4,661) because most households sit at ~0; the model already
   generated 4.8x too much liquid dispersion before any mixing. Education makes
   a pre-existing liquid-side mismatch worse, not better.
2. The comparison as run is **apples-to-oranges**: a 3-group mixture against a
   comphs-only PSID sample. The honest version needs the 1,635-household tensor
   without the comphs filter. Uniform weighting also deliberately
   over-represents somehs and compco relative to population shares.

### 9.3 Income process and returns

`scripts/gate_nuisance_mixture.py`. The single 10x10 `VCV_firststage_income.mat`
covers the whole first stage — 7 profile coefficients then 3 AR(1) parameters —
so all ten are drawn jointly rather than the AR(1) alone.

Income process gives **1.23x**, concentrated where it is needed: illiquid 2.00x
at 25-30, 1.43x at 35-44, 1.50x at 45-55. Returns give **1.08x** and are
marginal.

**The conceptual objection stands and is not resolved by the number.** This
bootstrap is *sampling uncertainty in a group-level estimate*, not household
heterogeneity — the relative sd runs from 3.4% on the constant to **62% on
`kidscoeff`**, which is a statement about how precisely the coefficient was
estimated, not about how much households differ. Returns have no calibrated
dispersion at all; +-2pp is a chosen sensitivity. Both must be reported as
sensitivity ranges, never as estimated quantities.

### 9.4 Gate 1 — observation noise: FAIL

`scripts/gate1_compare.py`. σ = 0.30 in logs on the four dollar features (age is
exact in PSID and never perturbed), applied identically to the training,
held-out and SBC windows, 5-seed retrain, then re-run on PSID.

**The two numbers the gate was written to check both moved the "right" way:**

```
                        baseline     noisy    change
rho at ceiling              9.3%      0.1%     -9.2pp
beta between/within         0.80      0.87     +0.06
```

**That was a PASS on the criterion as originally written, and the criterion was
wrong.** It had no guard against the estimates simply becoming uninformative,
which is what happened. Held-out recovery on *simulated* data, where the truth
is known:

```
            corr base  corr noisy   mae base  mae noisy  mae change
beta            0.799       0.611     0.0906     0.1326      +46.4%
delta           0.817       0.747     0.0174     0.0216      +24.1%
crra            0.847       0.683     0.4220     0.7177      +70.1%
```

The network can no longer recover parameters it demonstrably recovered before.
The tell is that **ρ between/within collapsed 6.62 → 0.79** — the project's one
solid heterogeneity finding evaporates, because ρ's within-household sd widened
8.3× (0.107 → 0.887). A posterior that wide stops concentrating near any
boundary, which is the whole reason the ceiling pileup fell.

The two readings — *"noise revealed the sharp estimates were overconfident"* and
*"noise destroyed the signal"* — are **indistinguishable from the PSID numbers
alone**, and separable only on simulated data. There the answer is unambiguous.

The gate now carries a third condition, that held-out recovery must survive.
Recording that the first version would have passed this run is the point: two
sensible-looking criteria were not enough.

### 9.5 Decision

```
Gate 1  observation noise      FAIL   destroys signal, does not explain misfit
Gate 2  initial wealth         FAIL   forgotten by age 35
Gate 2b education group        PASS   1.79x, grows with age
Gate 2c income process         weak   1.23x, and the wrong object conceptually
Gate 2c returns                weak   1.08x, no calibrated dispersion at all
```

Regeneration proceeds on the **narrowed scope**: education group as the
justifying source, with the sources that cost no extra solve carried along.
The four-source design in the original plan is not what survived.

### 9.5 The credit-card margin is wrong at every θ, including theirs

> **Largely retracted — see §12.2.** This section compares a *cardholder-
> conditional* model against an *unconditional* PSID sample, which guarantees
> an apparent over-prediction. Corrected, the ratio is 1.14× sample-weighted
> rather than 1.5–3.6×, and the model reproduces its own `%Visa` calibration
> target within 5%. The text below is kept as the record of what was believed.

`scripts/borrowing_margin.py`. Share of households in net credit-card debt:

```
ages      PSID gross  PSID net   ours (post. median)   Laibson et al. MSM
25-30          31.5%     19.5%                 47.0%                61.2%
31-34          34.3%     22.0%                 71.1%                59.2%
35-44          34.3%     21.3%                 76.1%                56.1%
45-55          37.9%     21.4%                 77.6%                49.6%
```

**Two denominators, because the model admits only one account.** Its `X` is a
single net position: a household cannot hold cash and card debt at once, they
*are* the same account. PSID households can and do — **13.9% of household-waves
hold card debt alongside non-negative net liquid**, and the model cannot
represent them at all. So PSID's gross incidence (35.2%) and its net-negative
share (21.3%) bracket what `X < 0` is trying to be, and the overshoot is quoted
against the bracket: **1.5–2.2× against gross, 2.4–3.6× against net.**

The two-asset model exists to explain the **credit-card debt puzzle** —
households holding illiquid wealth while revolving expensive card debt — and
that is also the margin β is identified off: present bias is what makes a
household borrow at 10.59% while holding an asset returning 5%. So this is the
one moment the model should get right.

It over-generates borrowers by **1.5–3.6× depending on the denominator, at
Laibson et al.'s own MSM estimate as well as ours**. That rules out the parameters we recovered as the cause. It
also rules out heterogeneity as the fix: this is the location of the whole
distribution, not its width, and §9.1–9.4 are all about width.

PSID's borrowing share is essentially **flat in age** (19.5 / 22.0 / 21.3 /
21.4). The model's is steeply age-varying and *in opposite directions at the two
θ* — rising 47%→78% at ours, falling 61%→50% at theirs. Whatever the model is
doing on this margin, it is not what the data do.

**Caveat.** Their α = 2.02 doubling of SCF card debt (§6, deviation 2) scales
the *amount* owed, not the *incidence* of owing, so it moves this comparison far
less than it moves debt levels — but households who deny card debt outright are
still missed on the PSID side. Deviation 1 compounds it: their sample is
conditional on *holding* a card and ours is not, so our denominator includes
households that cannot borrow at all. Both push the same way, and neither is
remotely large enough to close even the 1.5× low end.

**This displaces heterogeneity as the leading explanation for β.** §7.1 proposed
that missing precautionary motives are routed through ρ; that still stands for
ρ. But β is identified off borrowing, and borrowing is misfit by 3× before any
parameter is estimated. Any β this project reports is conditional on that.

### 9.6 Within-group initial wealth: carried as code, not used in generation

`scripts/gate_initwealth_marginal.py`. Gate 2 killed initial wealth as a
*justification* for regenerating. It costs no extra solve, though — it is a
forward-pass argument — so the remaining question was whether to carry it along
anyway. That is a different question, because **education already moves initial
wealth between groups** as one of its four blocks:

```
MED_LIQ_WEALTH     comphs +0.0549   somehs -0.0371   compco +0.1923
MED_TOTAL_WEALTH   comphs  1.4696   somehs  1.0999   compco  3.5894
```

so what was undecided is only the *within*-group spread on top of that shift.
Measured by holding θ and the three education solves fixed and varying only the
forward-pass seeding, with each group's PSID draws recentred on its own SCF
median:

```
band     marginal widening   share of PSID household-waves
25-30          1.13x                     8.1%
31-34          1.03x                    12.9%
35-44          1.02x                    46.0%
45-55          1.00x                    30.6%
weighted by where our data is:  1.02x
```

**No, and the reason is not just that it is small.** The one place it acts is
illiquid at ages 25-30 (1.50x), and that is precisely where the model is
*already* over-dispersed: education-only illiquid IQR there is 32,000 against
PSID's 13,106, and adding initial wealth takes it to 48,000. It moves the fit
the wrong way at the only ages where it does anything.

That is the Gate 1 failure mode restated — buying width the data does not ask
for, at the cost of information per household. `simulate(initial_wealth=...)`
stays in the code and stays tested; it is simply not exercised during
generation.

### 9.7 The principle Gate 1 established, applied to the remaining sources

Gate 1 added noise to `x` *after* simulation: pure information destruction with
no structural content, and recovery collapsed. Education is different in kind —
households genuinely differ in their income profile and credit access, so the
widening is real variation rather than added noise.

But the decisive difference is that **education is observed in PSID**. That lets
the posterior be *conditioned* on it, `q(θ | x, edu)`, which recovers the
information the extra dispersion costs — exactly as `age` is already handled.
An unobserved nuisance can only be marginalised, and marginalising is pure
width: the Gate 1 mechanism with a nicer justification.

```
source                     widening   observed in PSID   verdict
education group              1.79x           yes         IN, conditioned
income process               1.23x           no          OUT
returns (R_gamma)            1.08x           no          OUT
within-group initial wealth  1.02x           n/a         OUT (section 9.6)
M = 8 households per solve    n/a            n/a         IN (see below)
```

`M = 8` is the one unambiguous free win: `dispatch.py:108` simulates one
household per 12.4 s solve, and the forward pass is negligible against the
solve. These are genuine independent draws from `p(x | θ, nuisance)`, unlike the
`k` window augmentation which reuses one trajectory. It adds no dispersion the
data has to absorb — it reduces Monte Carlo error in the training target.

The income-process bootstrap is dropped on both grounds at once: it is
unobserved, *and* it was never the right object (§9.3 — a 62% relative sd on
`kidscoeff` is estimation precision, not household variation).

---

## 10. Regeneration plumbing

Implemented; the long run has not been started.

### 10.1 `Calibration` bundles

`grids.py` read `cal.*` module globals **at call time**, so a `ModelSpec` could
not express "solve this draw as somehs" — it would return a comphs solution and
nothing would complain. Two thirds of a mixed dataset would have been silently
mislabelled.

`laibson_calibration.Calibration` is a frozen bundle of the blocks education
moves, with `COMPHS` / `SOMEHS` / `COMPCO` instances and `EDUC_GROUPS` fixing
the index order (a reordering would relabel every stored draw).
`ModelSpec.calib` carries the selected bundle, and every `grids.py` function
takes it as `c`, defaulting to `COMPHS`.

**Five blocks, not the four the plan named.** Demographics is education-varying
too (`a1_kids` runs 0.262 / 0.358 / 0.576 across somehs / comphs / compco) and
is included, because excluding it would give somehs households comphs family
structure — incoherent, since family size enters both the income profile and the
consumption equivalence scale. That couples to `scripts/typical_household.py`,
whose `model_kids` / `model_depadul` re-centre PSID moments on the model's own
demographic profile; both now take the bundle, so a per-group posterior must be
re-centred on **its own** group's profile.

Verification:

- `python -m hh_npe.simulator.laibson_calibration` now checks **all three**
  bundles bit-exactly against the `.mat` files (21 values each), plus that
  `COMPHS` agrees with the module globals. A wrong value in `SOMEHS` or `COMPCO`
  would disturb no existing result — it would only corrupt the two thirds of the
  new dataset nothing else checks.
- `tests/test_calibration_bundles.py` (34 tests): defaults are bit-identical to
  explicit comphs at every level from `grids` up to a full `solve`, the bundle
  demonstrably reaches the solver, and an explicit `psi` still overrides it.

### 10.2 M households per solve

`simulate_batch_twoasset_gpu(..., n_households=M)`. The forward pass is
negligible against the ~12.4 s solve, so M > 1 is nearly free, and unlike the
`k` window augmentation — which reuses one trajectory — these are genuine
independent draws from `p(x | θ)`.

**The load-bearing detail.** With M > 1 a shard holds M rows per θ.
`build_windowed` now repeats θ across them while keeping `panel_id` as the
**draw** index, because `_use_grouped_split` keys the train/validation split on
that id: two households of one θ on opposite sides of the split leak exactly as
two windows of one panel would, and neither the loss nor the coverage would show
it. M is recovered from the row count, so pre-M shards — all 256 existing ones,
which have no such field — keep working unchanged.

Education draws are grouped **before** solving, because `solve_batch` shares one
calibration across a GPU batch; mixing groups within a batch would silently
solve them all as the first one. Households are seeded off the draw index rather
than a running counter, so grouping does not change what any draw produces.

### 10.3 What the shard records

`educ` (per draw) and `n_households` are written into every shard and into
`solver_config.json`. The education index cannot be recovered afterwards, and
without it the dataset supports none of marginalising, conditioning, or
reweighting to population shares — which is the entire reason for drawing it.

Two bugs the end-to-end smoke test caught that no unit test would have:

1. `assemble()` assumed one row per draw and crashed on the boolean mask
   (`size of axis is 32 but ... 128`). It now repeats θ per household using the
   shard's own `n_households`.
2. `--help` crashed with `TypeError: %o format` — a pre-existing latent bug,
   since argparse `%`-formats help text and an unescaped `~99% of` parses as a
   conversion. Unrelated to this work, surfaced by it.

Smoke test (32 draws, coarse grid, `--n_households 4 --educ mixed`):

```
educ counts over 32 draws   [10 10 12]     (uniform target ~10.7)
panel rows                  64 = 16 draws x 4 households
windowed                    128 rows, 32 unique panel_id, exactly 4 per draw
theta constant within draw  yes
households within a draw    differ
median income by group      comphs 52000   somehs 30000   compco 72000
```

### 10.4 Choosing `k`

`k` is **windows per simulated panel**, not waves per window. The chain is
`θ ~ prior`, one solve, a full lifecycle panel over ages 20-90, then `k` random
start ages, each cutting an `n_waves`-long observation window. Total rows are
`draws × M × k`.

**`k` is not a generation decision.** Shards store the annual panel and
`build_windowed` cuts windows at training time, so `k` can be swept afterwards
at zero solve cost. Only `M` is fixed at generation, because it changes what the
shard contains.

Direct evidence from the earlier sweep, all at `M = 1`:

```
        beta corr   rho corr   beta mae   rho mae
k=5        0.752      0.817     0.1040    0.4927
k=8        0.761      0.832     0.1007    0.4694
k=10       0.760      0.828     0.1014    0.4662
```

It plateaus at 8. But **`M` and `k` substitute for start-age coverage and not
for independence**: each of the `M` households draws its own start ages, so
windows per θ is `M × k` either way. At `M=8, k=1` those 8 windows come from
**8 independent households**; at `M=1, k=8` they come from **one trajectory** --
overlapping years, one shared income-shock realisation.

So `M=8, k=1` dominates the current `M=1, k=8`: identical row count
(57,344 × 8 = 458,752), identical start-age coverage, identical training time,
but every row is an independent draw from `p(x | θ)` rather than a correlated
slice of one path. That independence is exactly what the network needs in order
to learn the dispersion the education mixture adds.

**Decision: generate at `M = 8`, train at `k = 1`.** Sweep `k = 2` afterwards as
a cheap follow-up -- re-windowing only, no re-solving -- while expecting little
from it, since 8 windows per θ was already the plateau and these 8 carry
strictly more information than the old 8.

### 10.5 The generation run

`scripts/run_phase4_generation.sh`. Two stages, chained so the second cannot
start if the first fails:

```
1. SBC simulations   ~3.5 h    1000 draws, educ=mixed
2. Generation        ~9.4 d    65536 draws, M=8, educ=mixed
```

**SBC runs first, and not only because it is short.** It exercises the new
`educ` grouping in `solve_batch` at production settings — full grid,
`theta_batch 16`, `chunk 16` — so a defect in that path costs 3.5 h instead of
9.4 days.

SBC must simulate under the *same* process the training set uses. A marginalised
posterior validated against comphs-only simulations would have its calibration
score measure the mismatch rather than the posterior, and would look like
miscalibration no amount of training could fix. `educ` is therefore part of the
`--sbc_cache` key: the existing cache carries no `educ` field, reads back as
`comphs`, and is correctly rejected under `mixed` rather than silently reused.

Settings, and why:

| | | |
|---|---|---|
| grid | `full` | Laibson et al.'s exact 190×84; the 12.45 s/draw the budget is built on |
| draws | 65,536 | unchanged — `M` sharpens the conditional at each θ, not the coverage of θ, so the draw count still sets the effective sample |
| `M` | 8 | nearly free against a 12.4 s solve |
| `k` | 1 at training | §10.4; free to re-sweep later |
| shard dir | `phase4_educ_dataset_shards` | `_check_config` refuses to mix configs, correctly — the new run must not write into `phase3_dataset_shards` |
| GPU | V100 | the same card the existing dataset used, so no cross-architecture mixing |

Disk: 2.18 GB projected at M=8, measured from the smoke shard (16.6 KB/draw at
M=4). 9.9 GB free after clearing 9.3 GB of `uv` cache.

The run is resumable — `generate_dataset.py` skips existing shards — and the
education draw is taken from the run seed, so a shard written after an
interruption describes the same draw it would have originally.

**Run log.** Started 2026-09-08 01:52 UTC.

```
stage 1  SBC simulations   3.46 h   (predicted 3.5)
         educ counts [335 342 323] over 1000 draws, uniform target 333
         same thetas as the comphs cache, different panels -- so SBC now
         differs from the previous run in the generative process only
stage 2  generation        started 05:20 UTC, 12.5 s/sample, ETA 9.40 d
         shard size 16.0 MB x 128 = 2.05 GB (projected 2.18)
```

SBC uses **M = 1**, not M = 8. It validates `q(θ | x)` for a *single*
observation, and each training row is one household's `x`, so one household per
θ is the marginal each row is drawn from. M > 1 would give M observations per θ
and muddle the rank computation.

The precheck's 13.07 s/draw overstated, as expected: 32 draws is three partial
batches against a `theta_batch` of 16, average fill 10.7. At `block = 512` the
fill is 15.5 and the measured rate is 12.5 s/sample, which is the figure the
9.4-day budget was built on.

First shard verified rather than assumed: 512 draws, `M = 8`, `x` of
(4096, 7, 4) = 512 × 8, `educ` of length 512 (draws, not rows), 100% alive, and
the income ordering somehs 33,000 < comphs 49,000 < compco 78,000 reproducing on
simulated data what §10.6 finds independently in PSID.

**One accepted imperfection.** With education grouped before solving, each
group's last batch within a block is partial, and `solve_batch` is reproducible
only at a fixed `theta_batch`. That is a tie-breaking difference, not an error:
~99% of states hold two exactly-tied choices, so either is optimal and the
resulting `(θ, x)` pair is still a valid draw from the joint. It matters only
for bit-exact reproduction, and SBC and training share one config, which is the
property that actually has to hold.

### 10.6 The all-groups PSID tensor

`build_psid_tensor.py --educ_groups` keeps every education group and records the
group index per household, applying the rest of their sample filter (not
self-employed, no business or farm income), which is group-independent.

```
head-in-all-7 cohort           2119
+ usable education             2108
+ not self-employed            1875
+ no business/farm income      1627

comphs  889     somehs  211     compco  527
```

**1,627, not the 1,635 the plan estimated.** The mapping is by year equivalent of
their `2_buildmoments.do:69-74` SCF `EDCL` categories — somehs `EDCL 1`, comphs
`EDCL 2-3`, compco `EDCL 4` — and `EDUC_GROUPS` is asserted equal to
`laibson_calibration.EDUC_GROUPS`, since the stored index is read back through
the latter and a drift would relabel every household.

**Cross-check: the comphs subset reproduces the existing 889 exactly** — same
`psid_row` set, and identical on income, liquid, illiquid and age. Consumption
differs slightly because the rental growth rate is self-calibrated on the anchor
sample, which is now 1,627 households (2.61%/yr) rather than 889 (2.49%/yr).
The effect is immaterial: median relative change 0.14%, p90 0.37%, and the
sample median consumption moves +0.05% — inside the ±0.16% imputation noise §5
already reports.

**The mapping validates against the calibration.** The income ordering holds on
both sides, which it need not have:

```
group      N     PSID income   model income   ratio    PSID cons   borrow%
comphs   889          43353          55601     1.28        35743     21.3%
somehs   211          28947          37028     1.28        28253     11.5%
compco   527          79503          83723     1.05        54462     18.7%
```

**And a new observation worth following up.** The model over-predicts income by
~28% for both non-college groups but only 5% for college graduates — consistent
with the college wage premium widening since their 1982-91 estimation window.
§4 tested "calibration vintage" and refuted it, but that test was comphs-only;
the per-group view is more nuanced. *Caveat:* the model figure is a mean and
PSID's a median, so the levels are not strictly comparable — only the pattern
across groups is, and only to the extent skewness is similar across them.

`somehs` also borrows at half the rate of the other two (11.5% against 21.3%
and 18.7%), which is what its near-zero credit limit (`C0_CREDIT` 0.00057
against comphs's 0.167) would predict.

### 10.8 An off-by-one in the window start age, found mid-run

Validating the training input path against real shards at the shard-16 milestone
(8,192 draws — a power-of-2 Sobol prefix, so a valid partial dataset) turned up
a **pre-existing** misalignment that affects every previous result too.

`aggregate_waves` reports each wave at the *last* year of its window
(`series[:, t1 - 1]`), so a window opened at `start_age = S` reports its first
wave at age **S + 1**. Passing `--start_low 25 --start_high 46` therefore
produces simulated wave-0 ages of **26–47**, while PSID's are **25–46**:

```
start_low=25 start_high=46   wave0 age 26-47   wave6 38-59
start_low=24 start_high=45   wave0 age 25-46   wave6 37-58
PSID all-groups              wave0 age 25-46   wave6 36-59
```

**Impact: ~5% of PSID households sit outside the training support in `age`** —
48 of 889 comphs and 78 of 1,627 all-groups are aged 25 at wave 0, an age the
network never saw. It has to extrapolate in a feature it otherwise anchors on.
How much that moved those households' posteriors is **not measured**; the point
here is the gap, not a quantified bias.

**The fix is free and belongs at training time:** `--start_low 24
--start_high 45`. Window start ages are a `compare_windows` argument, not a
generation one — the shards store annual panels — so this costs nothing and
needs no change to the run in progress.

The residual difference at the far end (37–58 against 36–59) is **not**
fixable by shifting. PSID interviews are 11–13 years apart across seven waves
(§2's own filter), while the simulator's are exactly 12. Shifting the start
cannot manufacture a variable span.

The rest of the validation passed on real shards: 13,824 draws → 110,592 rows at
`M=8, k=1`, exactly 8 rows per draw, `panel_id` contiguous and equal to the draw
index, θ matching its Sobol draw on 2,000 spot checks, education recoverable
through `panel_id` and near-uniform, and the group income ordering holding
(comphs 49,000 / somehs 32,000 / compco 79,000).

### 10.9 The start-age correction: hypothesis refuted, but the fix matters anyway

The §10.8 fix was re-run as a paired experiment — `outputs/startage_fix`,
identical to `outputs/flow_fix` in every argument except
`--start_low 24 --start_high 45`, same shards, same `k`, same five seeds.

**The hypothesis was that the ~5% of households aged 25 at wave 0, which were
extrapolating outside the training support, would move and the rest would not.
That is not what happened.**

```
change, corrected minus baseline   d beta    d delta    d crra    d in-box
age 25 (affected, N=48)           -0.0253    +0.0033   -0.0203    -0.0017
age >25 (control, N=841)          -0.0232    +0.0009   -0.0396    +0.0035
all households (N=889)            -0.0232    +0.0009   -0.0322    +0.0015
```

β moved by the same −0.023 in both groups, and ρ moved **more** in the control
(−0.040) than in the supposedly affected group (−0.020). By the criterion stated
before the run — *"a shift in both is retraining noise; a shift confined to the
age-25 households is the alignment"* — the support gap had **no detectable
differential effect**. The 48 households that were extrapolating were not
meaningfully harmed by it.

**But the correction changed the population estimates anyway, and one change is
large:**

```
                      baseline   corrected
beta    median          0.8465      0.8234
crra    median          4.5002      4.4680
rho at ceiling            9.3%        4.2%      <- less than half
delta at ceiling         43.8%       45.2%
in-box mass p10           0.638       0.739
```

**The ρ ceiling pileup more than halved.** That is one of the two numbers the
whole regeneration exists to move (§9.4), and part of it came free from a window
alignment. In-box mass at p10 improved 0.638 → 0.739, so the model represents the
hard tail of the sample better. δ pinning is unchanged, slightly worse.

**This is not a worse model on a better window — it is the same model.** Held-out
recovery is flat:

```
            corr base  corr fixed   mae base  mae fixed
beta            0.799       0.793     0.0906     0.0917
delta           0.817       0.816     0.0174     0.0175
crra            0.847       0.846     0.4220     0.4238
coverage_90    .920/.910/.909       .918/.904/.913
```

The per-seed `log q` is lower for the corrected runs (5.153–5.202 against
5.234–5.274) and the ensemble's is 5.436 against 5.471. **That is not evidence
of a worse fit**: each is scored on its own window, and the corrected window
covers younger households, where less wealth has accumulated and there is less
signal about (β, δ, ρ). It is a harder task, not a worse model, and the two
numbers are not on a common scale.

**Consequence for §1.** The headline numbers there were computed on the
misaligned window. The corrected values are β 0.8234, δ 0.9907, ρ 4.4680, with
the ρ pileup at 4.2%. β moves *toward* Laibson et al.'s 0.5305 but remains far
from it. Seed-level uncertainty on these shifts has **not** been quantified —
the ρ pileup change is the robust signal, being a large relative move; the
β shift of −0.023 against a between-household sd of 0.10 is 0.23 sd and should
be treated as suggestive.

### 10.10 What the regeneration can and cannot deliver — a correction to §9.7

§9.7 argued education in on the grounds that it is **observed**, so the posterior
can be conditioned on it and recover the information the extra dispersion costs.
That reasoning is right, and it has a consequence I did not draw out at the time:

**A comphs household under the conditioned model gets the comphs calibration —
which is exactly the old baseline.** Conditioning on education does not widen
`p(x | θ)` for that household at all. So for the 889 comphs households, the
education mixture cannot by itself move the ρ pileup or the β ratio.

The widening that §9.2 measured (1.79×) is a property of the **marginalised**
model, which deliberately discards education even though we observe it. That is
the Gate 1 pattern in a new costume: width bought by throwing information away.
It is worth computing as one variant, but it is not the variant to prefer, and I
should not have implied the 1.79× would transfer to the conditioned case.

**So what does move the two questions? `M = 8`, not education.** With `M = 1` the
network sees one `x` per θ and must infer how much `x` varies at fixed θ from the
population. With `M = 8` it sees eight, which teaches the conditional spread
directly. That should *widen* within-household posteriors where they were
over-confident, which is precisely the mechanism behind the inflated ρ
between/within ratio of 7.0 — if the model cannot generate within-θ dispersion,
the network has to attribute observed dispersion to θ.

Revised expectations, recorded before the results exist so they cannot be fitted
to them afterwards:

| deliverable | source | confidence |
|---|---|---|
| ρ between/within ratio falls toward truth | `M = 8` | the clearest mechanism |
| β between/within ratio rises above 1.0 | `M = 8`, only if between-household variation is real | genuinely uncertain |
| ρ ceiling pileup falls further | already 9.3% → 4.2% from §10.9 | most of it may be spent |
| per-group posteriors for somehs (211) and compco (527) | education bundles | new, and the clearest gain |
| pooled conditioned posterior over all 1,627 | education bundles | sharper than marginalised |

**The honest summary is that the strongest case for the nine days is the
per-group science — 738 households that could not be analysed at all before —
and `M = 8`'s effect on within-household calibration. The education mixture's
1.79× widening is real but applies to the variant we have reason not to prefer.**

### 10.11 A confound in the per-group comparison, found at launch

The per-group models train on **one third of the θ draws**. Uniform education
sampling gives ~21,845 draws per group, and after the train/held-out split the
comphs model sees **19,049 draws** against the baseline's **57,344**:

```
                        draws    rows      windows per draw
baseline (comphs-only)  57344  412880      k=8 x M=1
phase4 comphs           19049  152392      k=1 x M=8
phase4 conditioned      57344  458752      k=1 x M=8
```

Rows are comparable; **independent θ draws are not**. The effective sample for
learning `p(θ | x)` is the draw count, so the per-group comphs model is
θ-starved by 3× relative to the baseline it would naturally be compared against.
Any degradation it shows could be that alone, with nothing to do with `M = 8` or
education.

**So the comphs-vs-baseline comparison should lead with the *conditioned* model,
not the per-group one.** The conditioned model keeps all 57,344 draws and still
gives a comphs household the comphs calibration, which is the like-for-like
contrast. The per-group models remain the right vehicle for somehs and compco —
there is no baseline for those at all — but for comphs they answer a different
question than they appear to.

This was foreseeable from the plan's own arithmetic ("uniform gives ~21,845
draws per group") and I did not draw the consequence until the filter printed
its row count. Recorded here so the comparison is not read the wrong way later.

### 10.12 Conditioned vs marginalised: right on simulated data, mixed on PSID

Same 1,627 households, same rows, differing only in whether the observed
education group is supplied to the network.

**On held-out simulated data, conditioning wins on everything**, as §10.10
predicted:

```
                  beta corr  beta mae   crra corr  crra mae    log q
cond (uses educ)      0.763    0.0983       0.838    0.4615    5.090
marg (withholds)      0.735    0.1051       0.822    0.4953    4.759
```

**On PSID it is mixed, and that is the interesting part:**

```
                        beta     delta      crra
median (cond)         0.8220    0.9942    4.4437
median (marg)         0.8000    0.9846    4.5305

median posterior sd, cond    0.1561    0.0102    0.1236
median posterior sd, marg    0.1556    0.0185    0.1030
marg / cond width             0.997     1.820     0.833

at ceiling, cond               0.0%     54.0%      8.2%
at ceiling, marg               0.1%     32.8%     16.8%
in-box median, cond           0.962  (p10 0.643)
in-box median, marg           0.981  (p10 0.632)
```

Conditioning makes δ **1.82× sharper**, leaves β unchanged, and makes ρ
**0.83× — that is, wider**. It also pins far more households at the δ ceiling
(54.0% against 32.8%) while pinning fewer at the ρ ceiling (8.2% against 16.8%),
and the marginalised model represents the data slightly better (in-box 0.981
against 0.962).

**Why the two disagree.** "Conditioning is strictly sharper" holds for the
*true* posterior and for a correctly specified model. On simulated data the
education-specific calibration is correct by construction, so supplying it adds
real information and every metric improves. On PSID the model is misspecified in
ways we have already documented — the credit-card margin is wrong by 1.5-3.6×
at every θ (§9.5), and compco households sit outside the wealth range the model
can represent (§10.9's per-group in-box p10 of 0.434). Conditioning forces the
network to commit to a particular group's calibration; marginalising hedges
across all three. **Under misspecification, hedging can be the more robust
choice, and that is what the ρ and in-box numbers show.**

So §10.10's argument was right about the mechanism and too confident about the
conclusion. The correct statement is: conditioning is preferable when the model
is right, and we have independent evidence this model is wrong in specific,
identified ways. Neither variant should be reported as *the* answer — the
disagreement between them is itself a measure of how much the education
calibration is doing, and how much of it the data will not support.

### 10.13 Phase 4 headline results

Figure: `figures/05_phase4_per_group.png`. **Laibson et al.'s estimate sits
outside all three groups' 68% contours but inside their 95% contours** — in the
β–ρ panel especially, the dashed contours extend down toward it. Their point is
not excluded by these posteriors; it sits in the tail.

```
group      N     beta     delta     crra    d@ceil   r@ceil   in-box p10
comphs   889   0.8100    0.9922   4.4625     49.3%     2.5%        0.687
somehs   211   0.7881    0.9760   4.7155     30.3%    31.8%        0.714
compco   527   0.7888    0.9973   4.2254     76.7%     0.0%        0.434

Laibson et al. MSM (comphs only)
               0.5305    0.9891   1.9355
```

**The two questions the regeneration existed to answer:**

```
                              rho@ceiling    beta between/within
baseline (misaligned window)         9.3%                   0.80
+ start-age fix                      4.2%                   0.64
+ Phase 4 (M=8)                      2.5%                   0.62
```

- **ρ ceiling pileup: answered, yes.** 9.3% → 2.5%, and most of the first step
  came free from the §10.8 window fix rather than from the nine days.
- **β between/within: answered, no — and it moved the wrong way.** `M = 8`
  taught the network how much `x` varies at fixed θ, and the honest consequence
  is *wider* within-household posteriors (0.129 → 0.153) against a flat
  between-household spread (~0.095). **β heterogeneity is not demonstrated**,
  and the regeneration made the evidence against it stronger. That is a finding
  about the project's premise, not a shortfall to be explained away.

The result holds in all three education groups independently (ratios 0.62 /
0.83 / 0.74), so it is not an artifact of the comphs sample.

**A statistic that nearly misled us.** Computing within-household sd from a
single representative household gave ρ ratios of 7.38 → 17.67 → 13.96, which
reads as "ρ heterogeneity tripled". The denominator had swung 2.3× because it
rested on one household. Using the median posterior sd across all households
gives 7.28 → 7.07 → **5.41**, a modest decline. The fragility was flagged before
the run and the robust statistic is what §1 and this section report.

**Known gaps, recorded rather than hidden:**

- The five `cond` seeds saved their posteriors but died before writing their own
  scores (the SBC-conditioning bug of §10.12's run). The **ensemble** is fully
  scored; only the ensemble-vs-members comparison is missing for that variant,
  and recovering it would cost a full retrain for a diagnostic.
- `somehs`'s 31.8% ρ pinning and `compco`'s in-box p10 of 0.434 mean those two
  groups' estimates carry structural caveats the comphs one does not.
- δ pinning at the 1.0 ceiling **worsened** across the whole programme (43.8% →
  49.3% for comphs, 76.7% for compco). Nothing here addressed it, and it is the
  clearest remaining defect.

---

## 11. Audit corrections

### 11.1 The δ "ceiling pinning" claim was wrong

§10.13 reported δ pinning at 43.8% → 49.3% and called it "the clearest remaining
defect", worsening across the programme. **That is an artifact of the metric, and
the direction is backwards.**

The metric was "posterior *mean* within 5% of the prior span of the upper bound".
For δ, whose span is 0.15, that band starts at 0.9925 — and Laibson et al.'s own
estimate is 0.9891, only 0.003 below it. The band flags ordinary patience as
"pinned". It also conflates *concentrated near the top* with *truncated by the
prior*, which are different things.

δ is not against the wall at all:

```
run          p50      p90      p99      max   >0.999  >0.9999
comphs    0.9922   0.9982   0.9993   0.9997     3.1%     0.0%
somehs    0.9760   0.9971   0.9983   0.9986     0.0%     0.0%
compco    0.9973   0.9993   0.9996   0.9998    16.1%     0.0%
```

**No household reaches 0.9999, let alone 1.0.**

The correct diagnostic is whether the prior *truncates* the posterior — whether
a household's 95th percentile sits at the bound:

```
run           beta p95@hi   delta p95@hi   crra p95@hi
baseline            0.0%          29.9%          0.6%
startage            0.0%          25.8%          0.1%
ph4 comphs          0.0%          24.3%          0.1%
ph4 somehs          0.0%          15.6%          0.0%
ph4 compco          0.0%          52.0%          0.0%
```

By that measure:

- **δ truncation *improved*, 29.9% → 24.3%** — the opposite of what §10.13 said.
- **ρ truncation was already negligible (0.6%) and is now 0.1%.** The headline
  "ρ pileup 9.3% → 2.5%" is a mean-proximity number, not a truncation number;
  the improvement is real but the magnitude was overstated by the metric.
- **β is never truncated, at either bound, in any run.** Its bounds are not
  binding, so the β result of §10.13 does not depend on the prior.

**§10.13's "δ pinning worsened" sentence is retracted.** The real residual is
that ~24% of comphs and 52% of compco households have posteriors the δ ≤ 1
bound cuts into. That is worth reporting as a limitation — δ > 1 is not
economically meaningful, so this is the model saying "at least as patient as the
data can express" — but it is a modest and *improving* issue, not the clearest
remaining defect.

**Lesson for the metric, not just the number.** "Within 5% of the span" behaves
completely differently across parameters with different spans and different
posterior widths. Truncation of the credible interval is the parameter-free
question and should be the reported statistic.

### 11.2 β over-coverage does not rescue the heterogeneity result

β's 90% coverage is 0.913–0.950 against a 0.900 target, i.e. the posteriors are
slightly *too wide*. That inflates the within-household sd and biases the
between/within ratio **downward — against the heterogeneity hypothesis** — so it
had to be checked rather than assumed harmless.

Removing it generously (treating all the over-coverage as spurious width, a
1.098× inflation at coverage 0.929) moves the comphs ratio from **0.62 to 0.68**.
Still far below 1.0. The conclusion does not depend on it.

### 11.3 The variance decomposition, which is sharper than any ratio

> **§60 (2026-10-31): withdrawn.** The identity below treats a posterior mean as the truth plus independent noise whose variance is the posterior variance. A Bayesian posterior mean is pulled toward the prior instead. The identity that holds, when the population is the prior, is `Var(θ) = Var(means) + E[posterior var]`; it is checked on v2's SBC set to within 1.5%. On those simulated households, whose true β spans the whole box, the difference reads −0.009 to −0.017. So "β heterogeneity is not detectable" was never evidence of homogeneity. §60 replaces the test with a comparison against simulated households that share θ.

`Var(posterior means) = Var(true θ) + Var(estimation error)`. With calibrated
posteriors the second term is the mean posterior variance, so

```
Var(true θ)  =  Var(means)  −  mean posterior variance
```

A **negative** estimate means the posterior means are less spread out than the
posteriors are wide: there is no between-household variation left after
accounting for estimation error.

```
                 Var(means)   mean post var    Var(true)   implied sd
ph4 comphs
  beta             0.008992        0.024484    -0.015492    none detectable
  delta            0.000581        0.000384    +0.000198        0.0141
  crra             0.913917        0.497606    +0.416311        0.6452
ph4 somehs
  beta             0.017026        0.024816    -0.007791    none detectable
  delta            0.001003        0.000630    +0.000374        0.0193
  crra             0.594133        0.520034    +0.074099        0.2722
ph4 compco
  beta             0.016512        0.029710    -0.013198    none detectable
  delta            0.000140        0.000165    -0.000025    none detectable
  crra             0.985424        0.771142    +0.214282        0.4629
baseline
  beta             0.010586        0.019107    -0.008520    none detectable
  crra             0.652451        0.510289    +0.142162        0.3770
```

**β's variance estimate is negative in every run and every education group,
including the Phase 3 baseline.** So this was never a Phase 4 artifact — β
heterogeneity was not detectable before the regeneration either, and the
regeneration only made that clearer. The honest statement is stronger than
"the ratio is below 1": **there is no evidence of between-household variation in
β at all.**

#### With bootstrap uncertainty, which the point estimates above hide

2,000 resamples over households. `P` is the probability that `Var(true θ) > 0`,
i.e. that between-household variation survives estimation error.

```
run             N   beta P   delta P   crra P    crra implied sd [95% CI]
ph4 comphs    889    0.000     1.000    1.000    0.643 [0.522, 0.745]
ph4 somehs    211    0.000     1.000    0.752    0.264 [0.000, 0.540]
ph4 compco    527    0.000     0.060    0.997    0.458 [0.265, 0.583]
ph4 cond     1627    0.000     1.000    0.597    0.096 [0.000, 0.298]
baseline      889    0.000     1.000    0.996    0.375 [0.210, 0.500]
```

- **β: `P = 0.000` in every run without exception.** The strongest statement in
  this document. Not a thin-sample artifact either — somehs's β ratio bootstraps
  to 0.83 with a 95% interval of [0.76, 0.90], entirely below 1.
- **δ heterogeneity is real** (`P = 1.000`) everywhere **except compco**
  (`P = 0.060`).
- **ρ heterogeneity is *not* uniformly established, which the point estimates
  above obscured.** It is solid for comphs (`P = 1.000`) and compco (0.997), but
  only 0.752 for somehs and **0.597 for the pooled conditioned model**, whose
  implied sd interval includes zero.

That last one deserves care rather than a headline. The conditioned model has
*wider* ρ posteriors than the marginalised one (§10.12), so more of the observed
spread is attributable to estimation error and less to real variation — a
mechanical effect, not necessarily an economic one. But there is also a
substantive reading available: conditioning on education absorbs between-group
differences in the income process into the calibration, leaving less residual
variation to attribute to risk aversion. **These two explanations are not
separated by anything we have run**, and the ρ heterogeneity claim should be
stated as "clear within comphs, not established pooled" rather than as a single
number.

The earlier sentence here — "ρ heterogeneity is real in all three groups,
implied sd 0.27–0.65" — was a point estimate reported without uncertainty and is
**superseded by this table**.

This should lead any writeup of the heterogeneity question, in place of the
between/within ratio — the ratio compresses a two-term decomposition into one
number and hides that one term exceeds the other.

### 11.4 Robustness to the consumption correction — and δ brackets Laibson

Every number reported anywhere in this document uses the **uncorrected** arm.
The corrected arm — which applies the Engel upper bound on differential
under-reporting, `φ' = 0.130`, so richer households are assumed to under-report
more (Aguiar & Bils) — has been computed throughout and never reported. It is a
free robustness check and it had not been run.

```
ph4 comphs      uncorrected   corrected     shift   as frac of between-sd
beta                 0.8100      0.8150   +0.0051                    0.05
delta                0.9922      0.9835   -0.0087                   -0.36
crra                 4.4625      4.4950   +0.0325                    0.03
```

**β and ρ are essentially unmoved** (≤0.20 of a between-household sd in the
worst group), and `Var(true β)` stays **negative in every group under both
arms**. The §11.3 conclusion does not depend on the correction.

**δ is the interesting one.** The correction moves it *down* past Laibson et
al.'s 0.9891, from 0.9922 to 0.9835. The two arms therefore **bracket their
estimate**: with no under-reporting correction we are slightly more patient than
them, with the maximum defensible correction slightly less. δ replicates their
value to within the width of the measurement-error assumption — a stronger
statement than the point comparison §1 makes, and one that cost nothing to
establish.

### 11.5 The illiquid floor biases β upward for indebted households

The illiquid feature is floored at zero because the model requires `Z ≥ 0`. The
code already flags this as real rather than an artifact, but its consequence for
the estimates had not been measured.

```
household-waves with net illiquid < 0 before flooring     17.9%
  median shortfall                                      -14,042
  p10 shortfall                                         -53,866
households floored in at least one wave                   45.4%
households floored in every wave                           1.9%
```

Comparing households floored in at least half their waves (N=122) against the
rest:

```
param      floored      rest      diff   in between-sd
beta        0.8419    0.8048   +0.0371            0.39
delta       0.9862    0.9928   -0.0066           -0.28
crra        4.5694    4.4492   +0.1203            0.13
```

**Flooring makes indebted households look wealthier than they are, and they are
assigned a higher β — less present bias — by 0.39 of a between-household sd.**
The direction is exactly what the mechanism predicts: a household whose net
illiquid position is −$50,000 but recorded as 0 does not look like it is
behaving impatiently.

This is a **candidate contributor to the β gap** against Laibson et al., and a
new one — it sits alongside §9.5's credit-card margin rather than replacing it.
Its size bounds the contribution: +0.037 on the 13.7% of households heavily
affected, against a total gap of 0.28, so it explains a modest fraction at most.

There is **no fix inside this model** — it cannot represent negative illiquid
wealth — so this belongs in the limitations rather than the to-do list.

### 11.6 The port still reproduces Laibson et al. after the Calibration refactor

§10.1 rewrote every `cal.*` read site in `grids.py` and `twoasset.py` to take an
education bundle. Unit tests confirmed the comphs bundle is bit-identical to the
old globals, but the end-to-end check — does the port still reproduce their
published table-3 moments — had not been re-run.

`scripts/validate_twoasset.py`, at their own estimates
(β=0.5305, δ=0.9891, ρ=1.9355):

```
grid 107x56 ("mid")        MSM objective q = 75.3   (theirs 77.2)
port fidelity               mean |log(ours/theirs)| = 0.0327
grid 81x46 ("coarse")      MSM objective q = 83.6
port fidelity               mean |log(ours/theirs)| = 0.0685
```

Moment-by-moment, `ours/theirs` runs 0.96–1.11 at the mid grid. **3.3% mean
deviation, against the "within 4%" recorded when the port was first validated
(commit `149206b`).** The refactor is clean.

The MSM objective itself moves between runs — 75.3 here against 85.3 recorded
earlier — because the forward simulation is stochastic and `q` is a sum of 16
squared standardised deviations, so it amplifies Monte Carlo noise. **Port
fidelity, not `q`, is the statistic to track**: it is a direct per-moment
comparison and is stable.

---

## 12. What the audit changed

Run after Phase 4 was declared complete. Two reported conclusions were wrong,
one was materially understated, and one recurring bug class was closed.

| | finding |
|---|---|
| **Retracted** | δ "ceiling pinning worsened, the clearest remaining defect" (§10.13). Metric artifact; by credible-interval truncation it *improved*, 29.9% → 24.3% (§11.1) |
| **Overstated** | ρ pileup "9.3% → 2.5%" is mean-proximity; by truncation it was 0.6% → 0.1%, already negligible before Phase 4 (§11.1) |
| **Understated** | β heterogeneity: not "ratio 0.62" but `Var(true β) < 0` with bootstrap `P = 0.000` in every run and group, *including the Phase 3 baseline* (§11.3) |
| **Overstated** | "ρ heterogeneity is real in all three groups" — `P = 0.752` for somehs and 0.597 for the pooled conditioned model (§11.3) |
| **New** | The illiquid floor biases β *upward* by 0.39 sd for indebted households — a previously unidentified contributor to the β gap (§11.5) |
| **New** | The two consumption-correction arms **bracket** Laibson's δ, a stronger replication claim than the point comparison (§11.4) |
| **Fixed** | `ensemble_eval` now refuses to score an ensemble on data its members were not trained on — the bug that produced an invalid Phase 4 comparison (§12.1) |
| **Verified** | Port fidelity 3.3% after the Calibration refactor (§11.6); headline numbers robust to dropping households the model cannot represent; orthogonality claim re-measured |

### 12.1 The recurring bug, and the guard

Three separate times a transformation was added at one site and missed at
another that consumed it: SBC not conditioned, SBC not filtered by group, and
`ensemble_eval` inheriting neither. The first aborted loudly on a feature-count
mismatch. **The second and third did not** — they produced plausible numbers
from the wrong data, and one of them was reported before being caught.

`compare_windows` now records `shards`, `sbc_cache`, `start_low`, `educ_group`
and `condition_educ` in each run's `_config`, and `ensemble_eval` refuses to
proceed when its own arguments disagree with what the members recorded. Verified
against the original failure: it catches both the `start_low` and `educ_group`
mismatches, and passes the correct invocation.

The general lesson is that `ensemble_eval` *rebuilds* its evaluation data rather
than reusing the members', which makes every training argument a silent
correctness dependency. Defaults that are right for one phase are wrong for the
next, and nothing in the type system notices.

### 12.2 §9.5's credit-card misfit is largely a denominator error — retracted

§9.5 reported the model over-generating card borrowers by **1.5–3.6× at every θ
including Laibson et al.'s own**, called it a location error no heterogeneity
could fix, and said it "caps what any β estimate here can mean". Setting out to
fix it showed there is much less to fix.

**The model matches its own calibration target.** Their `%Visa` moment is the
share holding card debt **conditional on holding a card** — `4_initialwealth.do`
drops `hasVisa != 1`. The port reproduces it within 5%:

```
ages        SCF target   our sim   ours/theirs
21-30           0.6395    0.6249          1.03
31-40           0.6292    0.6089          1.04
41-50           0.5884    0.5468          1.05
51-60           0.5027    0.4802          1.01
```

§9.5 compared that cardholder-conditional model against an **unconditional**
PSID sample. Non-cardholders sit in the denominator and can never enter the
numerator, so the comparison was guaranteed to show the model over-borrowing.
This is §6's deviation 1 — "`hasVisa` is not in PSID" — which was documented and
then not applied to the one comparison it governs.

PSID does not observe possession, so the conditional share is the unconditional
share divided by the holding rate. That rate is **at least 65.8%** (the share
ever reporting debt across seven waves) and ~70–76% for US families:

```
ages      uncond   /0.66   /0.70   /0.76     SCF   model   model/PSID@0.70
25-30      31.5%   47.7%   45.0%   41.4%   63.9%   62.5%              1.39
31-40      33.5%   50.8%   47.9%   44.1%   62.9%   60.9%              1.27
41-50      37.2%   56.4%   53.2%   49.0%   58.8%   54.7%              1.03
51-59      36.3%   55.0%   51.9%   47.8%   50.3%   48.0%              0.93
```

**Sample-weighted across our households' actual age distribution: 57.1% model
against 50.2% PSID-implied — 1.14×, not 1.5–3.6×.** At ages 41–50 the model is
exact (1.03) and by 51–59 it slightly *under*-predicts (0.93).

**What survives is smaller and more specific: an age-gradient disagreement
between SCF and PSID.** SCF has card-debt incidence *falling* with age
(63.9% → 50.3%); PSID has it *rising* (45.0% → 51.9%). The model is calibrated
to SCF and inherits SCF's gradient. Because our sample is concentrated at ages
31–50, it sits where the two sources disagree most, and the model over-predicts
by ~1.3× at the younger end.

**There is no fix inside the model.** The gradient comes from the credit-limit
function and income profile, both estimated on SCF. Re-estimating them against
PSID would be calibrating to the data we are testing against — and PSID records
balances, not limits, so it cannot identify the limit function anyway.

**Consequence for §9.5's strongest claim.** "β rides on a margin misfit by 3×,
capping what any β estimate here can mean" is **retracted**. The margin is
matched at ages 41+ and over-predicted by ~1.3× at 31–40. That is worth stating
as a limitation on β, but it is not the disqualifying defect §9.5 described.

This does not disturb §11.3: β heterogeneity is undetectable on internal
evidence — the variance decomposition — which does not depend on this
comparison at all.

### 12.3 "compco's wealth range exceeds the model" — wrong direction, wrong cause

§11 listed compco's in-box p10 of 0.434 as the model being unable to represent
its **wealthiest** households. Setting out to fix it showed the opposite.

`in_box_frac` is the fraction of posterior draws inside the **θ** box — it is a
statement about parameters, not about the wealth grid, and I read it as the
latter. The 90 compco households with in-box mass below 0.5 are the **poorest**
in the group:

```
                  low in-box (90)     rest (437)   ratio
median income               36,474         81,168    0.45
median consumption          27,925         56,277    0.50
median illiquid              9,458         90,174    0.10
```

In-box mass correlates **+0.57 with consumption** and +0.38 with income. Poor
college-educated households, not rich ones.

**The cause is the per-group model, not the model's wealth range.** The compco
calibration has the steepest income profile of the three (`agecoeff` 0.247,
mean income ~83,700 at ages 35–44). A per-group model trained only on compco
draws has **never seen a household earning 36,000**, because the compco
calibration does not generate one. Those households fall outside its training
support entirely.

The same 527 households under all three models:

```
                     per-group     cond     marg
all compco (527)         0.825    0.883    0.979
low in-box (90)          0.416    0.676    0.940
households < 0.5          17.1%     2.1%     3.2%
```

**Sharing one network across education groups fixes it** — the conditioned model
can borrow support from the comphs and somehs calibrations for a household its
own group's calibration cannot produce. Marginalising fixes it further still,
which is §10.12's hedging-under-misspecification result showing up concretely
rather than in the abstract.

**What this changes, and what it does not.** Switching compco to the conditioned
model barely moves the estimates — β +0.020, δ −0.0001, ρ +0.044 — so the
reported per-group numbers were not far wrong. But two things do change:

- **compco's ρ heterogeneity does not survive the switch.** Per-group implies a
  between-household sd of 0.463; conditioned implies none detectable. That
  finding was model-dependent and should not have been reported as a property
  of the group. Consistent with §11.3's `P = 0.597` for pooled-conditioned ρ.
- **δ truncation is unaffected** — 52.0% per-group against 51.8% conditioned.
  That is a genuinely separate problem and remains open.

**Recommendation: the conditioned model should be the default for all three
groups**, not the per-group models. The per-group models are θ-starved by 3×
(§10.11) *and* lack support for atypical members of their own group. Their only
advantage — that they cannot leak calibration across groups — is not worth
either cost.

**That prediction was wrong.** `somehs` should, on the group-calibration story,
have *rich* misfits — its calibration generates the least wealth. It does not:
its low-in-box households are also the poorest (income 10,801 against 33,219),
and comphs shows the same sign (`corr(in-box, income) = +0.38`,
`corr(in-box, consumption) = +0.57`). The pattern is universal, so the
explanation cannot be group-specific. §12.4 has the real one.

### 12.4 The real constraint: the income process cannot generate poor households

```
           model p1   model p5      PSID p1   PSID p5
comphs       15,000     19,000            0     6,819
somehs       10,000     13,000        1,516     1,516
compco       22,000     32,000        2,386    20,234
```

The simulated income floor is a 3-state Tauchen AR(1) times a lognormal
transitory shock — bounded support with thin tails. PSID has households at or
near **zero** income in every group. **Nothing the model can produce at any θ
reaches them.**

Households with at least one wave below the model's 1st-percentile income:

```
           floor     waves below    households with any wave below
comphs    15,000           14.5%                             33.3%
somehs    10,000           17.0%                             40.8%
compco    22,000            5.7%                             16.1%
```

and their in-box mass is much lower — median 0.855 vs 0.988 (comphs), 0.871 vs
0.992 (somehs), **0.498 vs 0.895 (compco)**, with correlations −0.34 to −0.50.
compco's apparent severity is not that its households are unusual but that its
floor is the highest (22,000), so more of its members fall under it.

**This is §7.1's diagnosis localised.** §7.1 observed the model lacks tail
events — "the excess is tail events the model has no mechanism for". This is
specifically the *left* tail: unemployment spells, disability, zero-income
years. A 3-state AR(1) cannot produce them, and no preference parameter
substitutes.

**Excluding the affected households changes nothing material:**

```
comphs  889 -> 720 (81% kept):  beta +0.0009  delta +0.0005  crra +0.0024
somehs  211 -> 125 (59% kept):  beta -0.0005  delta -0.0188  crra -0.0305
compco  527 -> 442 (84% kept):  beta -0.0100  delta +0.0002  crra +0.0120
```

`Var(true β)` remains **none detectable in every group on the clean subsample**,
so §11.3's central result does not rest on households the model cannot
represent. (`somehs`'s ρ heterogeneity does not survive the restriction —
0.272 → none — consistent with its borderline `P = 0.752`.)

**There is no fix within the current simulator**, and adding one means an
unemployment/disability process, which §"Not in scope" excluded for needing
external data. The actionable steps are the two already available: prefer the
conditioned model, which mitigates the symptom (compco in-box below 0.5 falls
17.1% → 2.1%), and report the below-floor share alongside any per-group
estimate so readers know what fraction of the sample the model is extrapolating
over.

### 12.5 Why income differs, and what could calibrate it

§12.4 established that the model cannot generate poor households. This is the
diagnosis of *why*, and an assessment of the fixes.

**It is not a level problem.** Medians match within 2–14%; the failure is
entirely in the shape of the residual distribution. Removing each source's own
age profile from log income, ages 25–59:

```
group    src       sd   IQR-sd   skew    kurt      p1      p5     p95     p99
comphs   model  0.510    0.536   0.00   -0.67   -1.03   -0.84    0.84    1.03
         PSID   0.901    0.774  -1.83    6.88   -3.53   -1.79    0.77    1.10
somehs   model  0.505    0.527  -0.00   -0.51   -1.08   -0.84    0.83    1.07
         PSID   0.961    0.798  -1.42    3.45   -3.68   -2.01    0.96    1.28
compco   model  0.381    0.390  -0.00   -0.57   -0.79   -0.63    0.63    0.79
         PSID   0.720    0.573  -1.70    7.80   -2.49   -1.21    0.85    1.31
```

Three things, and the third is the one that matters:

1. **The model is symmetric; PSID is strongly left-skewed** (0.00 vs −1.4 to
   −1.8). Tauchen discretises a Gaussian AR(1) and the transitory shock is
   lognormal, so nothing in the process *can* generate skew.
2. **The model is platykurtic; PSID is leptokurtic** (−0.5 to −0.7 vs +3.5 to
   +7.8). Negative excess kurtosis is the signature of a 3-state
   discretisation — mass on three points is flat-topped, not bell-shaped.
3. **The upside roughly matches; only the downside is missing.** Model p99
   +0.79 to +1.07 against PSID's +1.10 to +1.31 — comparable. Model p1 −0.79 to
   −1.08 against PSID's **−2.49 to −3.68** — three times deeper. Plus 1.1–3.3%
   of PSID waves at *exactly zero* income.

**The characters are opposite, not merely different in degree.** Defining a
disruption as a wave below half that household's *own* median:

```
group     P(disrupt)   median drop   P(recover next wave)
comphs          6.8%          0.27                  76.9%
somehs         10.0%          0.19                  77.6%
compco          5.0%          0.36                  71.8%

model's lowest Tauchen state   0.52–0.61x mean, P(stay) 0.73–0.83
```

PSID has **occasional, deep, transitory** collapses — to a fifth or a quarter of
usual income, with ~77% recovering by the next wave. The model has **permanent-
ish, moderate** variation — a worst state at 0.52× mean that households stay in
80% of the time. No amount of re-tuning a symmetric AR(1) turns one into the
other.

#### Calibration options, in order of what they would actually buy

| option | effect | cost |
|---|---|---|
| More Tauchen states | fixes kurtosis (flat-top → bell) but adds **no** skew and does not widen support | cheap, regeneration |
| Widen `AR1_GRID_SPAN` | deepens the left tail but **symmetrically**, overshooting an upside that already matches | cheap, regeneration |
| Re-estimate AR(1) on PSID | our own data, but a Gaussian AR(1) still cannot produce skew | moderate |
| **Add a disruption state** | **the mechanism the data show**; targets above are directly estimable | regeneration + revalidation |
| Restrict the sample | already validated: §12.4 shows β shifts ≤0.010 | **free** |

**The disruption state is the right fix and it is fully specified by the table
above**: probability ~5–10% per wave, income multiplier 0.19–0.36, persistence
~23%. That is a standard unemployment state in the lifecycle literature, and
PSID identifies all three parameters directly. Implementation touches
`discretize_transitory` and the solver's expectation step — the policy must
*anticipate* the risk or precautionary saving is wrong, which is the whole point.

**Two objections that have to be stated.**

1. **It deviates from the paper being replicated.** Laibson et al. deliberately
   remove unemployment — `unemprate` is a control stripped by the
   typical-household adjustment (§6). Adding it estimates a different model.
2. **It would break port fidelity.** The port currently reproduces their
   table-3 moments to 3.3% (§11.6), which is the evidence the implementation is
   correct. Changing the income process forfeits that check, and the model would
   need revalidating against a target it no longer shares with them.

**Recommendation: do not add it to replicate Laibson et al.** The honest framing
is that their model, faithfully ported, cannot represent a third of PSID
households because its income process has no left tail — and that this is a
finding about the model rather than a defect in the port. The cheap mitigation
(restricting to households the model can generate) is already validated and
moves nothing. A disruption state is the right next study, not a patch to this
one.

### 12.6 δ truncation: the bound binds, and it should

~24% of comphs and 52% of compco households have their δ 95th percentile at the
1.0 bound (§11.1). This is the diagnosis and the decision not to widen it.

**It is not diffuse posteriors brushing the edge — it is the opposite.**
Truncated households have *tighter* δ posteriors than the rest:

```
comphs                truncated      not
delta posterior mean     0.9979   0.9859
delta posterior sd       0.0043   0.0162
90% CI width             0.0076   0.0432
```

They are confidently estimated at δ ≈ 0.998, and the interval clips because the
bound is 0.002 away from a posterior that is 0.004 wide.

**The bound does bind.** Sampling the flow *without* the box restriction, 40
truncated households against 40 others:

```
                median P(delta > 1)   p90    median raw delta draw
truncated                     0.236  0.400                 0.9994
not truncated                 0.008  0.091                 0.9928
```

Nearly a quarter of the posterior mass for these households lies above 1.0, so
the truncation is real rather than an artifact of where the interval falls.

**What makes them look patient is the saving rate, not the wealth level.**
Truncated households are *poorer* — median income 29,653 against 46,040,
illiquid 8,425 against 15,914 — and accumulate *less* (1.51× against 2.14×
over the seven waves). But they consume a smaller share of income, **c/y 0.79
against 0.87**, and c/y is what identifies δ. The model reads a 21% saving rate
as patience regardless of the base it is saving from.

#### Why widening the prior is the wrong fix

**δ ≤ 1 is an economic restriction, not an arbitrary prior edge.** δ > 1 means
valuing future utility more than present utility. The model already carries
mortality (`DEATH_PROB`), so effective discounting is `δ × survival` and δ = 1
means "no pure time preference beyond mortality" — a coherent boundary, and the
one the literature imposes.

**And the bias it induces is negligible.** The raw (unclipped) median for
truncated households is 0.9994 against the clipped mean of 0.9979 — **0.0015**.
Widening `delta_high` to, say, 1.02 would require a full regeneration (~9.7 GPU
days, since the prior box is sampled at generation) to move δ by about one part
in seven hundred, into a region that is economically meaningless.

**The constraint does not contaminate the other parameters**, which was the real
risk. Truncated against non-truncated households: β 0.8091 vs 0.8118, ρ 4.4309
vs 4.4646. Essentially identical, so δ hitting its boundary is not being
absorbed by β or ρ.

**Resolution: report rather than re-estimate.** For the affected households δ is
**censored at 1.0**, and should be reported as "at the patience constraint"
rather than as a point estimate with a symmetric interval. The population
figures in §1 are unaffected at the reported precision, and β — the parameter
this project exists to estimate — is untouched.

This closes the last of the issues §11 listed as open. What remains are the two
structural limits neither fixable nor in scope here: the income process has no
left tail (§12.4–12.5) and the credit-limit age gradient follows SCF rather than
PSID (§12.2).

---

## 13. Two reparameterisation tests

Both proposed after the audit, both retraining-only (no regeneration), both run
as single seeds against matched controls.

### 13.1 `log(1 − δ)` as the estimation target — works, adopt it

δ = 1 is a hard wall that a normalising flow must press a spike against; under
`d' = log(1 − δ)` it moves to −∞ and **truncation becomes structurally
impossible** (`δ = 1 − exp(d') < 1` for every finite `d'`). The flow is trained
on transformed θ and draws are inverted back, so all metrics stay in δ space.

**On held-out simulated data: a clean null.** Against a control run by identical
code on the same held-out set, differing only in parameterisation:

```
param    corr none  corr log1m   mae none  mae log1m  cov none  cov log1m
beta         0.786       0.784     0.0960     0.0967     0.887      0.882
delta        0.784       0.787     0.0203     0.0202     0.877      0.866
crra         0.836       0.838     0.4404     0.4457     0.879      0.887
```

β and ρ unmoved is the control signal that matters: the transform rescales one
axis without disturbing the joint fit.

**That test could not detect what the transform is for.** Held-out θ is uniform
on [0.85, 1.0], so only ~1.3% of it sits where truncation happens. The
pathology lives on PSID, where posteriors concentrate at δ ≈ 0.998.

**On PSID it works.** The 216 comphs households whose δ interval was clipped:

```
                        baseline     log1m
delta posterior mean      0.9979    0.9989
delta p95                 0.9999    0.9997
90% CI width              0.0076    0.0022
max p95 across them     0.999982  0.999853

controls (673 unclipped)
delta posterior mean      0.9859    0.9867
90% CI width              0.0432    0.0376

whole sample: p95 at 1.0   24.3%      0.0%
              delta median 0.9922    0.9930
              in-box       0.972     0.981
```

Every prediction that mattered came out the right way. Truncation eliminated;
the affected households move **+0.001**, not to 1; **no runaway** — the feared
unanchored tail did not appear, max δ is 0.9999; controls barely touched;
`Var(true β)` still negative, so §11.3's headline is untouched.

**Caveats.** Single seed against a 5-seed ensemble baseline, so small
differences in β (0.8100 → 0.8001) and ρ (4.4625 → 4.4828) are within
seed-to-seed noise and should not be read. And the clipped households' intervals
become **3.5× tighter**, which is the predicted resolution gain but cannot be
calibration-checked on PSID — the simulated test barely samples that region.

**Recommendation: adopt.** It costs nothing on simulated data, removes a real
reporting defect affecting a quarter of households, and does not disturb the
headline. It should be the parameterisation whenever the models are next
retrained.

### 13.2 Signed-log features — a real calibration gain

> **Retracted. The comparison was invalid and the effect reverses when it is
> repaired — see §19.1.** The baseline members quoted below were scored against
> 1,000 *unfiltered* SBC draws, two thirds of them `somehs` and `compco`
> households the model was never trained on; the log-feature members were scored
> against the 335 `comphs` draws. The per-group SBC filter landed on 2026-09-19,
> after the baseline members had already run. Rescored on the same 335 draws the
> baseline covers 0.901 / 0.870 / 0.881, not 0.751 / 0.715 / 0.655, and log
> features move all three *away* from nominal. Everything from here to the end
> of §13.3 is kept for the record only.


Signed `log1p` on the four dollar features (signed because `liquid_assets` is
negative whenever a household borrows). Against the matched comphs baseline:

```
                baseline (5 seeds)   log features (1 seed)   target
beta coverage                0.751                   0.842    0.900
delta coverage               0.715                   0.827    0.900
crra coverage                0.655                   0.827    0.900
log q                        4.879                   4.614        —
beta corr                    0.773                   0.771        —
crra corr                    0.817                   0.833        —
```

**The baseline members badly under-cover** — 0.655–0.751 against 0.900, i.e.
over-confident posteriors, which is the dangerous direction. Log features move
all three substantially toward nominal, well outside the baseline's
seed-to-seed range (β spans just [0.738, 0.765]). Recovery is flat, ρ slightly
better; the cost is ~0.27 of log q.

**The motivation, and why the sign of the effect is the opposite of intuition.**
The embedder normalises globally, so in levels a PSID household at the 1st
percentile of income sits 1.6 sd below the simulated mean — unremarkable — and
the network answers confidently on an input far outside its support. In logs the
same household is several sd out. Logs do not *lessen* the left-tail problem
(§12.4); they make it **visible**, which is what produces honest posteriors
instead of confident wrong ones. Independently, the simulator generates income
as lognormal, so logs are the scale on which it is actually Gaussian
(simulated log skew −0.11 against +1.24 in levels).

**Caveats.** Single seed, and ensembling already supplies much of this gain —
baseline members at 0.751 become 0.929 ensembled. A 5-seed log-features ensemble
could overshoot into over-coverage, so the single-model gain may not survive to
the level actually reported. And the original motivation — better behaviour on
out-of-support PSID households — is **still untested**; it needs a full ensemble
plus a PSID run (~4 h).

**Recommendation: promising, not yet proven.** Worth the 4 h to test properly
before adopting, unlike §13.1 which is already established.

### 13.3 Log features at full ensemble: calibration yes, the motivation no

> **Question 1's answer is retracted with §13.2 (see §19.1).** Question 2 —
> whether log features make the network humble about households it cannot
> generate — used no SBC draws and stands as written: the answer is no.


Five seeds, matched to `outputs/phase4/comphs_*` in every argument except
`--log_features`, then ensembled and run on PSID.

**Question 1 — does the single-seed calibration gain survive ensembling?
Yes, and it does not overshoot.** The concern was that ensembling already adds
~0.18 to coverage, so starting from 0.842 could land near 1.0.

```
                  levels   logfeat   target
beta coverage      0.934     0.925    0.900
delta coverage     0.887     0.899    0.900
crra coverage      0.916     0.904    0.900
mean |deviation|   0.021     0.010        —

members mean       0.751/0.715/0.655   0.864/0.838/0.861
ensemble log q     5.096     4.960
beta corr / mae    0.794 / 0.0938      0.793 / 0.0955
crra corr / mae    0.841 / 0.4468      0.850 / 0.4400
```

All three move toward nominal and the mean absolute deviation **halves**.
Ensembling contributed *less* on top of log features (+0.061 against +0.183),
which is coherent: ensembling corrects approximation variance, and
better-calibrated members have less of it to correct. Recovery is flat on β and
slightly better on ρ, at a cost of 0.14 log q.

**Question 2 — does it help the households the model cannot generate? No.**
This was the motivation (§13.2), and it is not supported. Ratio of 90% CI width,
below-income-floor households against the rest — above 1 means appropriately
*less* confident where the model is extrapolating:

```
          levels   logfeat
beta        1.00      0.79
delta       0.48      0.64
crra        1.67      1.76
in-box     0.855     0.816   (below-floor households, median)
```

**β gets worse** (1.00 → 0.79) and δ improves but stays pathological — under
both parameterisations the network is *more* confident about δ for households it
cannot represent than for those it can. Only ρ behaves sensibly. In-box mass for
the affected households slips slightly.

So logs make the extrapolation visible to a *reader* (§12.5's diagnostic) but do
not make the *network* humble about it. Those are different things, and I
conflated them when proposing the test.

**Effect on the PSID headline** (both 5-seed, N=889):

```
param      levels   logfeat    shift   Var(true) levels -> logfeat
beta       0.8100    0.8350   +0.0250        none -> none
delta      0.9922    0.9916   -0.0005       0.014 -> 0.012
crra       4.4625    4.4823   +0.0199       0.645 -> none
delta p95 at 1.0      24.3%     19.7%
```

β moves +0.025 — a quarter of a between-household sd, not nothing — and **ρ's
between-household heterogeneity does not survive** (0.645 → none detectable).
That echoes §11.3's finding that ρ heterogeneity is the fragile one: it was
already only `P = 0.597` in the pooled conditioned model. **`Var(true β)` stays
negative under both**, so the headline is unaffected.

**Verdict: adopt for calibration, not for the stated reason.** The calibration
gain is real, survives ensembling, and costs nothing in recovery. The
out-of-support argument that motivated it is refuted and should not be repeated.
Note that adopting it makes ρ heterogeneity **not** demonstrable, which is a
substantive change to a reported result — it should be adopted together with a
restatement of §1's ρ claim, not quietly.

---

## 14. Benchmarking against the published literature

`scripts/literature_ranges.py`, `figures/07_literature_comparison.png`.

**Why this replaces the single-point comparison.** Laibson et al.'s MSM estimate
is a representative-agent fit to population moments; this project estimates a
distribution over households. Those are different objects, and §6's deviation 3
already noted that "same information set" is never literally true. Asking
whether per-household posteriors fall within what the literature finds plausible
is a fairer question than whether they reproduce one number — particularly since
§12.2 and §12.5 establish that their model cannot represent a third of our
sample.

Sources are meta-analyses or distributional estimates rather than single
studies, so the band reflects the spread of the field:

| parameter | source | value |
|---|---|---|
| β | [Imai, Rutter & Camerer, *EJ* 2021](https://academic.oup.com/ej/article/131/636/1788/5912830) — 220 estimates, 28 CTB studies | 0.82 [0.74, 0.90] monetary; 0.66 [0.51, 0.85] non-monetary |
| β | [Cheung, Tymula & Wang, *Mgmt Sci* 2023](https://docs.iza.org/dp14625.pdf) | 0.94 [0.90, 0.97] monetary; 0.68 [0.57, 0.82] non-monetary |
| δ | [Carroll, Slacalek, Tokuoka & White, *QE* 2017](https://onlinelibrary.wiley.com/doi/abs/10.3982/QE694) | heterogeneous annual δ, agents spread ≈ 0.02 about the mean |
| ρ | [Elminejad, Havranek & Irsova, *JES* 2025](https://onlinelibrary.wiley.com/doi/full/10.1111/joes.12689) — 1021 estimates, 92 studies | ≈ 1 in economics, 2–7 in finance, after publication-bias correction |

Carroll et al. deserves particular weight: it estimates a **distribution** of
discount factors, which is the closest published object to what this project
produces, and finds the spread across households *modest* — about 0.02 — which
is the same order as our δ between-household sd of 0.024 (§1).

**Results.** 88.9% of households' β and 79.2% of all three parameters jointly
fall inside the band. Our β median of 0.810 lands inside Imai et al.'s
confidence interval. Laibson et al.'s 0.5305 lies below the non-monetary lower
bound of both CTB meta-analyses.

**What this does and does not establish.** It does not vindicate the model —
§12.4's income-process limitation and §12.6's δ censoring are untouched by it,
and agreement with an experimental literature estimated on entirely different
data is suggestive rather than confirmatory. What it does establish is that the
β gap against Laibson et al. is **not evidence that these estimates are wrong**,
which is how it has been treated since §1 was first written.

**And it does not rescue β heterogeneity.** §11.3's result stands unchanged:
`Var(true β)` is negative in every run and group. The *level* of β agrees with
the literature; the *spread* across households remains undetectable.

---

## 15. Why ρ is 4.46: two moments that disagree

§14 left ρ as the outlier — 4.46 against a consumption-Euler consensus near 1.
Holding β = 0.810 and δ = 0.9922 at our estimates and sweeping ρ (ages 35–44,
3,000 households):

```
   rho    med illiquid   vs PSID   dlogc/dlogy   vs PSID
   1.0         556,000     43.2x         0.072      1.1x
   2.0         284,000     22.0x         0.116      1.7x
   3.0         204,000     15.8x         0.143      2.1x
   4.5          60,000      4.7x         0.454      6.8x
   5.0               0      0.0x         1.026     15.4x
  PSID          12,882         —         0.067         —
```

**ρ is identified by two moments that point in opposite directions.**

- **Consumption–income comovement** — the moment consumption-Euler studies use —
  says **ρ ≈ 1**. At ρ = 1 the simulated `dlog c / dlog y` slope is 0.072
  against PSID's 0.067: near-exact.
- **Wealth level** says ρ ≈ 4.6. Between ρ = 4.5 (60,000) and ρ = 5.0 (0) the
  model passes through PSID's 12,882, and our estimate of 4.46 sits essentially
  at that crossing.

**So the gap against the literature is a moment-choice difference, not an
error.** [Elminejad et al.](https://onlinelibrary.wiley.com/doi/full/10.1111/joes.12689)'s
1021 estimates come from consumption Euler equations, which is the moment
that implies ρ ≈ 1 here too. Our estimator conditions on the whole trajectory
including wealth, and the wealth moment dominates. Both numbers are correct
for their own moment; **no single ρ satisfies both**, which is a specification
failure of the model rather than a disagreement about the world.

### 15.1 §7.1's explanation of high ρ is backwards — retracted

§7.1 asserts: *"High ρ is the only channel this model has for generating
precautionary saving, so missing precautionary motives are routed through it."*
That implies high ρ raises wealth. **In this model it does the opposite:**
median illiquid wealth falls monotonically from 556,000 at ρ = 1 to 0 at
ρ = 5.

The dominant channel is intertemporal substitution, not precaution. ρ is also
the inverse EIS, and with δ·R_gamma = 0.9922 × 1.05 = 1.042 > 1 a low-ρ
household is both patient and willing to defer, so it accumulates enormously.
Raising ρ lowers the EIS and shuts that down. The precautionary effect exists
but is swamped.

So the correct statement is the reverse of §7.1's: **ρ is pushed high because
the model over-saves relative to PSID, and high ρ is what suppresses saving.**
That also explains §12.6's ρ ceiling pile-up — at ρ ≥ 5 wealth collapses to
zero and the comovement slope jumps to 1.03, a degenerate regime, and
households needing still less wealth have nowhere to go.

**A caveat on the sweep.** This is one (β, δ) pair and a single seed per ρ, so
the crossing point is indicative rather than an estimate. The qualitative
finding — monotone decline, opposite to §7.1 — is robust across the whole
range and is what the retraction rests on.

---

## 16. Fixing the income left tail: implemented, and it makes ρ worse

§12.5 identified a disruption state as the right fix and treated it as
expensive. **It is structurally free.** `grids.discretize_transitory` returns a
`(probs, levels)` pair consumed in exactly three places — the CPU and GPU
solvers' expectation steps and the forward pass — all of which only integrate
or sample it. Adding a low-income mass point adds no state and changes no
solver. It is now a `ModelSpec` option, `disrupt_p` / `disrupt_mult`, **off by
default** so the faithful port and every existing result are untouched.

Parameters come from §12.5's PSID measurement: probability 0.05–0.10 per wave,
multiplier 0.19–0.36. It belongs in the *transitory* shock because 77% of
disrupted households recover by the next wave.

**It works on what it was meant to fix.** Residual log income, ages 25–59:

```
arm                  sd    skew   kurt      p1      p5    min income
off               0.509   -0.00  -0.64   -1.03   -0.83         8,000
p=0.068 m=0.27    0.605   -0.52  +0.40   -1.98   -1.27         4,000
p=0.10  m=0.20    0.701   -0.85  +0.86   -2.33   -1.62         3,000
PSID              0.901   -1.83  +6.88   -3.53   -1.79            37
```

Skew and excess kurtosis both flip to the correct sign — the distribution stops
being symmetric and platykurtic — and **the share of households the model
cannot generate falls from 33.3% to 15.7%**. It does not close the gap: a
single mass point produces a spike, where PSID has a continuum of bad outcomes
reaching essentially zero income.

**But it moves the wealth moment the wrong way.** Holding θ fixed at our
estimates, ages 35–44:

```
arm                med income   c/y   med illiquid   borrow%
off                    49,000  0.990        68,000     63.8%
p=0.068 m=0.27         47,000  0.985        68,000     55.9%
p=0.10  m=0.20         46,000  0.976       132,000     46.6%
PSID                   43,353  0.822        12,882     21.3%
```

Income, c/y and the borrowing share all move **toward** PSID. Median illiquid
wealth moves **away**, nearly doubling at the stronger setting — which is
precautionary saving behaving exactly as theory says: more income risk, more
buffer. PSID households hold *less* wealth than the model already generates, so
the correct mechanism pushes the wrong direction.

**This compounds §15 rather than relieving it.** ρ is identified by the wealth
moment and is already pushed to 4.46 to suppress over-saving. Adding income
risk raises wealth further, so a re-estimated ρ would likely go **higher**, not
toward the Euler-equation consensus of ~1. The two problems are coupled: the
model cannot simultaneously generate poor households and low wealth.

**Status: implemented, tested, not adopted.** Using it requires regeneration
(~9.7 GPU-days) and forfeits the table-3 port-fidelity check (§11.6), and on
present evidence it would trade a better income distribution for a worse wealth
fit and a higher ρ. The honest recommendation is unchanged from §12.5: this is
the right next *study*, not a patch to this one. The code is in place so that
study does not have to start from scratch.

---

## 17. Strategy review: what is left to try

Prompted by "check all the strategies we can take". Three new findings came out
of the check itself, two of which change earlier conclusions.

### 17.1 The wealth gap is 2–3×, not 5–13× — another statistic mismatch

Their wealth moment is a **winsorised weighted mean** of the wealth-to-income
ratio (`regress wy_ratiohat aged*, noc`, `3_scfanalysis:195`). §15 compared it
against our **median**, and wealth is heavily right-skewed.

```
band      SCF w/debt   SCF nodebt   PSID mean   PSID median
21-30           1.22         1.66        0.41          0.09
31-40           1.87         2.80        0.83          0.24
41-50           3.38         4.61        1.49          0.64
51-60           4.65         8.07        2.63          1.47
```

Like-for-like the gap is **2–3×**, not the 5–13× a median comparison implies.
This is the third time in this audit that a moment was compared against a
differently-constructed statistic (§12.2's cardholder denominator, §11.1's
proximity-vs-truncation, now mean-vs-median).

A residual 2–3× remains. [Pfeffer et al. (2016)](https://dx.doi.org/10.3233/JEM-160421)
find SCF and PSID median net worth differ by only **6%**, so it is not a survey
artifact. Two candidates: PSID's summary wealth **excludes defined-contribution
pensions** — our `ira` variable is W22 "ANNUITY/IRA", which does not capture
employer 401(k) — and their sample is conditioned on holding a credit card,
which selects wealthier households.

### 17.2 The illiquid return is a powerful, unexamined lever

`R_gamma = 1.05` is their benchmark, and `δ·R_gamma = 1.042 > 1` is what drives
the over-accumulation §15 attributes to low ρ. Median illiquid wealth at ages
35–44, holding β and δ at our estimates:

```
  rho     R=1.02    R=1.03    R=1.04     PSID
  1.5     40,000   220,000   300,000   12,882
  2.0     40,000   156,000   236,000   12,882
  3.0     40,000   100,000   172,000   12,882
```

**At `R_gamma = 1.02` wealth appears insensitive to ρ. That reading was wrong —
see §18.** `R_free` is 1.0203, so `R_gamma = 1.02` makes the illiquid asset pay
*less* than liquid while still carrying a liquidation penalty. It is dominated,
nobody trades into it, and the flat 40,000 is simply the age-20 endowment of
`(1.4696 − 0.0549) × y0 = 39,124` sitting frozen. Insensitivity to ρ there is
the asset being economically dead, not identification passing to another
moment. Any usable `R_gamma` must exceed `R_free`.

A 2% real return is defensible as net of tax, fees and idiosyncratic risk,
where 5% is a gross long-run equity figure. **This has not been tested in
estimation**, only in simulation at fixed θ, and it is a deviation from their
calibration.

### 17.3 The strategies, with cost and evidence

| # | strategy | cost | evidence | verdict |
|---|---|---|---|---|
| 1 | `log(1−δ)` target | retrain | §13.1 — truncation 24.3% → 0%, estimates unmoved | **adopt** |
| 2 | Signed-log features | retrain | §19.1 — the member-level gain was a scoring artefact; ensemble edge is inside the noise and costs 0.13–0.20 log q | **not adopted** |
| 2a | Wider embedder (`d_model` 128, 3 layers, 64 out) | retrain | §19.3, §19.6 — improves log q, all six recovery measures and calibration together | **adopt** |
| 2b | Derived moment channels (`card_debt`, two ratios) | retrain | §19.4 — best log q of any arm, but calibration unmoved; not additive with 2a | alternative to 2a |
| 2c | Larger flow (`hidden_features`, `num_transforms`) | retrain | §19.2 — every increase loses log q and converges earlier | **refuted** |
| 2e | Card-access types + gross liquid wealth + edge-concentrated draws (option A) | **regenerate** (~4.7 GPU-days, comphs) | §24, §24.1, §26, §30 — closes most of the liquid-level misfit in simulation; targets the edge under-coverage | **prepared, awaiting launch** |
| 2d | Quasi-hyperbolic vs exponential (β ≡ 1) model comparison | **regenerate** (~2.5 GPU-days, 2 params, comphs) | §21 — out-of-sample, amortised model comparison, SBC, moment fit | **planned** |
| 3 | Lower `R_gamma` | **regenerate** | §18 — no `R_gamma > R_free` matches both moments; §17.2's reading was wrong | **refuted** |
| 4 | Income disruption | **regenerate** | §16 — fixes income tail, worsens wealth and ρ | not alone; pair with 3 |
| 5 | Add DC pensions to the PSID wealth measure | new PSID pull | §17.1, Pfeffer et al. | cheap, addresses the residual 2–3× |
| 6 | Condition PSID on cardholding | rebuild tensor | §12.2 — their sample is cardholders | cheap, partially closes 17.1 |
| 7 | Widen the ρ prior | regenerate | §15 — wealth collapses to 0 at ρ ≥ 5 | **pointless** |
| 8 | Widen the δ prior | regenerate | §12.6 — bias is 0.0015 | **pointless** |
| 9 | Denser δ sampling near 1 | regenerate | §13.1 — only 1.3% of draws above 0.998 | only alongside 1 |
| 10 | More Tauchen states | regenerate | §12.5 — adds no skew | **pointless alone** |
| 11 | Re-estimate the income AR(1) on PSID | moderate | §12.5 — Gaussian cannot produce skew | pointless alone |
| 12 | Drop illiquid wealth from the features | retrain | §15 — removes the moment that forces ρ high | diagnostic, not a fix |

> **Rows 3 and 4 no longer carry a case for regenerating — see §18**, and §19.5
> prices a plain doubling of the dataset at less than the free changes in rows 1
> and 2a. The paragraph below is kept because it states what the case *was*.

**If a regeneration is to happen, 3 + 4 together is the case for it.** They
address opposite sides of the same coupling §16 identified — the model cannot
currently generate poor households *and* low wealth. A lower return lowers
wealth; a disruption supplies the poor households; each alone makes the other
worse. Neither has been tested in estimation.

**Everything above 3 in the table is free or nearly so**, and 5 and 6 attack
the remaining data-side gap without touching the simulator. Those are worth
doing regardless of the regeneration decision.

### 17.4 Strategy 6 (cardholder conditioning) — refuted

Their sample is conditional on holding a credit card, so conditioning ours the
same way should have closed part of §17.1's residual gap. It does the opposite:

```
band      SCF w/debt   SCF nodebt   all 889   cardholders 585
21-30           1.22         1.66      0.41              0.44
31-40           1.87         2.80      0.83              0.79
41-50           3.38         4.61      1.49              1.40
51-60           4.65         8.07      2.63              2.44
```

The reason is the proxy. PSID has no possession variable, so `--require_card`
uses "ever reported card debt across seven waves" — a **borrowing** indicator.
Borrowers are less wealthy than non-borrowers, so conditioning on it selects
*down* the wealth distribution. §6's deviation 1 warned this proxy selects on
the outcome; this is that warning appearing on a moment it was not raised for.

Cheap test, clear answer, and it leaves DC pensions as the only remaining
candidate for the residual.

### 17.5 Strategy 5 (DC pensions) — well-founded, needs a new PSID pull

The extracts hold the standard wealth module only: W2 other real estate, W6
vehicles, W11 farm/business, W16 stocks, W22 annuity/IRA, W28
checking/saving and CD/bonds, W34 other assets, W39A card debt. **No
employer-pension variables.**

That is the documented gap, not an oversight in our extract. Per the
[Boston Fed study](https://www.bostonfed.org/publications/research-department-working-paper/2019/measuring-household-wealth-in-the-panel-study-of-income-dynamics-the-role-of-retirement-assets.aspx),
PSID's standard wealth summary *"does not include the value of
defined-contribution (DC) pensions"*; that information sits in a separate
**pension module**, and augmenting with it *"substantially raises the estimate
of household wealth for the typical household"* and *"brings the PSID measure
much closer to the SCF summary wealth measure."*
[Pfeffer et al. (2016)](https://dx.doi.org/10.3233/JEM-160421) reach the same
conclusion — SCF and PSID medians differ by only 6% once DC pensions are added.

**This matters more here than in a generic wealth study.** The model's illiquid
asset `Z` carries a *liquidation penalty* — `grids.liquidation_penalty`, falling
from 0.5 in youth toward 0 in retirement, explicitly a stand-in for
early-withdrawal penalties on retirement accounts. Employer DC balances are the
single largest such asset for a typical household, and our `Z` excludes them.
We are omitting the asset the model's illiquid state was designed to represent.

**Expected magnitude.** Our mean wealth-to-income at ages 31–40 is 0.83 against
an SCF target of 1.87–2.80. If DC pensions roughly double the measure for the
typical household, as the Boston Fed result implies, that lands near 1.66 —
inside the SCF range. **Strategy 5 could close most of the residual 2–3× on its
own**, which would in turn relieve the wealth moment that §15 shows is forcing
ρ to 4.46.

**What to request from the PSID Data Center**: the pension-module variables
giving the *current value of employer-provided defined-contribution accounts*
for head and spouse, for waves 2011–2023, matched to the same family-interview
IDs as the existing extracts. Those values then enter `illiquid` in
`build_psid_tensor.py` alongside `ira` (W22).

**Caveat to check on arrival.** The pension module is not fielded identically in
every wave, so coverage may be uneven across 2011–2023. If it is, the choice is
between a shorter balanced panel and imputing the gaps — and §5's rental-value
work is the precedent for how to do the latter without letting the imputation
become a function of the features being estimated on.

### 17.6 The J365411 extract is pension *income*, not pension wealth

A new extract `J365411` was supplied for §17.5. It does not contain what that
strategy needs, and the distinction is the whole point of the strategy.

```
53 variables, all of the form:
  VA PENSION OF HEAD AMT            AMOUNT NONVA RETIREMENT
  OTHER PENSION OF HEAD             AMOUNT OTR PENSION INCOME
  PENSION/ANNUITY WF AMT            AMOUNT RETIREMENT INCOME
variables matching value|balance|worth|equity|asset|accumulated:   0
```

These are **annual income flows received** from pensions, not **account
balances**. §17.5 needs the stock of defined-contribution wealth — what sits in
a 401(k) today — because that is what enters the model's illiquid state `Z`.

It also adds nothing on the income side, for three independent reasons:

- 26 of the 53 codes are **already in `tax.pkl`**.
- Our sample is aged 25–46 in 2011, so pension income is near-absent: **1.1% of
  households report any**, median 3,500 against a median household income of
  35,061.
- Pension income is inside PSID's total family income, so it is already inside
  `nasry` and therefore already inside our after-tax non-asset income feature.
  Adding it would double-count.

**What to request instead.** DC balances live in the family file's **Section P**
(pensions), not Section W (wealth) — which is why the wealth-module extract
never had them. PSID revised Section P in 2015 and streamlined it again in 2019,
so variable names differ by wave and must be looked up per year rather than
guessed. In the PSID Data Center variable search, the target is the
current-job pension question asking **how much is currently in the account**,
for head and spouse, waves 2011–2023.

Two practical notes for that pull:

1. **Check wave coverage before building.** The pension section is not fielded
   identically every wave. If 2011–2023 is unbalanced, the choice is a shorter
   balanced panel or imputation, and §5's rental-value work is the precedent for
   imputing without making the imputed value a function of the features being
   estimated on.
2. **It belongs in `illiquid`, beside `ira` (W22)** in `build_psid_tensor.py`,
   not in income — it is a stock, and the model's `Z` carries a liquidation
   penalty precisely to represent early-withdrawal penalties on such accounts.

### 17.7 Strategy 5 implemented: DC pensions narrow the gap by ~20%, not away

The `J365419` extract supplies what §17.6 asked for — **Section P**, all seven
waves, head and spouse:

```
P20  AMT IN PENSION ACCT NOW          current job's DC balance
P49  AMT NOW PREV PNSN ACCT (x2)      balances left at up to two former employers
P16  HOW BENEFIT FIGURED              plan type, which gates whether P20 applies
```

Row alignment with `tax.pkl` was verified on all seven family-interview IDs
before use rather than assumed, and the wave code map is generated from the
extract rather than hand-written — a first attempt that guessed the P49 codes by
offsetting from P20 was wrong in all seven waves and the check caught it.

**Coverage on our 889 comphs households**: 59.1% hold a DC balance in at least
one wave, 25.2% of household-waves are positive, median 18,403 among those.

**Result** (winsorised mean wealth-to-income, their moment definition):

```
band   SCF w/debt  SCF nodebt   ours    +DC   gap before   gap after
21-30        1.22        1.66   0.41   0.45         3.0x        2.7x
31-40        1.87        2.80   0.83   0.99         2.2x        1.9x
41-50        3.38        4.61   1.49   1.86         2.3x        1.8x
51-60        4.65        8.07   2.63   3.30         1.8x        1.4x
```

**§17.5 predicted DC pensions might "close most of the residual 2–3×". They do
not — they close about a fifth of it.** The prediction extrapolated the Boston
Fed finding for the typical PSID household to a sample that is comphs-only,
younger, and lower-participation. The gain grows with age (1.11× at 21–30 to
1.32× at 51–60), as balances accumulate, which is the right shape but not
enough magnitude.

It is worth keeping regardless: these are genuinely part of the illiquid state
the model represents, the floor now binds on 175 rather than 197 households in
2011 because DC balances legitimately offset other debt, and the remaining gap
is now 1.4–2.7× rather than 1.8–3.0×.

**A sentinel bug worth recording.** The DK/refused code is not constant across
waves: 2011–13 use the 9-digit 999999998/9, 2015 onward also carry the 8-digit
99999998/9. A 9-digit-only threshold let the latter through, where they
survived as ~1e8 and, once summed with a real balance, as values like
100,011,998 that no longer resemble sentinels. Caught by checking the magnitude
of the change rather than only that it ran: max added wealth was 92,014,408.
Genuine balances have a p99 of 843,200.

---

## 18. The R_gamma strategy: tested and not worth a regeneration

### 18.1 §17.2's reading was wrong

§17.2 reported that at `R_gamma = 1.02` wealth becomes insensitive to ρ, and
treated that as identification usefully passing to the consumption moment. It
is not. `R_free` is **1.0203**, so at 1.02 the illiquid asset pays *less than
liquid* while still carrying a liquidation penalty. It is dominated. Nobody
trades into it, and the flat 40,000 is the age-20 endowment,
`(1.4696 − 0.0549) × y0 = 39,124`, sitting frozen:

```
median illiquid by age, R_gamma = 1.02      age 25   age 35   age 45
  rho 1.5                                   40,000   40,000   40,000
  rho 3.0                                   40,000   36,000   40,000
for contrast, R_gamma = 1.04
  rho 1.5                                   68,000  204,000  428,000
```

Insensitivity there is the asset being economically dead. This was checkable
from the calibration constants without any GPU time, and it was the main
argument §17.3 gave for regenerating.

### 18.2 No defensible (R_gamma, ρ) pair matches both moments

Re-run with `R_gamma > R_free` only. PSID targets: median illiquid 17,014
(DC-augmented, §17.7) and comovement 0.067.

```
median illiquid, ages 35-44        comovement
 rho   R=1.025   R=1.035   R=1.04    R=1.025  R=1.035  R=1.04
 1.5   156,000   268,000  300,000      0.129    0.120   0.106
 2.5    52,000   172,000  204,000      0.140    0.141   0.140
 3.5    40,000   132,000  156,000      0.136    0.142   0.141
 4.5    56,000    56,000   60,000      0.420    0.459   0.486
```

The best wealth cell is 40,000 — still **2.4×** the target. The best comovement
cell is 0.106 — still **1.6×**. They sit in opposite corners. **§15's
specification failure is robust to the return calibration**, which is a stronger
statement than §15 could make on its own.

**What it does buy.** Moving from the baseline (`R = 1.05`, ρ = 4.46: wealth
~60,000, comovement 0.454) to `R = 1.025` with ρ ≈ 3 gives wealth 40,000 and
comovement 0.136 — the comovement error falls from **6.8× to 2.0×** and wealth
from 3.5× to 2.4×, with ρ landing near 3 rather than 4.46. Real, but not a
resolution, and it costs the port-fidelity check.

**An identification warning found along the way.** Between ρ = 3.5 and ρ = 4.5
the model changes regime: wealth stops falling and turns back up, and the
comovement jumps from ~0.14 to ~0.45. §15 saw the same discontinuity near
ρ = 5 at `R = 1.05`; a lower return moves it down. **Our estimate of 4.46 sits
essentially on that boundary**, which is a poor place for a posterior to
concentrate and may explain why ρ's between-household heterogeneity is the
fragile one (§11.3's `P = 0.597` pooled).

### 18.3 Recommendation: do not regenerate for this

§17.3 made the case for regeneration rest on `R_gamma` plus the income
disruption together. That case is now weaker on both halves:

- `R_gamma` cannot reconcile the two moments at any defensible value (§18.2).
- The disruption improves the income tail but raises wealth (§16), and wealth is
  the moment already missed by 2.4× at best.

Both interventions would forfeit the table-3 port-fidelity check that is our
evidence the implementation is correct, in exchange for a model that still
misses both target moments by ~2×. **The honest reading is that this
specification cannot represent our PSID sample, and that is the finding** —
not a defect to be tuned away with nine GPU-days.

What a regeneration *would* legitimately deliver is the §13.1 `log(1−δ)`
reparameterisation and the §13.3 log features, both of which are free, both
validated, and neither of which needs new simulations — they only need
retraining on the existing dataset.

---

## 19. Training-side strategies

Prompted by "move to the training and modelling part: find any possibility we
can change, try it, compare". Nothing here touches the simulator or the dataset,
so every arm is a retrain on the data already on disk.

**The noise floor first**, because several earlier comparisons were read against
nothing. Five seeds of `outputs/phase4/comphs_*`, identical in every argument,
varying only network initialisation and batch order:

```
             mean       sd     range
log q       4.870    0.041    [4.785, 4.921]
corr beta   0.776    0.003    [0.772, 0.778]
corr crra   0.827    0.006    [0.817, 0.831]
coverage    see 19.1          sd 0.006-0.014
```

and the SBC coverage estimates themselves carry a binomial standard error of
**0.016** on 335 draws. A coverage difference below ~0.023 between two arms is
not measurable with this SBC set, however many seeds are averaged.

### 19.1 §13.2's signed-log-feature evidence was a scoring artefact

Two independent provenance leaks, both in `ensemble_eval`, both of the class the
`_check_provenance` guard was written for and neither covered by it:

1. **The per-group SBC filter** (`compare_windows.py`, commit `a46047e`,
   2026-09-19) landed *after* the Phase 4 per-group members ran on 2026-09-17/18.
   Those members scored their calibration against all 1,000 SBC draws, of which
   roughly two thirds are `somehs` and `compco` households a `comphs`-only model
   was never trained on. The stored rank files say so outright:
   `outputs/phase4/comphs_s0/sbc_ranks_7w.npz` is `(1000, 3)`,
   `outputs/test_logfeat/w7_s0/sbc_ranks_7w.npz` is `(335, 3)`. §13.2 compared
   the first against the second.
2. **`start_high` was hardcoded** to `START_HIGH[7] = 46`, the pre-Phase 4
   window convention. Every Phase 4 member trained at 45 (§10.8), so both the
   ensembles and the members were scored on held-out and SBC windows cut one
   start age wider than training. `start_high` was already recorded in each
   member's `_config`; it simply was not checked.

Both are fixed. `start_high` is now a flag and a guarded field, and members are
scored **in place** on the sets the ensemble is scored on rather than read back
out of their own `results.json`, which records whatever scoring path was current
when that member ran. On its first outing the new `start_high` check aborted a
run of mine that would otherwise have produced numbers I was about to report.

**Rescored fully matched** — both arms at `start_high` 45, the same 335
education-filtered SBC draws, five seeds each, one code path:

```
                      levels    logfeat     diff
member log q           4.879      4.675   -0.204
member cov beta        0.891      0.864
            delta      0.835      0.838
            crra       0.879      0.861
member mean |dev|      0.032      0.046

ensemble log q         5.095      4.966   -0.129
ensemble cov beta      0.928      0.904
              delta    0.863      0.875
              crra     0.916      0.907
ensemble mean |dev|    0.027      0.012
ensemble corr b/d/r   0.790/0.789/0.841   0.782/0.790/0.845

ensembling lift       0.038/0.028/0.037   0.041/0.037/0.046
```

Three separate claims come apart.

**§13.2's member-level evidence is wrong.** The levels baseline covers
0.891 / 0.835 / 0.879, not the 0.751 / 0.715 / 0.655 that section reported as
"badly under-covering, the dangerous direction". And log features are *worse* at
member level, mean absolute deviation 0.046 against 0.032 — the opposite sign to
the one claimed.

**§13.3's mechanism argument inverts.** It reported that ensembling contributed
less on top of log features and read that as better-calibrated members having
less approximation variance to correct. Matched, ensembling lifts log features
*more* (0.041 / 0.037 / 0.046) than levels (0.038 / 0.028 / 0.037). The
log-feature members carry more approximation variance, not less.

**The ensemble-level calibration edge survives, at about half the claimed size.**
Mean absolute deviation 0.012 against 0.027, where §13.3 reported 0.010 against
0.021. Log features do land all three parameters within 0.01 of nominal while
levels over-covers β at 0.928 and under-covers δ at 0.863. But the per-parameter
differences are -0.024, +0.012, -0.009 against a **0.023 standard error on the
difference** (binomial, 335 draws, two arms), so this is a consistent direction
rather than a measured effect.

**Verdict: still do not adopt, but for the cost rather than a refutation.** The
ensemble-level direction is favourable and within noise; the price is 0.129 to
0.204 log q, worse member calibration, and — already established in §13.3 —
ρ's between-household heterogeneity ceasing to be detectable, which is a
substantive change to a reported result rather than a free improvement.

**A residual the wrong window was masking: δ under-covers.** At 0.835 the levels
members sit 4.1 binomial standard errors below nominal, and ensembling lifts δ
only to 0.863 while β and ρ both clear 0.92. `ensemble_eval`'s own closing note
is the right reading — coverage still short after ensembling is bias, not
variance. §13.1's `log(1 - δ)` transform, the one reparameterisation that
survived, is precisely a fix to δ's geometry, so it now has a second motivation
independent of the PSID truncation it was proposed for.

### 19.2 The flow is not capacity-limited

`hidden_features=50, num_transforms=5` are sbi's own defaults. They had been
carried unchanged since Phase 1 and never swept, and they size the flow for a
dataset two orders of magnitude smaller than the 152,392 rows from 19,049 panels
a single education group now supplies. The obvious guess was that they were too
small.

They are not. One seed per arm, `comphs`, identical to the baseline otherwise:

```
                       log q   corr b/d/r           cov b/d/r            epochs
baseline (50, 5)       4.870   0.776 0.780 0.827    0.901 0.870 0.881       96
flow_wide (256, 5)     4.685   0.759 0.783 0.811    0.893 0.845 0.899       73
flow_deep (50, 10)     4.799   0.769 0.776 0.822    0.893 0.830 0.869       89
flow_big (128, 8)      4.747   0.769 0.776 0.823    0.869 0.830 0.881       85
```

All three cost log q — width 0.185, depth 0.071, both together 0.123, against a
seed sd of 0.041 — and all three converge *earlier* than the baseline, which is
what over-parameterisation looks like under early stopping. Correlation and
coverage follow log q down. Width is worse than depth, and combining them is no
better than either alone.

### 19.3 The embedder *is* capacity-limited — widening it wins on every metric

The same sweep widened the summary network instead of the flow: `d_model` 64 to
128, two encoder layers to three, output 32 to 64. It is the only arm of the
capacity sweep that improved anything, and at five seeds and ensembled it
improves everything.

```
                      baseline   embed_big
member log q             4.879       4.874
member cov beta          0.891       0.878
            delta        0.835       0.839
            crra         0.879       0.860
member mean |dev|        0.032       0.041

ensemble log q           5.095       5.130
ensemble cov beta        0.928       0.913
              delta      0.863       0.878
              crra       0.916       0.910
ensemble mean |dev|      0.027       0.010
ensemble corr b/d/r  0.790 0.789 0.841   0.801 0.798 0.854
ensemble mae b/d/r  0.0953 0.0193 0.4452  0.0924 0.0188 0.4165
```

Every ensemble measure improves: log q, all three correlations, all three errors,
and coverage moves **closer to nominal on all three** parameters. ρ's mean
absolute error falls 6.4%. Per-seed the recovery gains are +0.008 / +0.009 /
+0.014 in correlation and -0.0027 / -0.0005 / -0.0278 in error against member
seed sds of 0.003-0.006 and 0.0002-0.009, so 2-3 sd each and consistent in sign
across all five seeds.

The members look slightly *worse* calibrated (mean absolute deviation 0.041
against 0.032) and the ensemble more than absorbs it. That is §19.1's mechanism
running in the intended direction: sharper members carry more approximation
variance, and ensembling is what corrects approximation variance.

**It also all but matches signed-log features on their own chosen ground, for
free.** Ensemble mean absolute deviation 0.015 here against 0.012 for log
features — log features are still marginally the better calibrated of the two —
but they pay 0.129 log q for it and this *gains* 0.035. Most of the calibration
case made in §13.2 and §13.3 is available without the cost.

So the bottleneck was never how flexible the flow is; it was **how much of the
trajectory reaches it**. A 32-number summary of a seven-wave, five-feature panel
was discarding information that a 64-number summary keeps, and no amount of
extra spline capacity downstream could recover what the embedder had already
thrown away — which is why §19.2's arms all lost.

### 19.4 Laibson et al.'s own moment definitions, appended as channels

`card_debt = 1{liquid < 0}`, `liquid / income` and `illiquid / income`, added as
three extra features. Their sixteen target moments are `[%Visa, meanVisa,
wealth|debt, wealth|no debt] x 4 age bands` — a borrowing indicator, and wealth
conditional on it, scaled by income. All three are **exact functions of columns
already in `x`**, so this cannot add information. It tests whether the flow is
spending capacity rediscovering them.

Single seed, matched to the baseline seed in every other argument:

```
arm (seed 0)   log q   corr b/d/r          mae b/d/r              epochs
base_s0        4.807   0.773 0.777 0.817   0.0998 0.0200 0.4684     96
derived        4.936   0.783 0.786 0.837   0.0957 0.0196 0.4424    156
embed_big      4.886   0.789 0.787 0.833   0.0950 0.0194 0.4319     69
derivlog       4.872   0.778 0.789 0.843   0.0984 0.0194 0.4390    121
combo          4.818   0.781 0.788 0.845   0.0961 0.0194 0.4344     73
```

`derived` has the best held-out log q of anything tried, +0.129 on the matched
seed against a member seed sd of 0.041, and it trains 60 epochs *longer* than
the baseline before converging — the opposite of §19.2's flow arms, which quit
early and landed worse. The indicator is the likely bulk of it: `1{liquid < 0}`
is a discontinuity at exactly zero, and after the embedder's global
standardisation a household at -$200 and one at +$200 differ by a hair, when the
borrowing margin β rides on is precisely the sign.

**`combo` is the informative arm.** Derived features plus the wide embedder is
*worse* than either alone on log q — 4.818 against 4.936 and 4.886 — and
converges at 73 epochs against `derived`'s 156. They are **two routes to the same
gain, not two gains**: the derived channels hand the flow the structure the
32-dim bottleneck was destroying, and the wider embedder gives that structure
room to survive the bottleneck instead. Supplying both only adds parameters.

That is also the cleanest evidence for §19.3's diagnosis. Two interventions at
opposite ends of the pipeline, each worth about the same, and not additive, is
what one underlying deficiency looks like.

`derivlog` adds signed-log features on top of `derived` and costs 0.064 log q —
a third independent arm where log features lose (§19.1).

### 19.5 The learning curve, and what a second regeneration would buy

Whether the model is short of data or short of capacity, measured directly:
retrain on a quarter and a half of the `comphs` draws. All three arms are scored
through `ensemble_eval --train_n 57344` so they sit on **one** held-out set —
`compare_windows` holds out everything above `--train_n`, so each arm's own
`results.json` scores it on a different set and those numbers are not comparable
across arms.

```
panels    log q   corr b/d/r          mae b/d/r
 4,771    3.985   0.705 0.758 0.757   0.1149 0.0212 0.5792
 9,542    4.546   0.751 0.770 0.797   0.1035 0.0205 0.5138
19,049    4.807   0.773 0.777 0.817   0.0998 0.0200 0.4684

per doubling   log q    corr β    corr δ    corr ρ
 4.8k -> 9.5k  +0.562    +0.046    +0.012    +0.039
 9.5k -> 19k   +0.261    +0.022    +0.008    +0.020
```

**Each doubling buys almost exactly half what the one before it did.** The curve
is saturating, not linear. Extrapolating one more doubling — which is another
~9.7 GPU-days of generation — gives roughly +0.13 log q, β correlation +0.011 and
ρ correlation +0.010.

Set against §19.4:

```
                                  cost              log q    corr β
another doubling of the dataset   ~9.7 GPU-days     +0.13     +0.011
--derived_features                one retrain       +0.129    +0.010
wider embedder                    one retrain       +0.035    +0.011
```

**Three appended columns deliver what nine more GPU-days of generation would
deliver.** They are not substitutes in mechanism — extra draws supply samples,
derived channels supply structure — but on every metric measured here they buy
the same amount, and one of them is free.

This also qualifies §19.2. Over-fitting at fixed data does say the network is not
the constraint, but the returns to data are already halving, so "the training set
is the binding constraint" is too strong. The better description is that the
constraint is **how the data is presented to the flow**, which is precisely what
§19.3 and §19.4 both act on and why they are not additive.

None of this touches §15 and §18, which are about the specification failing to
reproduce PSID's wealth and consumption-comovement moments at any θ. More draws
and better features both sharpen per-household recovery on simulated data;
neither makes the model fit the data.

### 19.6 What to adopt

All three arms at five seeds, ensembled, `start_high` 45, the same 335
education-filtered SBC draws, one code path:

```
                      baseline  embed_big    derived
member log q             4.879      4.874      4.914
member log q sd          0.041      0.035      0.037
member cov beta          0.891      0.878      0.893
            delta        0.835      0.839      0.843
            crra         0.879      0.860      0.879

ENSEMBLE log q           5.095      5.130      5.155
ensemble cov beta        0.928      0.913      0.928
              delta      0.863      0.878      0.875
              crra       0.916      0.910      0.925
ensemble mean |dev|      0.027      0.015      0.026
ensemble corr b/d/r  0.790 0.789 0.841   0.801 0.798 0.854   0.793 0.792 0.848
ensemble mae b/d/r  .0953 .0193 .4452   .0924 .0188 .4165   .0940 .0193 .4348
```

**Adopt the wider embedder.** `derived` takes held-out log q by a clear margin
(+0.060 against +0.035) but leaves calibration exactly where the baseline had it,
0.026 against 0.027, and its recovery gains are about half the size.
`embed_big` is the only arm that improves **all three families of measure at
once**: density fit, all six recovery statistics, and calibration from 0.027 to
0.015 — with δ's under-coverage, the specific residual §19.1 uncovered, the thing
that moves (0.863 to 0.878).

That the two arms split this way is consistent with §19.4 rather than at odds
with it. They repair one deficiency by different routes, and the routes are not
equivalent in what they leave behind: the derived channels hand the flow
better-conditioned inputs, which shows up in density; the wider embedder moves
the bottleneck itself, which shows up everywhere.

**Recommended configuration when the models are next retrained**, all three
retraining-only and none requiring new simulations:

| change | evidence | effect |
|---|---|---|
| `--d_model 128 --n_layers 3 --embed_dim 64` | §19.3, §19.6 | +0.035 log q, recovery +2-3 sd on all six, calibration 0.027 to 0.015 |
| `log(1 - δ)` estimation target | §13.1, §19.1 | δ truncation 24.3% to 0%; also the one parameter still under-covering |
| keep levels features | §19.1 | signed logs cost 0.129-0.204 log q for a calibration edge inside the noise |
| keep `hidden_features 50, num_transforms 5` | §19.2 | every increase loses |
| keep 5-seed ensembling | §19.1, §19.6 | +0.22 log q over the best member, and the only thing lifting β and ρ coverage above 0.90 |

**Not recommended:** a second regeneration on these grounds. §19.5 puts another
~9.7 GPU-days at roughly +0.13 log q and +0.011 β correlation, which the free
changes above already deliver. That is a separate question from §18's, which
asked whether a *different* specification could reproduce PSID's moments; the
answer there was also no.

---

## 20. The adopted configuration on PSID

§19.6's recommendation applied to the 889 comphs households: the wider embedder
(§19.3) and the `log(1 - δ)` estimation target (§13.1). Neither had been run
with the other before, so this is also the first test that they compose.

Three arms, all on `psid_x_educ_rental.pt` filtered to comphs, all 5-member
ensembles:

| arm | embedder | target |
|---|---|---|
| `baseline` | 64 / 2 / 32 | δ |
| `arch_only` | 128 / 3 / 64 | δ |
| `adopted_full` | 128 / 3 / 64 | `log(1 - δ)` |

```
                          baseline   arch_only  adopted_full
median of means  beta       0.8100      0.8366      0.8399
                 delta      0.9922      0.9920      0.9942
                 crra       4.4625      4.4495      4.4538
sd across hh     beta       0.0948      0.0938      0.0985
                 delta      0.0241      0.0233      0.0229
                 crra       0.9560      0.7020      0.8885
median post sd   beta       0.1530      0.1356      0.1483
                 delta      0.0108      0.0121      0.0085
                 crra       0.1766      0.2452      0.1333
90% CI covers    beta        0.557       0.418       0.496
Laibson          delta       0.664       0.732       0.559
                 crra        0.238       0.263       0.264
```

### 20.1 The δ truncation is removed

The defect §12.6 and §13.1 identified, measured the same way across all three
arms — the share of households whose δ 95th percentile sits at or above 0.9999:

```
                delta p95 >= 0.9999   median delta CI   in-box mass (median)
baseline                     14.5%           0.02512                  0.972
arch_only                    24.6%           0.02829                  0.940
adopted_full                  0.4%           0.01842                  0.974
```

**The wider embedder makes it worse before the transform makes it better.**
Sharper posteriors press harder against the wall, so `arch_only` truncates 24.6%
of households against the baseline's 14.5%. The two adopted changes are
therefore complements rather than independent options: one buys recovery and
aggravates the boundary, the other removes the boundary it is pressing against.

On the household the contour figure happens to draw first, which is a clipped
one:

```
                delta mean       p95    CI width
arch_only         0.995362  0.999908    0.023202
adopted_full      0.996922  0.999494    0.009729
```

2.4x tighter and off the wall. Every prediction §13.1 made for the transform
holds at five seeds and with the new embedder: truncation gone, no runaway (max
p95 0.999937 across all 889), in-box mass restored, and the affected households
move by ~+0.0015 rather than to 1.

### 20.2 ρ heterogeneity is not identified

> **§60 (2026-10-31):** the decomposition used here is invalid (§11.3's note). The numbers below are as computed, but they do not measure heterogeneity.

This is the substantive result, and it retracts part of §1.

`Var(true θ) = Var(posterior means) - E[posterior variance]`, bootstrapped over
households by `scripts/heterogeneity_test.py` (10,000 replicates; the two terms
are estimated on the same households and move together, so the *difference* is
resampled rather than two separate bootstraps differenced):

```
             baseline                  arch_only                adopted_full
        Var(true)  P<=0          Var(true)  P<=0           Var(true)  P<=0
beta     -0.01548  1.000          -0.01137  1.000           -0.01391  1.000
delta    +0.00020  0.000          +0.00016  0.000           +0.00019  0.000
crra     +0.41734  0.000          -0.06879  0.947           +0.30606  0.000
```

**ρ's sign flips with the configuration.** Three specifications, all defensible,
all at least as good as the baseline on simulated data, and ρ's between-household
heterogeneity is decisively present, absent, and decisively present again. The
95% intervals are `[+0.282, +0.551]`, `[-0.151, +0.015]` and `[+0.191, +0.424]`
— they do not overlap in sign.

What drives it is the ρ posterior width, which is a modelling artefact rather
than a property of households:

```
                 rho between sd   rho within sd (rms)   ratio
baseline                 0.9565                0.7054    1.36
arch_only                0.7020                0.7494    0.94
adopted_full             0.8890                0.6959    1.28
```

Because `Var(true)` subtracts the within term, an over-confident posterior
manufactures heterogeneity. `arch_only` widens ρ's posteriors by 6% and narrows
the between-household spread by 27%, and the finding vanishes; `adopted_full`
narrows them again and it returns. Nothing about the 889 households changed.

**So the honest statement is that ρ heterogeneity is not identified by this
design**, and §1's between/within ratio of 5.41 for ρ should not be read as
evidence of it. §11.3 had already found it fragile — non-significant at
`P = 0.597` in the pooled conditioned model while significant in the per-group
one — and this is the same fragility appearing under a different perturbation.

**β and δ are stable, and they answer opposite ways.** β's `Var(true)` is
negative in all three arms at `P = 1.000`: the spread in β posterior means is
*smaller* than estimation error alone would produce, so there is no detectable
β heterogeneity, confirming §11.3 under two further specifications. δ's is
positive in all three at `P = 0.000`, with `Var(true) ≈ 0.00019`, a true
between-household spread of about **0.0138**.

**The per-household contribution therefore rests on δ**, and it is small: a
between-household sd of roughly 1.4 percentage points in the annual discount
factor. That is a much narrower claim than the project has been making, and it
is the one the evidence actually supports.

### 20.3 The transform trades a boundary defect for a shape defect

SBC on the same 335 education-filtered draws. Ranks are invariant under a
monotone map, so calibration is directly comparable across parameterisations
even though held-out log q is not — `adopted_full`'s log q is in
`log(1 - δ)` space and is omitted for that reason.

```
                        baseline   arch_only   adopted_full
ensemble cov beta          0.928       0.913          0.896
ensemble cov delta         0.863       0.878          0.842
ensemble cov crra          0.916       0.910          0.899
ensemble mean |dev|        0.027       0.015          0.021
ensemble ks_p beta        0.1801      0.3814         0.2106
ensemble ks_p delta       0.1263      0.1716         0.0074
ensemble ks_p crra        0.8510      0.0892         0.1686
```

`adopted_full` puts β and ρ almost exactly on nominal — 0.896 and 0.899 — and
is the worst of the three on the one parameter it was adopted to fix. δ's rank
uniformity is rejected, and not marginally or by one seed:

```
delta member ks_p
  baseline       0.0341  0.0098  0.1294  0.2346  0.0036
  arch_only      0.0178  0.0001  0.1372  0.0606  0.0049
  adopted_full   0.0009  0.0006  0.0001  0.0038  0.0007
```

All five seeds under the transform, two to three orders of magnitude below the
scattered values the other arms give.

**§13.1 could not have detected this.** It scored held-out coverage and never
ran SBC — the same gap §19.1 found running through §13.2 and §13.3 — and
held-out θ is uniform on [0.85, 1.0], so only ~1.3% of it sits where the
transform does its work.

The mechanism is that the transform stretches the δ axis very unevenly. Most of
the prior maps into a narrow log range while the tail runs out to -13.8, so the
flow must represent a badly-conditioned density, and its rank distribution pays
for it. That is a *shape* defect over the whole prior, traded for the *boundary*
defect it removes at δ = 1.

**Neither arm dominates, and the choice depends on which defect matters.**
`arch_only` is the better-calibrated model on simulated data (mean absolute
deviation 0.015, δ ranks not rejected) and truncates a quarter of PSID
households. `adopted_full` removes the truncation, lands β and ρ on nominal, and
fails δ's rank test. Since the PSID per-household posterior is the deliverable
and truncation corrupts it directly, `adopted_full` is the right arm to *report*
— with this cost stated, not buried.

**The one surviving finding does not depend on the choice.** `Var(true δ)` is
+0.00020, +0.00016 and +0.00019 across the three arms, `P = 0.000` in every one.
The δ heterogeneity result is invariant to the whole of §19 and §20.

### 20.4 What §19.6 got wrong

§19.6 recommended `log(1 - δ)` on §13.1's evidence, which had no SBC. With SBC
the recommendation needs splitting:

| change | simulated-data verdict | PSID verdict |
|---|---|---|
| wider embedder | **adopt** — best calibration of the three, best log q, best recovery | worsens δ truncation 14.5% to 24.6% |
| `log(1 - δ)` | **costs** δ rank uniformity at all five seeds | **adopt** — truncation 24.6% to 0.4%, intervals 35% tighter |

Both are still worth taking together for the reported headline, because the two
δ defects do not cancel — they trade — and the PSID one falsifies reported
intervals while the simulated one shows up as a rank statistic over a region
PSID does not occupy. But §19.6's flat "adopt" for the transform was written
without the evidence that would have qualified it.

---

## 21. Planned: quasi-hyperbolic vs exponential discounting

**Not yet run.** Added to the plan on 2026-09-26.

**Question.** Does present bias earn its place? Train two models on PSID-shaped
simulations and compare them on the same households:

| model | parameters | discounting |
|---|---|---|
| quasi-hyperbolic (current) | β, δ, ρ | `β·δ^t` — the β-δ approximation to hyperbolic discounting |
| exponential | δ, ρ (β ≡ 1) | `δ^t` — standard time-consistent discounting |

Setting β = 1 recovers exponential discounting exactly, so the second model is
nested in the first. Laibson et al. report both on their own data: benchmark
(0.5305, 0.9891, 1.9355) and exponential (1, 0.9600, 1.4663)
(`laibson_calibration.EXPONENTIAL_PREFS`); they find the exponential model fits
their moments worse.

**What it costs.** The exponential model needs its own training set. The current
dataset draws β uniformly on [0.3, 1.0], so essentially no draw has β = 1 and it
cannot be retrained into a two-parameter model. That means a new generation run,
but a smaller one than Phase 4's:

- two parameters instead of three;
- comphs only, since the comparison is to Laibson's comphs sample;
- §19.5's learning curve: returns halve with each doubling, so ~16,384 draws at
  `M = 8` should suffice. Roughly **2.5 GPU-days**, against 9.7 for the full set.

**Comparisons, in order of how directly they answer the question:**

1. **Out-of-sample prediction** (§22's design). Infer each household's
   parameters from waves 1–5 under each model and forecast waves 6–7. If the
   exponential model forecasts as well, β adds nothing a household's own
   behaviour can detect.
2. **Amortised model comparison.** Train a classifier on simulations from both
   models to output `p(model | x)` per household (Radev et al. 2021, the
   BayesFlow model-comparison approach). NPE gives no marginal likelihood, so this
   is the NPE-native replacement for a Bayes factor. It also answers a
   household-level version: the share of households the data assign to each
   model.
3. **Calibration.** SBC for each model on its own simulations, so neither wins by
   being mis-fit.
4. **Fit to PSID moments.** Both at their inferred parameters, against the
   wealth and consumption-comovement targets of §15 and §18. The current model
   misses both by ~2×; the question is whether dropping β makes that worse.

**Free preliminary check (run 2026-09-26, current headline model).** Whether
each household's 90% β interval reaches 1:

```
90% beta interval reaches 0.99 or above      58.0% of households
90% beta interval clearly excludes 1 (<0.95)   4.5%
median household's beta 95th percentile       0.991
```

For 95% of households the data do not rule out β = 1, so the exponential model
is a live candidate at the household level. That is the same weak household-level
identification §20.2 found, seen from the other side, and it is exactly why the
comparison needs the forecasting and model-comparison tests rather than
per-household intervals.

**Watch for.** §20.2 found no detectable β heterogeneity. If the exponential
model forecasts as well, the natural reading is that β is weakly identified at
the household level in this panel, not that present bias is absent: the
population-level β of 0.84 can still differ from 1 while no single household's
data can tell.

---

## 22. Out-of-sample forecasts: do household parameters predict?

`scripts/oos_prediction.py`. A 5-wave comphs model (wide embedder, linear δ, 3
seeds) infers each of the 889 households' parameters from **waves 1–5 only**.
Each household is then started at its own observed wave-5 state — liquid and
illiquid wealth and income — and the solved model is run forward two waves, 200
times, by `twoasset.simulate_from` (tested to continue a household exactly as
`simulate` does). Every rule faces the same income shocks for a given household
(common random numbers), so differences between rules are the parameters and
nothing else. Scored with CRPS on `asinh(v / 1000)`, lower is better.

```
                        household  population   laibson  persistence
consumption    wave 6      0.298       0.336      0.353       0.280
               wave 7      0.323       0.348      0.369       0.311
liquid         wave 6      2.698       2.794      2.252       1.385
               wave 7      2.381       2.385      1.911       1.502
illiquid       wave 6      1.145       1.081      1.020       1.066
               wave 7      1.277       1.154      1.080       1.325
```

**The test that matters — household minus population:**

```
                        diff        95% CI            households better
consumption  wave 6    -0.038   [-0.048, -0.028]          61.9%
             wave 7    -0.024   [-0.032, -0.016]          59.2%
liquid       wave 6    -0.096   [-0.238, +0.050]          47.5%
             wave 7    -0.004   [-0.119, +0.113]          46.8%
illiquid     wave 6    +0.064   [-0.008, +0.135]          46.8%
             wave 7    +0.124   [+0.045, +0.201]          48.1%
all, averaged          +0.004   [-0.039, +0.049]          48.3%
```

**Averaged over targets, household-specific parameters forecast no better than
one population parameter set.** That is §20.2's heterogeneity result seen out of
sample: the per-household posteriors carry little information about a
household's future beyond what the population posterior carries.

**The exception is consumption**, where household parameters forecast about 11%
better at wave 6 and 7% at wave 7, with intervals clear of zero and about 60% of
households better off. That is the one place household-level information is
visible. For illiquid wealth at wave 7 they are slightly *worse*.

**Persistence beats every model on nearly every target** — on liquid wealth by a
wide margin (1.38 against 2.25–2.79). Started from a household's actual state,
the model makes large, lumpy wealth moves within two years (illiquid $6k to $68k,
swings of ~$20k into card debt) that real households do not. This is the
over-accumulation and lumpy illiquid adjustment §15 and §17.2 identified, now
measured directly on 889 households. The start state itself was verified to
reproduce the observed wave-5 values, so this is model behaviour, not a mapping
error.

**Laibson et al.'s parameters forecast wealth better than our own population
estimate** (liquid 2.25 against 2.79, illiquid 1.02 against 1.08 at wave 6),
while forecasting consumption worse. Their ρ of 1.94 produces less aggressive
wealth moves than our 4.5. Consistent with §15: our ρ is pulled up by wealth
*levels*, and that does not carry over to wealth *dynamics*.

**Reading.** The household-level posteriors are informative about consumption and
about little else a household does next. Improving that is a model-specification
problem — the wealth dynamics — before it is an estimation problem.

---

## 23. Is the single-household posterior width the data's limit?

Prompted by figure 10: the network was trained on this very simulator, so why is
one simulated household's posterior wide and its point estimate off the truth?

A correct posterior is only as narrow as the data allow, and one household's
seven noisy waves allow little. The test: give the model more data generated by
the same θ and see whether the posterior tightens around the truth. Every
simulated draw stores 8 independent households sharing one θ, so
`scripts/pooling_check.py` pools M of them —
`p(θ | x_1..x_M) ∝ Π q(θ | x_i) / p(θ)^(M-1)`, on a 3-D grid in the flow's
`log(1 - δ)` space with the prior's Jacobian — over 60 held-out comphs draws.

```
 M    posterior sd (rel. to M=1)    median |error|            90% coverage
       beta  delta  rho   1/sqrt(M)   beta   delta    rho      beta delta  rho
 1     1.00  1.00  1.00    1.00      0.059  0.0171  0.241      0.90  0.88  0.92
 2     0.64  0.61  0.57    0.71      0.036  0.0069  0.113      0.90  0.92  0.92
 4     0.41  0.41  0.42    0.50      0.035  0.0059  0.069      0.88  0.73  0.85
 8     0.27  0.27  0.28    0.35      0.027  0.0053  0.052      0.80  0.72  0.78
```

**The width is the data's limit.** All three posteriors tighten around the truth
as households are added: with 8 households ρ's error falls from 0.24 to 0.05 and
β's from 0.059 to 0.027. The network extracts the information; a single
household's panel does not contain much.

They tighten somewhat *faster* than `1/sqrt(M)` and coverage falls below nominal
from M = 4. That was stated as the expected caveat before the run: multiplying M
approximate posteriors multiplies their small over-confidence. It is a property
of the pooling, not of the data. A 2-draw smoke test had suggested β barely
shrinks; on 60 draws it shrinks like the others.

---

## 24. The wealth-dynamics misfit is a liquid-wealth level misfit

§22 found persistence out-forecasting the model, widely on liquid wealth. The
first hypothesis was the illiquid asset: deposits are free and it pays
`R_gamma = 1.05` against `R = 1.02`, while withdrawals pay a ~31% penalty at 45,
which predicts one-way, lumpy moves into illiquid wealth. **That is wrong.**
`scripts/wealth_dynamics.py` compares the two-year change from each household's
real wave-5 state, model against what the household actually did:

```
                        ΔZ p90    Z big up   Z down  |  ΔX median   ΔX p10
PSID                  +114,558     23.8%     30.7%  |          0    -9,830
model (population θ)   +33,524     11.1%     34.2%  |    -10,962   -29,701
```

PSID illiquid wealth moves *more* than the model's (house prices and retirement
accounts). The misfit is **liquid**: the model drains the median household by
$11,000 in two years; the median PSID household does not move.

**It is not preferences.** The drain is -9,720 with β = 1, -5,010 at ρ = 2,
-10,000 at δ = 0.995, -10,295 at Laibson et al.'s θ.

**It is a level misfit.** The model's own households sit deep in net debt:

```
ages    PSID median liquid   model median   PSID net debt   model net debt
35-39            $1              -$6,000          21%             65%
40-44            $0              -$9,000          22%             75%
45-49          $140             -$13,000          21%             83%
```

Dropped into the model at a real household's state, each household is pulled
toward the model's equilibrium. The "lumpy dynamics" are that pull.

**Why the model over-borrows, as a decomposition of a ~55-point gap:**

| piece | size | evidence |
|---|---|---|
| **Net vs gross (co-holding).** The model has one liquid account, so "carries card debt" can only mean net liquid < 0. Laibson et al.'s %Visa is a *gross* share; real households hold checking and card debt together. | ~15 pts | PSID share with any card balance 36% against 21% net-negative |
| **Cardholders vs everyone.** Their targets are shares of *cardholders*; PSID includes households without cards, and 22–44% report exactly $0 liquid, a mass the model never produces. | ~18 pts | among ever-borrowers, 54% carry a balance per wave, close to their 50–64% |
| **Our θ over-borrows relative to the calibration.** Even their targets are 50–64%; at our population θ the model produces 75–83%. | ~16–20 pts | model at our θ against `TARGET_MOMENTS` |

**The data-side fix closes only the first piece.** `build_psid_tensor.py
--liquid_def gross` enters any household with a card balance as `-card debt`,
which is what the model's X < 0 means. It raises PSID's debt share to 33–38%
and cuts the two-year drain from -$10,962 to -$9,000 — about a fifth. The
remaining two pieces need the model changed.

### 24.1 A no-card household type closes most of the rest

Piece 2 suggests a specific model change: let some households have no credit
card, so they cannot borrow. Tested in simulation at the population θ, without
regenerating: PSID households that report card debt in any wave (65.8%) are
solved as cardholders, the rest with a zero credit line. PSID liquid wealth on
the gross definition.

```
                                  PSID gross   all cardholders   card types
share in card debt, ages 40-44       36%             75%             50%
two-year liquid change, median        $0          -$9,000          -$2,412
mean |model - PSID| liquid change      —            3.15            2.62   (asinh)
```

Two thirds of the debt-share gap and three quarters of the two-year drain close,
and the liquid forecast error falls 17%, all before any retraining. The type
assignment uses a biased proxy (it misses cardholders who always pay in full),
so these are indicative, not final.

**What remains is PSID's mass at zero.** 39-54% of PSID households report under
$1,000 of liquid wealth; the model produces 7-12%. Its no-card households hold a
positive buffer rather than nothing. That may be reporting (unreported checking
balances) as much as behaviour, and is the next-largest gap.

---

## 25. Bug: every solve used the comphs credit limit

`grids.liquid_grid`, which sets each age's borrowing limit inside both the CPU
and GPU solvers, called `credit_limit(age, xjump)` **without the education
calibration**. Every solve therefore used the comphs credit limit whatever
group it was for, while the forward pass (`simulate`) used the group's own.
Found while testing §24.1, whose zero-credit households kept borrowing to
-$31,000.

**Affected:** every somehs and compco solve — the Phase 4 per-group, pooled
(`marg`) and conditioned (`cond`) models, and figures 11-14. somehs should have
almost no credit (`c0_credit` 0.0006 against comphs' 0.167) and compco more than
double (0.42). **Unaffected:** everything comphs, since comphs is the default —
the headline, §19-§23, figures 08-10 and 15. Confirmed: the calibration
self-check and all GPU tests pass unchanged after the fix.

**Why the tests missed it.** The bundle tests checked that the credit limit
*differs* between groups, and that a group's *solution* differs from comphs —
which it does anyway, because income differs. New tests pin the limit inside the
solver: a zero-credit bundle must produce no liquid position below zero, on CPU
and GPU.

**Consequence.** Every non-comphs result from Phase 4 on is from a model solved
with the wrong borrowing limit and needs regenerating before it is reported.
Their β and δ medians happen to sit close to comphs', but that cannot be
assumed to survive the fix.

---

## 26. Planned: regeneration with card-access types (option A)

**Agreed 2026-09-27. Prepared, not launched** — awaiting a decision after review of §27. Launch with `scripts/run_optionA_generation.sh`. Ready: card types in `generate_dataset.py --card_types`, the dispatch and the SBC simulations (tested: no-card draws never borrow; cardholder draws are bit-identical to before), and PSID liquid wealth on the gross definition (`psid_x_educ_rental_grossliq.pt`). A 32-draw smoke run on the full grid passed: type stored per draw, no-card households 0% in debt against 73% for cardholders, 12.4 s per draw, so 32,768 draws is ~4.7 GPU-days. **Still to do at training time:** giving the network the card type (conditioning, like `--condition_educ`) or marginalising it, and the PSID card proxy for conditioning.

- **Scope.** comphs only — the group comparable to Laibson et al.
- **Model change.** A per-draw card-access type: cardholder (comphs credit line)
  or no card (zero credit line), recorded per draw like education so the
  posterior can be conditioned on it or marginalised. Uses the §25-fixed
  solvers, so the credit limit reaches the solve.
- **Data change.** PSID liquid wealth on `--liquid_def gross`, matching what
  X < 0 means in the model.
- **Size.** ~32,768 draws at `M = 8`: each card type needs enough draws of its
  own (§19.5's learning curve). About 4.8 GPU-days at Phase 4's measured
  12.7 s per draw.
- **Before the long run.** A 256-draw smoke shard: confirm the type is recorded,
  that no-card households never borrow, and that comphs cardholder draws are
  bit-identical to the current solver.
- **Evaluation.** SBC, the §22 out-of-sample test (the target being to close
  the gap to persistence on liquid wealth), the §24 wealth-dynamics comparison,
  and the heterogeneity test.

**Expected, from §24.1 at fixed θ:** debt share at 40-44 from 75% to ~50%
(PSID gross 36%), two-year liquid drain from -$9,000 to ~-$2,400. Not addressed:
PSID's mass of households at ~$0 liquid (39-54% against the model's 7-12%).

Deferred: option B (all three groups, repairing §25's somehs and compco) until
the comphs result shows the fix works; option C (adding the β = 1 dataset of
§21) can share the run.

---

## 27. Scale-free input representations

Proposed because the absolute dollar level may matter less to behaviour than
relative quantities, and because removing it would make the model immune to the
§24 liquid-level misfit. Three arms, each matched to the wide-embedder levels
model (linear δ, comphs, same SBC draws), 5 seeds each:

| arm | input |
|---|---|
| log + row-wise | signed log, then each feature z-scored within the household |
| log + anchor | all four dollar features divided by the household's mean income, then log (income, consumption) or asinh (liquid, illiquid) |
| log + row-wise + ratios | the first arm plus mean consumption, liquid and illiquid wealth relative to mean income, as per-household constants |

**Simulated data:**

```
ENSEMBLE                  log q   corr b/d/r            mae b/d/r              cov b/d/r
levels                    5.130   0.801 0.798 0.854   0.0924 0.0188 0.4165   0.913 0.878 0.910
log + row-wise            2.226   0.541 0.635 0.682   0.1454 0.0278 0.7219   0.893 0.872 0.901
log + anchor              4.153   0.753 0.787 0.843   0.1067 0.0198 0.4474   0.910 0.860 0.878
log + row-wise + ratios   2.850   0.596 0.728 0.729   0.1376 0.0233 0.6548   0.884 0.857 0.899
```

Per-feature z-scoring destroys the ratios between features — saving rates,
wealth-to-income — that identify θ, and the log step cannot recover them; the
three ratios help (2.23 to 2.85) but also cannot restore each feature's own
relative volatility. Anchor scaling, which divides every feature by one common
number, keeps the ratios and loses much less. **Levels still win by about one
log-q point**: every comphs household shares one income profile, so a
household's income *level* locates it on the income process. All four arms are
calibrated; they differ in how much they learn.

**PSID:**

```
                  median b/d/r             in-box   90% width b/d/r       δ heterogeneity
levels            0.837 0.992 4.449        0.940    0.423 0.028 0.226     yes (P=0.000)
log + row-wise    0.731 0.939 4.374        0.993    0.592 0.127 0.495     none
log + anchor      0.761 0.956 4.478        0.993    0.541 0.108 0.199     none
row-wise + ratios 0.739 0.945 4.343        0.993    0.579 0.113 0.495     none
```

- **Robustness gain, as intended:** in-box mass rises to 0.993 — without
  absolute levels nearly every PSID household is representable.
- **δ loses its information.** Intervals widen about fourfold and the median
  slides toward the prior's centre. Patience shows up mainly in how *much*
  wealth a household holds, which these representations remove. The δ
  heterogeneity finding disappears for the same reason: not measurable, rather
  than absent.
- **ρ ≈ 4.5 survives all three**, anchor even with a narrower interval. High
  ρ is therefore not a by-product of the liquid-level misfit.

**Verdict.** Keep levels for the headline and fix the misfit in the model
(option A, §26). Log + anchor is worth keeping as a robustness check: it
reproduces ρ and the absence of β heterogeneity without relying on dollar
levels. Figures 16-18 (literature comparison for each arm against the levels
model) and 19-20 (one PSID household under anchor and under log + row-wise).

---

## 28. Anchor + income level, with static normalisation restricted

§27's anchor arm lost about one log-q point to levels. Two follow-ups, both
matched to the other representation arms (wide embedder, linear δ, comphs, same
SBC draws), 5 seeds each:

- **anchor, no static** — anchored channels enter exactly as computed, with no
  training-set standardisation; only age keeps its fixed scaling. A control for
  the concern that dividing by training-set constants harms generalisation.
- **anchor + level** — the same, plus `log(household mean income)` as one
  constant channel (`--mean_income_channel`), the only channel besides age with
  fixed training-set scaling (`--static_norm_channels age log_mean_income`,
  verified in the saved model). Anchored ratio × mean income recovers every
  dollar value (tested), so this is a **lossless re-expression of the levels
  input**: same information, different presentation.

```
ENSEMBLE (simulated)     log q   corr b/d/r            mae b/d/r              cov b/d/r    |dev|
levels                   5.130   0.801 0.798 0.854   0.0924 0.0188 0.4165   0.913 0.878 0.910  0.015
anchor (static all)      4.153   0.753 0.787 0.843   0.1067 0.0198 0.4474   0.910 0.860 0.878  0.024
anchor, no static        4.109   0.748 0.782 0.838   0.1079 0.0199 0.4513   0.913 0.869 0.893  0.017
anchor + level           5.051   0.795 0.796 0.851   0.0934 0.0190 0.4244   0.904 0.872 0.907  0.013

PSID (889 comphs)        median b/d/r          in-box   90% width b/d/r    all 3 in lit. range
levels                   0.837 0.992 4.449     0.940    0.423 0.028 0.226        82.8%
anchor, no static        0.786 0.955 4.483     0.995    0.525 0.108 0.198        50.1%
anchor + level           0.861 0.992 4.503     0.952    0.379 0.027 0.192        77.6%
```

**Static normalisation of the anchored channels is unnecessary.** With and
without it the anchor arm is identical within seed noise (4.109 against 4.153),
so the scale-free channels can go in with no training-set constants at all.

**The income level was the missing information.** One number per household
closes ~90% of the gap to levels (4.11 to 5.05 against 5.13), recovery matches
on every parameter, and calibration is the best of any arm. On PSID δ returns
fully — median 0.992, width 0.027, heterogeneity +0.00016 at P = 0.000, all as
under levels — and the β and ρ intervals are slightly narrower. Robustness to
the §24 liquid-level misfit improves only marginally (in-box 0.940 to 0.952):
with the level back, the misfit is visible again, as it must be for a lossless
re-expression.

**ρ heterogeneity flips once more:** +0.145, 95% CI [+0.045, +0.246],
P = 0.002, where levels had -0.069 at P = 0.947. A fourth configuration and a
fourth answer, strengthening §20.2: ρ heterogeneity is not identified. β
heterogeneity is absent here too (P = 1.000), as in every representation tried.

**Verdict.** Anchor + level is a legitimate alternative to levels — equivalent
information, marginally better calibrated, free of training-set constants on the
dollar channels. It is not a fix for the misfit; option A (§26) still is. Like
every arm in §27–§28 it uses linear δ, so if adopted for the headline it should
be retrained with the `log(1 - δ)` target. Figures 21 (literature comparison
against levels) and 22 (one PSID household).

---

## 29. Anchor + level with the log(1 − δ) target

§28's anchor + level arm, retrained with the `log(1 - δ)` target and matched to
the current headline model (levels + `log(1 - δ)`, wide embedder, comphs, same
held-out and SBC draws). Static standardisation on age and `log(mean income)`
only; the four anchored channels enter as computed.

```
HELD-OUT (δ space, 5 seeds)   corr b/d/r            mae b/d/r              cov b/d/r
levels + log(1-δ)             0.792 0.788 0.855   0.0935 0.0200 0.4107   0.874 0.849 0.871
anchor+level + log(1-δ)       0.789 0.792 0.853   0.0945 0.0199 0.4167   0.873 0.856 0.867

SBC (ensemble)                cov b/d/r            ks_p b/d/r              |dev|
levels + log(1-δ)             0.896 0.842 0.899   0.211 0.007 0.169        0.021
anchor+level + log(1-δ)       0.901 0.860 0.910   0.247 0.048 0.081        0.017

PSID (889 comphs)             median b/d/r         in-box   width b/d/r        δ p95 ≥ 0.9999
levels + log(1-δ)             0.840 0.994 4.454    0.974    0.457 0.018 0.221      0.4%
anchor+level + log(1-δ)       0.852 0.992 4.498    0.983    0.428 0.025 0.218      0.0%
```

**Recovery is unchanged** (every correlation within 0.004, every error within
0.006).

**δ calibration improves, partly.** §20.3 found the `log(1 - δ)` target costs δ
rank uniformity. With anchor + level, δ coverage rises from 0.842 to 0.860, the
ensemble rank test moves from p = 0.007 to p = 0.048, and member p-values from
0.0001-0.004 to 0.0001-0.042. Better, and overall mean |deviation| falls from
0.021 to 0.017, but δ still sits at the edge of rejection: the representation
eases the shape defect of §20.3 without removing it. δ's PSID intervals are
correspondingly a little wider (0.025 against 0.018), which is the honest
direction for a parameter that was over-confident.

**PSID is essentially the same.** Medians within 0.012 / 0.002 / 0.044, no δ
truncation, slightly more mass in the box (0.983), slightly narrower β intervals.
Heterogeneity: β none (P = 1.000), δ identical (+0.00019, P = 0.000), ρ
+0.097 (P = 0.012) against +0.306 — the same parameter moving again, consistent
with §20.2.

**Verdict.** A modest, consistent improvement at no cost: the same information
and PSID answers, better calibration where the headline was weakest, and no
training-set constants on the dollar channels. **Candidate to replace the
headline configuration**; the difference is small enough that the headline
numbers barely move either way. Figures 23 (literature comparison against the
current headline) and 24 (one PSID household).

---

## 30. Pre-regeneration audit and the final option A design

Done before committing ~4.7 GPU-days, to catch anything that must be decided at
generation time. The rule applied: anything that only changes how stored
simulations are *read* can be done later, because full annual panels are
stored — input representation, the δ and β target transforms, the PSID
liquid-wealth definition, observation noise, the $0 liquid mass. Only changes to
*what is simulated* had to be decided now.

### 30.1 The calibration failure is at the upper edges, where PSID households are

SBC 90% coverage by true parameter value, adopted model (§29); the same pattern
holds in every model tried:

```
beta   [0.30, 0.80) 0.949    [0.80, 0.95) 0.913    [0.95, 1.00) 0.516  (n=31)
delta  [0.85, 0.95) 0.862    [0.95, 0.98) 0.952    [0.98, 1.00) 0.707  (n=41)
rho    [0.5,  3.5)  0.936    [3.5,  4.5)  0.838    [4.5,  5.0)  0.893  (n=28)
```

The overall ~0.90 was an average of over-coverage in the interior and serious
under-coverage at the upper edges. *(§35.1: much of this, β's especially, is
what even an exact posterior shows when grouped by the true θ.)* Those edges
are where real households sit:

```
                      training draws (uniform)   PSID posterior means
delta > 0.99                  6.7%                     54.2%
delta > 0.998                 1.3%                     19.0%
rho > 4.5                    11.1%                     48.9%
beta 90% CI reaching 0.99       —                      55.7%
```

### 30.2 Fix: an edge-concentrated training proposal

`hh_npe.npe.prior.EdgeMixture`: half the draws from the uniform prior, half from
β ∈ [0.75, 1], `1 - δ` log-uniform on [1e-4, 0.05], ρ ∈ [3.5, 5]. The **inference
prior stays uniform**: a network trained on these draws learns
`q(θ|x) ∝ p(x|θ) p~(θ)`, and posterior draws are reweighted by `p/p~`
(`EdgeMixture.log_weight`). Because half the proposal is the prior, every weight
lies in (0, 2]. Tested: reweighted draws recover the uniform prior's moments and
its 6.67% share above δ = 0.99; the concentrated density integrates to one,
Jacobian included.

```
share of training draws    uniform   edge mixture
delta > 0.998                1.3%       24.8%
delta > 0.99                 6.7%       40.4%
beta > 0.95                  7.1%       13.6%
rho > 4.5                   11.1%       22.2%
```

β's edge gets only twice the draws, deliberately: β posteriors are wide, so its
edge failure is more likely the flow's difficulty with the hard bound at 1 than
too few draws. That calls for a training-side transform like `log(1 - δ)`,
which needs no regeneration.

**Required at training time:** importance reweighting in every sampler —
`psid_posterior.sample_all`, `ensemble_eval` estimation and SBC ranks — with SBC
simulations still drawn from the uniform prior, so they test the *corrected*
posterior.

### 30.3 Stored θ, and a guard against silent mispairing

Shards did not store θ; training re-derived it from the uniform Sobol sampler.
Under a new proposal, any script still calling that sampler would pair every
simulation with the wrong θ and nothing would fail. Shards now store `theta`,
and `build_windowed` refuses any θ that does not match it (tested both ways on a
real smoke shard).

### 30.4 Other simulation changes considered

| change | decision |
|---|---|
| 16 households per draw instead of 8 | **adopted** — the solve dominates, so it costs nothing (0.11 h per 32 draws either way); benefit plausible but unmeasured |
| card-access types, 50/50 | kept (§24.1, §26) |
| all three education groups | deferred — comphs only; somehs/compco need regenerating after §25 anyway, later |
| stochastic illiquid return (house prices) | not now — a new solver state variable, a large model change |
| naive vs sophisticated present-bias type | not now — halves draws per type; a separate study |
| exponential (β = 1) model | its own run (§21) |
| lower `R_gamma`, income disruption, random initial wealth, wider priors | ruled out earlier (§16, §18, Gate 2); ρ's ceiling is not binding (2.8% of intervals reach 4.9) |

### 30.5 Final design — prepared, not launched

comphs; 32,768 draws from `EdgeMixture`; 16 households per draw; card type 50/50;
the §25-fixed solvers; θ, card type and full annual panels stored per draw; SBC
(1,000 draws, uniform prior, card types) first as a gate. ~4.7 GPU-days, ~2.1 GB.
Smoke run (32 draws, full grid) passed every check. Launch:

    nohup ./scripts/run_optionA_generation.sh > logs/optionA.log 2>&1 &

---

## 31. Where does ρ ≈ 4.5 come from? Three tests

Every model estimates ρ ≈ 4.5, far above the consumption-Euler consensus (~1)
and Laibson et al.'s 1.94. Three tests, all on the adopted configuration (§29),
comphs.

### 31.1 Adding DC pension wealth to PSID: no effect

Pension balances (Section P, §17.5) spliced into the headline tensor's illiquid
wealth, so illiquid wealth is the only difference. (The separately built pension
tensor's rental imputation had recalibrated its rent growth on the 889-household
sample, 2.49% against 2.61% a year, shifting imputed consumption by up to $1,952;
splicing removes that confound.)

```
                       median b/d/r       ρ CI covers 1.94   all 3 in lit.
headline               0.852 0.992 4.498        16.9%            81.2%
with DC pensions       0.848 0.993 4.494        18.0%            82.2%
```

The 480 households with pension balances move ρ by a median of -0.001. ρ is not
an artefact of PSID omitting retirement wealth. Figures 27 (population) and 28
(household #174, whose illiquid wealth rises by $29-54k from wave 3: δ 0.9935 to
0.9968, β 0.854 to 0.819, ρ 4.53 to 4.51).

### 31.2 Without illiquid wealth in the inputs: ρ stays high but loses its precision

```
                     held-out corr b/d/r   PSID median b/d/r   ρ 90% width   ρ CI covers 1.94
adopted              0.789 0.792 0.853     0.852 0.992 4.498       0.22           16.9%
no illiquid wealth   0.702 0.747 0.789     0.832 0.995 4.241       1.56           47.6%
```

**Illiquid wealth is what pins ρ down, not what sets it high.** Without it the
median ρ is still 4.24 — the remaining series (income, consumption, liquid
wealth) also point high — but the ρ interval widens sevenfold, and nearly half
the households' intervals now include Laibson's 1.94. Recovery on simulated data
falls for all three parameters, so illiquid wealth carries genuine information,
not only misfit. δ heterogeneity is no longer detectable (P = 0.074). Figure 29.

### 31.3 ρ fixed at a known value: the data do not imply Laibson's β

A network trained with ρ as an input (log ρ, no training-set statistics)
estimates only β and δ (`scripts/rho_conditioned.py`). Knowing ρ sharpens β a
great deal on simulated data — held-out correlation 0.88 against 0.79 when ρ is
estimated jointly — so β and ρ are substantially confounded.

On PSID, per-household posterior means at each fixed ρ:

```
                         median β   median δ   β 90% width   β in lit.   δ in lit.
ρ = 1                     0.931      0.9737       0.212        47.1%       84.4%
ρ = 1.94 (Laibson)        0.901      0.9842       0.275        60.5%       85.0%
ρ = 2                     0.900      0.9848       0.281        60.7%       84.9%
ρ = 4.5 (joint estimate)  0.842      0.9960       0.429        85.9%       89.9%
```

**Lowering ρ toward Laibson's value moves β up, away from their 0.53, not
toward it.** At their own ρ of 1.94, PSID households imply β ≈ 0.90 and δ ≈
0.984: nearly no present bias. Less risk aversion means less precautionary
saving, so the observed wealth has to be explained by more patience — higher β
— rather than less. Their (β = 0.53, ρ = 1.94) combination is not what this
panel implies at any fixed ρ tested. At ρ = 4.5 the conditional model reproduces
the joint estimate (β 0.842 against 0.852), a consistency check.

The in-box mass (0.986-0.991) does not discriminate between the fixed ρ values,
so this test says what β and δ would be *given* ρ, not which ρ fits best; that
answer comes from the joint model, where 83% of households' intervals exclude
1.94. Figure 26.

### 31.4 Reading

- ρ ≈ 4.5 is **robust**: to pension wealth, to input representation (§27-§29),
  and it survives removing illiquid wealth (4.24).
- Illiquid wealth is its **main source of precision**, not the source of its
  level.
- Present bias and risk aversion **trade off**: fixing ρ at literature values
  pushes β toward 1. The panel is consistent with either high risk aversion and
  mild present bias (the joint estimate) or low risk aversion and almost none —
  never with Laibson et al.'s strong present bias at their ρ.

---

## 32. R_gamma as a fourth estimated parameter — pilot

**Proposed 2026-09-28; pilot running.** The illiquid return R_gamma, fixed at
1.05 so far, estimated per household on [1.025, 1.075] (above R_free = 1.0203,
below which the illiquid asset is dominated, §18).

**Why per block, not per draw.** The GPU solver's main efficiency is computing
each state's consumption options once and sharing them across the 16 draws
solved together; the illiquid dividend `(R_gamma - 1) Z` is part of that shared
tensor. Per-draw R_gamma would break the sharing (16x the largest array). So
R_gamma is drawn per block of 16 consecutive draws from its own Sobol stream,
and the card type per block too, keeping every batch full: **no extra GPU time
per draw**, and 2,048 distinct R_gamma values over 32,768 draws.

**Cost.** 12.4 s per draw regardless. A fourth parameter needs more draws for
the same per-parameter precision: ~32,768 (4.7 GPU-days, somewhat worse than the
three-parameter plan), ~49,152 (7.0), ~65,536 (9.4).

**The real risk is identification.** Patience and the return enter the Euler
equation roughly as δ·R_gamma; only the liquid/illiquid split separates them.
The ρ-conditioned test (§31.3) showed a confounded parameter can cost a lot
(β recovery 0.88 with ρ known, 0.79 with ρ estimated).

**Pilot.** The first 4,096 draws of the full run (~14 h), written into the final
shard directory with the final flags — the samplers are prefix-stable (tested),
so the full run continues from them. A four-parameter model (adopted
configuration) then reports held-out recovery of all four parameters and the
correlation between δ and R_gamma estimation errors (`scripts/rgamma_pilot.py`).
If R_gamma recovers, continue to the full size; if not, drop it and restart
with the three-parameter design, losing only the pilot.

**Implemented:** `PriorBox` gains optional `rgamma_low/high` (appended last, so
β/δ/ρ columns are unchanged; `PHASE3_RGAMMA`); `generate_dataset.py
--rgamma_range`; per-draw `r_gamma` in the GPU dispatch (a draw at 1.05 is
bit-identical to the old default; a higher return raises illiquid holdings);
SBC simulations with per-block R_gamma. **Pending:** the SBC smoke test waits
for the GPU (the pilot holds 15.4 of 16 GB).

### 32.1 Pilot result: R_gamma is identifiable

First 4,096 draws of the option A run (14.7 h generation), four-parameter model
in the adopted configuration, 3 seeds, held-out simulated households:

```
            corr     mae     mae / prior sd   90% coverage
beta        0.621   0.1195       0.591           0.864
delta       0.739   0.0211       0.487           0.859
rho         0.689   0.5703       0.439           0.846
R_gamma     0.636   0.0088       0.610           0.871
error correlation, delta vs R_gamma: -0.157
```

- **R_gamma recovers about as well as β**: typical error 0.0088 on a 0.05-wide
  range, 39% below the prior's, with calibration like the other parameters.
- **δ–R_gamma confounding is mild**: error correlation -0.16, the expected sign,
  far from the near-substitution the Euler-equation argument allowed for.
- **Adding R_gamma costs β, δ, ρ little.** Correlations are not comparable to
  earlier runs (half of these draws are concentrated near the edges, which
  mechanically lowers correlation), so the fair comparison is error relative to
  the prior width. There the pilot matches §19.5's three-parameter quarter-size
  run almost exactly: β 0.59 against 0.57, δ 0.49 against 0.49, ρ 0.44 against
  0.45.

SBC simulations with per-block R_gamma smoke-tested once the GPU was free: four
columns, R_gamma constant within blocks and inside the range.

**Recommendation: continue.** The pilot's 8 shards are the first 4,096 draws of
the full run; `run_optionA_generation.sh` runs the SBC simulations (~3.5 h),
then resumes generation to 32,768 draws (~4.1 more GPU-days).

### 32.2 The concentrated region, re-aimed with R_gamma free

The edge mixture's concentrated half (§30.2) was aimed at where PSID households
sat with R_gamma fixed. With R_gamma free they may move, so the pilot's
four-parameter model was applied to PSID (importance-weighted to the uniform
prior; `rgamma_pilot.py --psid_check`):

```
                               pilot (R_gamma free)   3-param headline
median beta / delta / rho      0.753 0.976 4.56        0.852 0.992 4.50
households beta >= 0.75            51%                     80%
households delta >= 0.95           77%                     90%
households rho >= 3.5              89%                     91%
```

ρ does not move. β and δ move down — partly real (a free return can carry some
of what patience carried), partly the pilot's shrinkage toward the prior centre
at 4,096 draws. Per household, PSID says little about R_gamma yet: posterior sd
0.0127 against the prior's 0.0144.

```
concentrated region                        prior volume   households inside (pilot / 3-param)
beta >= 0.75, delta >= 0.95, rho >= 3.5         4.0%              39% / 67%
beta >= 0.60, delta >= 0.92, rho >= 3.0        13.5%              85% / 87%
```

**Widened.** Still 50/50: the widened region is ~4x denser than uniform instead of
~13x, but covers 85-87% of households instead of 39-67%. The δ edge fix survives
— within the region δ is log-uniform, and 45% of its δ draws still land above
0.998 (48% before).

**The pilot draws are kept.** `SwitchedProposal`: the original mixture for draws
0-4,095, the widened one after. Verified against all 8 pilot shards (θ including
R_gamma, and the card type, reproduced exactly). Inference weights use the
empirical mix of the draws actually trained on, so `log_weight` takes the
training-set size; both parts are half uniform, so every weight stays in (0, 2]
(tested at n = 4,096, 20,000 and 32,768, recovering the uniform prior's moments).
The run's recorded config now names the switched proposal, with a `_note`
recording why; the resume check ignores `_`-prefixed documentation keys and was
dry-run against the real configuration.

The widened part holds 28,672 draws, not a power of two, so Sobol's strict
balance guarantee is weakened slightly (a 36,864-draw run would restore it, at
~14 more GPU-hours; not needed).

---

## 33. Option A's PSID input: gross liquid wealth and DC pensions

Decided 2026-09-29, while option A generates. DC pensions enter the **PSID
data** the trained model is applied to, not training (which uses simulated
households only).

Reasons to include them: the model's illiquid asset carries an early-withdrawal
penalty precisely to represent retirement accounts, so omitting DC balances
under-measures exactly that quantity; Laibson et al.'s SCF wealth includes
retirement accounts; §17.5 found they close about a fifth of the PSID-SCF wealth
gap; and §31.1 found they barely move the estimates. Caveat: 480 of 889
households report a DC balance — no plan is correctly zero, but under-reporting
cannot be excluded.

`data/processed/psid_x_comphs_optionA.pt` combines both data-side fixes as
column splices on identical households (verified): liquid wealth on the gross
definition (§24; changes 30.6% of household-waves) and illiquid wealth with DC
pensions (§31.1; 22.7%). Income, consumption and age are identical to the
headline tensor. Primary PSID input for option A; the headline tensor and each
single-fix version remain available as robustness checks.

---

## 34. Training plan for option A: β stays linear

Decided 2026-09-29. β is estimated on its linear scale. A `log(1 - β)` target
(or a logit on [0.3, 1]) is held as a **last-resort strategy**, used only if β's
upper-edge under-coverage (0.52 at β ≥ 0.95, §30.1) persists after training on
the edge-concentrated draws.

Reasons: the edge mixture already attacks that failure at its source, by
putting more training draws near β = 1; and unlike δ's tight posteriors, β's are
wide (sd ~0.14), so a log transform would turn them into long tails — the kind
of badly-conditioned density that gave the `log(1 - δ)` target its shape defect
(§20.3).

**First check after training:** SBC coverage by region, as in §30.1 — whether
β ≥ 0.95 and δ ≥ 0.98 now cover near 0.90. If β's edge still fails, test the β
transform then, as three arms (linear, `log(1 - β)`, logit) judged on edge
coverage, overall rank uniformity and held-out recovery.
*Revised in §35.1: coverage by true-θ region is not a calibration test; the
check is coverage by posterior-mean region.*

---

## 35. Option A training setup — prepared, not launched

Prepared 2026-10-03 while the last generation shards finish.
`scripts/optionA.py` (`verify`, `train`, `evaluate`, `psid`) and
`scripts/run_optionA_training.sh`, which waits for generation to exit and
refuses to train unless `verify` passes.

**Configuration.** The adopted one (§29): anchor + level inputs, `log(1 - δ)`
target, wide embedder, static standardisation on age and log mean income only.
R_gamma is a fourth target. Five seeds, ensembled. Training uses draws
0–31,743 (62 shards); the last 2 shards are held out.

**θ is read from the shards and checked.** `verify` regenerates the
`SwitchedProposal` sequence and requires the stored θ to equal it, since the
weights are only right for those draws. It also checks R_gamma and card type
are constant per block of 16, and that every panel is finite. It passes on the
61 shards written so far: 31,232 draws, cardholder share 0.509, R_gamma
1.0250–1.0750.

**Importance weights everywhere, enforced.** Every summary is weighted back to
the uniform prior (`hh_npe.evaluation.weighted`). Per draw the order is: reject
in the flow's box, invert `log(1 - δ)`, then weight in θ space.

- The checkpoint records its proposal and training size, and `load_posterior`
  refuses to load it unless the caller weights. So no older script —
  `psid_posterior`, `ensemble_eval`, the household figures, the OOS test — can
  silently report the proposal's posterior.
- The SBC rank becomes the weighted CDF at the truth.
- Tested on a toy whose "network" is the exact posterior under a proposal:
  weighted SBC is calibrated (coverage 0.90, KS passes), while unweighted SBC
  fails (KS p < 1e-6).

**Card type is marginalised.** The network never sees the card type; its
posterior integrates over it at the 50/50 generation share. PSID has no
card-access variable, and its only proxy (any reported card debt) adds nothing
the network cannot see: a household that borrows shows negative liquid wealth,
which no no-card household can. The proxy also misclassifies cardholders who
never borrow, so conditioning on it would only add bias.

### 35.1 Coverage by true-θ region is not a calibration test

An exact Bayesian posterior is calibrated on average over the prior, and
conditionally on any function of the data. It is **not** calibrated
conditionally on the true θ. At a prior edge, a wide likelihood leaves the
truth in the posterior's tail. A uniform-prior Gaussian toy, with exact
posteriors at the widths of β and δ on uniform draws:

```
                       posterior sd   coverage | truth in edge   observed (§30.1)
beta,  truth >= 0.95      0.09-0.15          0.62-0.74            0.516 (n=31)
delta, truth >= 0.98      0.010-0.025        0.80-0.90            0.707 (n=41)
by posterior-mean bin     any                0.90 in every bin
```

- **β:** roughly 55–75% of the shortfall that §30.1 reported is what an exact
  posterior would show. The rest is about 1.5 binomial standard errors.
- **δ:** perhaps a quarter to a half is inherent; a real shortfall likely
  remains.

The edge-concentrated proposal is still justified, since it puts training data
where PSID households sit, but the planned check changes:

- **The calibration check is coverage by posterior-mean region**, a function of
  the data, which an exact posterior passes at 0.90 in every bin.
- Coverage by true-θ region is still printed, for continuity, labelled as not a
  calibration test.
- The β-transform decision (§34) is made on the posterior-mean table.

### 35.2 A held-out sampling flaw, fixed here

`build_windowed` returns rows grouped by window start age, and earlier scripts
scored a prefix of the held-out rows.

- **Training scripts (first 1,024 rows):** in §29's comphs set these came from
  only **171 distinct draws**, with start ages up to 40, never 41–45.
- **`ensemble_eval` (first 2,048 rows):** 334 draws, covering all start ages.

Comparisons between arms remain fair, because every arm used the same rows.
But held-out recovery rests on fewer independent θ than the row count
suggests, and the members' numbers come from younger windows only. The SBC sets were unaffected (one window per
draw, at random ages). Option A scores **one random household per draw**.

### 35.3 What `evaluate` and `psid` report

- **SBC**, on the 1,000 uniform-prior simulations with weighted ranks: coverage
  and rank uniformity per parameter, for the ensemble and each member.
  - Recovery on the same draws (corr, mae / prior sd, contraction), comparable
    to earlier models' uniform held-out draws.
  - Coverage by posterior-mean and by true-θ region.
- **Held-out proposal draws**, scored with the network's unweighted q:
  recovery comparable to the pilot (§32.1), plus held-out log q.
- **PSID**, both consumption arms, `psid_x_comphs_optionA.pt`:
  - medians, spread and widths for all four parameters;
  - shares in the meta-analytic ranges;
  - interval coverage of Laibson et al.'s values (R_gamma: their calibrated
    1.05);
  - in-box mass and effective sample size (ESS);
  - the 4-parameter figure.

  Files keep `psid_posterior`'s format, plus `names`, so the heterogeneity test
  (now 4-parameter) and figure 08's script read them.

**Smoke test** on CPU passed end to end: 2 members, 2 epochs, 1,024 draws.
Weighted ESS was 47–60% of kept draws for PSID households, hence 4,000 draws
per household by default. Full test suite: 382 passed.

**Expected cost:** ~0.5 M training rows, 3.3× §29's. Roughly 75–100 min per
seed, about 5 h for five seeds run two at a time, plus ~30 min of evaluation.

---

## 36. Option A results

Trained 2026-10-03, 16:45–20:53 UTC, after `verify` passed on all 64 shards:
five seeds, converged after 75–103 epochs, 507,904 rows from 31,744 draws.
Evaluation is on the 1,000 uniform-prior SBC simulations (importance-weighted),
and on 1,024 held-out proposal draws with one household each.

### 36.1 Calibration: δ fixed, one β tail left

```
SBC, ensemble (weighted)     beta    delta   rho     R_gamma
90% coverage                 0.897   0.897   0.912   0.932
rank KS p                    0.164   0.407   0.018   see below
§29 headline, coverage       0.901   0.860   0.910
§29 headline, KS p           0.247   0.048   0.081
```

- **δ's calibration defect is gone.**
  - Coverage rose from 0.860 to 0.897, and the KS p-value from 0.048 to 0.407.
  - Truths at δ ≥ 0.98 now cover 0.825 (n = 126), up from 0.707 (n = 41). That
    is inside what an exact posterior shows there (0.80–0.90, §35.1).
  - The edge-concentrated proposal did what §30.2 built it for.
- **R_gamma's pooled rank test is invalid as computed.** The 1,000 SBC ranks
  share only 63 distinct R_gamma values (one per block of 16), so they are not
  independent. Taking one draw per block instead, the median KS p is 0.43, and
  it rejects at 5% in 4.8% of 2,000 random picks. Coverage 0.932 has a
  block-bootstrap 95% CI of [0.894, 0.962].
- **ρ is marginal** (KS p = 0.018). Its mean error is +0.022 (se 0.022), and
  coverage holds in every region below.
- **Members alone under-cover** (0.855–0.916); the ensemble restores 0.90, as
  before.

Coverage by posterior-mean region (the calibration check, §35.1):

```
beta     [0.3, 0.8)  0.907 (776)   [0.8, 0.95)  0.859 (220)   [0.95, 1)  — (4)
delta    [0.85,0.95) 0.886 (774)   [0.95, 0.98) 0.953 (127)   [0.98, 1)  0.909 (99)
rho      [0.5, 3.5)  0.912 (793)   [3.5, 4.5)   0.911 (146)   [4.5, 5)   0.918 (61)
R_gamma  lower third 0.943 (193)   middle       0.922 (626)   upper      0.956 (181)
```

**β's upper tail is too short where its posterior mean is high.** For the 224
draws with a posterior mean of at least 0.8:

- the truth lies above the 95th percentile 11.2% of the time instead of 5%
  (about 4 binomial standard errors);
- it lies below the 5th percentile only 2.7% of the time.

So the posterior stops short of the bound at 1, which is what §34 anticipated.
By true θ, β ≥ 0.95 covers 0.494 (n = 79), below an exact posterior's 0.62–0.74.

For PSID this matters on one side only:

- About half of households have β means above 0.78. Their upper β limits are
  somewhat too low; if anything, they are less present-biased than their
  intervals say.
- The lower limits, which decide whether Laibson et al.'s 0.53 is covered, are
  not affected.

This is §34's trigger for testing a β transform.

### 36.2 Recovery

```
SBC draws (uniform θ)      corr    mae / prior sd   contraction
beta                       0.788       0.495           0.558
delta                      0.796       0.458           0.617
rho                        0.831       0.354           0.679
R_gamma                    0.688       0.506           0.491
§29 held-out corr b/d/r    0.789 0.792 0.853

held-out proposal draws    corr    mae / prior sd   cov90    pilot (§32.1) corr, mae/sd
beta                       0.694       0.508        0.902        0.621  0.591
delta                      0.833       0.361        0.896        0.739  0.487
rho                        0.788       0.328        0.914        0.689  0.439
R_gamma                    0.764       0.466        0.915        0.636  0.610
```

- **Adding R_gamma costs β and δ nothing measurable.**
- ρ's correlation is 0.831 against 0.853. The evaluation sets differ: §29's came
  from the prefix-flawed held-out rows of §35.2.
- Eight times the pilot's draws cut every parameter's error by 14–26%.

### 36.3 PSID

40,000 draws per household (§36.4); input `psid_x_comphs_optionA.pt` (§33).

```
PSID comphs, N = 889     beta    delta    rho     R_gamma
median of means          0.784   0.9885   4.593   1.0451
§29 headline             0.852   0.9919   4.498   (1.05 fixed)
median 90% width         0.502   0.049    0.186   0.0415   (prior width 0.05)
mean in meta range       82.2%   91.5%    99.8%     —      all three 76.5% (§29: 81.2%)
CI covers Laibson        62.8%   77.2%    13.2%   92.5% (their 1.05)
```

- **β moves down by 0.07, as the pilot predicted** (§32.2): a free return
  carries part of what patience carried.
  - Several things changed at once: R_gamma free, card type marginalised, the
    gross-liquid-plus-pensions input, and edge-concentrated training. The shift
    cannot be attributed to any one of them.
- **ρ ≈ 4.6 again, with R_gamma free.** The high ρ is not an artefact of fixing
  the return.
- **ρ's PSID precision matches its precision on simulated data.**
  - SBC draws whose posterior-mean ρ is at least 4.3 have a median posterior sd
    of 0.087, a median error of 0.039 and coverage of 0.945.
  - So the tight PSID intervals are how the model behaves in that region, not
    an extrapolation. Misspecification is a separate question.
- **PSID says little about R_gamma per household.**
  - The posterior sd is 0.0130, against the prior's 0.0144 (0.0103 on simulated
    data).
  - Households lean slightly below 1.05 (median 1.045), and 92.5% of intervals
    include it.
- **Corrected-consumption arm:** β 0.773, δ 0.985, ρ 4.58, R_gamma 1.047; 68.6%
  of households have all three in the meta-analytic range.

Heterogeneity (`heterogeneity_test.py`):

```
           betw sd   within rms   Var(true)   P<=0    §29 P<=0
beta       0.109     0.154        -0.0118     1.000    1.000
delta      0.0195    0.0235       -0.00017    1.000    0.000
rho        0.580     0.581        -0.0013     0.527    0.012
R_gamma    0.0087    0.0125       -0.00008    1.000     —
```

**No parameter shows heterogeneity above estimation noise.**

- **δ:** §29's detectable heterogeneity came from its over-confident posterior.
  Once δ is calibrated, the within-household sd rises from 0.0186 to 0.0235 and
  the spread between households falls.
- **ρ:** the within term is dominated by the ~17% of households whose ρ
  posteriors are wide (90% width p90 = 3.6). The 737 households with 90% widths
  below 0.4 show no heterogeneity either (Var(true) = -0.028, P = 1.0).

Figures:
- 31: household means against the literature and the §29 headline;
- 32: all four parameters.

### 36.4 The weights cost effective sample size on PSID

- **The ESS is low on PSID.** The median ESS is 12% of kept draws, against 98%
  on the SBC simulations. (The smoke test's 47–60% came from 2-epoch networks.)
- **It is lowest near δ = 1.** Across households, corr(log ESS, mean δ) =
  -0.66. In the concentrated region 1 - δ is log-uniform, so the weight falls
  roughly in proportion to 1 - δ. A posterior spanning an order of magnitude in
  1 - δ therefore carries weights spanning one too.
- **At the old default of 4,000 draws, ESS p10 was 106.** The default is now
  40,000 draws (p10 1,069).
  - Medians and shares moved by at most 0.002 and 1 point.
  - ρ's median posterior sd doubled (0.069 to 0.138) while its 90% width did not
    (0.184 to 0.186). ρ posteriors have a tight core and a thin, long lower tail
    that 4,000 draws under-sampled.
  - So any sd-based statistic for ρ needs the larger budget.
- **`sample_weighted` now caps draws per sampling call** at 262,144 per member.
  At 40,000 draws, 256-household batches ran for more than 25 min; capped, the
  run takes 86 s.

### 36.5 Next

- **β transform (§34): screened in §37 (β stays linear), revisited on a
  fresh SBC set in §38: logit adopted, PSID restated in §39.**
- **Rerun the OOS test (§22) and the wealth-dynamics comparison on option A.**
  Household figures must resample with the weights (`weighted.resample`).

---

## 37. β-transform screen: β stays linear

Run 2026-10-04, as §34's last-resort step, triggered by §36.1's short
upper tail. Option A retrained twice more, all else equal (data, inputs,
`log(1 - δ)`, architecture, seeds 0–4), with β's flow target changed:

- `log1m`: `log(1 - β)`. This moves the wall at β = 1 to minus infinity, as
  `log(1 - δ)` did for δ. The lower wall at 0.3 stays.
- `logit`: `log((β - 0.3) / (1 - β))`. This removes both walls.

Both are capped at `1e-6` from each end, beyond every training draw.
Importance weights are still applied in θ space, after inversion. Held-out
`log q` adds the transform's Jacobian back, so all arms compare with β on its
own scale. `evaluate` now also reports which side of the interval the misses
fall on.

**Criteria, fixed before training** (`scripts/compare_beta_transforms.py`):

1. **The tail.** Where β's posterior mean is in [0.8, 0.95), the share of
   truths above the 95th percentile and the share below the 5th are each at
   most 0.075, on at least 100 draws. Linear: 0.114 above, 0.027 below.
2. **β overall.** SBC coverage in [0.88, 0.92], and rank KS p ≥ 0.05.
3. **No collateral damage.** δ, ρ and R_gamma coverage each within 0.02 of the
   linear arm's.
4. **Recovery.** β's error over the prior sd is no worse than linear's by more
   than 0.01. Held-out `log q` breaks ties.

An arm passing 1–3 replaces linear. If none does, β stays linear.

Run with `scripts/run_beta_transform_screen.sh`: ten training jobs, two at a
time, 01:04–07:55 UTC (72–98 epochs each). Evaluation and PSID (40,000 draws)
followed for each arm, then the comparison (`outputs/beta_transform_screen.json`)
and figure 33.

### 37.1 No arm passes; the tail does not move

```
                                          linear       log1m        logit
beta tail, posterior mean in [0.8, 0.95)
  n                                       220          213          226
  truth above 95th pct (5% if calibrated) 0.114        0.108        0.106
  truth below 5th pct                     0.027        0.038        0.044
  coverage, true beta >= 0.95 (n = 79)    0.494        0.532        0.544
SBC coverage / KS p
  beta                                    0.897/0.164  0.894/0.733  0.899/0.046
  delta                                   0.897/0.407  0.899/0.079  0.895/0.049
  rho                                     0.912/0.018  0.914/0.158  0.904/0.221
  R_gamma coverage (KS invalid, §36.1)    0.932        0.936        0.928
beta corr / mae over prior sd             0.788/0.495  0.793/0.488  0.787/0.497
held-out log q (beta on its own scale)    6.615        6.440        6.601

criteria: 1 tail                          no           no           no
          2 beta overall                  yes          yes          no (KS 0.046)
          3 no collateral                 yes          yes          yes
          4 recovery                      yes          yes          yes
```

- **Criterion 1 fails for both transforms.** The upper miss rate falls by at
  most 0.008, about half a binomial standard error. Neither arm passes 1–3, so
  by the rule fixed beforehand β stays linear.
- **The same draws miss in every arm.** All three arms share the SBC truths.
  - Linear misses above in 25 draws, log1m in 23 and logit in 24; 20 of these
    draws miss in all three.
  - Every miss has a true β of at least 0.95, except one in each transformed
    arm. The median is 0.993.
  - Of the 220 draws in the region, 57 have a true β of at least 0.95.
- **So whatever drives the miss rate, it is not how the flow represents β.**
  Draws with β near 1 get posterior means of 0.8–0.95 and intervals that stop
  short of the truth, whatever the output space. What the three arms share is
  the network's training, its embedding of the trajectories, the importance
  weights, and the SBC set itself. §37.3 tests these on held-out data and does
  not reproduce the miss rate.
- **Single KS p-values move a lot between arms trained on the same data.** δ
  went from 0.407 to 0.049 and ρ from 0.018 to 0.221, with coverage unchanged.
  Logit's failure of criterion 2 (0.046) sits within that spread. It does not
  change the decision, since criterion 1 already fails.
- **Linear keeps the best held-out fit** (6.615 against 6.601 and 6.440).

### 37.2 PSID: the β lower limit depends on the target

```
PSID comphs, N = 889, uncorrected    linear        log1m         logit
median of means  beta                0.784         0.767         0.768
                 delta               0.9885        0.9906        0.9883
                 rho                 4.593         4.543         4.611
                 R_gamma             1.0451        1.0451        1.0462
beta median 90% limits               0.473-0.980   0.438-0.979   0.419-0.981
beta CI covers 0.53                  62.8%         66.8%         76.0%
all three in meta range              76.5%         76.5%         78.7%
ESS p10                              1069          1102          1041
```

- **δ, ρ, R_gamma and the meta-range shares barely move.**
- **The transforms change β's lower limit on PSID, not its upper one.**
  - The median lower limit drops from 0.473 to 0.438 (log1m) and 0.419
    (logit). The share of households whose interval covers Laibson et al.'s
    0.53 rises from 62.8% to 66.8% and 76.0%.
  - On simulated data the lower side is calibrated in every arm (below-5th
    rates 0.027–0.044).
  - So on PSID the flows extrapolate differently into β's lower tail, and
    simulation cannot say which is right.
- **This revises §36.1's "the lower limits are not affected".** That held for
  the tail defect on simulated data. On PSID the lower limit carries a
  model-choice uncertainty of about 0.05. The covers-0.53 share should be
  quoted as roughly 63–76%, not 62.8%.

Figure 33: household posterior means for the three arms, with 68/95% contours.

### 37.3 Held-out diagnostic: the tail is not reproduced

`scripts/tail_diagnostic.py` (linear arm; output
`outputs/optionA/tail_diagnostic.{json,npz}`). It uses the 1,024 held-out
draws: the last two shards, all from the widened proposal, with 16 households
each and the training code path. Two checks run on the same draws:

- **The network's own `q`.** It is reweighted only from the training mixture
  to the widened proposal (weights 0.86–1.15). If `q` is right, its ranks are
  calibrated on these draws.
- **The importance-weighted posterior that SBC checks**, with each truth
  weighted by p / p~. This estimates the uniform-prior SBC on held-out data.

90% intervals are block bootstraps over blocks of 16 draws, which share R_gamma
and card type. The SBC set gets the same bootstrap.

```
beta, posterior mean in [0.8, 0.95)    n (households)  above 95th            below 5th
SBC set (uniform, 1 hh per draw)          220          0.114 (0.079-0.150)   0.027 (0.010-0.046)
held-out, q                    1 / draw   344          0.061 (0.044-0.079)   0.058 (0.042-0.076)
                               all       5385          0.050 (0.040-0.062)   0.045 (0.039-0.052)
held-out, weighted, truths p/p~ 1 / draw  256 (n_eff 125)  0.074 (0.039-0.114)   0.027 (0.010-0.048)
                               all       4095 (n_eff 2061) 0.049 (0.029-0.072)   0.033 (0.025-0.041)

coverage, true beta >= 0.95  SBC 0.494 (0.406-0.582)   held-out q 0.636 (0.583-0.685)
                             held-out weighted 0.694 (0.606-0.772)
```

- **The network is calibrated in β's upper tail on held-out data.** On 5,385
  households the upper miss rate is 0.050. Truths at β ≥ 0.95 cover 0.636,
  inside an exact posterior's 0.62–0.74 (§35.1).
- **The importance weights do not create a short tail either.** On the same
  draws, reweighted to the uniform prior, the rate is 0.049.
- **Only the SBC set shows the excess.** Its 90% interval (0.079–0.150) and the
  held-out one (0.029–0.072) do not overlap; the difference is about 2.6
  standard errors.
  - The cleanest subgroup is true β ≥ 0.95 outside the concentrated region,
    where both sets draw θ uniformly and every truth weight is 2. There the
    upper miss rate is 0.470 (0.373–0.569, 66 draws) in the SBC set against
    0.267 (0.172–0.373, 464 households from ~29 draws) on held-out.
  - 68% of the SBC set's 25 upper misses lie in that subgroup (median truth
    β 0.993, δ 0.937, ρ 2.9).
- **No mechanical difference between the two sets was found.**
  - Both use the same simulator code: no numerical simulator change between
    the SBC run (2026-09-29) and the held-out shards (2026-10-03).
  - Both cut windows with the same function (`cut_windows`).
  - Initial wealth is the SCF median for every household in both, and shocks
    are drawn independently per household from the same streams, so one
    household per draw and 16 per draw have the same distribution.
  - Income shocks are not shared across draws in either set.
  - Away from the tail the two sets agree. With posterior mean in [0.3, 0.8),
    the upper / lower miss rates are 0.041 / 0.052 in the SBC set and
    0.043 / 0.044 on held-out (weighted).
- **Reading.** Two estimates of the same quantity from the same generator
  disagree at ~2.6σ. The SBC excess may be partly chance: its tail estimate
  rests on 79 draws with β ≥ 0.95. Inverse-variance pooled, the upper miss rate
  in the region is 0.066 ± 0.011, a mild excess at most.
  - §36.1's "about 4 binomial standard errors" overstated the evidence for a
    defect.
  - The transform screen's null result fits with there being little to fix.
  - PSID's β upper limits are probably not materially too low.

### 37.4 Next

- **If the β tail matters for a claim, settle it with a fresh SBC set:** 1,000
  uniform draws with 16 households each, through `generate_dataset.py` (the
  training code path), ~3.5 h GPU. Run in §38.
- **Rerun the OOS test (§22) and the wealth-dynamics comparison on option A**,
  as in §36.5.

---

## 38. A fresh SBC set, 16 households per draw: a mild β tail excess

Run 2026-10-04, 15:27–19:10 UTC, to settle §37.3's disagreement. The first SBC
set puts truths above β's 95th percentile 0.114 (0.079–0.150) of the time where
the posterior mean is in [0.8, 0.95). The held-out draws, reweighted to the
uniform prior, give 0.049 (0.029–0.072).

**The set** (`scripts/run_sbc16.sh`):
- 1,024 uniform-prior draws (scrambled Sobol on the box), generated by
  `generate_dataset.py` with every training setting. This is the training code
  path, not `simulate_sbc_once`.
- 16 households per draw; R_gamma and card type per block of 16; same GPU
  model.
- Seed 30,000,000. Household shock streams overlap neither training nor the
  first set.
- 3.7 h on the V100; the evaluation took 2 min.

**The evaluation** (`scripts/sbc_households.py`) scores all three β arms
(linear, log1m, logit) on every household's importance-weighted posterior:
- rates and coverage over all ~16,000 households, with a bootstrap over blocks
  of 16 draws;
- KS p-values on one household per draw (one per block for R_gamma);
- figure 34: rank ECDFs against the first set's.

**Reading, fixed before the run** (`verdict` in the script). It is based on the
linear arm's upper miss rate where β's posterior mean is in [0.8, 0.95),
with its 90% interval:

- **At most 0.075, with the interval reaching 0.05:** the first set's excess
  was chance. β's upper tail is calibrated, and §36.1's defect is withdrawn.
- **At least 0.075, with the interval above 0.05:** the defect is real, and
  §37.3's held-out diagnostic missed it. The next step is to find out why.
- **Anything else:** a mild excess, reported as such.

The §37 decision (β stays linear) is revisited only if linear fails here and
a transform passes §37's criterion 1 on this set.

### 38.1 Result: the defect is real but mild

```
beta, posterior mean in [0.8, 0.95)     households (draws)   above 95th            below 5th
first SBC set (1 hh per draw)            220                 0.114 (0.079-0.150)   0.027
held-out, weighted (§37.3)               4095 (n_eff 2061)   0.049 (0.029-0.072)   0.033
fresh set   linear                       3285 (459)          0.078 (0.057-0.100)   0.037
            log1m                        3209 (459)          0.062 (0.044-0.081)   0.039
            logit                        3267 (461)          0.062 (0.044-0.081)   0.035
fresh set, linear, 1 hh per draw          197                0.071 (0.042-0.104)   0.010

fresh set                       linear        log1m         logit
coverage / KS p (1 hh per draw)
  beta                          0.899/0.844   0.898/0.681   0.905/0.404
  delta                         0.902/0.178   0.905/0.109   0.904/0.015
  rho                           0.907/0.782   0.909/0.742   0.907/0.365
  R_gamma (KS 1 hh per block)   0.904/0.596   0.904/0.502   0.898/0.382
beta coverage, mean in [0.8, 0.95)  0.885     0.899         0.904
coverage, true beta >= 0.95     0.568         0.602         0.615      (1,168 households)
beta corr / mae over prior sd   0.755/0.511   0.754/0.511   0.754/0.512
```

- **By the reading fixed beforehand, linear's defect is confirmed.** Its upper
  miss rate is 0.078, and the 90% interval (0.057–0.100) lies above 0.05.
- **It is mild, less than half the size the first set suggested.** The
  excess is 2.8 points against the first set's 6.4.
  - Coverage in the region is 0.885 against 0.90. The region holds 20% of
    households.
  - Overall, β covers 0.899 with KS p = 0.844.
- **The misses are the same kind as before.**
  - 91% of them have a true β of at least 0.95 (median 0.990).
  - Truths in [0.98, 1) cover only 0.23–0.29.
  - Posterior means shrink toward the middle of the prior by 0.14 there, the
    same in every arm.
- **The three sets need no mechanism to reconcile them.**
  - The fresh set lies 1.6 SE above the held-out estimate and 1.4 SE below the
    first set. Pooled by inverse variance, the rate is 0.071 ± 0.008.
  - The simplest reading is that the first set drew high and the held-out
    draws low.
  - So I have not searched for a cause, a departure from the "find out why"
    step fixed beforehand.
- **Both transforms cut the excess by 0.016 on the same households.**
  - The paired block bootstrap gives 90% intervals of 0.009–0.024 (log1m) and
    0.010–0.023 (logit).
  - That interval covers household sampling, not training noise; retraining
    linear with other seeds could move its rate.
  - The direction matches the first set, where the cut was 0.006–0.008.
- **Coverage at true β ≥ 0.95 rises from 0.568 to 0.602–0.615.** An exact
  posterior gives 0.62–0.74 there (§35.1).
- **The fresh set's rank ECDFs stay inside the KS band for every parameter**
  (figure 34). The first set's ρ and R_gamma curves touched or left it; its
  R_gamma band is not valid, since ranks are shared within blocks (§36.1).

### 38.2 The §37 decision, revisited: logit adopted

The trigger fixed in advance has fired: linear fails here, and both
transforms pass criterion 1. §37's criteria, on the fresh set:

```
                                                     linear   log1m   logit
1 tail: above and below 95th/5th each <= 0.075       no       yes     yes
2 beta coverage in [0.88, 0.92], KS p >= 0.05        yes      yes     yes
3 delta, rho, R_gamma coverage within 0.02 of linear —        yes     yes
4 beta mae over prior sd within 0.01 of linear       —        yes     yes
held-out log q (tie-break, §37.1)                    6.615    6.440   6.601
```

- **Under §37's rule, logit replaces linear.** An arm passing 1–3 replaces
  linear, and held-out `log q` breaks the tie between the transforms: logit
  (6.601) is level with linear (6.615), while log1m (6.440) is clearly worse.
- **Caveats on logit.**
  - It failed criterion 2 on the first set (KS p = 0.046).
  - Its δ KS p is 0.015 here, though δ coverage is a normal 0.904. Among
    twelve KS tests, one at this level or lower has about a 17% chance.
- **What switching changes is PSID's β lower limit (§37.2).**
  - The median lower limit falls from 0.473 to 0.419.
  - The share of households whose interval covers 0.53 rises from 62.8% to
    76.0%.
  - Simulated lower tails are calibrated in every arm, so simulation cannot
    say which PSID lower limit is right. Quote the 63–76% range either way.
- **Decided 2026-10-04: logit adopted**, as the rule says (§39). The
  upper-tail gain it buys is small.

Figure 34: rank ECDF minus u, per parameter, for the fresh set (one household
per draw) and the first set (linear arm), with the fresh set's KS 95% band.

### 38.3 Next

- Logit adopted; PSID restated in §39.
- **Rerun the OOS test (§22) and the wealth-dynamics comparison** on the logit
  arm (§39.2).

---

## 39. Logit β adopted: the PSID headline

> **§40 (2026-10-05):** ρ ≈ 4.6 lies where the solver loses float64 resolution;
> these numbers stand only until the data are regenerated with the fix.

Decided 2026-10-04 after §38.2. Option A's headline model is now the logit-β
ensemble:
- networks in `outputs/optionA_beta_logit`;
- PSID posteriors in `outputs/psid_optionA_beta_logit` (40,000 draws per
  household, the input of §33);
- heterogeneity in `outputs/optionA_beta_logit/heterogeneity.json`.

§36.3's linear numbers stay as the reference. Figures 31 and 32 now show the
logit arm; the linear versions are in git history at `e889a0b`.

```
PSID comphs, N = 889     beta    delta    rho     R_gamma
median of means          0.768   0.9883   4.611   1.0462
  linear (§36.3)         0.784   0.9885   4.593   1.0451
median 90% width         0.551   0.053    0.188   0.0418
  linear                 0.502   0.049    0.186   0.0415
mean in meta range       84.0%   91.8%    100.0%    —      all three 78.7% (linear 76.5%)
CI covers Laibson        76.0%   75.0%    10.2%   92.6% (their 1.05)
  linear                 62.8%   77.2%    13.2%   92.5%
```

- **β moves down by 0.016 and its intervals widen at the bottom.** The median
  lower limit is 0.419, against 0.473; the upper limit barely moves (0.981
  against 0.980).
  - So 76.0% of households' intervals include Laibson et al.'s 0.53, up from
    62.8%.
  - As §37.2 says, simulation cannot decide between the two lower limits;
    the honest statement is still about 63–76%.
- **δ, ρ and R_gamma barely move.** ρ ≈ 4.6, and 90% of household intervals
  still exclude their 1.94.
- **Corrected-consumption arm:** β 0.758, δ 0.9846, ρ 4.60, R_gamma 1.048;
  73.0% of households have all three in the meta-analytic range (linear 68.6%).
- **The weights cost the same as before:** median ESS 13% of kept draws, p10
  1,041.

Heterogeneity (`heterogeneity_test.py`):

```
           betw sd   within rms   Var(true)   P<=0    linear P<=0
beta       0.099     0.164        -0.0172     1.000   1.000
delta      0.0194    0.0244       -0.00022    1.000   1.000
rho        0.451     0.496        -0.043      0.903   0.527
R_gamma    0.0087    0.0128       -0.00009    1.000   1.000
```

**Still no parameter shows heterogeneity above estimation noise.**

Figures:
- 31: household means against the literature and the §29 headline;
- 32: all four parameters, 68/95% contours.

### 39.1 Later: a logit target for δ

Requested 2026-10-04 and deferred until the OOS rerun (§39.2) is done. δ's
target is `log(1 - δ)` (§13.1). That removes the wall at δ = 1, but not the
lower wall at 0.85.

- **Near δ = 1 the two targets are nearly the same.** Logit's slope relative to
  `log(1 - δ)` is 1.07 at δ = 0.99 and 1.15 at 0.98. So PSID's δ medians
  (~0.988) should barely move.
- **They differ near 0.85, and PSID reaches there.**
  - 24% of households have a δ lower limit below 0.90, and 6% below 0.87.
  - β's lower limits moved when logit removed β's wall at 0.3 (§37.2). The same
    could happen for δ.
- **On simulated data, δ has no tail defect to fix.** Where the posterior mean
  is in [0.85, 0.95), the upper / lower miss rates are 0.047 / 0.055 on the
  fresh set (§38.1).
- **Plan:**
  - five seeds with logit on both β and δ (~3.5 h);
  - then evaluation and PSID, judged as in §37: δ coverage and region rates
    on the §38 set, no collateral damage, held-out `log q`;
  - and what it does to PSID's δ lower limits.

### 39.2 Out-of-sample forecasts and wealth dynamics: driven by a solver artefact (§40)

Run 2026-10-04 23:07 to 2026-10-05 07:08 UTC (`scripts/run_oos_optionA.sh`).
It is §22's test with option A's model and input:
- five 5-wave members, logit β, trained with `optionA.py train --n_waves 5`;
  they see waves 1–5 only;
- parameters importance-weighted to the uniform prior;
- R_gamma per household, rounded to 0.0025 for batching;
- start state and targets from the gross-liquid-plus-pensions tensor;
- output in `outputs/oos_optionA`.

**Card access is not observed in PSID.**
- Households seen borrowing in waves 1–5 (61.4%) are cardholders.
- For the rest, the forecast mixes the two types at the weight `a / (1 + a)`,
  where `a` is the share of cardholders at the population θ who never borrow
  over the same five ages.
- At the population θ, every simulated cardholder borrows at some point
  (`a = 0` at every age). So the headline weight is identical to the §24.1
  proxy: no card unless seen borrowing.
- At weight 0.5, liquid forecasts are worse for every rule.

```
CRPS (lower is better)   household  population  laibson  persistence   §22 household / persistence
consumption  wave 6        0.331      0.344      0.353     0.279         0.298 / 0.280
             wave 7        0.350      0.354      0.374     0.311         0.323 / 0.311
liquid       wave 6        2.038      2.250      1.576     1.396         2.698 / 1.385
             wave 7        1.806      1.955      1.387     1.469         2.381 / 1.502
illiquid     wave 6        1.481      1.916      1.020     1.060         1.145 / 1.066
             wave 7        1.525      1.827      1.058     1.296         1.277 / 1.325

household minus population   diff     95% CI             households better   §22
consumption  wave 6         -0.013  [-0.022, -0.003]        53.8%           -0.038
             wave 7         -0.005  [-0.012, +0.003]        51.7%           -0.024
liquid       wave 6         -0.211  [-0.312, -0.115]        54.6%           -0.096
             wave 7         -0.149  [-0.229, -0.071]        55.3%           -0.004
illiquid     wave 6         -0.435  [-0.579, -0.292]        57.3%           +0.064
             wave 7         -0.302  [-0.434, -0.173]        59.3%           +0.124
all, averaged               -0.186  [-0.240, -0.134]        58.7%           +0.004
```

Wealth dynamics, wave 5 to 6, at the population θ (0.761, 0.976, 4.61, 1.048):

```
                                 ΔZ p10     ΔZ p90   Z big down   ΔX median   ΔX p10
PSID (what they did)            -49,055    127,337      9.9%            0     -8,281
model                          -242,488      9,341     35.9%       -8,205    -26,012
  same, rho 1.94 in place of 4.61  -5,867   63,321      1.2%            0    -16,450
Laibson et al.'s theta           -5,118     78,335      1.6%           -4    -19,604
```

At the population θ, the model's own cardholders are 84–91% in net debt at ages
35–49 (median liquid wealth −$13,000 to −$20,000). PSID gross is 33–38%.

**ρ drives every one of these results, and the population θ sits where the
solver fails (§40).**
- **ρ alone.** Changing only ρ, from 4.61 to 1.94, removes the illiquid
  drawdown. Wave-6 CRPS falls from 2.23 to 1.59 (liquid) and from 1.67 to
  1.02 (illiquid). That matches Laibson's θ, and on illiquid wealth it beats
  persistence.
- **δ and β matter little.** δ = 0.988 gives 2.18 / 1.47; β = 1 gives
  2.13 / 1.39.
- **The household rule's gain over the population rule is not yet evidence of
  household-specific information.** Households whose posterior ρ is lower sit
  nearer the part of the solver that works.
- **Not interpretable until the solver is fixed and the data regenerated.**
  - Card types do improve liquid forecasts for every rule against §22:
    Laibson's θ goes from 2.25 to 1.58.
  - But that comparison also mixes in the input change (gross liquid,
    pensions).

---

## 40. The solver loses float64 resolution at high ρ

Found 2026-10-05 while checking §39.2. It affects every dataset since Phase 3
wherever ρ ≳ 4.2, and option A's PSID estimates sit in that region.

**Mechanism.** Both solvers compute CRRA utility in dollars, as
`h * ((c / h)^(1 - ρ) - 1) / (1 - ρ)`. This is CPU `_crra`, GPU `solve_batch`,
and the bequest term.
- **The "−1" splits every period's utility into two parts:** a constant of
  order `h / (ρ - 1)`, and a variable part `(c / h)^(1 - ρ) / (1 - ρ)`.
- **At ρ = 4.6 the variable part is too small to resolve.**
  - At `c / h` = $13,000 the variable part is about 1e-15, and the
    difference between neighbouring choices is smaller still.
  - float64 resolves about 1e-16 of the constant. The value function,
    summed over 71 periods, resolves about 1e-15.
- **So choices that differ in the model tie exactly in the solver.** Ties break
  toward the lowest index: the most borrowing, then the least illiquid wealth.
- **This is SIMULATOR_SPEC's float32 failure** (borrowing inflated ~50% at
  ρ = 1.94), reached in float64 at high ρ.
- **The batch dependence noted in §10.5 is the visible symptom.** Last-bit
  differences between batch sizes flip these ties.

**Evidence** (`scripts/solver_precision_check.py batch` and `sweep`).
θ = (0.7612, 0.9759, ρ), cardholders, R_gamma 1.048. Each column
compares one ρ solved alone against the same ρ solved in a batch with the
others, followed by the model's own households at ages 40–44:

```
                                     rho 1.94   rho 3.0   rho 4.0   rho 4.6
current solver
  policy agreement, alone vs batch  x 1.000    0.995     0.287     0.825
                                    z 1.000    1.000     0.766     0.212
  share in net debt (alone)            45%      35%       29%       98%
  illiquid median (alone)            124,000  124,000   132,000        0
patched solver (constant dropped)
  policy agreement, alone vs batch  x/z 1.000  1.000     1.000     1.000
  share in net debt                    45%      35%       28%       24%
  illiquid median                    124,000  124,000   132,000   140,000
```

Dropping the constant is exact in real arithmetic, because a per-period
constant never changes a choice. Patched, the solver is batch-invariant at
every ρ and smooth in ρ. At ρ ≤ 3 it behaves exactly as the current solver
does.

**Where it starts.** Cardholders, R_gamma 1.05, ages 40–44. Each cell is the
share in net debt / illiquid median, current solver → patched solver:

```
beta, delta    rho 3.5          4.0              4.2              4.4              4.6             5.0
0.77, 0.988    31%/188k→31%/188k 31%/188k→28%/188k 37%/156k→28%/188k 57%/124k→27%/188k 95%/0→27%/188k  100%/0→25%/188k
0.95, 0.95     25%/108k→25%/108k 23%/108k→23%/116k 29%/108k→22%/116k 55%/92k→21%/116k  94%/2k→20%/124k  100%/0→19%/124k
0.50, 0.99     47%/124k→47%/124k 46%/124k→43%/124k 50%/116k→41%/132k 75%/76k→40%/132k  98%/0→38%/132k  100%/0→35%/140k
```

- **The two solvers agree up to ρ ≈ 4.0, for every (β, δ).**
- **They part at 4.2, and by 4.6 the current solver puts almost every
  cardholder in debt with no illiquid wealth.**
- **Patched, debt falls smoothly as ρ rises, as precautionary saving
  predicts.**
- **No-card households show the same failure in illiquid wealth.** They cannot
  borrow, so their debt share is 0% by construction. At β 0.77, δ 0.988 their
  illiquid median goes from $188k at ρ 3.5 to $132k at 4.4 and $0 from 4.6 on;
  patched, it stays at $172–188k. The other (β, δ) pairs fail the same way: illiquid $0
  from ρ 4.6 on, against $124–132k patched at β 0.5, δ 0.99.

**Exposure.**
- 37% of option A's 32,768 draws have ρ ≥ 4.0, and 30% have ρ ≥ 4.2. The
  edge-concentrated proposal aimed draws at where PSID lies.
- 94.5% of PSID households' ρ means are at least 4.0, and 88% of their 90%
  lower limits are too.

**What it means.**
- **Above ρ ≈ 4.2 the simulator is not Laibson et al.'s model.** It is a
  rounding artefact with a systematic bias toward borrowing and liquidation.
- **The network learned that artefact faithfully, so SBC could not see it.**
  The artefact is a deterministic function of θ and the batch configuration.
- **PSID's ρ ≈ 4.5–4.6 cannot be interpreted until the data are
  regenerated.** That covers §15, §29, §31 and §36–§39. β and δ were
  estimated jointly with ρ, so the same applies to them.
- **Results at ρ ≲ 4 are unaffected.** These include §31.3's fixed-ρ runs and
  anything at Laibson et al.'s θ.

**Fix (applied 2026-10-05, §41).** Utility is centred at mean income per adult
rather than at $1 (`ModelSpec.crra_centred`, default True; False reproduces the
old datasets bit for bit). This keeps the log limit at ρ = 1, which simply
dropping the constant would not. The original proposal was:
- Drop the constant from period and bequest utility in both solvers, keeping
  the log branch.
- Record the change in `solver_config.json`, so old and new datasets are never
  mixed.
- Tests:
  - CPU/GPU parity;
  - batch invariance at ρ = 4.6 and 5;
  - unchanged behaviour at ρ ≤ 3;
  - the Laibson moment self-check.
- Then regenerate option A (~4.7 GPU-days), retrain with logit β, and rerun
  SBC, PSID and §39.2.

---

## 41. Before regenerating: the solver fix, and two proposed changes gated

Requested 2026-10-05: before regenerating option A, check whether two changes
would work:
- the illiquid liquidation penalty as an estimated parameter;
- initial wealth drawn from PSID's range.

All checks run on the fixed solver.

### 41.1 The solver fix

The fix centres utility at the calibration's mean income per adult, `k`:

```
u = h ((c/h)^(1-ρ) - k^(1-ρ)) / (1-ρ)
```

- This differs from the textbook form only by a per-period constant, so no
  choice can move in real arithmetic.
- It keeps the variable part resolvable at high ρ, and keeps the log limit at
  ρ = 1.
- In the bequest term, the baseline is now exactly zero.
- **Where it lives:**
  - `ModelSpec.crra_centred`, default True, in both solvers. The legacy
    branches are kept literally as they were.
  - `generate_dataset.py` records `crra_centred` in `solver_config.json`. A
    shard directory from before the fix lacks the key, so resuming it under
    the fix is refused.
- **Tests:** the 123 existing solver, GPU-parity, card, R_gamma, SBC-match and
  shard tests pass with the fix as default. `tests/test_crra_centred.py` (7
  tests) checks:
  - the constant shift;
  - the log limit;
  - resolution at ρ = 4.6;
  - GPU = CPU, centred;
  - batch invariance at ρ = 4.6, centred;
  - the penalty scale.

`ModelSpec.liqpen_scale` (default 1, bit-identical) scales the penalty's age
schedule for the gate below.

### 41.2 Method

`scripts/gate_regeneration.py` uses local Fisher information at four θ points
(cardholders, R_gamma 1.05, s = 1).

- **Statistics per household:** for a 7-wave window starting at 28 or 40, and
  for each wave, log consumption, asinh liquid and asinh illiquid wealth, each
  over the household's mean income.
- **Jacobian:** central differences on the same 4,000 households and shocks.
- **Information:** `I = J' Σ^-1 J`.
- **Reported:** the Cramér–Rao sd per household, in prior-sd units. `s` has a
  prior of 0.25–1.5 times the current schedule.
- **Caveat:** these linear summaries are far coarser than what the network
  extracts, so the absolute values are pessimistic. Option A's network
  contracts β to 0.56 of its prior sd on simulated data. The comparisons are
  what this measures.

### 41.3 The liquidation penalty: not identifiable, do not estimate it

```
CR sd per household / prior sd, fixed seed   window from 28               window from 40
                                       beta  delta  rho  R_g    s     beta  delta  rho  R_g    s
mid rho (0.77, 0.988, 2.0)   4 params  1.75  0.55  2.70  1.75   -     3.52  0.28  2.78  1.46   -
                             + s       3.71  0.75  3.15  1.76  15.2   3.53  0.29  2.84  1.50  9.4
high rho (0.77, 0.988, 4.0)  4 params  4.24  0.95  5.10  1.16   -     2.55  0.44  3.20  1.01   -
                             + s       5.17  0.96  6.17  1.18  15.5   2.60  0.44  3.57  1.23  4.0
Gate 2 (0.85, 0.990, 4.5)    4 params  5.26  1.04  6.86  1.16   -     2.88  0.38  4.69  1.10   -
                             + s       6.40  1.05  7.99  1.16  14.2   2.91  0.38  4.98  1.16  4.3
present-biased (0.55, 0.975, 3.0)
                             4 params  8.38  1.99  8.07  2.84   -     5.82  1.39  5.76  1.96   -
                             + s       8.80  2.08  8.30  2.95   5.4   5.82  1.51  5.84  2.08  6.3
```

- **s is far less identified than R_gamma.** Its CR sd is 4–15 prior sds,
  2–13 times R_gamma's (1.0–2.9), which is 3–170 times less information. The
  pilot found R_gamma itself only moderately identified (§32.1).
- **Estimating it costs the other parameters.** ρ's CR sd rises 1–21%, and β's
  doubles for young windows at mid ρ.
- **Even across its whole prior, the penalty barely moves behaviour.**
  Cardholders at ages 40–44, s = 0.25 → 1.5:

  ```
  high rho:        debt 29% → 26%, illiquid median 172k → 188k, zero illiquid 9% → 3%, big 2-yr drops 0.7% → 0.2%
  present-biased:  debt 45% → 52%, illiquid median 52k → 84k,  zero illiquid 28% → 21%, big 2-yr drops 2.5% → 1.5%
  ```

  - Model households almost never liquidate (0.2–2.6% big two-year drops,
    against PSID's 9.9%).
  - So the penalty seldom binds on an observed choice. Where it does move
    anything, it moves the illiquid level, which R_gamma and β also move.
- **Verdict: keep the schedule fixed.** If a misspecified penalty is a worry
  for the other estimates, test that after regeneration as a sensitivity run
  (PSID at s = 0.5 and 1.5), not as a fifth parameter.

### 41.4 Initial wealth from PSID's range: forgotten by the mid-30s, small help at young ages

The seed is a PSID household's wave-1 (liquid, illiquid) ratio to mean income,
drawn jointly and applied at age 20.

```
persistence: sd ratio PSID seed / SCF-median seed      25-30   31-34   35-44   45-55
illiquid (four theta points)                         1.34-1.51 1.13-1.20 1.04-1.07 1.01-1.02
liquid                                               1.00-1.10 0.98-1.02 0.98-1.00 0.99-1.00

CR sd / prior sd, 4 params        window from 28: SCF seed -> PSID seed        window from 40
                                  beta          delta        rho               beta        rho
mid rho                           1.75 -> 2.39  0.55 -> 0.70  2.70 -> 3.25     3.52 -> 3.40  2.78 -> 2.69
high rho                          4.24 -> 5.86  0.95 -> 1.25  5.10 -> 6.51     2.55 -> 2.75  3.20 -> 3.17
present-biased                    8.38 -> 14.86 1.99 -> 3.28  8.07 -> 13.45    5.82 -> 5.38  5.76 -> 5.15
```

- **Gate 2 (§9.1) holds on the fixed solver.** The model forgets its age-20
  wealth by the mid-30s, slightly more slowly than on the old solver (1.04
  against 1.00 at 35–44).
- **The cost is concentrated in young windows.** For windows starting at 28,
  the CR sds of β, δ and ρ rise 20–77%, so information falls by a third to two
  thirds. For windows starting at 40 nothing changes beyond noise.
- **What it buys is a level shift toward PSID at young ages.** The model's
  young households hold far more illiquid wealth than PSID's (50/50 card
  types):

```
illiquid at 25-30         p25      p50      p75      p90
PSID (with pensions)        0    2,808   15,989   48,586
model, SCF seed     8,000-40,000  32,000-60,000  68,000-140,000  124,000-204,000
model, PSID seed        0-6,000   12,000-44,000  60,000-116,000  116,000-188,000
```

  The PSID seed closes part of that gap at 25–34 and none of it at 35–44,
  where PSID's median is 17,014 against the model's 56,000–204,000.
- **Verdict: optional.** It costs no compute (forward pass only), helps the
  level fit and robustness of windows starting before ~32, and costs those
  windows information. It does nothing for the larger problem the gate
  surfaced.

### 41.5 What the gates surfaced: the fixed model over-accumulates illiquid wealth

At every θ tried, the fixed model's households hold 3–12 times PSID comphs'
median illiquid wealth at 35–44, even with DC pensions counted, and PSID has a
mass at zero (p25 = 0) that the model rarely produces. On the old solver, high
ρ produced households with no illiquid wealth, which may be part of why PSID
mapped to ρ ≈ 4.6. On the fixed solver, high ρ produces more illiquid wealth,
not less. So after regeneration, PSID's estimates may move a long way, and:

- **The edge-concentrated proposal must be re-aimed.** Its concentrated half
  (β ≥ 0.6, δ ≥ 0.92, ρ ≥ 3; §32.2) was aimed at where PSID sat under the
  broken solver. Re-aim it from a pilot, as §32.2 did: the first 4,096 draws,
  a quick four-parameter model, and PSID's posterior on it.
- **The level misfit (§24) is the main open problem, now on the illiquid
  side.** Neither proposed change addresses it.

## 42. Laibson's fixed calibration against PSID, and the SCF first stage rerun

Requested 2026-10-05, before regenerating:
1. check every SCF-fitted parameter against PSID;
2. vary the age-20 starting wealth from PSID's range, with no initial debt;
3. make card access an input if PSID can tell it;
4. check the four points raised with the calibration table.

**Scripts.**
- `scripts/scf_first_stage.py` ports their SCF code (`2_buildmoments.do`,
  `4_initialwealth.do`, `5_examinecredlimits.do`) to Python and reruns it on
  the public SCF files. The replication package ships only 10-row stubs.
  `data/external/scf/download.sh` fetches the full public data, the summary
  extract and NBER TAXSIM for 1995–2013, plus 2016–2022 for card holding.
- `scripts/check_calibration_psid.py` is the PSID side.
- Outputs: `outputs/scf_first_stage.json` and `outputs/calibration_check.json`.

**Decision taken with this section:** couples are the primary PSID sample, and
generation stays a 2-adult model. Couples means legally married (A3 = 1) in at
least 4 of 7 waves: 409 of the 889 households, or 310 if married in all 7.
The single-adult version is in `TODO.md`.

### 42.1 The port reproduces their seed; the credit-limit curve does not reproduce

```
                                   ours       theirs
seed, total wealth / mean income   1.4425     1.4696     -1.8%
seed, liquid / mean income         0.0506     0.0549     -7.8%  (0.004 x $27,655 = $120)
credit limit / mean income at 25    0.177      0.205
                              45    0.517      0.358
                              65    0.903      0.619
```

- **Seed:** it reproduces when 1995 and 1998 use national unemployment.
  - Their code uses census-division unemployment for those years, but the
    public files carry no region (X30074).
  - Dropping the two years instead gives 1.5755, further away.
- **Credit limit:** our coefficients are stable across implicates and do not
  match theirs.
  - Their curve sits between the raw median and the raw mean of
    limit/income by age:

    ```
    age                 25     35     45     55     65     75
    theirs           0.205  0.268  0.358  0.475  0.619  0.790
    raw median       0.121  0.159  0.222  0.253  0.343  0.421
    raw fit (mean)   0.237  0.340  0.453  0.574  0.703  0.841
    + demographics   0.239  0.337  0.438  0.544  0.652  0.765
    + cohort (full)  0.177  0.341  0.517  0.704  0.903  1.113
    ```

  - The cohort step is where we and they part. A handful of very large limits
    ($1–7M) move it, and the public files may have been revised since their
    run.
  - The limit is therefore reported descriptively, not re-estimated.
- **Bug found while porting:** `Y1` and `YY1` are int16 in some years, so the
  implicate number `Y1 − 10·YY1` wrapped round and silently dropped 2010 and
  2013. They are now widened first, with an assertion.

### 42.2 The age-20 seed is an artefact of the two-head adjustment

Median total wealth / mean income at ages 20–24, comphs:

```
                                                   SCF      PSID 2011-23
raw, all households                               0.121     0.055   (1,624 heads)
raw, cardholders                                  0.133       -
raw, married                                      0.147     0.229   (207 heads)
cardholders + 2-head adjustment only              2.020
cardholders + kids only / dep. adults only        0.015 / 0.133
cardholders + unemployment only                  -0.173
cardholders + all demographics                    1.410
+ cohort 1980-84 = their seed                     1.443  (published 1.4696)
```

- **Their typical-household adjustment raises the seed tenfold.**
  - The regression of wealth/income on number of heads, across ages 20–90,
    gives b_nhead = 2.38 (implicate 1).
  - That coefficient comes from older couples' wealth. Adding it to the 56% of
    20–24-year-old cardholders who are single moves the median from 0.13 to
    1.41–2.02.
- **SCF's own young couples disagree with the seed.** Their raw median is
  0.147.
- **SCF and PSID roughly agree on young wealth:** raw medians of 0.12–0.15
  against PSID's 0.06 (all) and 0.23 (married).
- **In dollars,** the simulator starts every household with $40,641 at 20.
  The raw SCF median for young couples is about $4,000, and PSID's is about
  $6,300.
- **This explains §41.5's young-age illiquid excess.** The model's 25–30
  illiquid wealth is mostly the frozen seed: $39,124 against PSID's median
  of $2,808.
- **Verdict:** replace the fixed seed with a PSID pool, as point 2 asked:
  - married comphs heads aged 20–24, 207 persons;
  - liquid floored at 0;
  - no parameter estimated.

  PSID married young heads, ratio to model mean income:

  ```
             p10     p25     p50     p75     p90
  liquid   -0.043   0.000   0.020   0.134   0.341   (floored at 0 in the pool)
  illiquid  0.000   0.029   0.174   0.739   1.427   23% at zero
  ```

### 42.3 Credit limit and α against PSID

PSID reports balances, not limits, so the limit itself cannot be checked; what
can be checked is whether PSID borrowers fit under it. Borrowers are
gross-liquid < 0, in 2010 $:

```
                 in debt   debt p50   debt p90   model limit   beyond limit   x2.02
couples 25-34      0.47      3,620     15,610      12,000         15.8%        36.7%
        35-44      0.45      4,848     19,018      17,000         11.1%        31.3%
        45-54      0.46      5,521     19,350      23,000          7.3%        25.0%
        55-70      0.41      7,206     14,412      26,000          2.4%        19.5%
SCF 2010-13, comphs, raw CCBAL among debtors:
        25-34      0.40      1,514      8,516
        35-44      0.44      2,034     14,237
        45-54      0.47      2,288     17,221
```

- **The limit is roughly right.** 2–16% of couples' borrowing waves exceed it,
  mostly at young ages. Those waves lie outside the model's support, as they
  always have.
- **Do not apply α = 2.02 to PSID.**
  - PSID's median balance among borrowers is already 2.1–2.4 times SCF's raw
    median, and its p90 is similar.
  - The borrowing incidence also matches SCF's (0.41–0.47 against
    0.40–0.47).
  - So PSID does not under-report the way SCF does. Doubling it would put
    20–37% of borrowing waves beyond the limit.
  - This retires §6 deviation 2 as a units mismatch. PSID's raw balance is
    already on the scale of SCF × α.
- **Mean-income denominator:** SCF after-tax mean income for comphs
  cardholders is 0.92–1.15 of the model's mean income at ages 22–60, but 0.73
  at age 20. The seed and limit ratios are therefore on nearly the same scale
  as the model's income.

### 42.4 Composition and income: couples match the model's family, not its income

```
                 kids per family              adults           married
          PSID all  couples  model     PSID all  model
25-34       1.35     1.55     1.55       1.53     2.07          0.35
35-44       1.30     1.69     1.66       1.82     2.28          0.47
45-54       0.57     0.83     0.70       2.06     2.50          0.50
55-70       0.18     0.19     0.08       2.01     2.31          0.43

median after-tax income (2010 $)
          all 889   couples   not couples   model (exact median)
25-34      31,137    48,940      23,065         39,000 (age 30)
35-44      43,353    65,356      26,917         50,000 (age 40)
45-54      45,753    74,186      28,239         52,000 (age 50)
55-70      40,280    67,897      28,909         47,000 (age 58)
```

- **The IPUMS kids profile is right for couples.**
- **Income is where couples depart:** they earn 1.25–1.43 times the model's
  median, and singles 0.54–0.61 times.
  - §3's validation, "simulated median income matches PSID", held only for
    the mixed sample.
  - Couples' incomes stay inside the model's support: the top Tauchen state is
    1.94 times the mean.
  - The anchor + level inputs carry log mean income, so the network sees the
    level. The calibrated income profile still describes an average PSID
    1982–91 household with spouse = 2, which is poorer than today's married
    comphs couples.
- **We do not change the income process** (§12.5's reasons hold). It is a
  caveat for the couples headline.

### 42.5 Card access: PSID cannot observe it, but it bounds it

- **PSID has no possession question.**
  - W38A asks only whether the household has card debt.
  - SCF does ask: X410 for any credit card, and X7973 for a bank-type card,
    the only possession question from 2016 on.
  - Codebook scan: see 42.6.
- **What PSID does give:** a household that ever reports card debt is a
  cardholder for certain, because the model's no-card type cannot borrow.
  - That is 66.5% of all 889 and **79.5% of couples**.
  - It is a lower bound on the cardholder share.
- **SCF holding rate:** bank-card holding for comphs couples aged 25–54 in
  2016–2022 is 0.65–0.86.
- **Implication for the card prior π:**
  - For couples, π lies in about 0.80–0.86.
  - At most (0.86 − 0.795)/0.205 ≈ 32% of never-borrowing couples are
    cardholders.
  - The current network integrates card type at the 50/50 generation share,
    which is far too low for couples.
- **Plan (point 3):**
  - Condition the network on card.
  - Give households with any debt card = 1, exactly.
  - Give never-borrowers card = 1 with a probability from a classifier
    trained on simulated never-debt windows, shifted to π.
  - Report the cardholder-conditional posterior, which is like-for-like with
    Laibson's cardholder sample. Generation already records card per draw,
    so this is training-side only.

### 42.6 PSID codebook scan for a possession variable

All CARD/CREDIT labels in the 2011–2023 family-file codebooks, scanned with
the `PSID_DATA.md` recipe.
- **Every wave** has only W38A (has card debt) and W39A (amount), plus their
  imputation and accuracy flags.
- **Two one-off items:**
  - 2019 `GSD11 WTR USED CREDIT CARD MORE OFTEN` (ER72984);
  - 2021 `GCOVID10 HOW MNG FINAN - USE CREDIT CARD` (ER79056).

  A "yes" to either implies a card, but each is asked in one wave only and
  probably only of a sub-population. It could confirm cardholding for a few
  never-borrowers. Not pursued now, as it needs a new PSID pull.
- **Conclusion:** PSID has no possession variable. Card access stays a
  probability for households with no debt (§42.5).

### 42.7 Verdicts on the four points raised with the calibration table

1. **Starting illiquid wealth: replace it.** The seed is a two-head-adjustment
   artefact, about 10 times both SCF's and PSID's raw young-couple medians
   (§42.2). Use the PSID married-young pool, with liquid ≥ 0.
2. **Return spread (R_gamma against R): no PSID check is possible.** Keep
   R_gamma estimated on 1.025–1.075. The pilot checks for pile-up at the lower
   edge and widens it to 1.021 if needed, which must stay above R = 1.0203.
3. **Household composition: the largest mismatch.**
   - At 35–44, married households hold $62,871 median illiquid (15% at
     zero); unmarried households hold $3,465 (40% at zero).
   - §41.5's "over-accumulation" is largely a comparison against
     single-adult households the model does not describe.
   - Couples are now the primary sample, and the single-adult type is in
     `TODO.md`.
4. **Penalty and home equity: keep them.** SCF wealth also includes home
   equity, so PSID's illiquid definition matches the one their targets and
   seed use. The penalty barely moves behaviour (§41.3); test it as a
   sensitivity after regeneration.

**Next:**
- the couples PSID tensor and the seed pool (generation code);
- the 4,096-draw uniform pilot;
- re-aim the proposal from couples' posteriors;
- the full regeneration, after a go;
- training with card conditioning.

## 43. Option A2: couples, a PSID seed pool, and the pilot

Agreed 2026-10-05. This is the regeneration design after §40–42. Generation
stays the option A process:
- comphs only;
- card types 50/50;
- R_gamma on 1.025–1.075, drawn per block of 16;
- 16 households per draw;
- full grid, with panels stored.

Three things change.

1. **The fixed solver:** utility is centred at mean income (§40–41).
2. **Starting wealth is drawn from a PSID pool.** It replaces the single SCF
   seed (§42.2).
   - The pool is 207 PSID married comphs heads aged 20–24 (2011–2023), under
     Laibson et al.'s filter, one row per person at the youngest age seen.
   - Each row is the joint (liquid, illiquid) ratio to model mean income at
     the person's own age. Liquid is gross and **floored at 0**, so no
     household starts in debt. Illiquid includes DC pensions, net of
     non-card debt, floored at 0.
   - Liquid: median 0, p90 0.31, 53% at zero. Illiquid: median 0.157,
     p90 1.29, 26% at zero.
   - Households are drawn with replacement, keyed on the draw index, from a
     stream separate from income, so income paths are unchanged.
   - Nothing is estimated.
   - Built by `scripts/build_couples_inputs.py` as
     `data/processed/seed_pool_couples.npz`; PSID-derived, never committed.
3. **The PSID headline sample is couples:**
   `data/processed/psid_x_comphs_couples.pt`.
   - 409 households married in at least 4 of 7 waves, of which 310 are
     married in all 7.
   - Built as a row subset of the option A tensor, so x is unchanged.
   - `married_waves` is stored with it.

**Code.**
- `dispatch.simulate_batch_twoasset_gpu(init_pool=...)` and
  `draw_initial_wealth`.
- `generate_dataset.py`:
  - `--init_pool`: the pool's sha256 and size go into `solver_config.json`,
    so a resume under another pool, or under none, is refused;
  - `init_wealth` is stored per shard;
  - `--max_draws`: stop after a prefix of the run.
- `compare_windows.simulate_sbc_once(init_pool=...)`.
- `optionA.py`: reads the uniform pilot shards and checks `init_wealth` in
  `verify`.
- `tests/test_init_pool.py`, 6 tests:
  - draws are keyed on the draw;
  - no pool gives the default path, bit for bit;
  - the pool moves the start and leaves income and income states identical;
  - age-20 liquid is ≥ 0 and illiquid lands on the drawn grid point;
  - a draw's households don't depend on its batch;
  - end to end: seeds stored, `--max_draws` honoured, and a resume under
    another pool, or none, is refused.

**Pilot.** `scripts/run_optionA2_pilot.sh` generates the first 4,096 of
32,768 draws (`--max_draws 4096`), uniform on the prior box, into
`data/processed/optionA2_dataset_shards`. It takes about 14 h. The rest of the
run waits for the concentrated region to be re-aimed from couples'
posteriors. Switching then is a documented `solver_config` change, verified
to reproduce these shards, as in §32.2.

The Sobol θ prefix and the per-block R_gamma and card draws are prefixes of
the full run's sequences (checked).

The pilot model:
- `optionA.py train --shards data/processed/optionA2_dataset_shards
  --beta_transform logit`;
- 6 training shards, 2 held out;
- then `psid --x data/processed/psid_x_comphs_couples.pt`.

**Checks before launch.**
- **Full test suite:** 432 passed, 5 skipped.
- **Smoke test on the full grid:** 32 draws, M = 16, with the pool; 13.0 s per
  draw.
  - Seeds are stored: 512 × 2, all ≥ 0, 55% with zero liquid.
  - Age-20 liquid is ≥ 0.
  - No-card draws never go below −$1,000, the known one-step rounding of
    cash minus income.
  - R_gamma and card are constant within blocks.
- **Launched** 2026-10-05 15:03 UTC, log in `logs/optionA2_generation.log`.

### 43.1 Initial income from PSID too (requested 2026-10-05)

The model's age-20 income is `exp(mean log income + persistent state +
transitory)`. The persistent state is drawn from the stationary distribution
of the 3-state Tauchen chain: low (−0.661) 24.5%, middle 51%, high 24.5%. It
is now drawn from the same PSID person as the wealth seed.

**The pool's third column.** For each person:
- **Income:** log after-tax non-asset income in their pool wave, via TAXSIM
  exactly as the panel. `taxsim_run.after_tax` is factored out for reuse.
- **Deflation:** to 2010 $, at the income year.
- **Floor:** $1,000. Two persons fall below it.
- **Reference:** the model's mean log income at the person's age is
  subtracted.

```
                      p10     p25     p50     p75     p90
log income vs model  -0.626  -0.136   0.190   0.581   0.796
```

The median young couple's after-tax income is $33,831. Their log income is
correlated +0.17 with their liquid seed and +0.11 with their illiquid seed,
which is why the three are drawn jointly.

**The state.** The household's initial state is drawn from its posterior given
that person's income, under the model's own income process:
- prior: the stationary distribution;
- likelihood: e = state + transitory, with transitory sd 0.212.

`simulate(initial_state=...)` still consumes the uniform the default draw
would have used, so every later shock is unchanged.

Over the pool, the implied initial states are:

```
              low     mid    high    mean income multiplier at 20
stationary   0.245   0.510   0.245        1.111
PSID pool    0.171   0.459   0.369        1.263   (+14%)
```

- Young couples start richer than the model's profile, consistent with
  §42.4.
- With persistence 0.84 per year, half the gap is gone in about 4 years.

**Code and runs.**
- **Pool:** `data/processed/seed_pool_couples_income.npz`, 207 × 3, sha256
  bd89225281dc…. A 2-column pool still means wealth only.
- **`dispatch.draw_initial_conditions`:**
  - returns wealth and states;
  - its wealth part is the same stream as `draw_initial_wealth`.
- **`generate_dataset.py`:**
  - stores `init_state` per shard;
  - restricts `--init_pool` to comphs, because the state posterior uses its
    income process.
- **`optionA.py verify`:** checks `init_state` equals the panel's age-20
  income state.
- **Tests:** three more.
  - A 3-column pool picks the state, and its wealth part is unchanged.
  - Passing the default draw's own state as `initial_state` reproduces the
    panel bit for bit.
  - Dispatch uses the pool's state, and generation stores it.
- **The pilot moves to `data/processed/couples_dataset.pt`** (log
  `logs/couples_generation.log`).
  - The 15:03 launch was the wealth-only process.
  - That process could not be stopped from this session, so it is left for
    the user to stop.
  - Its directory `optionA2_dataset_shards` is not used.

**Smoke test and launch (2026-10-06).**
- The wealth-only process was stopped at 6 of 8 pilot shards; its directory
  is not used.
- **Smoke test:** 32 draws, full grid, the income pool. Every check passes:
  - `init_state` equals the panel's age-20 income state in all 512
    households;
  - liquid wealth at 20 is ≥ 0;
  - no-card households never go below −$1,000;
  - θ, card and the wealth rows are identical to the wealth-only smoke test
    (same draw stream);
  - every stored x is finite.
- **Simulated age-20 log income** relative to the model mean tracks the pool
  (the pool's figure adds the transitory shock and unemployment):

```
                        p10     p25     p50     p75     p90
pool                  -0.626  -0.136   0.190   0.581   0.796
simulated, pool       -0.635  -0.156   0.096   0.561   0.770
simulated, default    -0.715  -0.310   0.019   0.463   0.732
```

- **Pilot launched** at 03:18 UTC: `scripts/run_optionA2_pilot.sh`, 4,096
  draws, about 14 h.

### 43.2 Pilot result: PSID moves to low ρ; the old concentrated region misses it

**Run.** 4,096 uniform draws, finished in 14.67 h. `run_optionA2_pilot_model.sh`:
- verify;
- 3 logit-β members, each trained on 6 shards (3,072 draws);
- PSID posteriors for couples (409) and all 889 (40,000 draws each);
- `optionA2_pilot_report.py`.

**The model is calibrated.** The pilot is uniform, so its 2 held-out shards
are an SBC set under exactly this generative process: PSID seed pool, fixed
solver. The old option A SBC cache is not. 1,024 draws, one household each
(`outputs/optionA2_pilot/heldout.json`):

```
ensemble     cov90   KS p   corr   mae/prior sd   contraction
beta         0.893   0.061  0.604      0.660         0.371
delta        0.909   0.144  0.794      0.469         0.595
crra         0.893   0.932  0.816      0.459         0.664
R_gamma      0.875   0.093  0.712      0.535         0.528
```

By posterior-mean region, 90% coverage is 0.86–0.94 everywhere. Single
members under-cover R_gamma (0.835–0.860), and the ensemble repairs most of
it.

**PSID, uncorrected posterior means.** The option A row is the logit headline,
§39 (old solver, SCF seed):

```
                               beta    delta    crra   R_gamma
option A, all 889 (§39)       0.768   0.9883   4.611   1.0462
A2 pilot, all 889             0.707   0.9812   1.446   1.0472
A2 pilot, couples (409)       0.683   0.9844   1.360   1.0418
  couples p10 / p90           0.443 / 0.857   0.956 / 0.996   0.693 / 2.669   1.029 / 1.064
  couples median post. sd     0.154   0.0076   0.586   0.0081
Laibson et al. MSM            0.5305  0.9891   1.9355  (1.05 calibrated)
```

- **ρ falls from 4.6 to 1.4.** No household's mean is at or above 4.2. This
  is §41.5's warning come true: the old solver's high-ρ ties produced zero
  illiquid wealth, which is where PSID used to map.
- **Laibson et al.'s point sits inside couples' 68% contours** in every pair
  but one:
  - inside for β–δ, β–ρ, δ–ρ (only just), β–R_gamma and δ–R_gamma;
  - outside for ρ–R_gamma, where the calibrated 1.05 is above couples' ridge.

  Couples' 90% intervals cover it in:
  - β: 79%;
  - δ: 60%;
  - ρ: 66%;
  - R_gamma (at 1.05): 59%.
- **Meta-analytic ranges** (couples): β 54.5%, δ 91.7%, ρ 70.4%, all three
  33.5%.
  - All three was 78.7% under option A.
  - The ρ misses are all below 1, none above 7.
- The corrected posterior moves ρ further down (couples median 1.14).

**Edges.**
- **R_gamma, the question the pilot was for:** no pile at the 1.025 floor.
  - 11.7% of couples' means are in the bottom decile of the box (10% if
    uniform).
  - 7.1% have a 90% upper bound below 1.035.
  - Keep [1.025, 1.075].
- **ρ, a new floor:**
  - 12.5% of couples' means are below 0.75;
  - 8.6% have a 90% upper bound below 1.0, so their posterior is pressed
    against ρ = 0.5;
  - all 889: 9.0% and 5.4%.
- **δ:** 34.7% of couples have a 90% lower bound above 0.98, the δ → 1 edge
  (§39.1).
- **β:** nothing at either edge. 1.7% have an upper bound below 0.5, and none
  a lower bound above 0.9.

**Re-aiming.**
- **Current `EDGE_WIDENED`** (β ≥ 0.60, δ ≥ 0.92, ρ ≥ 3, §32.2) covers 3% of
  couples' and 3% of all 889's posterior means. It must not be used for the
  rest of the run.
- **The candidate from couples' p10/p90** is β ≥ 0.40, δ ≥ 0.95, with ρ
  unrestricted (its p10 rounds to the 0.5 floor).
  - It covers 87% of couples and 82% of all 889, in 29% of the 4-D box.
  - As the concentrated half of a 50/50 mixture, the whole run (pilot plus
    28,672 draws) has 2.1× uniform density inside it and 0.56× outside.
- Widening ρ by 0.5 is moot, because the candidate already reaches the floor.

**Levels at couples' median θ** (0.683, 0.9844, 1.36, 1.0418): 80%
cardholders, PSID seed pool with income, ages 35–44.

```
                illiquid p25 / p50 / p75          zero   in debt
model           12,000 / 108,000 / 252,000         17%     42%
PSID couples    11,202 /  59,809 / 149,578         15%     45%
```

- §41.5 had 3–12× PSID's median illiquid at every θ tried. Here the median is
  1.8× and p75 1.7×, while p25, the zero share and the debt share match.
- This is one θ for everyone, not a posterior predictive. A per-household
  check (each couple at its own posterior) would take about 1.5 GPU-hours.

**Figure** (`scripts/plot_optionA2_pilot.py`):
`figures/35_optionA2_pilot_psid.png`. It shows per-household posterior means
for couples, all 889 and option A, the meta-analytic range, the candidate
region and Laibson et al.'s point.

**Waiting for the user** before the remaining 28,672 draws (about 4.1
GPU-days):
1. **Proposal:** the re-aimed 50/50 mixture, or uniform throughout.
2. **The ρ floor:** keep 0.5, or widen.

### 43.3 The rest of the run: re-aimed mixture, ρ floor kept (decided 2026-10-06)

**Decisions.**
- The remaining 28,672 draws come from a mixture re-aimed at PSID couples.
- ρ keeps its 0.5 floor.

**Proposal: `SWITCHED_A2`** (`src/hh_npe/npe/prior.py`).
- **Draws 0–4,095** are the uniform pilot, kept exactly.
- **The remaining draws** are `EdgeMixture(**EDGE_A2)`: half uniform on the
  box, half on β ∈ [0.40, 1], δ ∈ [0.95, 1], with ρ and R_gamma unrestricted.

**δ is uniform within the region, not log-uniform as in §30/§32.2**
(`EdgeMixture(delta_log=False)`).
- Log spacing on [1e-4, 0.05] would put 59% of the region's δ draws above
  0.996, where 11.5% of couples' means sit, and 18% above 0.9997, where none
  do.
- Near δ = 0.95–0.96 it would give fewer draws than the uniform prior.
- Uniform spacing gives the density quoted in §43.2. Counting all 32,768
  draws, it is 2.09× the uniform prior inside the region and 0.5625×
  outside.
- The weight p/p̃ is piecewise constant:
  - 0.478 inside the region;
  - 1.778 outside it.

**The pilot draws reproduce exactly.**
- `SWITCHED_A2.sample(32768)[:4096]` equals the stored θ of all 8 pilot
  shards, including R_gamma, and the card types, through the generator's own
  path.
- `optionA.py verify --partial` passes against `a2_switched`.
- The smallest 1 − δ in the run is 1.58e-6, so no draw is clipped by
  `LOG1M_EPS`.

**Code.**
- **`EdgeMixture`** gains `delta_log` (default True) and `density()`. The
  default path is bit-identical, so §32.2's run and weights are unchanged.
- **`UniformProposal`:** the uniform prior as a proposal object.
- **`SwitchedProposal`** takes `first` and `second`. Its default is still
  §32.2's pair.
- **New:** `SWITCHED_A2`, and the proposal name `a2_switched` in
  `proposal_log_weight`, `generate_dataset.py --proposal` and
  `optionA.load_shards`.
- **Tests** (`tests/test_edge_mixture.py`, 10 more), checking that:
  - the pilot prefix is exact;
  - draws are prefix-stable past the switch;
  - the second part is the re-aimed mixture, with δ uniform and ρ
    unrestricted;
  - the region density is flat and integrates to one;
  - the default `EdgeMixture` is unchanged;
  - weights stay ≤ 2 and recover the prior's means at n = 4,096, 20,000 and
    32,768;
  - pilot-only weights are 1;
  - the quoted 2.09× / 0.5625× densities hold.

**The shard directory's `solver_config.json`** now names `a2_switched`, with a
`_note` recording the change.

**Launch:** `scripts/run_optionA2_full.sh`, started 23:43 UTC on 2026-10-06.
- It writes into the same directory (`couples_dataset_shards`): shards 9–64.
- About 12.8 s per draw, so about 4.2 days.

**Queued after generation (requested 2026-10-07):** `scripts/run_optionA2_model.sh`
(PID 166790). It waits on the generation wrapper and goes on only if the run
exits with rc=0 and all 64 shards pass `optionA.py verify`. Then:
- 5 logit-β members, two at a time, card type marginalised as in option A;
- PSID posteriors for couples and all 889 (each ships its population contour
  figure);
- the two single-household figures, from `scripts/plot_optionA2_households.py`:
  - **figure 36:** a held-out simulated household against its true θ;
  - **figure 37:** the typical PSID couple, nearest the couples' median
    posterior mean, with Laibson et al.'s point and the meta-analytic ranges.

Both households are picked by rule, as for figures 10 and 15. Sampling follows
`optionA.psid`: reject in the flow box, invert, importance-weight to the
uniform prior, and resample for the contours. No SBC runs in this step, because
option A's SBC cache was simulated under the old process.

**Tested on the pilot model** (3 members, on CPU).
- **Simulated:** the median-error household out of 141 interior ones in a
  pool of 300. All four 90% intervals cover the truth.
- **PSID:** couple #82, ages 36–49. Its estimate is β 0.69, δ 0.984, ρ 1.11,
  R_gamma 1.044.

**Checks during the run.**
- **First re-aimed shard (shard 9, draws 4,096–4,607):** θ matches
  `SWITCHED_A2.sample(32768)[4096:4608]` exactly, R_gamma included. Every
  concentrated draw is in the region. Start states equal the panel state at
  age 20, liquid wealth there is ≥ 0, and every value is finite.
- **Shards 9–28 (10,240 draws, checked 2026-10-08):** θ matches and every value
  is finite. 64.3% of draws are in β ≥ 0.40, δ ≥ 0.95, against 64.3% expected:
  half from the concentrated part, plus the 28.6% of the uniform half that
  lands there.

**Paused on 2026-10-10** so the GPU could be used for other work. Generation was
stopped with SIGTERM right after shard 49 was saved (02:50 UTC). That leaves 49
of 64 shards, 25,088 of 32,768 draws, and nothing partial on disk. The queued
model chain (PID 166790) was stopped too. The remaining 15 shards are about 28
GPU-hours. A restart resumes from the finished shards and needs the model chain
queued again on the new wrapper PID.

**Exit-code logging bug, found at the stop.** In the generation wrapper,
`echo "$(date …) full run exited rc=$?"` reported rc=0 for the killed run: the
`$(date)` substitution runs first and resets `$?`. The model chain's guard
grepped for that line, so the guard was not real. `optionA.py verify` would
still have refused 49 shards.
- `run_optionA2_full.sh` and `run_optionA2_model.sh` now capture `rc=$?` before
  the echo.
- The guard now reads only the last "full run exited" line, because the log is
  appended to across resumes.
- The wrong line in the ignored `logs/couples_full.log` is followed by a
  hand-added rc=143 correction.
- The same pattern is in about 45 echo lines of older wrapper scripts. They have
  not been changed, so their logged rc values say nothing.

**Resumed at 07:59 UTC on 2026-10-10** with the same wrapper, appending to its
log. The log reported 49 shards complete and 15 to go, and the resume's
`solver_config.json` check passed. The model chain was queued again, as PID
297852 on wrapper 297830.
The first resumed shard (shard 50, draws 25,088–25,599, saved 09:48 UTC, 12.8 s
per draw) matches the a2_switched sequence. Every stored value is finite, and
64.3% of its draws are in the region.

### 43.4 Model on the full run: calibrated, sharper, and pressing on the ρ and R_gamma floors

**Run.** Generation ended cleanly at 11:52 UTC on 2026-10-11, with 64 shards and
all 524,288 households kept. `optionA.py verify` passed at 11:54. The five logit-β
members took about 1.4 h each, two at a time, and finished between 13:19 and
15:54. PSID couples and all 889 ran at 40,000 raw draws each, and figures 36–37
followed at 15:58. Every step returned rc = 0.

**Held-out simulated households.** The two held-out shards (draws
31,744–32,767) all come from the re-aimed mixture q₂, so each case is weighted
by p/q₂ (0.445 inside the region, 2.0 outside; ESS 658 of 1,024). Each posterior
is importance-weighted to the uniform prior. This estimates the same prior-
averaged quantities as the pilot's uniform held-out table (§43.2); the pilot's
3-member values are in brackets. Script: `scripts/check_optionA2_heldout.py`,
which writes `outputs/optionA2/heldout_check.json`. It is not a full SBC: the
SBC under the new process belongs to step 7.

| 5-member ensemble | 90% coverage | truth < 5% / > 95% | corr | MAE / prior sd | contraction |
|---|---|---|---|---|---|
| β | 0.931 (0.893) | 0.036 / 0.033 | 0.825 | 0.448 (0.660) | 0.634 (0.371) |
| δ | 0.900 (0.909) | 0.060 / 0.040 | 0.846 | 0.379 (0.469) | 0.718 (0.595) |
| ρ | 0.899 (0.893) | 0.042 / 0.059 | 0.899 | 0.340 (0.459) | 0.789 (0.664) |
| R_gamma | 0.919 (0.875) | 0.046 / 0.035 | 0.791 | 0.426 (0.535) | 0.609 (0.528) |

- The standard error of a coverage figure is about 0.012 at ESS 658.
- Single members cover 0.86–0.90. As in option A, the ensemble lifts coverage,
  and β now slightly over-covers.
- The weighted held-out log q is 7.15, against 4.50 for the pilot ensemble, the
  same estimand.

**PSID**, uncorrected arm; the pilot's couples in brackets:

| | couples (409) median | sd across households | median posterior sd | all 889 median |
|---|---|---|---|---|
| β | 0.746 (0.683) | 0.157 | 0.155 (0.154) | 0.750 |
| δ | 0.9845 (0.9844) | 0.019 | 0.0071 (0.0076) | 0.9850 |
| ρ | 0.921 (1.360) | 0.623 | 0.365 (0.586) | 1.105 |
| R_gamma | 1.0382 (1.0418) | 0.014 | 0.0078 (0.0081) | 1.0439 |

- Per-couple correlation with the pilot's means: β 0.57, δ 0.82, ρ 0.64,
  R_gamma 0.83.
- 87.8% of couples' means lie in the re-aimed region, against 87% on the pilot.
- No couple has ρ ≥ 4.2.
- Weights cost little: median ESS / kept is 0.82 and the ESS p10 is 22,497 of
  40,000. The in-box median is 0.92. No household is unrepresentable.
- Against Laibson et al.: the couples' 90% interval covers their β for 71%, δ
  for 63%, ρ for 42%, and R_gamma = 1.05 for 52%.
- The share whose means fall inside the meta-analytic range on all three is
  20.3% for couples and 28.0% for all households.
- The consumption-corrected arm moves δ down (median 0.9793) and R_gamma up
  (1.0436).

**Figures.**
- **36:** held-out simulated household #136 of a pool of 300 (draw 32207,
  cardholder, ages 44–56). It is the median-error household of the 110 interior
  ones, with a standardised error of 0.347. All four 90% intervals cover the
  truth:

  | | truth | estimate | 90% interval |
  |---|---|---|---|
  | β | 0.667 | 0.768 | [0.54, 0.96] |
  | δ | 0.9599 | 0.9601 | [0.943, 0.976] |
  | ρ | 4.20 | 3.58 | [2.62, 4.55] |
  | R_gamma | 1.0355 | 1.0347 | [1.031, 1.039] |

- **37:** PSID couple #280, ages 43–55, nearest the couples' median (distance
  0.124). Estimates, 90% intervals, and whether Laibson et al.'s value is
  covered:

  | | estimate | 90% interval | Laibson covered? |
  |---|---|---|---|
  | β | 0.747 | [0.37, 0.97] | yes |
  | δ | 0.9862 | [0.9755, 0.9954] | yes |
  | ρ | 0.89 | [0.53, 1.71] | no, theirs is 1.94 |
  | R_gamma | 1.0366 | [1.0269, 1.0492] | no, theirs is 1.05 (just above) |

  Its ρ mass runs into the 0.5 floor, and its β–R_gamma 68% region reaches
  1.025.
- **38** (`scripts/plot_optionA2_psid.py`): per-household means, A2 couples and
  all 889 against the pilot's couples. Both A2 sets sit lower in ρ than the
  pilot and pile against the ρ and R_gamma floors.

**The floors.** Same script. "Lower 5%" is the
lower end of the household's 90% interval.

| share of households | couples, A2 | all 889, A2 | couples, pilot |
|---|---|---|---|
| ρ mean < 1.0 | 0.555 | 0.439 | 0.296 |
| ρ lower 5% < 0.55 | 0.575 | 0.516 | 0.315 |
| R_gamma mean < 1.030 | 0.267 | 0.191 | 0.117 |
| R_gamma lower 5% < 1.0275 | 0.619 | 0.637 | 0.340 |
| either floor | 0.880 | 0.867 | 0.621 |
| both floors | 0.313 | 0.286 | 0.034 |

- The two floors are nearly unrelated across households: corr(ρ, R_gamma) of the
  means is −0.12 for couples.
- The piling grew as the model sharpened. That is the signature of a likelihood
  that wants values below the box, not of noise pushing means outward.

**Held-out calibration near the floors** (5 members, weighted as above):
- **R_gamma, by posterior-mean region.** Where the mean is in [1.025, 1.030)
  (n = 41), 90% coverage is 0.740, and the truth falls below the posterior's 5th
  percentile 22.9% of the time. The estimate near the floor is pushed up, away
  from truths that sit at the floor. Every other bin covers 0.913–0.932.
- **ρ, by posterior-mean region.** Coverage is 0.95 in [0.5, 0.75) and 0.92 in
  [0.75, 1.0), but those bins hold only 12 and 48 cases.

So the R_gamma intervals of the 27% of couples whose mean is below 1.030 are
probably biased upward. That is a network-at-the-edge problem, like β's before
its logit target (§37). Separately, the data seem to want ρ < 0.5 and
R_gamma < 1.025 for many households.

**Options, not started; the user decides:**
- **(a) A bounded target for R_gamma**, logit within its box as for β.
  Retraining only, about 4 GPU-h. It fixes calibration at the edge but cannot
  represent values below 1.025.
- **(b) Widen the box below the floors**, simulating only the added strips
  (each case is then weighted by the empirical proposal mixture):
  - R_gamma down to 1.021, which must stay above R = 1.0203 (§43 plan, step 5):
    about 2,600 draws, roughly 9 GPU-h at 12.8 s per draw;
  - ρ down to 0.3: about 1,500 draws, roughly 5 GPU-h. The solver has not been
    checked below 0.5.
- **(c) Keep the box** and report the floors as binding for the households that
  reach them.
- **Interim check (2026-10-11, members s0 and s1 only):** it showed the same
  calibration and floors, slightly weaker.

### 43.5 R_gamma floor: a bounded target and a strip below the box (decided 2026-10-11)

**Decision:** do options (a) and (b) of §43.4 for R_gamma, and keep the ρ floor
at 0.5. The floor is a theoretical guideline: ρ much below it, and certainly
below 0.3, is not meaningful.

**(b) The strip.** `scripts/run_optionA2_strip.sh` adds 3,072 draws with
R_gamma on [1.021, 1.025), so the prior widens to [1.021, 1.075] without
regenerating the main run.
- 1.021 stays above R_free = 1.0203, below which the illiquid asset is
  dominated (§18).
- **Same generative process as the main run:** comphs, card 50/50, R_gamma and
  card per block of 16, M = 16, full grid, panels stored, fixed solver, PSID
  seed pool.
- **(β, δ, ρ)** come from the A2 mixture alone (`A2_STRIP` =
  `EdgeMixture(**EDGE_A2)`, proposal `a2_strip`), the same draws as 87% of the
  main run.
- **Seed 100000,** so income shocks and starting states (seed + draw + 1) never
  repeat the main run's (1–32,768).
- **6 shards of 512, the last held out.** That leaves 2,560 training draws,
  the main run's training density per unit of R_gamma (2,560 / 0.004 vs
  31,744 / 0.050), so the weights are nearly continuous across 1.025.
- **Smoke test, 32 draws:**
  - θ is the `a2_strip` sequence, with one R_gamma and card per block;
  - starting states match and everything is finite;
  - 63% of households hold no illiquid wealth, against 60% in the main run at
    R_gamma < 1.030 and 30% at R_gamma > 1.060.
- **Launched** at 16:27 UTC on 2026-10-11, at about 12.8 s per draw: about 11 h.

**Weights for two runs** (`prior.proposal_log_weight` with `{"parts": [...]}`).
The network learns the posterior under the empirical mixture
Σ_k (n_k / n) q_k(β, δ, ρ) · U(R_gamma; range_k). The prior is uniform on the
union, so R_gamma's density no longer cancels as it does within one run. At
the designed sizes every weight is below 2.1.

**(a) Logit target for R_gamma**, as for β (§37): `rgamma_to_flow` /
`rgamma_from_flow` map [rgamma_low, rgamma_high] onto the whole line. The flow
can then put no mass past the floor; with the linear target it did, and
held-out coverage fell to 0.74 where the posterior mean sat within 0.005 of
the floor (§43.4). `_log_q` adds R_gamma's Jacobian back, so held-out log q
stays on θ's own scale.

**Code**, `scripts/optionA.py`:
- A run's box and flow targets are a `Spec`, read from its `results.json` by
  `spec_of`. Runs before §43.5 record neither and get the A box and a linear
  R_gamma, which maps bit-identically to before (tested).
- `load_shards` takes several directories. It concatenates their draws, gives
  each shard its run's offset (draw ids stay unique for the grouped
  validation split), and requires the R_gamma ranges to tile one interval and
  every other solver setting to agree. Each run's held-out count comes from
  `RUN_SIZE`.
- `train --rgamma_transform logit` and `--shards` (several) record
  `rgamma_range` and `rgamma_transform` only when they differ from the
  defaults.
- `_weighting` refuses a two-run ensemble given a bare β-transform name, so the
  older scripts (`oos_optionA`, `sbc_households`, `tail_diagnostic`) fail
  loudly on it instead of using the wrong box.
- `load_posterior` treats a `parts` proposal as weighted.

The held-out check, the household figures and the population figure
(`plot_optionA2_psid.py --series`) read the Spec and the shard list. Figure 38
reproduces byte-identically.

**Tests:** `tests/test_rgamma_strip.py`, 18 tests:
- the R_gamma map round-trips in numpy and torch, and its Jacobian matches a
  finite difference;
- the default Spec equals the pre-§43.5 maps for all three β targets;
- the wide logit Spec puts every flow point inside the box;
- two-run weights recover the uniform prior on the union, with mass 0.004 /
  0.054 below 1.025, and stay bounded and nearly continuous across 1.025;
- one part reduces to the single-run weight;
- fake shard directories combine with the right offsets, held-out counts and
  `parts`, and a settings mismatch or a gap in R_gamma is refused.

The full suite passes: 465 passed, 8 skipped.

**End-to-end smoke test on CPU:** one main shard plus the 32-draw strip, logit
β and R_gamma, 2 epochs. `train`, `verify`, `psid`, the held-out check, and
figures 36/37 all run on the widened box.

**Queued after the strip:** `scripts/run_optionA2w_model.sh` (A2w). It:
- verifies both runs together;
- trains 5 members (logit β, logit R_gamma);
- runs PSID for couples and all 889;
- runs the held-out check, including the strip's held-out shard and the floor
  table against A2;
- makes figures 39 (simulated household), 40 (typical PSID couple) and 41
  (A2w against A2).

### 43.6 A2w results: the R_gamma edge is fixed; ρ sits lower, and PSID's consumption volatility puts it there

**Run.** The strip finished at 03:05 UTC on 2026-10-12 (6 shards, rc = 0).
`optionA.py verify` passed on both runs together at 03:09: 35,840 draws in 70
shards, 34,304 for training, 3 shards held out, cardholder share 0.497, R_gamma
1.0210–1.0750. The five members (logit β, logit R_gamma) stopped after 80–116
epochs and finished between 04:34 and 07:53. PSID, the held-out check and
figures 39–41 followed by 07:58. Every step returned rc = 0.

**Held-out simulated households.** 1,536 draws: the main run's 2 held-out shards
and the strip's last. Each case is weighted by p / q_held (0.099–2.778, ESS
758), so the table estimates prior-averaged quantities on the widened box. A2's
values (§43.4) are in brackets.

| 5-member ensemble | 90% coverage | truth < 5% / > 95% | corr | MAE / prior sd | contraction |
|---|---|---|---|---|---|
| β | 0.903 (0.931) | 0.052 / 0.045 | 0.798 | 0.470 | 0.624 (0.634) |
| δ | 0.906 (0.900) | 0.057 / 0.037 | 0.842 | 0.390 | 0.708 (0.718) |
| ρ | 0.907 (0.899) | 0.042 / 0.052 | 0.881 | 0.364 | 0.769 (0.789) |
| R_gamma | 0.922 (0.919) | 0.033 / 0.045 | 0.787 | 0.428 | 0.606 (0.609) |

- Single members cover 0.85–0.89; the weighted held-out log q is 7.151 (A2:
  7.152).
- **The R_gamma edge defect is gone.** By posterior-mean R_gamma, 90% coverage
  is 0.975 in [1.021, 1.025) (n = 197, no truth above the 95th percentile) and
  0.906 in [1.025, 1.030) (n = 161), where A2 had 0.740 (n = 41). Every other
  bin covers 0.912–0.942.
- ρ near its floor still covers: 0.904 in [0.5, 0.75) (n = 18) and 0.931 in
  [0.75, 1.0) (n = 60).

**PSID**, uncorrected arm; A2 in brackets:

| | couples (409) median | p10 / p90 | median posterior sd | all 889 median |
|---|---|---|---|---|
| β | 0.753 (0.746) | 0.515 / 0.917 | 0.158 (0.155) | 0.795 |
| δ | 0.9827 (0.9845) | 0.9498 / 0.9939 | 0.0073 (0.0071) | 0.9817 |
| ρ | 0.794 (0.921) | 0.572 / 1.685 | 0.281 (0.365) | 0.930 |
| R_gamma | 1.0368 (1.0382) | 1.0234 / 1.0629 | 0.0086 (0.0078) | 1.0439 |

- Per-couple correlation with A2's means: β 0.84, δ 0.92, ρ 0.87, R_gamma 0.94.
  Couples' ρ moves down by a median of 0.08 and R_gamma by 0.002.
- Median ESS / kept 0.82, in-box median 0.94, no household unrepresentable.
- Couples' 90% intervals cover Laibson et al.'s β for 71%, δ 68%, ρ 32%,
  R_gamma = 1.05 for 55%.

**The floors** (`check_optionA2_heldout.py`; "floor" is each model's own
R_gamma floor, 1.021 for A2w and 1.025 for A2):

| share of households | couples, A2w | couples, A2 | all 889, A2w | all 889, A2 |
|---|---|---|---|---|
| ρ mean < 1.0 | 0.689 | 0.555 | 0.538 | 0.439 |
| ρ lower 5% < 0.55 | 0.736 | 0.575 | 0.697 | 0.516 |
| ρ upper 95% < 1.0 | 0.306 | 0.203 | 0.223 | 0.150 |
| R_gamma mean < floor + 0.005 | 0.186 | 0.267 | 0.134 | 0.191 |
| R_gamma lower 5% < floor + 0.0025 | 0.526 | 0.619 | 0.506 | 0.637 |
| R_gamma mean < 1.025 | 0.161 | – | 0.115 | – |
| either floor | 0.866 | 0.880 | 0.841 | 0.867 |
| both floors | 0.396 | 0.313 | 0.362 | 0.286 |

- **R_gamma:** the strip took the pile. 16% of couples' means are now below the
  old floor, and the share within 0.005 of the floor fell from 27% to 19%. Half
  of couples' intervals still reach 1.021, which is as low as the box can go
  (R_free = 1.0203).
- **ρ:** lower again. 31% of couples have a 90% interval entirely below 1.

**Figures.**
- **39:** held-out simulated household, draw 32655, cardholder, ages 34–46: the
  median-error household of 102 interior ones (standardised error 0.324). All
  four 90% intervals cover the truth: β 0.688 → 0.688 [0.46, 0.93], δ 0.9523 →
  0.9674 [0.942, 0.984], ρ 4.10 → 3.44 [2.05, 4.71], R_gamma 1.0432 → 1.0396
  [1.034, 1.046].
- **40:** PSID couple #169, ages 30–42, nearest the couples' median (distance
  0.130): β 0.754 [0.38, 0.99], δ 0.9834 [0.971, 0.995], ρ 0.67 [0.51, 1.09],
  R_gamma 1.0383 [1.026, 1.054].
- **41:** per-household means, A2w couples and all 889 against A2 couples.

**Why ρ is at the floor** (`scripts/rho_floor_diagnostic.py`, written to
`outputs/optionA2w/rho_floor_diagnostic.json`). Nothing is simulated for it.

*1. Where PSID sits on simple statistics.* Seven-wave windows, simulated
households in couples' region (β 0.60–0.90, δ 0.970–0.995, R_gamma
1.025–1.050; 13,696 windows from every third shard), by true ρ; medians, or
means for shares:

```
                                    rho 0.5-0.75  0.75-1   1-1.5  1.5-2.5  2.5-3.5  3.5-5   PSID couples (p25-p75)
illiquid / mean income                 2.334      2.366    1.931   1.727    1.548   1.694   1.082 (0.311-1.964)
liquid / mean income                   0.000      0.000    0.039   0.086    0.201   0.364   0.000 (-0.048-0.018)
in debt, cardholders (share of waves)  0.527      0.460    0.362   0.350    0.253   0.179   0.457 (all couples)
log c growth / year                    0.025      0.018    0.017   0.013    0.012   0.013   0.012
sd dlog c (2 years)                    0.190      0.181    0.153   0.123    0.107   0.094   0.246 (0.189-0.336)
sd dlog y (2 years)                    0.431      0.423    0.423   0.423    0.423   0.422   0.238 (0.155-0.362)
sd dlog c / sd dlog y                  0.475      0.440    0.359   0.293    0.245   0.220   1.100 (0.693-1.640)
```

- **Consumption volatility is the statistic that moves most with ρ**: in the
  model, wave-to-wave sd of log consumption halves from ρ = 0.5 to ρ = 4.
  PSID couples' 0.246 is above what the model produces even at the floor
  (0.190), and against income it is 1.10, where the model never exceeds 0.48.
- The liquid buffer and debt point the same way, more weakly: PSID's median
  liquid wealth of zero is the model's at ρ < 1.
- Illiquid wealth points the other way: the model holds more of it at low ρ.
- Separately, **the model's income is far riskier than couples'**: 2-year sd
  of Δlog income 0.42 at every ρ (Laibson et al.'s process, σ²_ε = 0.057,
  σ²_ν = 0.045, two heads), against 0.24 for PSID couples.

*2. Which input the network reads it from.* The ensemble's posterior for PSID
couples after changing one input channel; the same change on 368 held-out
simulated households in couples' region with true ρ in [1.5, 2.5) (median
1.95) is the control. "Smoothed" replaces a series by the household's own
least-squares trend across the 7 waves (log-linear for income and
consumption), keeping its level and growth. 10,000 draws per household.

```
                                    PSID couples: rho median   mean < 1   lo < 0.55   shift   control shift
base                                       0.796                0.69       0.74          -         (2.778)
consumption smoothed                       1.492                0.28       0.34       +0.697      -0.590
all four smoothed                          1.543                0.29       0.35       +0.747      -0.356
income smoothed                            0.763                0.70       0.76       -0.032      -1.168
illiquid smoothed                          0.742                0.76       0.77       -0.054      -0.252
liquid smoothed                            0.787                0.72       0.76       -0.009      -0.516
illiquid x2 / x0.5                     0.773 / 0.851                                 -0.022 / +0.055  -0.444 / +0.284
no card debt (liquid >= 0)                 0.784                0.70       0.77       -0.011      -0.001
consumption x0.85 / x1.15              0.766 / 0.803                                 -0.029 / +0.008  -0.028 / -0.251
all dollars x0.75 (income level)           0.799                0.68       0.74       +0.003      -0.429
```

- **Smoothing consumption is the only change that moves PSID's ρ**: the
  median goes from 0.80 to 1.49, and the share of couples with a mean below 1
  from 69% to 28%. On simulated households the same change moves ρ the other
  way (−0.59), so the rise comes from PSID's consumption, not from the change.
- Nothing else moves PSID's ρ by more than 0.06: not wealth levels, not
  wealth or income noise, not card debt, not the consumption or income level.
  §43.4's guess that the data want low ρ for their wealth is wrong.

**Reading.** ρ at the floor is the network reading PSID couples' wave-to-wave
consumption volatility. In the model, consumption that moves while income does
not means weak smoothing, which only low ρ produces; PSID's volatility is
beyond what the model produces at any ρ in the box, so the posterior presses on
the floor. The model has no measurement error in consumption. PSID's
consumption is a reported expenditure aggregate, and owners' rent for
2011–2017 is imputed backwards from their 2019+ value (median error 19%, p90
62%; `impute_rental_value.py`). The data here cannot separate measurement error
from consumption that really is that volatile, but the model produces the
latter at no θ in the box. As a rough size: if the model's ρ ≈ 2 volatility of
0.12 is the truth, iid noise of σ_c ≈ 0.15 per wave makes up PSID's 0.246.

**Options, not started; the user decides:**
- **(a) Consumption measurement error as an estimated nuisance.** Multiply each
  simulated wave's consumption by exp(σ_c z − σ_c²/2), with σ_c drawn per draw
  (e.g. uniform on [0, 0.4]), and add σ_c to the flow as a fifth parameter.
  Retraining only, on the existing draws: a 2-member screen is about 1.5
  GPU-h, five members about 4. Unlike §9.4's gate (σ = 0.30 fixed, on all four
  dollar series), this is one channel and its size is estimated. The budget
  constraint ties true consumption to income and wealth changes, which is what
  separates noise from smoothing; with waves two years apart that separation
  is partial, so the σ_c prior matters and is part of the result. Recovery of
  ρ on simulated data will fall; calibration is the test, as after §9.4.
- **(b) Consumption level only:** feed consumption's household mean instead of
  its path. A robustness arm, also retraining only.
- **(c) Couples' income process:** the model's income risk is about twice
  couples'. Changing it means regenerating (days). It does not move ρ in the
  ablation, but it shapes the buffer-stock motive that ρ and β are read
  through.

### 43.7 Observation noise on every feature, calibrated from PSID (decided 2026-10-12)

**Decision:** option (a) of §43.6, but not on consumption alone, which would
be cherry-picking. Every observed feature except the exact one (age) gets
noise at a level computed from PSID for that feature. This is not §9.4's
single fixed σ = 0.30.

**The signature** (`scripts/noise_calibration.py`, `outputs/optionA2n/noise_calibration.json`).
Classical measurement error multiplies a value by exp(σz), with z iid across
waves. It adds 2σ² to the variance of a change over any gap, while real
persistent shocks add more the longer the gap. So its signature is

    a = 2 V₁ − V₂ = −2 cov(Δz_t, Δz_{t−1}),

with V_k the variance of k-wave changes. Noise raises a by 2σ²; persistent
shocks leave it alone. Everything is on the network's input scale: log for
income and consumption, asinh for wealth, all over the household's mean
income. V_k is IQR-based, ((p75 − p25)/1.349)², because PSID's changes are
heavy-tailed: income changes have kurtosis 36, and 5% of them carry 66% of
the variance.

**Variance of k-wave changes, IQR-based** (`noise_calibration.py --profiles`;
model: cardholders, all β, δ, R_gamma; every second shard):

```
                         k = 1     2      6
income       PSID        0.047  0.074  0.205
             model       0.180  0.284  0.527    (the same at every rho)
consumption  PSID        0.070  0.094  0.160
             rho 0.5-0.75 0.064 0.127  0.371
             rho 1.5-2.5 0.026  0.068  0.209
             rho 3.5-5   0.012  0.038  0.134
liquid       PSID        0.007  0.009  0.018
             rho 0.5-0.75 0.001 0.003  0.023
             rho 1.5-2.5 0.016  0.030  0.086
illiquid     PSID        0.175  0.286  0.965
             rho 0.5-0.75 0.001 0.007  0.120
             rho 1.5-2.5 0.002  0.015  0.227
```

- **Income:** the typical couple's income is far smoother than the model's
  at every gap, about half its sd. §43.6's "about twice as risky" holds for
  the typical couple. Pooled variances differ less (0.180 against 0.225),
  because PSID's tails are heavy.
- **Consumption:** PSID has excess variance at short gaps but is smoother
  than the model at long gaps. The long gaps are confounded by the model's
  riskier income, so they do not settle ρ either.
- **Illiquid:** PSID is far more volatile at every gap. Part of that is
  iid-like; part is persistent (lumpy housing transactions, price and pension
  returns), which no iid noise represents and which is left unaddressed.

**The minimum required noise, and why it is not enough.** The minimum for a
feature is the smallest σ at which some cell (ρ bins × halves of β, δ,
R_gamma × card) reaches PSID couples' signature, with the noise added to the
cell's own simulated windows.
- **Over the whole box,** consumption needs none: corners of very impatient
  households without a card (δ < 0.925) track transitory income closely
  enough to show PSID's signature by themselves. Couples are nowhere near
  there.
- **Over couples' region** (the proposal's β ≥ 0.40, δ ≥ 0.95, from §43.2;
  ρ, R_gamma and card free): income 0, consumption 0, liquid 0, illiquid
  0.175 (90% interval 0.115–0.220).
- **Consumption still needs none,** because cells with ρ < 1 reach PSID's
  signature without noise (cell maximum 0.078 against PSID's 0.046). That is
  the very ambiguity in question: a minimum taken over θ always resolves it
  as "low ρ, no noise". Cells at higher ρ need σ ≥ 0.09 (ρ 1–1.5), ≥ 0.125
  (1.5–2.5) and ≥ 0.145 (3.5–5).
- A first version split β, δ, R_gamma into thirds. That left the ρ < 1 cells
  below 400 windows, so they dropped out silently and gave consumption 0.06.
  Halves keep every ρ bin.

**Applied (the user's choice): a range, marginalised.** Each simulated
household draws its own σ for each feature, uniform between the minimum and
the typical requirement. The typical requirement is the prior-weighted median
of the cells' own requirements over couples' region. The network marginalises
over how noisy a household's data are. PSID gets no added noise.

| feature | σ range | note |
|---|---|---|
| income | 0 | PSID is below the model at every cell |
| consumption | 0 – 0.15 | |
| liquid | 0 – 0.08 | 17 of 96 cells cannot reach PSID's signature at any σ ≤ 2 |
| illiquid | 0.175 – 0.455 | 25 cells cannot (mostly zero illiquid: multiplicative noise keeps zeros) |

**Code.**
- `optionA.add_obs_noise`: per household and feature, σ uniform on the
  range; each wave is multiplied by exp(σz). The noise is mean zero in logs,
  so medians are kept; zeros and signs are kept; age is never touched.
- `Spec.obs_noise` is written to `results.json` by `train --obs_noise
  FEATURE=LOW:HIGH` and read back by `spec_of`.
- `windows` / `windows_raw` add it, seeded from the window seed. So training,
  `evaluate`, the held-out check, the household figure and the ρ ablation's
  control households all carry the run's noise.
- `psid` records it as `training_obs_noise`.
- **Tests** (`tests/test_obs_noise.py`, 10):
  - zero noise is the identity; age is untouched; zeros and signs are kept;
  - per-household σ is uniform on the range, and a fixed σ is fixed;
  - bad features and bad ranges are refused;
  - Spec round-trips, and legacy configs read as no noise;
  - windows carry the noise per run, seeded;
  - the signature is about 0 for random walks and 2σ² with noise;
  - the calibration recovers a known σ for consumption, illiquid and liquid.

  With the strip and weighting tests, 49 passed.
- **CPU smoke test** (2 epochs, one shard per run): train, psid, the
  held-out check, figures and the ablation all run, and held-out wealth comes
  off the simulation grid.

**Launched** at 10:32 UTC on 2026-10-12: `scripts/run_optionA2n_model.sh`
(A2n). It runs:
- five members, two at a time (logit β and R_gamma, main run + strip);
- PSID for couples and all 889;
- the held-out check;
- the ρ ablation on the new ensemble;
- figures 42–44.

**What would count, stated before the result:**
- If couples' ρ moves well off the floor, the floor came from noise the model
  did not have. The range includes zero noise for consumption, so the data
  were free to keep it.
- If ρ stays at the floor with the noise available, low ρ survives a fair
  chance for noise.
- Held-out calibration under the same noise must hold in either case.

### 43.8 A2n results: with noise available, couples' ρ leaves the floor and reads as about 2

**Run.** `scripts/run_optionA2n_model.sh`, launched 10:32 UTC on 2026-10-12.
The five members stopped after 56–69 epochs and finished between 11:29 and
13:24. PSID, the held-out check, the ρ ablation and figures 42–44 followed by
13:31. Every step returned rc = 0.

**Held-out simulated households, carrying the same noise.** The cases and
weights are §43.6's: 1,536 draws, weighted by p / q_held (ESS 758). A2w's values
are in brackets.

| 5-member ensemble | 90% coverage | truth < 5% / > 95% | corr | MAE / prior sd | contraction |
|---|---|---|---|---|---|
| β | 0.908 (0.903) | 0.043 / 0.049 | 0.602 (0.798) | 0.665 (0.470) | 0.363 (0.624) |
| δ | 0.894 (0.906) | 0.057 / 0.048 | 0.722 (0.842) | 0.546 (0.390) | 0.538 (0.708) |
| ρ | 0.905 (0.907) | 0.050 / 0.044 | 0.773 (0.881) | 0.507 (0.364) | 0.598 (0.769) |
| R_gamma | 0.896 (0.922) | 0.056 / 0.048 | 0.722 (0.787) | 0.524 (0.428) | 0.529 (0.606) |

- **Calibration holds under the noise.** Coverage is 0.894–0.908, with the
  misses balanced on both sides. Single members cover 0.861–0.908.
- **The noise costs identification everywhere,** β most: β's contraction
  falls from 0.62 to 0.36. The weighted held-out log q falls from 7.151 to
  4.872.
- **By posterior-mean ρ,** coverage is 0.895–0.918 in every bin from 0.75 up.
  Only 5 held-out households have a mean below 0.75: under noise, even
  households whose true ρ is at the floor get means above it (next table).
- **By posterior-mean R_gamma,** coverage is 0.974 in [1.021, 1.025) (n = 143)
  and 0.854 in [1.025, 1.030) (n = 149). The other bins cover 0.868–0.925.

**PSID**, uncorrected arm; A2w in brackets:

| | couples (409) median | p10 / p90 | median posterior sd | all 889 median |
|---|---|---|---|---|
| β | 0.600 (0.753) | 0.438 / 0.785 | 0.164 (0.158) | 0.683 |
| δ | 0.9847 (0.9827) | 0.9429 / 0.9971 | 0.0115 (0.0073) | 0.9840 |
| ρ | 2.718 (0.794) | 1.955 / 3.519 | 0.984 (0.281) | 2.603 |
| R_gamma | 1.0538 (1.0368) | 1.0308 / 1.0672 | 0.0100 (0.0086) | 1.0535 |

- **Corrected arm:** couples' medians are β 0.594, δ 0.9766, ρ 2.663 and
  R_gamma 1.0564.
- **Laibson et al.'s values inside couples' 90% intervals:** β for 93% of
  couples (A2w 71%), δ 71% (68%), ρ 94% (32%), and R_gamma = 1.05 for 73% (55%).
- **Posterior mass inside the box:** median 0.999 (A2w 0.937). Median ESS /
  kept 0.74; no household is unrepresentable.
- **Per-couple correlation with A2w's means:** β 0.37, δ 0.65, ρ 0.23,
  R_gamma 0.59. Couples are re-ranked, most of all on ρ.

**The floors** (`check_optionA2_heldout.py`; the R_gamma floor is 1.021 for both):

| share of households | couples, A2n | couples, A2w | all 889, A2n | all 889, A2w |
|---|---|---|---|---|
| ρ mean < 1.0 | 0.007 | 0.689 | 0.007 | 0.538 |
| ρ lower 5% < 0.55 | 0.017 | 0.736 | 0.047 | 0.697 |
| R_gamma mean < floor + 0.005 | 0.046 | 0.186 | 0.034 | 0.134 |
| R_gamma lower 5% < floor + 0.0025 | 0.159 | 0.526 | 0.184 | 0.506 |
| R_gamma mean < 1.025 | 0.034 | 0.161 | 0.026 | 0.115 |
| either floor | 0.174 | 0.866 | 0.219 | 0.841 |
| both floors | 0.002 | 0.396 | 0.012 | 0.362 |

No couple's 90% interval now lies entirely below ρ = 1 (A2w: 31%). Most of
R_gamma's pile at its floor went with ρ's.

**What a known ρ looks like** (`rho_floor_diagnostic.py recovery`; written to
`outputs/optionA2n/rho_floor_diagnostic.json` and, for A2w,
`outputs/optionA2w/rho_floor_diagnostic.json`). The question it answers: are
couples' A2n means of about 2.7 a high ρ, or the prior's centre (2.75)? It
uses held-out simulated households in couples' A2n region (β 0.50–0.70, δ
0.965–0.995, R_gamma 1.043–1.062: couples' p25–p75 of A2n means), with the
run's noise, grouped by their true ρ. 784 households, 10,000 draws each,
uncorrected arm. Run as `rho_floor_diagnostic.py --out
outputs/optionA2n/rho_floor_diagnostic.json recovery --run_dirs
outputs/optionA2n/s{0..4} --region a2n`, and again with `--region a2w` and
with A2w's members.

```
A2n                         n   true med   means: med    p10    p90   sd med  contraction  mean<1  lo<0.55  cov90
sim, true rho 0.5-0.75     32     0.612          1.152  0.656  1.634    0.494        0.828    0.38     0.50  0.562
sim, true rho 0.75-1       80     0.944          1.402  0.836  2.385    0.640        0.678    0.25     0.24  0.863
sim, true rho 1-1.5       128     1.303          1.984  1.341  2.920    0.888        0.527    0.00     0.05  0.852
sim, true rho 1.5-2.5      96     1.868          2.634  1.982  3.440    0.951        0.472    0.00     0.00  0.948
sim, true rho 2.5-3.5     160     2.871          3.282  2.505  3.734    0.967        0.440    0.00     0.00  0.994
sim, true rho 3.5-5       288     4.195          3.754  3.119  4.147    0.882        0.524    0.00     0.00  0.976
sim, all in region        784     2.813          3.110  1.385  3.965    0.900        0.529    0.04     0.05  0.927
PSID couples              409                    2.725  1.952  3.516    0.985        0.417    0.01     0.02

A2w, same region, no noise: true rho 0.5-0.75 -> means 0.747; 1.5-2.5 -> 2.295; PSID couples 0.796
```

- **Posterior means are not estimates of the true ρ here.** In this region
  they sit above the truth for true ρ up to 3, and below it for ρ 3.5–5. That
  is what a weakly identified parameter on a bounded prior does.
- **On this scale, couples read as true ρ of about 2.** Their median mean of
  2.725 lies between the 1.5–2.5 group's 2.634 and the 2.5–3.5 group's
  3.282; interpolating gives true ρ ≈ 2.0. Their p10–p90 spread (1.95–3.52) is
  that of a single 1.5–2.5 group (1.98–3.44), so the data show no
  heterogeneity in ρ across couples beyond what the estimator's own noise
  produces. Laibson et al.'s population estimate is 1.94.
- **It is not just widening.** If couples were at ρ 0.5–0.75, A2n would still
  put 38% of their means below 1 and 50% of their lower bounds below 0.55.
  Couples have 1% and 2%, below even the simulated mix in their region (4%,
  5%).
- **PSID is a little less informative than simulated households:**
  contraction 0.42 against 0.47 for the 1.5–2.5 group.
- Coverage conditional on the true value is not a calibration test: an exact
  posterior also under-covers near the box's edges. Under A2n it is 0.56 for
  true ρ 0.5–0.75 here (A2w 0.63).
- **In A2w's region of §43.6,** A2n gives the 1.5–2.5 group means of 3.48;
  under A2w they were 2.78. Its coverage conditional on the true value falls
  to 0.60–0.69 for true ρ 1–2.5 there. A2n's means overstate ρ more for
  high-β, low-R_gamma households, so couples' means are read on their own
  A2n region's scale, above.

**Ablation under A2n** (`rho_floor_diagnostic.py ablate`; control: the 368
households of §43.6, now carrying the noise):

```
                                    PSID couples: rho median   mean < 1   lo < 0.55   shift   control shift
base                                       2.725                0.01       0.02          -         (3.482)
consumption smoothed                       2.816                0.01       0.01       +0.092      +0.158
all four smoothed                          2.526                0.02       0.05       -0.199      +0.036
income smoothed                            2.713                0.01       0.01       -0.011      +0.013
illiquid smoothed                          2.597                0.01       0.05       -0.127      -0.081
liquid smoothed                            2.575                0.01       0.03       -0.150      +0.033
illiquid x2 / x0.5                     2.629 / 2.735                                 -0.096 / +0.010  -0.203 / +0.058
no card debt (liquid >= 0)                 2.317                0.01       0.06       -0.408      -0.147
consumption x0.85 / x1.15              2.699 / 2.714                                 -0.025 / -0.010  +0.081 / -0.089
all dollars x0.75 (income level)           2.618                0.01       0.02       -0.106      +0.059
```

- **PSID's consumption is no longer special.** Smoothing it moves couples' ρ
  by +0.09 and the control's by +0.16, the same way and about as much. Under
  A2w it moved PSID by +0.70 and the control by −0.59.
- **The largest remaining lever is card debt.** Zeroing negative liquid wealth
  lowers couples' ρ by 0.41, against 0.15 for the control. The network reads
  "no debt and no liquid buffer" as lower ρ. No other change moves couples'
  ρ by more than 0.2.

**Figures.**
- **42:** held-out simulated household, draw 31955, cardholder, ages 36–48:
  the median-error household of 102 interior ones (standardised error 0.593).
  All four 90% intervals cover the truth: β 0.909 → 0.744 [0.47, 0.98], δ
  0.9540 → 0.9758 [0.952, 0.994], ρ 3.13 → 3.89 [2.30, 4.93], R_gamma 1.0661
  → 1.0618 [1.048, 1.073].
- **43:** PSID couple #7, ages 44–56, nearest the couples' median (distance
  0.206): β 0.635 [0.34, 0.93], δ 0.9837 [0.969, 0.994], ρ 2.62 [0.97, 4.61],
  R_gamma 1.0552 [1.038, 1.072].
- **44:** per-household means for A2n couples and all 889, against A2w
  couples.

**Reading, against the test stated in §43.7.**
- **Couples' ρ moved well off the floor while zero consumption noise was
  available,** and held-out calibration holds under the same noise. By the
  pre-stated rule, A2w's floor came from noise the model did not have:
  PSID's wave-to-wave consumption volatility, read as weak smoothing.
- **With that volatility allowed to be noise,** couples' posteriors look like
  those of households with true ρ ≈ 2, close to Laibson et al.'s 1.94. β also
  moves toward their value (0.60 against 0.53). R_gamma's floor pile mostly
  goes, and posterior mass stays in the box.
- **What it costs:** per-household ρ is now weakly identified. The median 90%
  interval spans 3.2 of the box's 4.5, and couples' A2n means correlate 0.23
  with A2w's. A2n speaks to where couples sit as a group, not to which
  couples have higher ρ.
- **The result depends on the noise range** (consumption 0–0.15), which
  comes from PSID's own signature (§43.7). How far ρ's location moves with
  the range's upper end has not been tested. (§43.10 tests it.)
- **Not addressed:** illiquid wealth's persistent excess volatility, and the
  model's income risk being about twice couples' (§43.6 (c)).

**Options, not started; the user decides:**
- **Noise-range sensitivity:** retrain with consumption 0–0.10 and 0–0.20,
  others as now. Retraining only; a 2-member screen is about 1 GPU-h per
  setting.
- **Adopt A2n as the working model** and run what follows on it: a new SBC,
  OOS, and the penalty and α sensitivities.
- **(b) consumption level only,** as a robustness arm (retraining only).
- **(c) couples' income process** (regeneration, days).

### 43.9 The observation-noise method, every feature (reference for A2n)

This section collects in one place how A2n's noise was measured, how each
feature's range was decided, and how it is applied. §43.7 records the decision
as it was made; the numbers here are the same run's
(`scripts/noise_calibration.py`, `outputs/optionA2n/noise_calibration.json`,
`logs/noise_calibration.log`).

**1. What is added.** Classical measurement error, multiplicative and
independent across waves. For simulated household i, feature f and wave t:

    observed_ift = true_ift × exp(σ_if · z_ift),   z_ift ~ N(0, 1) iid,
    σ_if ~ Uniform[low_f, high_f], drawn once per household and feature.

- **Features:** income, consumption, liquid wealth and illiquid wealth.
  Age is exact and never perturbed.
- **Mean zero in logs:** medians are unchanged; a zero stays zero, and a
  debt stays a debt.
- **Each household its own σ:** how noisy a household's records are is
  unknown, so the network learns a posterior that integrates over it.
- **PSID gets no added noise.** Its records already carry their own; the
  point is to train on simulated data that look like that.

**2. Measuring PSID's volatility, per feature.** The statistic must separate
noise from real shocks. The model's income, consumption and wealth changes are
persistent, while measurement error is not. Let V_k be the variance of k-wave
changes of a series. Persistent shocks make V_k grow with k; iid noise of
size σ adds the same 2σ² to every V_k. So the noise signature is

    a = 2 V₁ − V₂ = −2 cov(Δz_t, Δz_{t−1}),

which iid noise raises by 2σ² and a random walk leaves at zero. Details:
- **Scale:** each feature on the network's own input scale. Income and
  consumption are log(value / household mean income), floored at 1%; liquid
  and illiquid wealth are asinh(value / household mean income).
- **Robust variance:** V_k is IQR-based, ((p75 − p25) / 1.349)², pooled over
  all of a sample's k-wave changes. PSID's changes are heavy-tailed (income
  kurtosis 36; 5% of changes carry 66% of the variance), so a few extreme
  records do not set the noise for everyone.
- **Sample:** PSID couples (409 households, 7 waves, 2011–2023).
- **Uncertainty:** 200 bootstrap resamples of households give a 90%
  interval for a.

**3. What the model already produces.** The model has transitory movement of
its own, more at some θ than at others. So the requirement is not PSID's a
itself but the noise the model needs, at a given θ, to reach it.
- **Cells:** θ is split into cells: 6 ρ bins (0.5, 0.75, 1, 1.5, 2.5, 3.5, 5)
  × halves of β, δ and R_gamma within the region × card type. That gives 96
  cells, every one with at least 400 simulated windows. The windows are
  286,720, from every second training shard, with no noise.
- **Curve a(σ) per cell:** noise of size σ is added to that one feature of the
  cell's windows, for σ on a grid from 0 to 2 in steps of 0.005. The same z
  draws are used at every σ (common random numbers), so the curve is smooth in
  σ.
- **A cell's requirement** is the smallest σ at which its a(σ) reaches PSID's
  a; it is 0 if the cell already does without noise. It is ∞ if no σ ≤ 2
  does. That happens where most households hold exactly zero of the asset,
  because multiplicative noise keeps zeros.

**4. Minimum and typical.**
- **Minimum:** the smallest requirement over the region's cells. Below it, no
  θ in the region can produce what PSID shows. Its 90% interval is the
  minimum at PSID's a at its bootstrap 5th and 95th percentiles.
- **Typical:** the prior-weighted median of the cells' requirements. Cells
  are equal parts of β, δ, R_gamma and card within the region, so a cell's
  prior weight is its ρ bin's width. Cells that cannot reach count as ∞, so
  they push the median up and never down.
- **Region applied:** couples' region, β ≥ 0.40 and δ ≥ 0.95 (the training
  proposal's concentrated region, `EDGE_A2`, where 87–88% of couples'
  posterior means lay in the pilot, §43.2), with ρ, R_gamma and card left
  free so the rule does not presuppose ρ.
- **Region reported for reference:** the whole prior box (β ≥ 0.3,
  δ ≥ 0.85).

**5. Every feature, couples' region:**

| | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| PSID a (90% interval) | 0.0195 (0.0122–0.0292) | 0.0460 (0.0340–0.0561) | 0.0043 (0.0028–0.0061) | 0.0633 (0.0227–0.1022) |
| PSID V₁ / V₂ | 0.0469 / 0.0743 | 0.0701 / 0.0942 | 0.0069 / 0.0095 | 0.1748 / 0.2864 |
| model a without noise: median cell / max cell | 0.0751 / 0.1010 | −0.0055 / 0.0781 | 0.0015 / 0.0935 | −0.0225 / 0.0000 |
| minimum σ (90% interval) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0.175 (0.115–0.220) |
| typical σ | 0 | 0.150 | 0.080 | 0.455 |
| cells that cannot reach PSID at σ ≤ 2 | 0 of 96 | 0 | 17 | 25 |
| **applied range [low, high]** | **0 – 0** | **0 – 0.15** | **0 – 0.08** | **0.175 – 0.455** |
| whole box: minimum / typical | 0 / 0 | 0 / 0.150 | 0 / 0.145 | 0.260 (0.180–0.325) / ∞ |

Requirement by ρ bin, couples' region (smallest / median over the bin's 16
cells):

| ρ bin | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| 0.5–0.75 | 0 / 0 | 0 / 0.133 | 0 / 0.060 | 0.175 / 0.397 |
| 0.75–1 | 0 / 0 | 0 / 0.133 | 0 / 0.122 | 0.195 / 0.475 |
| 1–1.5 | 0 / 0 | 0.090 / 0.138 | 0 / 0.128 | 0.215 / 0.552 |
| 1.5–2.5 | 0 / 0 | 0.125 / 0.145 | 0 / 0.050 | 0.235 / 0.573 |
| 2.5–3.5 | 0 / 0 | 0.135 / 0.150 | 0 / 0.092 | 0.225 / 0.542 |
| 3.5–5 | 0 / 0 | 0.145 / 0.152 | 0 / 0.065 | 0.260 / 0.440 |

**6. Reading, feature by feature.**
- **Income: no noise.** PSID couples' a (0.0195) is below every cell's,
  without noise (the median cell is 0.075). The model's income already has
  more transitory variation than PSID shows: its process (Laibson et al.'s,
  two earners) is about twice as risky as the typical couple's at every gap
  (§43.7's lag profiles). Adding noise would only widen that gap, so the
  rule gives 0 at every cell, and income is left exact.
- **Consumption: 0 to 0.15.** PSID's a (0.046) is reached without noise only
  by cells with ρ < 1, where consumption tracks transitory income. Every
  cell with ρ ≥ 1 needs noise, and more the higher ρ (0.09 to 0.145 at the
  least, 0.138 to 0.152 typically). The minimum is therefore 0. It is 0
  because low ρ alone can produce the signature, and a minimum over θ always
  resolves that ambiguity as "low ρ, no noise". The typical cell needs
  0.15.
- **Liquid wealth: 0 to 0.08.** PSID's a is small (0.0043), and some cells
  reach it without noise at every ρ. The typical cell needs 0.08; 17 cells
  cannot reach it at all, because their liquid wealth is mostly exactly
  zero.
- **Illiquid wealth: 0.175 to 0.455,** the only feature with a positive
  minimum. No cell reaches PSID's a without noise: the model's illiquid
  path is smooth (deposits and growth), while PSID's jumps. The least any
  cell needs is 0.175 (90% interval 0.115–0.220); the typical cell needs
  0.455. 25 cells cannot reach it, mostly with zero illiquid wealth. Part of
  PSID's excess illiquid volatility is persistent (house purchases, price and
  pension swings) and is not represented by iid noise at all (§43.7).

**7. The range decision.** For each feature, the range is [minimum, typical].
- **Why not the minimum alone:** for consumption it is 0, and the floor
  question is exactly whether PSID's consumption volatility is noise or low
  ρ. Training with the minimum would build the answer "low ρ" into the model.
- **Why not the typical value alone:** a fixed σ of 0.15 would rule out the
  answer "no consumption noise, low ρ". The range keeps both explanations
  open, and the data decide between them.
- **Why not a ρ-specific requirement:** giving each draw the noise its own ρ
  needs would tell the network ρ through the noise. The range is the same
  for every draw.
- **Why the typical rather than the largest requirement:** the largest is ∞
  for liquid and illiquid, and it sits in corners the couples' posteriors
  never reach.
- **Why per household, uniform on the range:** the user's choice ("range,
  marginalised", 2026-10-12). The network does not know a household's σ and
  integrates over it.
- **The same rule for every feature.** No feature is singled out: income gets
  0 because the rule says so, not because it was left out.

**8. Where it is applied** (`optionA.add_obs_noise`; ranges in each
checkpoint's `results.json` as `obs_noise`, read back by `spec_of`):
- Training windows. Each run's windows draw their own noise, seeded
  `437,000 + window seed + run offset`, so it is fixed per run and never
  reuses the window's own stream.
- Every simulated window the ensemble is scored on: the held-out check, the
  ρ ablation and recovery, the household figures, `optionA.py evaluate`'s
  SBC and the A2n SBC (§43.11). Each uses its own seed, with the same ranges.
- Out-of-sample forecasts (§43.12): scored as simulated, and with the same
  noise on the forecast samples, since PSID's targets carry it.
- **Not applied:** PSID inputs, age, and the generator (shards hold the
  noise-free simulations; the noise is added when windows are built).

**9. Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/noise_calibration.py              # ranges -> outputs/optionA2n/noise_calibration.json
    PYTHONPATH=. .venv/bin/python scripts/noise_calibration.py --profiles   # §43.7's lag profiles and tails
    ./scripts/run_optionA2n_model.sh                                        # A2n, reads sigma_range from the JSON

Tests: `tests/test_obs_noise.py` (10). Among them: the calibration recovers a
known σ for consumption, liquid and illiquid, and the signature is 2σ² for
noise and about 0 for a random walk.

### 43.10 Noise-range sensitivity: couples' ρ reads 1.8–2.1 across the ranges

**Question.** How far do couples' results under A2n move when the noise ranges
of §43.9 move? Two kinds of arm. Consumption alone, since it carries the floor
question. And every noisy feature together, so that no feature is singled out.

| arm | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| A2n as calibrated (reference) | 0 | 0–0.15 | 0–0.08 | 0.175–0.455 |
| consumption 0–0.10 | 0 | 0–0.10 | 0–0.08 | 0.175–0.455 |
| consumption 0–0.20 | 0 | 0–0.20 | 0–0.08 | 0.175–0.455 |
| every range × 2/3 | 0 | 0–0.10 | 0–0.053 | 0.117–0.303 |
| every range × 4/3 | 0 | 0–0.20 | 0–0.107 | 0.233–0.607 |

- **Income stays at 0 in every arm.** The rule gives 0 (§43.9), and scaling 0
  leaves 0.
- **Illiquid's lower end** at × 2/3 and × 4/3 (0.117, 0.233) spans about the
  90% interval of its minimum (0.115–0.220).
- **What is retrained:** only the flow, two members per arm (seeds 0 and 1),
  on A2n's data and setup (main run plus R_gamma strip, logit β and R_gamma).
  The noise is the only change. The reference is A2n's own members 0 and 1, so
  every arm is compared at two members with the same seeds.
- **Per arm:** PSID couples (409), the held-out check (held-out windows carry
  the arm's own noise) and the known-ρ recovery in couples' A2n region
  (§43.8).

**Run.** `scripts/run_optionA2n_noise_sensitivity.sh`, 14:08–18:35 UTC on
2026-10-12, every step rc = 0 (`logs/optionA2n_sens.log`).

**The yardstick: what two members give with the noise unchanged.** PSID
couples and the recovery were also run on all 10 pairs of A2n's five members
(16:34–16:48 UTC, with the commands now in
`scripts/run_optionA2n_member_pairs.sh`). Pairs share members (each member is
in four), so their range is a guide to seed noise, not a confidence interval.

**PSID couples,** medians of the per-household posterior means (uncorrected
arm). "Known-ρ scale" maps couples' median mean to the true ρ of simulated
households that give the same median mean, by linear interpolation on each
arm's own recovery groups (as in §43.8, where it gave about 2.0).

| arm | β | δ | ρ | R_gamma | ρ, known-ρ scale | ρ median 90% width |
|---|---|---|---|---|---|---|
| A2n as calibrated (members 0, 1) | 0.591 | 0.9852 | 2.78 | 1.0552 | 2.07 | 3.12 |
| consumption 0–0.10 | 0.609 | 0.9883 | 2.56 | 1.0513 | 1.85 | 3.16 |
| consumption 0–0.20 | 0.580 | 0.9832 | 2.70 | 1.0543 | 2.09 | 3.27 |
| every range × 2/3 | 0.619 | 0.9870 | 2.52 | 1.0485 | 1.79 | 3.12 |
| every range × 4/3 | 0.610 | 0.9833 | 2.81 | 1.0552 | 2.08 | 3.14 |
| *A2n member pairs (10), min–max* | *0.591–0.612* | *0.9831–0.9864* | *2.63–2.82* | *1.0529–1.0552* | *1.83–2.23* | *3.08–3.22* |

- **Corrected arm, ρ medians:** 2.73, 2.50, 2.63, 2.43 and 2.73, in the same
  order.
- **The known-ρ mapping itself barely moves.** The median mean of the true ρ
  1.5–2.5 group is 2.56–2.68 across arms (pairs 2.54–2.68).

**The floors** (couples; share of households):

| arm | ρ mean < 1 | ρ lower 5% < 0.55 | either floor | both floors |
|---|---|---|---|---|
| A2n as calibrated | 0.010 | 0.015 | 0.156 | 0.002 |
| consumption 0–0.10 | 0.010 | 0.022 | 0.196 | 0.005 |
| consumption 0–0.20 | 0.007 | 0.017 | 0.183 | 0.002 |
| every range × 2/3 | 0.015 | 0.032 | 0.244 | 0.010 |
| every range × 4/3 | 0.005 | 0.005 | 0.127 | 0.000 |

A2w, with no noise, had 0.689 of couples with ρ mean < 1 (§43.8).

**Held-out calibration,** 2-member ensembles, each on windows carrying its own
noise:

| arm | 90% coverage, four parameters | contraction β / ρ | weighted log q |
|---|---|---|---|
| A2n as calibrated | 0.881–0.906 | 0.366 / 0.604 | 4.754 |
| consumption 0–0.10 | 0.898–0.903 | 0.389 / 0.620 | 4.757 |
| consumption 0–0.20 | 0.885–0.911 | 0.342 / 0.587 | 4.409 |
| every range × 2/3 | 0.880–0.904 | 0.415 / 0.622 | 4.974 |
| every range × 4/3 | 0.893–0.904 | 0.344 / 0.593 | 4.266 |

Log q is not a model comparison here: each arm is scored on windows with its
own noise, so the data differ. It falls as the noise grows because noisier
windows say less.

**Ranking.** Per-couple correlation of posterior means with the reference:
ρ 0.81–0.87 across arms, β 0.87–0.90, δ 0.90–0.93 and R_gamma 0.90–0.95.
Two pairs of A2n members that share no member correlate 0.79–0.89 on ρ, β
0.88–0.91, δ 0.89–0.95 and R_gamma 0.92–0.95 (15 such comparisons). The noise
range moves couples' ranking no more than the training seeds do.

**Figure 47:** PSID couples' per-household means, the five arms overlaid.

**Reading.**
- **Widening the ranges changes nothing.** Consumption 0–0.20 and every
  range × 4/3 put couples at 2.08–2.09 on the known-ρ scale, against 2.07 as
  calibrated, and their floors are the same or lower. By §43.9's table, every
  ρ bin's typical consumption need is 0.13–0.15, so room beyond 0.15 goes
  unused.
- **Narrowing them lowers ρ a little.** Consumption 0–0.10 gives 1.85, every
  range × 2/3 gives 1.79: 0.2–0.3 below the reference, at or just below the
  lowest member pair (1.83). A cap of 0.10 is below every ρ bin's typical
  need. Part of PSID's consumption volatility can then only be read as weak
  smoothing, the mechanism that put A2w at the floor, here in small measure.
- **Every range × 2/3 also moves R_gamma** to 1.0485, below every member pair
  (1.0529–1.0552). Its share of couples on either floor rises to 0.24.
- **Across every range tried, couples read as true ρ 1.8–2.1.** Laibson et
  al.'s 1.94 lies inside that interval. At most 1.5% of couples have a ρ mean
  below 1. Raising the ranges leaves §43.8's conclusion unchanged; lowering
  them shaves about 0.25 off ρ. The calibrated ranges are the ones §43.9's
  rule gives.
- **Calibration holds in every arm** (90% coverage 0.880–0.911).
- **Decision:** A2n keeps its calibrated ranges. The SBC, penalty, α and OOS
  checks (§43.11–43.12) run on its five members.

**Limits.**
- Two members per arm, on one seed pair.
- The noise's form (iid, multiplicative) is not varied, only its size.
  Illiquid's persistent excess (§43.7) is still not represented.

**Reproduce.**

    ./scripts/run_optionA2n_noise_sensitivity.sh       # arms -> outputs/optionA2n_sens/, outputs/psid_optionA2n_sens_*_couples
    ./scripts/run_optionA2n_member_pairs.sh            # yardstick -> outputs/optionA2n_sens/pairs/
    PYTHONPATH=. .venv/bin/python scripts/optionA2n_noise_sensitivity.py   # tables -> outputs/optionA2n_sens/summary.json
    PYTHONPATH=. .venv/bin/python scripts/plot_optionA2_psid.py \
        --series "A2n as calibrated=outputs/psid_optionA2n_sens_a2n_2m_couples" \
                 "consumption 0-0.10=outputs/psid_optionA2n_sens_cons010_couples" \
                 "consumption 0-0.20=outputs/psid_optionA2n_sens_cons020_couples" \
                 "every range x 2/3=outputs/psid_optionA2n_sens_all067_couples" \
                 "every range x 4/3=outputs/psid_optionA2n_sens_all133_couples" \
        --out figures/47_optionA2n_noise_sensitivity.png \
        --title "PSID couples' posterior means under A2n's noise ranges moved (2 members each)"

### 43.11 A2n's SBC, liquidation-penalty and α checks: calibrated; the penalty is absorbed by R_gamma and β, not ρ

**Run.** `scripts/run_optionA2n_sbc.sh`, every step rc = 0
(`logs/optionA2n_step2.log`):
- the SBC set, 18:35–22:08 UTC on 2026-10-12 (3.55 h);
- the penalty sets, ×0.5 to 23:50 and ×1.5 to 01:31;
- the evaluation and the α run, by 01:34.

The evaluation was run again at 06:58 with the unchanged-window breakdown
added to the penalty check (`logs/optionA2n_sbc_evaluate_rerun.log`). Its SBC
numbers are identical to the first run's.

**The SBC set.**
- 1,024 uniform-prior draws on A2w's box (R_gamma 1.021–1.075), 16
  households each.
- Generated with every A2 training setting: full grid, fixed solver, card
  type and R_gamma per block of 16 draws, PSID couples' seed pool.
- Seed 40,000,000; its household streams overlap no training run and no
  earlier SBC set.
- **Every window carries A2n's noise,** drawn as in training (§43.9).
- Scored on the five A2n members, importance-weighted to the uniform prior,
  2,000 draws per household (`scripts/sbc_optionA2.py`).
- Coverage uses all 16,384 households, with a bootstrap over blocks of 16
  draws. KS uses one household per draw.

| | 90% coverage (90% CI) | KS p, one household per draw |
|---|---|---|
| β | 0.901 (0.895–0.907) | 0.795 |
| δ | 0.893 (0.885–0.901) | 0.941 |
| ρ | 0.902 (0.894–0.910) | 0.625 |
| R_gamma | 0.895 (0.858–0.925) | 0.103 |

By posterior-mean region, coverage is:
- **β:** 0.897–0.920;
- **δ:** 0.891–0.905;
- **ρ:** 0.897–0.906 in every bin, including 0.5–1 (n = 418);
- **R_gamma:** 0.880–0.953. It is widest at the edges: 0.953 in [1.021,
  1.025) (n = 338) and 0.880 (0.781–0.947) in [1.06, 1.075).

- **A2n is calibrated on fresh draws** with the noise it was trained under.
  Every interval reaches 0.90, every KS p is above 0.10, and the rank ECDFs
  stay inside the KS band (figure 45).
- **§38's β tail excess is gone.** Where β's mean is in [0.8, 0.95), the
  truth is above the 95th percentile 0.052 (0.035–0.072) of the time. §38's
  logit arm gave 0.062 (0.044–0.081).
- Coverage given a true β ≥ 0.95 is 0.556 (n = 1,168). As in §38, coverage
  conditional on the truth at a box edge is not a calibration test.

**Liquidation penalty misspecified (×0.5, ×1.5).**
- **The sets:** the SBC set's first 512 draws again, same seed, with
  Laibson et al.'s liquidation penalty scaled by 0.5 and 1.5 in both the solve
  and the simulation (`generate_dataset.py --liqpen_scale`).
- **What is held fixed:** households, income shocks, card type and R_gamma
  are the same, and the windows draw the same noise. Each household is
  therefore paired with itself at the penalty the model assumes.
- **What changes:** the models are not retrained. This measures how far a
  wrong penalty moves the estimates, not what the right one is.

| | penalty ×0.5 | penalty ×1.5 |
|---|---|---|
| households whose windows are unchanged | 27.1% | 31.8% |
| changed households: β shift, median (p10, p90) | −0.035 (−0.133, +0.018) | +0.021 (−0.017, +0.101) |
| δ | +0.0024 (−0.0071, +0.0278) | −0.0003 (−0.0116, +0.0090) |
| ρ | −0.02 (−0.49, +0.29) | −0.01 (−0.34, +0.23) |
| R_gamma | +0.0039 (−0.0018, +0.0148) | −0.0024 (−0.0097, +0.0032) |
| 90% coverage, all 8,192: β / δ / ρ / R_gamma | 0.876 / 0.832 / 0.870 / 0.829 | 0.892 / 0.890 / 0.904 / 0.794 |
| at the true penalty | 0.902 / 0.892 / 0.903 / 0.903 | same |

Shifts are posterior mean at the scale minus at 1, in parameter units.
`sbc16.json` has them in prior sds as well.

- **Unchanged windows:** the solve is a grid search, so the penalty changes a
  path only where it changes a choice. For about 30% of households it never
  does, and their posteriors are identical.
- **ρ barely moves.** Its median shift is 0 at both scales, and its coverage
  stays at 0.87–0.90.
- **R_gamma and β absorb the penalty.** A cheaper liquidation reads as a
  higher illiquid return and a lower β; a dearer one the reverse. R_gamma's
  coverage falls to 0.83 at ×0.5 and to 0.79 at ×1.5, and to 0.74 among the
  households whose windows changed at ×1.5. δ's falls to 0.83 at ×0.5.
- **For PSID couples:** if the true penalty is half or one and a half times
  Laibson et al.'s, the ρ reading of §43.8 and §43.10 stands. Couples'
  R_gamma, and to a lesser degree β, should be read with the penalty as a
  maintained assumption. §41.3 found the penalty barely moves behaviour on
  average; here it moves about 70% of paths a little, and R_gamma reads
  those moves.

**α: PSID card debt × 2.02.** This is a stress test, not a correction. §42.3
found no reason to apply SCF's under-reporting factor to PSID. The run uses
`optionA.py psid --debt_scale 2.02` on the five A2n members. The couple-level
split uses `scripts/compare_psid_runs.py`.

| couples (409), uncorrected arm | as reported | card debt × 2.02 |
|---|---|---|
| β median | 0.600 | 0.561 |
| δ median | 0.9847 | 0.9869 |
| ρ median | 2.718 | 2.634 |
| R_gamma median | 1.0538 | 1.0529 |
| Laibson et al.'s β / δ / ρ / R_gamma inside the 90% interval | 93% / 71% / 94% / 73% | 90% / 71% / 92% / 76% |

- **325 couples (79.5%) report card debt in some wave.** Their shifts,
  median (p10, p90), are:
  - β −0.021 (−0.100, +0.018);
  - ρ −0.05 (−0.67, +0.13);
  - δ +0.0004 (−0.0014, +0.0107);
  - R_gamma −0.0002 (−0.0058, +0.0024).
- **The 84 couples without debt are unchanged to the last digit.** This
  checks that the scaling touches only debt.
- **Doubling debt moves couples a little toward Laibson et al.** β falls by
  0.04 and ρ by 0.08 at the median. Posterior mass stays in the box (median
  0.999).
- **Debt's effect on ρ is not monotone.** Zeroing it in §43.8's ablation
  lowered couples' ρ by 0.41, and doubling it lowers it by 0.08.
- **Figure 46:** couples' means with debt as reported and doubled.

**Reproduce.**

    ./scripts/run_optionA2n_sbc.sh        # SBC and penalty sets, evaluation, alpha run, figures 45-46
    PYTHONPATH=. .venv/bin/python scripts/sbc_optionA2.py --run_dirs outputs/optionA2n/s{0..4}   # evaluation alone
    PYTHONPATH=. .venv/bin/python scripts/compare_psid_runs.py --a outputs/psid_optionA2n_couples \
        --b outputs/psid_optionA2n_couples_alpha202 --x data/processed/psid_x_comphs_couples.pt

### 43.12 Out-of-sample forecasts under A2n: own parameters help consumption; every model rule beats persistence on wealth

**Run.** `scripts/run_oos_optionA2n.sh`, every step rc = 0
(`logs/oos_optionA2n.log`):
- **Members:** five 5-wave members on A2n's setup (main run plus R_gamma
  strip, logit β and R_gamma, the same noise ranges). They see waves 1–5
  only, and stopped after 46–60 epochs (01:34–03:57 UTC on 2026-10-13).
- **Forecasts** (`scripts/oos_optionA.py`, 03:57–06:02, output in
  `outputs/oos_optionA2n`):
  - PSID couples (409): parameters from waves 1–5, importance-weighted to the
    uniform prior. No couple fell back to the population.
  - Each couple is run forward from its observed wave-5 state and scored on
    waves 6–7 by CRPS.
  - R_gamma per couple, rounded to 0.0025 for batching.
  - The model's own households start from the couples' seed pool, as in
    training. The script checks the pool against the training data's hash.
- **Rules compared:**
  - **household:** each couple's own parameters;
  - **population:** the median of couples' means, (0.649, 0.979, 2.69,
    1.0558);
  - **laibson:** Laibson et al.'s θ, with R_gamma 1.05;
  - **persistence:** wave 5 carried forward.
- **Card access:** couples seen borrowing in waves 1–5 (74.6%) are
  cardholders. For the rest, the cardholder weight is a / (1 + a), as in
  §39.2.
  - Here a = 0.124 (median by age): the share of the population θ's
    cardholders who never borrow over five waves. It is no longer 0, as it
    was in §39.2. Non-borrowers' median weight is 0.109.
  - The headline, the "no card unless seen borrowing" proxy and a 0.5 weight
    give CRPS within 0.05 of each other, and the same household-minus-
    population differences within 0.007. The headline is reported.
- **Scoring with noise:** forecasts are scored as simulated, and again with
  the training noise drawn onto the forecast samples, since PSID's targets
  carry their own noise.

```
CRPS, as simulated (lower is better)   household  population  laibson  persistence
consumption  wave 6                       0.255      0.315      0.298     0.257
             wave 7                       0.259      0.310      0.295     0.268
liquid       wave 6                       1.605      1.676      1.673     1.769
             wave 7                       1.618      1.588      1.582     1.920
illiquid     wave 6                       0.878      0.911      0.928     0.952
             wave 7                       1.028      1.008      1.024     1.223

household minus population   diff     95% CI             couples better
consumption  wave 6         -0.060  [-0.076, -0.045]        61.9%
             wave 7         -0.052  [-0.066, -0.038]        57.5%
liquid       wave 6         -0.070  [-0.180, +0.048]        59.2%
             wave 7         +0.030  [-0.076, +0.136]        55.5%
illiquid     wave 6         -0.034  [-0.097, +0.029]        47.2%
             wave 7         +0.020  [-0.051, +0.086]        41.1%
all, averaged               -0.028  [-0.061, +0.007]        56.5%
```

**With the training noise on the forecasts:**
- household consumption CRPS is 0.245 and 0.252, illiquid 0.811 and 0.984;
- liquid is unchanged, since its noise is small;
- the household-minus-population differences move by at most 0.004.

**Reading.**
- **Own parameters help consumption,** and that is the only place the gain
  is clear.
  - Both waves' 95% intervals exclude 0, and 58–62% of couples are better
    off.
  - The household rule ties persistence at wave 6 (0.255 against 0.257) and
    beats it at wave 7 (0.259 against 0.268).
  - Under §39.2 (option A, all comphs heads, before the solver fix of §40)
    the household rule's consumption gain was −0.013 and −0.005.
- **On wealth, every model rule beats persistence at both waves.**
  - Liquid: 1.58–1.68 against 1.77–1.92.
  - Illiquid: 0.88–1.03 against 0.95–1.22.
  - Under §39.2, persistence beat every rule on liquid, and every rule but
    Laibson's on illiquid.
  - Own parameters add nothing clear over the population's on wealth: every
    interval spans 0.
- **The comparison with §39.2 is not like for like.** Since then the sample
  has become couples, and the model has gained the solver fix, the seed pool,
  card types and the noise. It shows that the model now forecasts couples'
  wealth better than carrying it forward. It does not show which change did
  it.
- **Parameters from waves 1–5 against all seven** (figure 48): couples'
  medians are β 0.649 (0.600), δ 0.979 (0.985), ρ 2.69 (2.72) and R_gamma
  1.0558 (1.0538). Per-couple correlations are 0.81, 0.76, 0.80 and 0.71.
  Two fewer waves move ρ's location little.

**Wealth dynamics, wave 5 to 6** (population θ, headline card weights; model
paths without the observation noise; Z illiquid, X liquid; "big" = a change
beyond the larger of half the starting value and $20,000):

```
                      ΔZ median   ΔZ p10    ΔZ p90   Z big up  Z big down  Z down   ΔX p10   ΔX p90   corr(ΔX, ΔZ)
PSID couples             +7,000   -91,000  +197,000    31.5%      11.0%     36.2%   -13,000  +21,000      +0.29
model                   +30,000    -2,000   +90,000    22.0%       0.7%     13.0%   -17,000  +14,000      -0.50
```

Liquid wealth by age, PSID couples (gross) against the model's own
households:

| ages | PSID median | PSID in debt | model cardholders: median / in debt | model, no card: median |
|---|---|---|---|---|
| 35–39 | $0 | 44% | $0 / 48% | $3,000 |
| 40–44 | $0 | 46% | $0 / 49% | $4,000 |
| 45–49 | $0 | 49% | −$1,000 / 51% | $4,000 |

- **§24's liquid level misfit is gone for couples.** The model's cardholders
  are in debt about as often as PSID couples (48–51% against 44–49%), with
  medians near zero on both sides. Under §24 the model was 65–83% in debt
  against PSID's 21–22%, with a −$6,000 to −$13,000 median.
- **The illiquid misfit is the one left.**
  - **The model's illiquid wealth climbs steadily:** median +$30,000 in two
    years, falling for 13% of couples and by a large amount for 0.7%.
  - **PSID couples' illiquid wealth is far more volatile:** median +$7,000,
    falling for 36% and by a large amount for 11%. Its upper tail is about
    twice the model's (p90 +$197,000 against +$90,000). Its lower tail is far
    deeper (p10 −$91,000 against −$2,000).
  - **The two accounts move in opposite directions in the model** (−0.50:
    money moves from one to the other) and together in PSID (+0.29: house
    prices, markets and income move both).
  - **What noise can and cannot explain:** observation noise drawn
    independently for each account would add falls and pull the correlation
    toward 0. It cannot make the correlation positive. This is §43.7's
    persistent excess illiquid volatility, now seen out of sample.
  - **Correction (§44.2): most of this misfit is measurement noise.** The
    model rows above are noise-free, while PSID's carry PSID's own noise.
    With A2n's training noise on the model's windows, couples' region
    shows:
    - 30% of one-wave illiquid changes falling, against PSID couples' 36%;
    - a p10 of −$70,000, against PSID's −$74,000.

    What remains is the correlation sign and who holds illiquid wealth at
    all, not its volatility.

**Limits.**
- Couples only, one two-wave horizon.
- Starting states are the observed wave-5 values, which carry their own
  noise.
- Card access is imputed for the 25% of couples never seen borrowing.

**Reproduce.**

    ./scripts/run_oos_optionA2n.sh        # 5-wave members, then forecasts -> outputs/oos_optionA2n/oos_results.json
    PYTHONPATH=. .venv/bin/python scripts/plot_optionA2_psid.py \
        --series "A2n, waves 1-7 (5 members)=outputs/psid_optionA2n_couples" \
                 "A2n, waves 1-5 only (5 five-wave members)=outputs/oos_optionA2n/oos_household_thetas.npz" \
        --out figures/48_optionA2n_oos_thetas.png \
        --title "PSID couples' posterior means: A2n from all seven waves and from waves 1-5 (the out-of-sample forecasts' parameters)"

---

## 44. Option A3: an illiquid valuation shock, built and calibrated, then put on hold

**Why.** §43.12's wealth dynamics suggested that the model's illiquid
wealth is too smooth. In Laibson et al.'s model the illiquid balance never
changes in value: its return R_gamma is paid out as a consumption dividend,
(R_gamma − 1)·Z, and Z moves only by deposits and withdrawals.

**Decided 2026-10-13 (user):**
- a per-household yearly valuation shock on Z, independent across couples
  and years, which households know about and plan for;
- its size calibrated from PSID as a range and marginalised, as with §43.9's
  noise.

The plan was the simulator change, a PSID calibration, then a 4,096-draw
pilot (~14 GPU-h) with gates stated in advance, then the full run after a go.

### 44.1 The shock in the simulator

- **`ModelSpec.z_return_sd`** is the annual sd of the shock. The chosen
  balance Z′ arrives as Z′·g, with log g ~ N(−σ²/2, σ²). E[g] = 1, so
  R_gamma stays the mean return.
- **`twoasset.z_shock_matrix`** puts it on the grid:
  - 9 Gauss–Hermite nodes, rescaled so the discrete mean of g is exactly 1;
  - each Z·g split between its two neighbouring grid points with linear
    weights;
  - below the top of the grid, E[Z_next | Z′] = Z′ exactly. Zero stays zero.
  - Gains beyond the top point ($3.47M) are capped. Over the last five grid
    points that pulls the mean down by 1–4% a year at σ = 0.1 and 8–12% at
    σ = 0.3. Below $1M the drift is under 0.3% even at σ = 0.5.
- **The solve** integrates over the matrix in the expectation step, on both
  the CPU (`_expectation_step`) and the GPU (`solve_batch`). It acts on the Z
  axis only, so it commutes with the income step, and its cost is negligible.
- **The simulation** draws each household's next Z from the same matrix, in
  both `simulate` and `simulate_from`. These draws come from their own stream,
  `default_rng([seed, 30])`, so income and state shocks are unchanged.
- **`dispatch.simulate_batch_twoasset_gpu(z_sd=...)`** takes σ per draw and
  groups by it as by R_gamma. `simulate_one_twoasset(z_sd=...)` does the
  same for a single draw.
- **Tests:** `tests/test_zshock.py` (9) checks that:
  - the matrix is a mean-preserving spread;
  - the simulation's transitions are the solve's matrix;
  - σ = 0 never builds the shock;
  - with the shock, the solve and illiquid paths change while income is
    unchanged;
  - `simulate_from` draws it too;
  - GPU and CPU panels are identical with the shock on;
  - dispatch at σ = 0 is bit-identical, and σ > 0 moves illiquid wealth only.

  The existing simulator tests also pass (130), so every dataset so far is
  unchanged.
- **Not yet done:** the generation flag (`--zshock_range`). It waits on
  §44.3.

### 44.2 Calibration from PSID: among couples who hold illiquid wealth, the model already matches

**Script:** `scripts/illiquid_shock_calibration.py`. It writes
`outputs/optionA3/zshock_calibration.json` and `logs/zshock_calibration.log`.

**Statistic:** d = V₆ − V₁, how much faster illiquid changes spread over six
waves than over one.
- The scale is the network's input scale: asinh of wealth over the
  household's mean income.
- V_k is IQR-based. iid noise cancels in d to first order.
- The model's windows carry A2n's illiquid noise, drawn as in training.

**The first pass ignores behaviour.** It compounds the shock onto A2's stored
windows at the wave level, keeping each window's deposits:

    Z̃_{w+1} = max(Z̃_w·G_w + (Z_{w+1} − Z_w), 0),   log G ~ N(−σ², 2σ²)

**Cells and rule:** §43.9's rule, on couples' region, with 96 cells and
286,720 windows.

**First, a correction to §43.12.** Its dynamics table compared noise-free
model paths with PSID data, which carry PSID's own noise. With A2n's noise on
the model's windows, couples' region has:
- 30% of one-wave illiquid changes falling (PSID couples 36%);
- a p10 of −$70,000 (PSID −$74,000).

**Over all couples,** PSID's d is 0.79 (90% 0.68–0.94). The model's median
cell has 0.41.
- The rule gives a range of [0, 0.39] a year.
- 46 of 96 cells cannot reach PSID's d at any σ ≤ 0.6, among them the median
  cell of every ρ bin below 2.5.

The reason is who holds illiquid wealth. A multiplicative shock cannot move a
zero balance:

| share of windows | always ≥ 0.5 × income | always < 0.1 × income | in between |
|---|---|---|---|
| PSID couples | 0.30 | 0.03 | 0.66 |
| model, ρ 0.5–0.75 | 0.52 | 0.31 | 0.17 |
| model, ρ 1.5–2.5 | 0.46 | 0.17 | 0.36 |
| model, ρ 3.5–5 | 0.50 | 0.09 | 0.41 |

The model is polarised: many couples always hold illiquid wealth and many
never do. PSID couples mostly move between the two. Pooled over everyone, the
rule asks the shock to make up for the never-holders through the holders.

**Among holders** (illiquid wealth ≥ 0.5 × mean income in every wave, on the
observed values, for both PSID and the model), the variance of k-wave changes
is:

```
                                    k = 1     2      3      4      5      6       d
PSID couples' holders (30%)          0.179  0.239  0.300  0.369  0.532  0.568   0.389 (90% 0.163-0.523)
model, couples' region, no shock     0.182  0.230  0.288  0.351  0.415  0.494   0.312
model, sigma = 0.14                  0.214  0.292  0.372  0.453  0.531  0.621   0.407
```

- **Without any shock** the model reproduces PSID holders' profile closely.
  V₁ agrees to 0.003. The model's median cell has d 0.284, inside PSID's 90%
  interval.
- **The rule gives a range of [0, 0.14] a year.**
  - The minimum's 90% interval is 0–0.15. It is reached at ρ 1.5–2.5, β
    0.4–0.7, no card.
  - By ρ bin, the median need is 0.11–0.20.
  - Only 1 of 86 cells cannot reach it.
- **At σ = 0.14** the model overshoots PSID holders' V₁ (0.214 against
  0.179). Falls barely move: 31% to 32%.

**Reading.**
- **§43.12's illiquid volatility misfit is mostly measurement noise.** A2n
  already carries that noise.
- **Among couples who hold illiquid wealth, the model's persistence matches
  PSID without a shock,** within PSID's interval. The shock the data ask for
  is 0 to 0.14 a year, and σ = 0 is consistent with them.
- **The misfit that remains is composition: who holds illiquid wealth at
  all.** A valuation shock cannot fix it. Two untested candidates:
  - PSID's illiquid wealth is net of non-housing debt (student, medical,
    family loans) and floored at 0 (`build_psid_tensor.py`), so many couples
    hover near zero as their debts change;
  - lumpy transactions, such as house purchases, which the model does not
    have.
- **The liquid–illiquid correlation's sign** (PSID +0.29, model −0.50) is
  also outside what a shock on Z alone can change.

### 44.3 Status: shelved (user, 2026-10-13)

- **The pilot was not launched.** The calibration that was to set its range
  shows the shock is barely needed.
- **The simulator change is kept,** tested and off by default.
- **The generation flag was not added.**
- **Next:** probe the holding-pattern misfit without regenerating (§44.4).

### 44.4 Probe: PSID illiquid wealth net of secured debt only

**Question.** PSID couples are mostly "in between" holders (§44.2). Is that
an artefact of netting unsecured debts out of illiquid wealth and flooring
it at zero?

**Built.**
- **The flag:** `build_psid_tensor.py --illiquid_debts {all,secured}`.
  - `all` is the definition used so far: every non-card debt.
  - `secured` subtracts only the debts that are secured by illiquid assets:
    other real estate, and farm and business.
  - It leaves out student, medical, legal, family and other loans, which the
    model has no place for.
- **The splice:** `scripts/splice_psid_column.py` took the illiquid column
  from the `secured` build and put it into the couples tensor, giving
  `psid_x_comphs_couples_illsecured.pt`. It refuses to splice unless both
  hold:
  - the `all` rebuild reproduces the couples' illiquid column exactly;
  - the `secured` build differs from the `all` build in that column only.

  Both held. The change touches 35.5% of household-waves and 71% of couples.

**PSID couples under the two definitions:**

| | all non-card debt (as used) | secured debt only |
|---|---|---|
| household-waves at zero | 14.1% | 5.0% |
| illiquid / mean income, p25 / median / p75 | 0.22 / 1.03 / 2.36 | 0.35 / 1.17 / 2.48 |
| holders / never / in between | 0.30 / 0.03 / 0.66 | 0.34 / 0.01 / 0.65 |
| start below 0.5 × income and end above | 36% | 36% |
| start above and end below | 6% | 5% |
| holders' d (90%) | 0.389 (0.163–0.523) | 0.290 (0.137–0.529) |
| all couples' d (90%) | 0.790 (0.684–0.938) | 0.758 (0.607–0.887) |
| noise signature a | 0.063 | 0.051 |

- **Holders:** the model's median cell has d 0.284, so under the secured
  definition the rule's range for the shock is [0, 0]. No cell needs one.
- **All couples:** the range is [0, 0.34], and 44 of 96 cells cannot reach
  PSID's d. Outputs are in `outputs/optionA3/zshock_calibration_illsecured.json`.

**A2n's posteriors on the secured tensor** (`optionA.py psid`, the five A2n
members, uncorrected arm; split with `compare_psid_runs.py --x_b`):
- **Couples' medians:** β 0.600 → 0.617, δ 0.9847 → 0.9852, ρ 2.718 →
  2.705, R_gamma 1.0538 → 1.0555.
- **The 290 couples whose input changed:** median shifts are about 0. The
  p10 / p90 of the shifts are −0.30 / +0.06 for ρ and −0.002 / +0.060 for β.
- **The 119 unchanged couples are identical,** which checks the splice.
- **Figure 49:** couples' means under both definitions.

**Reading.**
- **Netting unsecured debt is not behind the holding-pattern misfit,** and
  it barely moves the estimates. The headline keeps the definition used so
  far; the secured variant is a robustness check.
- **Without that netting, the valuation shock is not needed at all for
  holders.** A2n's noise alone reproduces their persistence.
- **The misfit is about when couples accumulate.**
  - **PSID:** a third of couples build illiquid wealth from below half a
    year's income to above it within the 12 years.
  - **The model, in couples' region:** couples mostly hold it throughout
    (46–52%) or never (9–31%).

  That is a question of levels by age, not of volatility. It belongs with
  the open items on the income process (§43.6 (c)) and on initial
  conditions (§42–43).

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/build_psid_tensor.py --match_laibson --with_pension \
        --illiquid_debts all --out data/processed/psid_x_pension_illdebts_all.pt
    PYTHONPATH=. .venv/bin/python scripts/build_psid_tensor.py --match_laibson --with_pension \
        --illiquid_debts secured --out data/processed/psid_x_pension_illdebts_secured.pt
    PYTHONPATH=. .venv/bin/python scripts/splice_psid_column.py --base data/processed/psid_x_comphs_couples.pt \
        --check data/processed/psid_x_pension_illdebts_all.pt \
        --source data/processed/psid_x_pension_illdebts_secured.pt \
        --feature illiquid_assets --out data/processed/psid_x_comphs_couples_illsecured.pt
    PYTHONPATH=. .venv/bin/python scripts/illiquid_shock_calibration.py \
        --psid_x data/processed/psid_x_comphs_couples_illsecured.pt \
        --out outputs/optionA3/zshock_calibration_illsecured.json
    PYTHONPATH=. .venv/bin/python scripts/optionA.py psid --run_dirs outputs/optionA2n/s{0..4} \
        --x data/processed/psid_x_comphs_couples_illsecured.pt --out outputs/psid_optionA2n_couples_illsecured
    PYTHONPATH=. .venv/bin/python scripts/compare_psid_runs.py --a outputs/psid_optionA2n_couples \
        --b outputs/psid_optionA2n_couples_illsecured --x data/processed/psid_x_comphs_couples.pt \
        --x_b data/processed/psid_x_comphs_couples_illsecured.pt
    PYTHONPATH=. .venv/bin/python scripts/plot_optionA2_psid.py \
        --series "A2n, couples (illiquid net of all non-card debt)=outputs/psid_optionA2n_couples" \
                 "A2n, couples (illiquid net of secured debt only)=outputs/psid_optionA2n_couples_illsecured" \
        --out figures/49_optionA2n_illiquid_debts.png \
        --title "PSID couples' posterior means under A2n: illiquid wealth net of all non-card debt and of secured debt only"

### 44.5 Illiquid wealth by age: too much too early, and a zero mass that does not fade

**Question.** §44.4 left one illiquid misfit: who holds illiquid wealth.
Is it timing, with the model's couples building illiquid wealth too early or
too late?

**Script:** `scripts/illiquid_by_age.py`. It writes
`outputs/optionA3/illiquid_by_age.json`, `logs/illiquid_by_age.log` and
figure 50. CPU only; nothing is re-solved.

**Design: each couple's posterior predictive.**
- **Ages.** Each of the 409 PSID couples gets model windows over its own
  ages: the window starts so that its age column matches the couple's first
  wave.
- **Parameters.** They are taken near the couple's A2n posterior (uncorrected
  arm, the headline). The windows are cut from the annual panels stored with
  A2's main run and strip (35,840 draws).
  - `posterior`: 64 draws from the couple's posterior, approximated as
    independent normals truncated to the box. Each is matched to its nearest
    stored draw, and one of that draw's 16 simulated couples is used.
  - `mean`: the 4 stored draws nearest the posterior mean, with all 16 of
    each draw's couples.
  - Matched draws lie a median 0.10–0.13 posterior sd from their targets in
    every parameter.
- **Card access.** A couple seen with negative liquid wealth (325 of 409) is
  matched to cardholder draws only. The rest are matched to draws of either
  type.
- **Noise.** The model's windows carry A2n's observation noise.
- **Weighting.** Every couple has the same number of model windows.
- **Statistic.** The ratio r of illiquid wealth to the window's mean income,
  per household-wave, by age.

**PSID couples against the model (posterior variant):**

```
                    median r          share r >= 0.5     share r < 0.1      share <= 0         median illiquid ($)   median income ($)
ages          PSID  PSID-s  model   PSID  PSID-s model   PSID PSID-s model   PSID PSID-s model   PSID      model       PSID     model
25-29         0.21  0.27    0.38    0.25  0.28   0.46    0.39  0.23  0.39    0.28  0.09  0.32     9,696    18,372     39,346   37,000
30-34         0.38  0.48    0.61    0.44  0.48   0.52    0.32  0.20  0.36    0.22  0.07  0.31    20,685    30,881     50,094   43,000
35-39         0.75  0.88    1.09    0.59  0.65   0.59    0.24  0.13  0.32    0.17  0.05  0.28    45,002    58,029     60,912   48,000
40-44         1.13  1.28    1.80    0.67  0.72   0.65    0.17  0.10  0.27    0.12  0.05  0.24    79,572   101,659     69,668   51,000
45-49         1.37  1.50    2.95    0.73  0.77   0.73    0.15  0.09  0.21    0.11  0.05  0.20    88,527   171,956     74,443   53,000
50-54         2.09  2.22    3.99    0.83  0.86   0.78    0.10  0.07  0.18    0.06  0.02  0.16   144,122   236,635     73,144   51,000
55-59         2.52  2.68    5.39    0.86  0.89   0.81    0.06  0.04  0.14    0.06  0.03  0.13   177,860   314,640     67,897   48,000
```

PSID is net of all non-card debt (the estimation input). PSID-s is net of
secured debt only (§44.4).

The model's p90 of r is 3.7 at 25–29 and 22 at 55–59. PSID's is 1.5 and 7.0.

**Window kinds.** "Up" means r below 0.5 in the first wave and at or above it
in the last; "down" is the reverse.

| share of couples | holders | never | up | down | other |
|---|---|---|---|---|---|
| PSID couples | 0.30 | 0.03 | 0.36 | 0.06 | 0.24 |
| PSID couples, secured | 0.34 | 0.01 | 0.35 | 0.05 | 0.24 |
| model, posterior | 0.51 | 0.16 | 0.18 | 0.05 | 0.10 |
| model, posterior mean | 0.51 | 0.13 | 0.20 | 0.06 | 0.11 |

**Couple by couple.** For each kind of PSID couple, the model's predicted
kinds:

| PSID kind (n) | model: holders | never | up |
|---|---|---|---|
| holders (124) | 0.62 | 0.10 | 0.16 |
| up (146) | 0.53 | 0.14 | 0.19 |
| other (100) | 0.42 | 0.22 | 0.19 |
| down (25) | 0.38 | 0.28 | 0.17 |
| never (14) | 0.25 | 0.38 | 0.16 |

The estimates carry some of who holds: 0.62 holders for PSID's holders
against 0.25 for its never-holders. But the model gives every kind of couple
16–19% up-movers. PSID has 36%.

**The model's zeros.** From the same couples' annual panels, ages 20–60:
- **The share at exactly zero** falls only from 30% at 25 to 16% at 60.
- **Most zeros are drained balances, not balances never started.**
  - 36% of couples drain a positive balance to zero at least once.
  - 77% of those at zero at 45 held some earlier.
- **The drained balances are small:** median $4,000 (p10 $2,000, p90
  $12,000), or 0.2 × income.
- **Drains happen in card debt:** 75% of drains, against 28% of other years
  with a balance.
- **They are not responses to bad income draws.** Mean log income growth in
  a drain year is +0.27, against 0.00 in other years.
- **Zero spells after a drain last a median 11 years** (p25 6, p75 21,
  censored at 60).

**Sensitivity.** On the corrected arm (`--arm corrected`, whose couples'
median δ is 0.977 against 0.985), the model's median r matches PSID through
40–44: 0.30 / 0.48 / 0.80 / 1.30 against 0.21 / 0.38 / 0.75 / 1.13. It still
overshoots after 45 (2.2–4.1 against 1.4–2.5). Its window kinds are 0.47 /
0.19 / 0.18 / 0.05 / 0.12. The zero mass, the drains and the up-mover
shortfall are the same. Output: `outputs/optionA3/illiquid_by_age_corrected.json`.

**Reading.**
- **Partly timing.** At the headline estimates the model's couples hold more,
  earlier:
  - 46% hold at least half a year's income at 25–29, against 25%;
  - the median ratio is 1.4–2.2 times PSID's at every age.

  Young couples who already hold cannot become up-movers. How big the
  overshoot is depends on δ: the corrected arm fits levels to the mid-40s.
- **Partly a zero mass that does not fade.**
  - **PSID:** the share near zero falls steadily with age. Net of secured
    debt it is 4% by 55–59.
  - **The model:** 14% are still near zero at 55–59, against PSID's 6%.
    They are mostly couples with card debt who drained a small balance and
    stayed out for about a decade.
- **Both point to how illiquid wealth accrues in PSID, which the model does
  not have:** gradual, near-automatic accumulation.
  - It is mortgage principal and employer pension contributions in PSID's
    illiquid wealth.
  - In the model, every deposit is a discretionary choice, and a small
    balance is drained when card debt makes that worthwhile.

  This is a hypothesis; it is not tested here.
- **The income profile is flatter than PSID couples'.** The model's median
  peaks at $53,000; PSID couples' at $74,000. That is §43.6 (c). The ratio r
  is relative to each window's own mean income, so it absorbs part of this,
  but not the timing of when saving is cheap.
- **Not volatility, and not netting (§44.2–44.4).** The valuation shock stays
  shelved.

**Figure 50:**
- median r with the p25–p75 band by age;
- the shares at ≥ 0.5 and < 0.1 by age;
- window kinds, PSID on both definitions against the model's two variants.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/illiquid_by_age.py
    PYTHONPATH=. .venv/bin/python scripts/illiquid_by_age.py --arm corrected \
        --out outputs/optionA3/illiquid_by_age_corrected.json --fig /tmp/fig50_corrected.png

### 44.6 What PSID couples' illiquid wealth is made of: home equity builds it, vehicles keep it off zero

**Question.** §44.5's reading was that PSID couples' illiquid wealth accrues
near-automatically, through mortgage principal and employer pension
contributions, and that this is what the model lacks. This splits the
estimation input into its parts to test that.

**Script:** `scripts/psid_illiquid_decomposition.py`. It writes
`outputs/optionA3/psid_illiquid_decomposition.json`,
`logs/psid_illiquid_decomposition.log` and figure 51.

**Components** (2010 dollars, summed exactly as `build_psid_tensor.py` sums
them for the couples tensor):
- home equity (PSID's wealth with equity minus without);
- DC pensions (Section P);
- IRAs; stocks outside IRAs; vehicles (net of their loans);
- other real estate, and other assets, both net of their debts;
- unsecured debt (student, medical, legal, family and other loans), as a
  negative.

Their sum, floored at zero, reproduces the tensor's illiquid column
exactly; the script refuses otherwise. 11.5% of household-waves are below
zero before the floor.

**Laibson et al.'s definition has the same scope.** Their illiquid wealth is
total wealth less liquid wealth, so it includes housing, vehicles net of
vehicle loans and retirement accounts (`2_buildmoments.do`: `nfin_nw`;
`4_initialwealth.do`).

**By age:** each component's mean over mean window income, so the
components add up to the mean ratio before the floor.

```
ages   owner   home    DC    IRA  stocks  vehicles  other RE  other  unsecured   total   median r
25-29  0.45    0.26   0.04   0.02   0.00     0.22      0.05    0.08    -0.20      0.48     0.21
30-34  0.57   -0.01   0.11   0.06   0.03     0.24     -0.02    0.18    -0.19      0.39     0.38
35-39  0.67    0.74   0.20   0.12   0.06     0.25      0.06    0.15    -0.20      1.37     0.75
40-44  0.75    0.89   0.38   0.22   0.05     0.27      0.05    0.30    -0.15      2.02     1.13
45-49  0.76    1.05   0.49   0.31   0.11     0.28      0.06    0.33    -0.13      2.50     1.37
50-54  0.81    1.40   0.87   0.59   0.39     0.33      0.09    0.15    -0.13      3.69     2.09
55-59  0.86    2.18   0.61   0.41   0.13     0.29      0.08    0.09    -0.10      3.69     2.52
```

- **Home ownership** rises from 45% to 86%.
- **DC pensions:** 16–39% of household-waves hold one.
- **Vehicles:** 88–92% hold them, worth 0.22–0.33 × income on average, at
  every age.

**What changes over the 12 years:** the mean change, first wave to last,
over window mean income.

| kind (n) | home | DC | IRA | stocks | vehicles | other | unsecured | total |
|---|---|---|---|---|---|---|---|---|
| holders (124) | 1.46 | 0.31 | 0.43 | 0.76 | 0.08 | −0.35 | −0.03 | 2.66 |
| **up (146)** | **2.88** | 0.23 | 0.18 | 0.04 | 0.19 | 0.10 | 0.02 | 3.63 |
| other (100) | 0.56 | 0.14 | 0.10 | 0.04 | −0.03 | −0.07 | −0.09 | 0.65 |
| down (25) | −0.40 | −0.13 | 0.01 | 0.01 | −0.38 | −0.81 | −0.19 | −1.89 |

"Other" here is other real estate plus other assets.

- **Up-movers' rise is 79% home equity.** For 76% of them home equity is the
  largest single rise. DC pensions are 6% of the rise, and the largest for
  8%.
- **Tenure.**
  - **Buyers:** 36% of up-movers went from renting to owning within the
    window. Of all couples who did, 73% are up-movers.
  - **Continuing owners:** 54% of up-movers owned throughout. Their home
    equity rose a mean 3.8 × income.

**With parts left out:**

| illiquid wealth | holders | never | up | down | other | share < 0.1 × income, 25–29 → 55–59 |
|---|---|---|---|---|---|---|
| as estimated | 0.30 | 0.03 | 0.36 | 0.06 | 0.24 | 0.39 0.32 0.24 0.17 0.15 0.10 0.06 |
| without home equity | 0.06 | 0.06 | 0.23 | 0.13 | 0.52 | 0.46 0.37 0.35 0.27 0.25 0.24 0.19 |
| home equity only | 0.17 | 0.15 | 0.44 | 0.04 | 0.21 | 0.65 0.54 0.41 0.32 0.28 0.21 0.15 |
| **without vehicles** | 0.23 | 0.09 | 0.38 | 0.04 | 0.26 | **0.58 0.52 0.37 0.29 0.25 0.15 0.12** |
| model at couples' estimates (§44.5) | 0.51 | 0.16 | 0.18 | 0.05 | 0.10 | 0.39 0.36 0.32 0.27 0.21 0.18 0.14 |

**Price against paydown, continuing owners.** The extract has no house value
or mortgage balance, only home equity and the annual mortgage payment, so
two bounds are used, per two-year gap.

**Owners with a mortgage:** the equity gain against twice the annual
payment. Payments include interest, so this bounds principal from above. On
a 30-year loan at 3.5–5%, principal is about 0.3–0.65 of the payment
between years 5 and 20.

| gap | n | equity gain, p50 | 2 × payment, p50 | gain above 2 × payment |
|---|---|---|---|---|
| 2011–13 | 216 | $1,300 | $19,000 | 20% |
| 2013–15 | 209 | $8,200 | $18,700 | 35% |
| 2015–17 | 224 | $12,600 | $18,600 | 41% |
| 2017–19 | 229 | $12,700 | $18,600 | 41% |
| 2019–21 | 195 | $22,600 | $18,000 | 55% |
| 2021–23 | 176 | $24,900 | $19,100 | 56% |

- **Through 2019,** the typical gain is within what amortisation alone gives:
  about $5,600–12,100 over two years at the median payment.
- **From 2019,** it is about twice that. That is the post-2019 rise in house
  prices.

**Owners with no payment in either wave:** their equity is the house value.
Its median real growth is about 0 a year, pooled. But n is only 22–55 per
gap, and these values are self-reported and include moves, so the series
(figure 51, right) is noisy.

**Reading.**
- **Pensions are not it.** For comphs couples, DC balances add 6% of
  up-movers' rise. The pension half of §44.5's hypothesis is rejected.
- **Housing is it,** through three channels:
  - **Buying a home.** A lumpy move into illiquid wealth, by about a fifth
    of all couples (18%), most of whom then become up-movers. In the model,
    illiquid deposits are not tied to a purchase or a down payment, and
    young couples already hold illiquid wealth: 46% at ≥ 0.5 × income at
    25–29, against PSID's 25%, when only 45% of PSID couples own.
  - **Amortisation.** Contractual principal repayment roughly accounts for
    continuing owners' typical equity gains through 2019. The model has no
    such forced saving.
  - **House prices after 2019.** A gain common to every owner in this one
    calendar period, which no lifecycle model with a constant R_gamma
    produces.
- **§44.5's zero mass is a vehicles misfit.** It locates the misfit; it
  does not excuse it.
  - **PSID:** nearly every couple owns a vehicle (0.22–0.33 × income), which
    keeps it off zero. Without vehicles, PSID couples' share below 0.1 ×
    income would be 0.58 at 25–29 and 0.12 at 55–59, at or above the model's
    0.39 and 0.14.
  - **The model:** it has no durable that every couple holds, so its
    low-wealth couples sit at Z = 0. They drain small balances in card debt
    (§44.5), which almost no PSID couple does with its car.
  - **Vehicles stay in the definition.** The model's illiquid asset is meant
    to hold them:
    - Laibson et al.'s illiquid wealth includes vehicles net of their loans;
    - the R_gamma dividend stands for the service flow of durables such as
      homes and cars;
    - A2's seed pool, the training households' starting wealth, is on the
      same definition (§43).

    Dropping vehicles because the model does not reproduce them would fit
    the data to the model. The without-vehicles numbers are a diagnostic of
    where the zero mass comes from, never an estimation input.
- **What is left, on the shared definition:**
  - **Timing:** the model's couples hold illiquid wealth too early.
  - **No durable floor:** nearly every PSID couple keeps some illiquid
    wealth (a vehicle), while the model lets it go to zero.
  - **No housing-specific accrual:** no purchase step, no amortisation, no
    common price gains. These make PSID couples' build-up gradual and
    tenure-driven.

  These are limits of the model, not of the data. Netting (§44.4) and
  volatility (§44.2) are not it.

**Figure 51:**
- mean components by age, with the median ratio;
- the 12-year changes by kind of couple;
- continuing owners' equity gain against the payment bound, per gap.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/psid_illiquid_decomposition.py

## 45. A population layer over the household posteriors: couples differ in β, δ and R_gamma, and pooled intervals are not yet calibrated

**Why (user, 2026-10-13).** One couple's posterior looked about as wide as the spread across all couples. If so, the household estimates would only be reproducing Laibson et al.'s single point. The numbers (A2n couples, uncorrected arm):

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| one couple's 90% interval ÷ the 5–95% range of couples' posterior means | 1.30 | 0.48 | 1.67 | 0.78 |
| reliability, var(means) / (var(means) + E[posterior var]) | 0.38 | 0.57 | 0.28 | 0.61 |
| contraction on simulated households, held-out | 0.36 | 0.54 | 0.60 | 0.53 |

β is weakly identified per couple even when the model is true.

**Plan (approved):**
- fit the population distribution g of θ over the 409 couples from their posteriors;
- test whether its spread exceeds what couples sharing one θ would produce;
- use g as each couple's prior (empirical Bayes), but only after simulated checks with gates stated in advance.

The two misspecification plans (§44.6) are parked.

### 45.1 Method

- **Draws.** `weighted.sample_draws` keeps each couple's 4,000 weighted draws. `sample_weighted`'s summaries are bit-identical to before.
- **Population g.** M1, the headline, is a normal in u (each parameter's logit on its box), with full covariance. Variants:
  - M1d: diagonal covariance;
  - M2: two normals;
  - TN: independent normals in θ truncated to the box. This family cannot pile mass at an edge by stretching it, which a wide normal in u can.
- **Marginal likelihood by importance sampling.** Each couple's points are its posterior draws plus 4,096 reference points of its own, drawn around the current fit at several widths and refitted twice. The two sets are combined by the balance heuristic.
  - **Why reference points:** recycling the draws alone leaves a floor. In the conjugate test (`test_reference_points_remove_the_recycling_floor`: 1,200 households sharing one θ, 3 dimensions), recycling leaves more than 0.3 of the likelihood's width on a spread that is truly zero. With reference points it falls to the statistical floor.
  - **Why each couple's own:** shared reference points carry one Monte Carlo error common to all couples. It does not average out over couples, and on the conjugate fixture it halved two of three spreads.
- **Fits** use L-BFGS on the GPU. Uncertainty comes from the observed information and from a 200-resample bootstrap over couples.
- **Code:** `src/hh_npe/evaluation/population.py`, tested in `tests/test_population.py` (11 tests). The conjugate normal case recovers the population and the analytic pooled posteriors, and the reference points remove the floor.

### 45.2 The network's own likelihood fails the uniform test

The likelihood implied by the network, q/p̃, was put through the uniform test of §45.3: 5 populations of 512 SBC households, whose true population is uniform on the box.

| | fitted / realised logit sd: five-member ensemble | one member (s0) | pooled 90% coverage: ensemble | one member |
|---|---|---|---|---|
| β | 0.85 / 1.82 (−54%) | 2.18 / 1.82 (+20%) | 0.24 | 0.28 |
| δ | 1.89 / 1.88 (0%) | 2.51 / 1.88 (+33%) | 0.73 | 0.68 |
| ρ | 2.14 / 1.72 (+25%) | 2.30 / 1.72 (+34%) | 0.60 | 0.58 |
| R_gamma | 1.58 / 1.81 (−13%) | 1.13 / 1.81 (−38%) | 0.68 | 0.58 |

Unpooled coverage is 0.87–0.91 throughout. Pooling raises the MSE by ×1.3–3.0.

**Reading.**
- **The posteriors are fine one at a time:** unpooled coverage is 0.87–0.91 here, and the SBC of §43.11 passes.
- **But the implied likelihoods are not accurate enough to deconvolve.** Their errors in width and shape change sign from one model to the next: averaging the members narrows β, while a single member widens it. They add up coherently across couples.
- **β suffers most:** it is weakly identified, so a small error in a likelihood's width moves the estimated spread a lot.

PSID fits made with this likelihood (β piled at 0.31) are not results.

### 45.3 The summary likelihood: learned from simulation

**Summary.** A couple is summarised by s, its posterior mean in u from the same 4,000 draws. p(s | θ) is learned by maximum likelihood (`summary_likelihood.SummaryMDN`: 4 full-covariance normals, an MLP of u(θ)).

**Training data:** 29,504 simulated pairs, from all held-out households plus a seeded random half of the SBC set, validated by draw.
- Any summary gives a valid likelihood, so this costs efficiency, never validity.
- The likelihood's widths are measured from how s actually scatters.

**The split had to be random.** The SBC set is a Sobol sequence, whose consecutive points alternate halves of the δ axis. A first split by draw parity left δ ≥ 0.925 untrained in the SBC half.

**Calibration on the 8,192 untrained SBC households:** 90% coverage of s is 0.897–0.913, and PIT KS p ≥ 0.08, for all four parameters.

**The uniform test, 5 populations of 512 untrained households:**

| | fitted logit sd | realised | bias | Hessian 90% covers | pooled 90% coverage | unpooled |
|---|---|---|---|---|---|---|
| β | 1.79 | 1.82 | −2% | 5 of 5 | 0.864 | 0.891 |
| δ | 1.87 | 1.88 | −1% | 5 of 5 | 0.888 | 0.884 |
| ρ | 1.71 | 1.72 | −1% | 5 of 5 | 0.863 | 0.897 |
| R_gamma | 1.73 | 1.81 | −4% | 5 of 5 | 0.902 | 0.910 |

Code: `scripts/hierarchical_summary.py`, tested in `tests/test_summary_likelihood.py`.

### 45.4 Validation where PSID's population sits

**V1, the null: every couple shares one θ.** Each null has 8,192 households simulated with the training generation's solver, settings and seed pool, starting at PSID couples' first-wave ages, with A2n noise. From these, 10 populations of 409 per card mix (50% and 85% cardholders). Three common θ:
- A2n's median posterior mean, (0.600, 0.985, 2.72, 1.054);
- Laibson et al.'s point, (0.531, 0.989, 1.94, 1.05);
- PSID's fitted population median, (0.351, 0.996, 2.55, 1.046), at β's floor.

Results:
- **The interior nulls are located accurately.** A shared β of 0.60 is fitted at 0.58–0.59 and 0.531 at 0.50–0.51. δ and R_gamma are essentially exact.
- **The method does not pull an interior population to the floor.**
- **At the floor, β is fitted at 0.39–0.40** against 0.351: a pull toward the interior.

**Spurious spread, against PSID:**

| | null 95th percentile, logit sd | PSID | null 95th percentile, natural sd, at PSID's location | PSID natural sd |
|---|---|---|---|---|
| β | 0.71 | **1.78** | 0.064–0.077 | **0.134** |
| δ | 0.39 | **0.88** | 0.0014–0.0018 | **0.0050** |
| ρ | 0.75 | 0.70 | 0.60–0.74 | 0.71 |
| R_gamma | 0.67 | **2.34** | 0.0075–0.0084 | **0.018** |

**V2, recovery at PSID's population.** 256 θ were drawn from PSID's fitted g, with R_gamma and card type per block of 16 as in generation, and 16 households each. That gives 10 populations of 409, with about 210 distinct θ each.
- Resampling the untrained SBC half was tried first, but left an ESS of 36: PSID's population sits where a uniform set has few draws.

| | fitted / realised logit sd | bias | Hessian 90% covers | G2 | pooled 90% coverage | unpooled | MSE pooled ÷ unpooled |
|---|---|---|---|---|---|---|---|
| β | 1.41 / 1.87 | −24% | 4 of 10 | fail | 0.68 | 0.50 | 0.25 |
| δ | 1.12 / 0.92 | +20% | 2 of 10 | fail | 0.85 | 0.55 | 0.04 |
| ρ | 0.75 / 0.76 | −1% | 10 of 10 | pass | 0.84 | 0.95 | 0.78 |
| R_gamma | 2.87 / 2.85 | +0% | 9 of 10 | pass | 0.83 | 0.74 | 0.98 |

- **The fitted β centre** is −1.71 in logit against a realised −2.68. Near the floor, the method places the population further from the edge than it is.
- **Gate G3 (pooled coverage 0.85–0.95) fails** for all four. δ is at 0.846.
- **Unpooled intervals cover worse still for β, δ and R_gamma** (0.50, 0.55, 0.74). If couples really sit near β's floor, the uniform-prior intervals miss the truth half the time.

Figure 53 shows the uniform and V2 recovery, the null against PSID, and the V2 coverage.

### 45.5 PSID couples

**M1, summary likelihood, uncorrected arm.** Natural units by sampling g; bootstrap 90% intervals for the sd.

| | median | 5–95% | sd (bootstrap 90%) |
|---|---|---|---|
| β | 0.351 | 0.303–0.715 | 0.134 (0.082–0.189) |
| δ | 0.9963 | 0.9853–0.9991 | 0.0050 (0.0030–0.0100) |
| ρ | 2.55 | 1.44–3.77 | 0.71 (0.54–0.91) |
| R_gamma | 1.046 | 1.022–1.074 | 0.018 (0.017–0.019) |

**Correlations:** R_gamma–δ −0.36, ρ–δ +0.22, R_gamma–ρ +0.26. The rest are within ±0.16.

**Families (sum log m / BIC):**
- M1: 1,133.5 / −2,182.7;
- M1d: 1,114.7 / −2,181.3;
- M2: 1,178.3 / −2,176.3;
- TN: 1,086.6 / −2,125.1.

Every family puts β's median at 0.35–0.38 and δ's at 0.995–0.997. In TN, R_gamma is close to uniform on its box.

**The corrected arm (consumption corrected):** β median 0.40 (0.305–0.848), δ 0.9924 (0.955–0.999), ρ 2.23, R_gamma 1.052.

**Posterior predictive check.** Draw θ from g, then a summary from p(s | θ), and compare with PSID's own summaries:
- **Agreement:** KS p 0.20 for δ, 0.10 for ρ, 0.51 for R_gamma.
- **β misfits mildly** (KS p 0.022). PSID has too many couples in the lowest decile (63 against about 41), and 2.7% of PSID β summaries lie beyond anything simulated households produce. Those couples look more present-biased than the model can be at β = 0.3.

**Pooled household posteriors.** They tighten each couple:

| | median posterior sd, unpooled | pooled |
|---|---|---|
| β | 0.152 | 0.072 |
| δ | 0.0082 | 0.0025 |
| ρ | 0.96 | 0.63 |

But they fail G3 in V2. **They are not reported as estimates, and the headline household estimates are unchanged.** The minimum pooled ESS is 16, and 10 couples are below 50.

Figure 52 shows PSID's population against one couple, unpooled and pooled.

### 45.6 Reading

- **Couples do differ in β, δ and R_gamma, beyond what estimation noise produces.** This holds against nulls placed at both the interior and PSID's own location, on the logit and the natural scale. ρ cannot be told from one common value.
- **So the household estimates are not just Laibson's point.** The population is not centred there either: β is concentrated low (median 0.35, against Laibson's 0.53), with a tail to about 0.7, and δ sits near 0.996.
- **β's floor binds.** The population piles at β = 0.3. Near the floor the method pulls toward the interior, so the truth is likely closer still. And 2.7% of couples are beyond the model's reach. The prior box, β ≥ 0.3 (training as well), is too narrow for these couples.
- **The edge is the method's weak point.** That is where V2 fails for β and δ, and where pooled coverage falls short. Pooling still helps a lot there: MSE falls to 0.25 for β and 0.04 for δ, and coverage rises from 0.50 to 0.68 for β.

**Calibrated, tighter household estimates need better accuracy at β's floor.** Options:
1. **Targeted simulation near the floor** to sharpen the summary likelihood there. About 1–2 GPU-hours, then rerun V2 and V3.
2. **Lower the β floor below 0.3.** This means regenerating and retraining, like the parked model plans.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/hierarchical_summary.py pairs
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_summary.py train
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_population.py fit --arm uncorrected
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_population.py fit --arm corrected
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_population.py ppc --arm uncorrected
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_population.py plot --arm uncorrected
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py null-sim
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py v2-sim
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py validate
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py report
    # the network's own likelihood (45.2):
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py validate --likelihood npe --parts uniform
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py validate --likelihood npe --parts uniform --members 0
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_population.py fit --likelihood npe

## 46. Why V2 failed, and a targeted fix: pooled households now pass at V2, but PSID's β population has no interior fit

**Why (user, 2026-10-14).** "let's try the targeted simulation near the beta floor. what is the main reason that hierarchical method is currently not working?"

### 46.1 The cause: no training data where PSID's population sits

PSID's fitted population (§45.5, M1) puts 40% of its mass in one corner: β's logit below −2.5 (β < 0.355) **and** δ's above 3 (δ > 0.993).

- **The summary likelihood's training pairs barely reach that corner:** 3 of its 2,048 trainable θ (48 couples). The training generation drew half its θ uniformly and half from `EDGE_A2` (β ≥ 0.40, δ ≥ 0.95). A uniform θ lands in the corner about 0.4% of the time.
- **In the corner the likelihood misplaces s**, on V2's couples, which it never saw:

| `diagnose`, V2's couples | n | median PIT of s under p(s \| true θ), β δ ρ R_gamma | s_β mean: actual / predicted |
|---|---|---|---|
| in the corner | 1,059 | 0.62, 0.48, 0.56, 0.48 | −0.34 / −0.63 |
| outside | 1,572 | 0.49, 0.54, 0.53, 0.47 | −0.18 / −0.13 |

- **Why it matters:** the likelihood expects floor couples' β summaries 0.3 sd lower than they are, so the fit reads them as higher-β couples. The population is pulled off the floor: V2's β centre was fitted at −1.6 to −1.9 against a realised −2.7 (§45.4).
- **Why it was missed:** checked on β alone, calibration looked fine, including at u_β < −4. The error is in the joint corner.

**Not the fit.** On three V2 populations, the population was refitted on reference points drawn around the *true* population and started there:
- it moves back to the same place as the adaptive fit: β centre −1.72, −1.95 and −1.92;
- on those points, the true population scores 83–86 log-likelihood units **below** the fit.

So the optimiser and the importance sampling find the likelihood's maximum. The likelihood is what disfavours the truth.

### 46.2 Targeted simulation

**Design (`hierarchical_summary.py targeted`):**
- **θ:** 384 draws from PSID's fitted population (§45.5, M1), widened 1.5-fold in sd, in 24 blocks of 16. R_gamma is per block, and card type alternates by block (the generation's half and half). 143 of the 384 θ lie in the corner.
- **Couples:** 32 per θ, so 12,288 in all. They are simulated as V2's are: the training solver and seed pool, PSID couples' start ages, and A2n's observation noise.
- **Cost:** 83 GPU-minutes, about 13 s per θ.

**Training (`train --variant targeted`):** all 12,288 are added to the trainable pairs.
- A likelihood is conditional on θ, so where its training θ come from changes only where it is accurate.
- The untouched SBC half and all of V1, V2 and V3 stay untrained.

**Calibration on the untouched SBC half is unchanged:** 90% coverage is 0.895–0.915, and the untouched NLL is 2.034 (2.049 before).

**In the corner, after retraining (`diagnose --variant targeted`):**

| | §45 likelihood | targeted |
|---|---|---|
| trainable θ in the corner | 3 | 146 |
| V2's corner couples, s_β predicted (actual −0.34) | −0.63 | −0.37 |
| median PIT of s_β in the corner | 0.62 | 0.52 |
| V2 β centre, populations 0, 1, 2 (realised −2.71, −2.66, −2.70) | −1.63, −1.90, −1.85 | −2.67, −2.78, −3.47 |
| true population's sum log m below the fit's | 83–86 | 61–65 |

So the bias is gone. A smaller error remains, and β's centre near the floor is now noisy rather than biased.

### 46.3 Validation with the targeted likelihood

**Uniform test:** it still passes. Spreads are within 4%, and pooled 90% coverage is 0.864–0.907.

**V2, at §45's PSID population:**

| | fitted / realised logit sd | bias | Hessian 90% covers | G2 | pooled 90% coverage | unpooled | MSE pooled ÷ unpooled |
|---|---|---|---|---|---|---|---|
| β | 2.20 / 1.87 | +22% | 6 of 10 | fail | **0.869** | 0.511 | 0.21 |
| δ | 1.13 / 0.92 | +19% | 4 of 10 | fail | **0.887** | 0.552 | 0.03 |
| ρ | 0.81 / 0.76 | +7% | 9 of 10 | pass | 0.828 | 0.949 | 0.88 |
| R_gamma | 3.35 / 2.85 | +15% | 4 of 10 | fail | **0.878** | 0.734 | 1.00 |

- **G3 now passes for β, δ and R_gamma** (it failed for all four in §45: 0.68, 0.85, 0.84 and 0.83). ρ misses by 0.02.
- **G2 fails differently:** spreads now come out 15–22% too *wide*, where §45 had them 24% too narrow for β. The Hessian intervals do not cover that bias.

**V1, the nulls.**
- **The null 95th percentiles of the logit sd** are β 1.01, δ 0.51, ρ 0.80 and R_gamma 0.53.
- **The null at PSID's floor location** (true β logit −2.54) is now fitted at −2.12 and −2.33 for the two card mixes. Under §45's likelihood it was about −1.9.
- **The interior nulls** are located as before.

**Heterogeneity verdicts are unchanged:**
- β, δ and R_gamma exceed the null even if PSID's spreads are deflated by V2's 15–22% bias;
- ρ does not (0.41 against a null 95th percentile of 0.80).

Figure 55 shows the uniform and V2 recovery, the null against PSID, and the V2 coverage.

### 46.4 PSID couples: β's population runs onto the floor

With 2 adaptive rounds, as in §45, M1 on the uncorrected arm gives:
- β: median 0.330 (5–95% 0.301–0.795), logit sd 2.44;
- δ: median 0.9960;
- ρ: median 2.22, logit sd 0.41, correlation with β −0.76;
- R_gamma: median 1.042.

The corrected arm gives β's logit sd 3.82, median 0.321 (0.300–0.959). **These are not estimates.** The fit had not settled after 2 rounds: the corrected arm's β logit sd went 1.41 → 2.63 → 3.82.

**More rounds** (`diagnose --variant targeted --rounds 6`): β's population centre (logit), with sum log m.

| round | PSID uncorrected | PSID corrected | V2 populations 0, 1, 2 (realised about −2.7) |
|---|---|---|---|
| 2 | −3.12 (1,128.7) | −3.50 (1,115.1) | −2.67, −2.78, −3.47 |
| 3 | −4.59 (1,133.8) | −6.52 (1,125.0) | −2.73, −2.94, −3.92 |
| 4 | −15.98 (11,535) | −15.85 (4,855) | −2.67, −3.23, −3.71 |
| 6 | −16.00 (511) | −15.97 (−150) | −2.98, −2.84, −3.75 |

- **Simulated populations wander but do not run away.** V2's β centre moves within −2.6 to −3.9 over rounds 1–6.
- **PSID's run away.** Each round moves β's mass further onto the floor, with the likelihood still rising.
- **From round 4 on, the numbers are an artefact.** The population reaches u = −16, where reference points are clipped (`Reference.U_MAX`) but weighted with the unclipped density. Its likelihood is then meaningless (11,535, then 511). `fit_adaptive` now records each round's share of clipped reference points (0.001 at PSID's round 3, 0.018 at round 4, 0.80 by round 6), so such a round is visible.

**The predictive check agrees.** PSID's couples are more present-biased than any population inside the box can produce:
- **Uncorrected:** β KS p 0.002 (0.022 under §45's likelihood). 78 couples fall in the lowest predicted decile, where about 41 are expected, and 1.7% lie beyond every simulated couple.
- **Corrected:** β KS p 0.024 and δ KS p 0.004.

**Pooled ESS is low.** 52 couples are below 50 (74 on the corrected arm), with a minimum of 5. Figure 54 shows it: one couple's pooled contours break into islands.

**Code:**
- `fit` now returns the best finite point if L-BFGS ends on NaN or its line search fails. This happened on the corrected arm's TN family, whose mean runs far below the box.
- `summaries` redraws a chunk when nflows' spline inverse asserts. This happened once, on one null set at one seed.
- Tests: `tests/test_population.py` (12), `tests/test_hierarchical_summary.py` (3).

### 46.5 Reading

- **The main reason the population layer failed (§45.4) was the summary likelihood, not the population method.** Its training data had almost nothing where PSID's population sits (low β *and* high δ), and there it put couples' summaries in the wrong place.
- **Targeted simulation fixes that bias.**
  - At V2, pooled household intervals now pass G3 for β, δ and R_gamma (0.87–0.89), with MSE falling to 0.21 of the unpooled for β and 0.03 for δ.
  - ρ misses G3 by 0.02.
  - Population spreads are overstated by 15–22%. This does not affect any heterogeneity verdict.
- **But PSID's population cannot be fitted inside the current box.** Its β mass keeps moving onto the floor; simulated populations of the same shape do not do this. Together with the predictive check, PSID's couples want β below 0.3.
  - So PSID's pooled posteriors are still not reported, and the headline household estimates are unchanged.
  - §45.5's β median of 0.35, made with the biased likelihood, should be read as an upper bound on where the population's centre lies.
- **Lowering β's floor (§45.6, option 2) is now the binding step**, not a refinement. It means regenerating and retraining, and it can share one regeneration with the two parked model plans (durables and housing in the illiquid asset; the couples' income process).
- **Interim alternative.** A population family with an explicit mass at the floor would describe the pile, but it would not let the model reach those couples.
- **GPU used:** about 3.3 hours (simulation 83 minutes, retraining and reruns about 1.5 hours, diagnostics about 40 minutes).

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py diagnose --variant base
    PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/hierarchical_summary.py targeted
    scripts/run_hier_targeted.sh
    PYTHONPATH=. .venv/bin/python scripts/hierarchical_validation.py diagnose --variant targeted --rounds 6

## 47. The population layer: stopped (user, 2026-10-14)

**Decision (user, 2026-10-14).** "let's stop trying hierarchical method. it's is far from initial idea but there aren't any meaningful result. So, I would rather get back to the option A3."

Work returns to option A3 (§44). This section records what §45–46 established and what they did not.

### 47.1 What it was for

§45 asked two questions of A2n's 409 couples:
1. **Do couples really differ,** or do the household estimates only reproduce Laibson et al.'s single point?
2. **Can the population serve as each couple's prior** (empirical Bayes) and give tighter household posteriors that stay calibrated?

### 47.2 What it delivered

| | outcome | where |
|---|---|---|
| a population estimate for PSID couples | **None.** §45's fits used a likelihood biased at β's floor. With that bias fixed, PSID's β population runs onto the floor and has no interior fit in the box. | §45.5, §46.1, §46.4 |
| tighter household posteriors | **None reported.** Pooled intervals passed G3 for β, δ and R_gamma only on simulated populations (V2). The PSID fit they would rest on did not settle. | §46.3–46.4 |
| do couples differ? | **Qualitatively yes for β, δ and R_gamma; ρ cannot be told from one common value.** PSID's fitted spreads exceed the shared-θ null under both likelihoods. But those fits are biased (§45) or unsettled (§46), so the size of the spread is not estimated. | §45.4, §46.3 |
| headline household estimates | **Unchanged:** A2n couples, uniform prior (§43). | |

### 47.3 What carries over

- **β's floor at 0.3 looks too high for PSID couples.**
  - Every population family in §45, and the targeted likelihood's fits in §46, pile β's mass at the floor.
  - In the predictive checks, 63–78 couples fall in the lowest predicted decile where about 41 are expected, and 1.7–2.7% of couples' β summaries lie beyond every simulated couple.

  A future regeneration could extend β below 0.3. ρ's floor stays at 0.5.
- **Near β's floor the uniform-prior intervals undercover.** At V2, a simulated population shaped like PSID's fit, unpooled 90% intervals covered the truth 0.50–0.51 of the time for β, 0.55 for δ and 0.73–0.74 for R_gamma (§45.4, §46.3). If PSID's couples sit where the population fits put them, the headline intervals are too narrow for couples at the floor.
- **β is weakly identified per couple:** reliability 0.38 and held-out contraction 0.36 (§45).
- **For any future population method:**
  - the network's own implied likelihood (q/p̃) is not accurate enough to deconvolve (§45.2);
  - a summary likelihood learned from simulation is, but only where its training θ reach (§46.1).

### 47.4 Code and outputs

- **Kept, tested, not developed further:**
  - `src/hh_npe/evaluation/population.py`;
  - `src/hh_npe/evaluation/summary_likelihood.py`;
  - `weighted.sample_draws`;
  - `scripts/hierarchical_population.py`, `scripts/hierarchical_summary.py`, `scripts/hierarchical_validation.py` and `scripts/run_hier_targeted.sh`.

  Their tests (18) are in `tests/test_population.py`, `tests/test_hierarchical_summary.py` and `tests/test_summary_likelihood.py`.
- **Outputs (git-ignored):** `outputs/hier_optionA2n_couples/` (935 MB, mostly the fits' importance-sampling points), `outputs/hier_summary/` and `outputs/hier_validation/`.
- **Figures:** 52 and 53 (§45), 54 and 55 (§46).

## 48. Why A2n's household posteriors are wider than A2's and A2w's

**Question (user, 2026-10-14).** "let's compare the A2n simulated household fig and A2 simulated household fig. what made the posterior area that large on A2n? what's the main reason? even the A2w is larger." Then: "but A2w has much wider width on rho."

**Method.** Figures 36, 39 and 42 each show a different household. Each figure picks the median-error household of its own pool (§43.4), not one of typical width. `scripts/compare_optionA2_widths.py` puts the same households through all three ensembles:
- 1,024 held-out households, one per draw of the main run's two held-out shards, which all three ensembles hold out;
- the three figure households, rebuilt by the plotting script's rule and checked against each figure's draw id;
- A2 and A2w see the windows noise-free, as they were trained. A2n sees them with its own noise, checked to be identical to its held-out check's windows.

### 48.1 A2 and A2w are the same width; figure 39's household is a wide one

**90% widths of the figure households:**

| household | ensemble | β | δ | ρ | R_gamma |
|---|---|---|---|---|---|
| figure 36 (draw 32207, ages 44–56) | A2 | 0.42 | 0.033 | 1.93 | 0.0078 |
| | A2w | 0.42 | 0.029 | 2.03 | 0.0068 |
| | A2n | 0.58 | 0.043 | 3.07 | 0.0125 |
| figure 39 (draw 32655, ages 34–46) | A2 | 0.45 | 0.034 | **2.86** | 0.0104 |
| | A2w | 0.45 | 0.041 | **2.61** | 0.0111 |
| | A2n | 0.47 | 0.088 | 2.17 | 0.0171 |
| figure 42 (draw 31955, ages 36–48) | A2 | 0.50 | 0.038 | 2.13 | 0.0106 |
| | A2w | 0.46 | 0.037 | 2.18 | 0.0122 |
| | A2n | 0.54 | 0.043 | 2.59 | 0.0249 |

**On the 1,024 households:**

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| median 90% width, A2 | 0.361 | 0.0372 | 1.88 | 0.0167 |
| A2w | 0.357 | 0.0377 | 1.89 | 0.0171 |
| A2n | 0.513 | 0.0802 | 2.72 | 0.0273 |
| A2w ÷ A2, median ratio (share wider) | 1.00 (0.47) | 1.00 (0.51) | 1.01 (0.54) | 1.06 (0.67) |
| A2n ÷ A2w, median ratio (share wider) | 1.35 (0.92) | 1.52 (0.92) | 1.34 (0.92) | 1.48 (0.83) |

- **A2w is not wider than A2.** The same household gets the same width: ρ's ratio is 1.01. R_gamma is 6% wider, as A2w's box reaches down to 1.021.
- **Figure 39's household is wide under every ensemble.** Its ρ width is 2.86 under A2 and 2.61 under A2w, against a median of 1.88. Figure 36's household sits near the median (1.93). The difference between figures 36 and 39 is the household, not the model.
- **Window age does not explain it.** ρ's median width under A2 is 1.88, 1.88 and 1.83 for windows starting at 20–34, 35–44 and 45 or older.

Figure 56 (`56_same_household_fig{36,39,42}.png`) overlays each figure household's three posteriors.

### 48.2 A2n: the observation noise

**A2n is A2w plus observation noise; nothing else in the training setup changed (§43.7).** On the same households it is 1.34–1.52 times wider, for 83–92% of them. This is the held-out contraction loss of §43.8 (β 0.62 → 0.36), seen household by household.

**Signal against noise** (`--signal_only`). The IQR-based variance of changes on the network's input scale, over the 16,384 windows of the main run's held-out group:

| feature | windows | 1-wave, noise-free | 1-wave, A2n | share that is noise | 6-wave, noise-free | 6-wave, A2n |
|---|---|---|---|---|---|---|
| consumption | 16,384 | 0.021 | 0.044 | 51% | 0.181 | 0.199 |
| liquid | 16,384 | 0.0139 | 0.0145 | 4% | 0.063 | 0.064 |
| illiquid | 16,384 | 0.0055 | 0.026 | 79% | 0.368 | 0.398 |
| illiquid, holders | 6,374 | 0.015 | 0.178 | **91%** | 0.315 | 0.502 |

"Holders" have illiquid wealth ≥ 0.5 × mean income in every wave (§44.2).
- **For couples who hold illiquid wealth, one-wave changes are 91% noise.** Over six waves, 37%.
- **The noise is PSID's.** With it, the model's holders have a one-wave variance of 0.178, against PSID holders' 0.179 (§44.2).

**Within A2n, a household's drawn noise hardly matters.** Log 90% width was regressed on each feature's drawn σ, scaled to its range. Each factor is the change in width from the bottom of the range to the top (se of the log about 0.02–0.09):

| | consumption 0–0.15 | liquid 0–0.08 | illiquid 0.175–0.455 |
|---|---|---|---|
| β | ×1.08 | ×1.03 | ×1.03 |
| δ | ×1.16 | ×1.00 | ×1.02 |
| ρ | ×1.05 | ×1.03 | ×1.03 |
| R_gamma | ×1.16 | ×1.02 | ×0.98 |

So a household's width is set mostly by the noise ranges the network was trained on, not by how noisy that household's window actually is.
- The network cannot read a household's σ from its window, so it allows for the whole range.
- Consumption is the partial exception (×1.16 for δ and R_gamma). Its noise has a signature the network can partly see: excess variance at short gaps (§43.7).

**Which feature: most likely illiquid wealth.**
- **Its noise is the largest against the model's own movement:** 91% of holders' one-wave changes. It is also the only noise that never reaches zero (0.175 at the least).
- **Illiquid wealth is ρ's main source of precision.** Dropping it from the inputs widened ρ's interval sevenfold (§31.2, phase-3 model).
- **§43.10's arms agree.** Scaling every range by 2/3 (illiquid 0.117–0.303) recovers β's contraction only to 0.415, against 0.366 for A2n (both two members) and 0.624 for A2w (five).

This is not proven. A regression within A2n's ranges cannot see the step from no illiquid noise to 0.175. The test: retrain two members with the illiquid noise off and everything else as in A2n, then compare with A2n's members 0 and 1 as in §43.10 (about 2 GPU-hours).

*Correction (§52, 2026-10-15):* the test was run, and **the guess above is wrong for the simulated households' widths.** With the illiquid noise off, the widths are A2n's (ρ ×1.00, β ×1.02). The step from A2w to A2n is the consumption and liquid noise: illiquid accounts for 4% of ρ's log width gap and 9–17% of the others'. The illiquid noise matters on PSID instead (§52).

### 48.3 Reading

- **The main reason A2n's posteriors are wider is the observation noise,** and most likely the illiquid noise. A2 and A2w are equally wide, and the figures differed because they show different households.
- **A2n's widths are the price of noisy data, and they are calibrated:** held-out 90% coverage is 0.894–0.908 (§43.8).
  - A2 and A2w were narrow because they treated every window as exactly measured.
  - PSID's windows are not, and A2w read PSID's noise as signal: its couples' ρ piled at the floor, and A2n's did not (§43.8).
- **Narrower posteriors would need less noise.** That is honest only if PSID's illiquid volatility is not measurement error. §44.2 found the model's holders match PSID's persistence only with this noise.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/compare_optionA2_widths.py
    PYTHONPATH=. .venv/bin/python scripts/compare_optionA2_widths.py --signal_only

## 49. Noise-free models on noisy data, and PSID's own accuracy codes

**Questions (user, 2026-10-14).** "look at the 56_same_household_fig39.png file. A2n only includes the true theta. it's important information. Second, let's check whether PSID provides the accuracy of data(including noise of measurement). I remember that I included some accuracy files from PSID. check out database on official PSID document."

### 49.1 A2 and A2w given noisy windows

**Figure 39's household (figure 56).** A2n's 68% regions contain the true θ in every panel. A2's and A2w's do not, in δ and R_gamma. All three 90% intervals cover it. Distance of the truth from the posterior mean, in posterior sds:

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| A2 | 0.43 | 1.60 | 1.29 | 1.48 |
| A2w | 0.01 | 1.14 | 0.82 | 1.03 |
| A2n | 0.45 | 0.42 | 0.09 | 0.39 |

One household is not evidence by itself. Over the 1,024 households of §48, each model covers the truth at the same rate on its own data: 0.88–0.93 per parameter for all three. But A2 and A2w were given exact windows there, and PSID's windows are not exact.

**The test** (`compare_optionA2_widths.py --noisy_inputs`): the same 1,024 households, with A2 and A2w also given A2n's noisy windows. 90% coverage is weighted by p / q_held as in §43.4 (ESS 658). Unweighted values are within 0.04, except R_gamma on noisy windows (0.07 lower).

| model, windows | β | δ | ρ | R_gamma | all four | ρ median 90% width | median \|mean − truth\| / sd |
|---|---|---|---|---|---|---|---|
| A2, exact | 0.930 | 0.900 | 0.899 | 0.919 | 0.734 | 1.88 | 0.68–0.71 |
| A2, noisy | 0.635 | 0.612 | 0.559 | 0.673 | 0.295 | 1.86 | 1.13–1.46 |
| A2w, exact | 0.919 | 0.904 | 0.912 | 0.940 | 0.753 | 1.90 | 0.60–0.72 |
| A2w, noisy | 0.609 | 0.593 | 0.512 | 0.659 | 0.258 | 1.75 | 1.23–1.53 |
| A2n, noisy | 0.906 | 0.899 | 0.889 | 0.909 | 0.708 | 2.72 | 0.73–0.75 |

- **Given noisy data, A2 and A2w stay as narrow as before but move off the truth.** Their 90% intervals cover 51–67% per parameter, and all four together 26–30%, against 73–75% on exact data.
- **A2n covers 0.89–0.91 on the same windows.**
- **So if PSID's data carry noise of A2n's size,** A2's and A2w's household intervals miss the truth about 40% of the time per parameter. Whether they do is §49.2's question.

### 49.2 PSID's accuracy codes

**What PSID provides.** Our extracts (`PSID-data/J3648*`) carry PSID's accuracy codes next to the wealth and expenditure amounts: 454 of them. The official codebooks define each as an "accuracy code for imputation of [the year's] wealth [or consumption] summary variables": 1 imputed, 0 not.
- **Wealth items** are imputed when the respondent gives no amount, or only a range from PSID's unfolding-bracket questions.
- **Expenditure items** are imputed by regression: "Missing values are imputed. Imputation may result in negative values due to linear regression model" (codebook).
- **The codes mark which values PSID filled in. They do not measure the error in reported values.**
- **No code covers income, home value or mortgage separately, or the Section P pension balances.**
- **Nothing in the pipeline used them until now.**

`scripts/psid_accuracy_codes.py` maps each input component to its code (by label; PSID's own "Accuracy of ER…" pointers carry typos in some waves) and summarises the 409 couples × 7 waves:

| feature | couple-waves with any component imputed | share of the feature's amount imputed | couples imputed in at least one wave |
|---|---|---|---|
| liquid | 6.9% | 11.8% | 24% |
| illiquid | 8.7% | 9.4% | 35% |
| consumption | 36% | 2.6% | 99% |
| income | no codes | | |

- **Liquid:** checking and savings are imputed for 8.3% of holders, card debt for 2.5% of those with a balance. The rate roughly doubles in 2021–2023, to 10–11% of couple-waves.
- **Illiquid:** among holders, other assets are imputed for 17%, stocks 14%, IRAs 13%, business assets 11% and vehicles 4%.
  - PSID's own wealth-with-equity total is imputed in 9–19% of waves, and 19% in 2023.
  - Home equity is imputed in at least 1.3% of couple-waves.
- **Consumption:** usually only small items.
  - **2015:** vehicle repair was imputed for 94% of couples. The codebook notes: "A programming error at ER60878 (F77) caused ER60881 (F80D) to be skipped if a valid response (in the range $1-$999,997) was given at ER60878 (F77)."
  - **2021–2023:** parking, bus/train, taxi and other transport are imputed for 7–31% of couples.
  - **By amount,** only 2.6% is imputed.
  - Our own imputation adds to PSID's: owners' rent for 2011–2017 is imputed backwards from their 2019+ value (§5).

**Does imputation explain PSID's noise?** §43.9's signature a = 2V₁ − V₂ was recomputed using only changes between waves in which nothing in that feature was imputed. For illiquid wealth, this also requires PSID's with-equity total to be unimputed, since home equity has no code of its own.

90% intervals are from 200 bootstrap resamples of couples, the same resamples for both values of a and their difference. The "every change" intervals reproduce §43.9's.

| feature | a, every change (90%) | a, unimputed changes only (90%) | difference (90%) | V₁, every / unimputed | changes kept |
|---|---|---|---|---|---|
| consumption | 0.046 (0.034–0.056) | 0.031 (0.006–0.061) | +0.015 (−0.013 to +0.038) | 0.070 / 0.071 | 1,004 of 2,454 |
| liquid | 0.0043 (0.0028–0.0061) | 0.0037 (0.0020–0.0049) | +0.0006 (0.0000 to +0.0017) | 0.0069 / 0.0061 | 2,201 |
| illiquid | 0.063 (0.023–0.102) | 0.026 (−0.013 to 0.074) | +0.037 (+0.001 to +0.058) | 0.175 / 0.138 | 1,948 |

- **The "every change" column reproduces §43.9.**
- **Illiquid: removing imputed waves lowers the signature by 0.037, about 60% of it.** But the 90% interval runs from 0.001 to 0.058, so the share is anywhere from nearly none to almost all. The point estimate without them, 0.026, would put the minimum illiquid noise near 0.115 rather than 0.175. Its own interval (−0.013 to 0.074) does not pin that down.
  - *Correction:* this paragraph first stated "about 60%" without its interval.
- **Consumption: not distinguishable from zero.** The kept changes also exclude nearly all of 2015.
- **Liquid: a real effect, but small** (0.0006 of 0.0043).
- **Selection caveat:** couples and waves without imputation may be calmer for other reasons, for example simpler portfolios.

**Published validation evidence.** PSID's own validation study, which matched workers' survey reports with their employer's payroll records, found annual earnings "fairly accurate", with errors "moderately larger for changes in earnings" (Bound, Brown, Duncan and Rodgers 1994, *Journal of Labor Economics*). That fits the rule giving income no noise (§43.9). We found no published PSID estimate of the size of reporting error in wealth or consumption items. The PSID website refused automated access, so its data-quality pages were not read directly.

**Method, in full** (`scripts/psid_accuracy_codes.py`).
1. **Codebooks.** Every variable's year, label and question text are read from `PSID-data/*_codebook.xml`, the official PSID codebooks shipped with each extract.
2. **Wealth items.** An amount labelled "IMP ⟨item⟩ ⟨year⟩" gets the code labelled "ACC ⟨item⟩ ⟨year⟩" in the same wave. Labels are used because PSID's "Accuracy of ER…" pointers carry typos: 2011 checking points at "ER523504", and 2015's with-equity code points at the without-equity total.
3. **Expenditure categories.** The code is the amount's name plus "A" through 2017 (from 2019, the next number), and its pointer names the amount. Either is accepted if the amount's label is the category's. One pointer has a typo: 2011 bus/train points at "ER52365C7".
   - Mortgage, property tax, home insurance, and vehicle loan and down payments are not in our consumption (`build_psid_tensor.py`), so their codes are left out.
4. **Home equity has no code of its own.** It is counted as imputed at least where PSID's with-equity wealth total is imputed and the without-equity total is not.
5. **Sample.** The 409 couples of `psid_x_comphs_couples.pt` (its `psid_row`), 7 waves. A feature counts as imputed in a wave if any of its components' codes is 1. The amount share is the imputed components' absolute amounts over all components' absolute amounts. Only shares are printed.
6. **Signature.** a = 2V₁ − V₂, with V_k the IQR-based variance ((p75 − p25)/1.349)² of k-wave changes on the network's input scale, as in §43.9. A change is kept only if every wave it spans is unimputed for that feature; for illiquid wealth, PSID's with-equity total must also be unimputed.

**Sources.**
- Official PSID codebooks for our extracts, `PSID-data/J364786`, `J364812`, `J364814`, `J364816` and `J364817` `_codebook.xml`. These hold the accuracy-code definitions ("Accuracy code for imputation of [year] wealth/consumption summary variables"), the expenditure imputation note, and the 2015 F80D programming-error note.
- PSID, *Data Quality*: <https://psidonline.isr.umich.edu/Guide/Quality/data_quality.aspx> (refused automated access; cited from search results).
- PSID wealth documentation, 1984–2001 waves (unfolding brackets, hot-deck imputation): <https://psidonline.isr.umich.edu/Data/Documentation/wlth1984-2001.pdf>.
- PSID Technical Series Paper 20-01, *Multiple Imputation with Massive Data* (hot-deck imputation of 2013 wealth; item nonresponse below 5% for most wealth components): <https://psidonline.isr.umich.edu/publications/papers/tsp/2020-01_Multiple_Imputation_w_Massive_Data.pdf>.
- Bound, Brown, Duncan and Rodgers (1994), "Evidence on the Validity of Cross-Sectional and Longitudinal Labor Market Data", *Journal of Labor Economics* 12(3), 345–368: <https://ideas.repec.org/a/ucp/jlabec/v12y1994i3p345-68.html>.

### 49.3 Reading

- **The noise question matters for the household intervals.** Noise-free models given noisy data cover the truth about 60% of the time per parameter.
- **PSID's codes may locate part of that noise, mostly in illiquid wealth.** How much is not pinned down: anywhere from nearly none to almost all of illiquid's signature. The codes give flags, not error sizes, and cover neither income nor pensions.
- **Options, not started; the user decides:**
  - **(a)** Treat PSID's imputed values as missing, with a mask channel in the network's input. Then recalibrate the noise on unimputed changes only. That could lower illiquid's minimum, by an amount the bootstrap leaves wide open. This needs retraining.
  - **(b)** Drop or down-weight imputed couple-waves in PSID's input. This cannot be done inside a fixed 7-wave window without (a).
  - **(c)** Keep A2n's noise as calibrated, which covers imputation and reporting error together.

  Lowering the noise without (a) would leave the network overconfident on PSID's imputed values.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/compare_optionA2_widths.py --noisy_inputs
    PYTHONPATH=. .venv/bin/python scripts/psid_accuracy_codes.py

## 50. Option (a): PSID's imputed values treated as missing — prepared, not launched

**Decision (user, 2026-10-14).** "ok keep the source and method written. let's take option a" (§49.3 (a)).

**First, a correction to §49.** Bootstrapping over couples shows that removing imputed waves lowers illiquid's noise signature by 0.037, with a 90% interval of +0.001 to +0.058. §49 now states that interval. Option (a) is still the principled treatment of values PSID itself marks as filled in. But how much it narrows the posteriors is open.

### 50.1 The masking rule

A couple-wave's consumption, liquid or illiquid value is **missing** if PSID imputed some part of it and the imputed share of its absolute amount is at least τ.
- For illiquid wealth the amount includes home equity and pensions. Home equity counts as imputed where its lower bound (§49) says so.
- Income and age have no codes and are never masked.

**When something is imputed, how much of the amount is it?** Consumption: a median of 5% (p25 3%, p75 9%). Liquid: the whole value (median 100%). Illiquid: a median of 28% (p25 8%, p75 75%).

`psid_accuracy_codes.py --tau 0 0.1 0.25` gives the share masked and PSID's signature a on unmasked changes, with 90% bootstrap intervals over couples:

| τ | consumption: masked, a | liquid: masked, a | illiquid: masked, a |
|---|---|---|---|
| no mask (§43.9) | 0, 0.046 | 0, 0.0043 | 0, 0.063 (0.023–0.102) |
| 0 (any imputation) | 0.360, 0.031 (0.006–0.061) | 0.069, 0.0037 | 0.100, 0.028 (−0.008 to 0.070) |
| 0.10 | 0.085, 0.043 (0.030–0.054) | 0.065, 0.0036 | 0.069, 0.036 (0.007–0.091) |
| 0.25 | 0.018, 0.045 (0.033–0.057) | 0.063, 0.0036 | 0.052, 0.043 (0.007–0.095) |

- **τ = 0 masks 36% of consumption waves for imputations worth 2.6% of the amount.** Its lower consumption signature comes from dropping 2015, the year of PSID's vehicle-repair programming error. Above τ = 0 the consumption signature is back at its unmasked level.
- **τ = 0.25 masks only material imputations:** 1.8% of consumption, 6.3% of liquid and 5.2% of illiquid couple-waves. **Recommended.**

### 50.2 Noise recalibrated on unmasked changes

`noise_calibration.py --mask_tau` uses PSID's signature on unmasked changes only. The model side is unchanged.

| σ range, couples' region | consumption | liquid | illiquid |
|---|---|---|---|
| A2n (§43.9) | 0–0.15 | 0–0.08 | 0.175–0.455 |
| τ = 0.25 | 0–0.15 | 0–0.07 | 0.155–0.41 (minimum's 90%: 0.080–0.215) |
| τ = 0 | 0–0.125 | 0–0.075 | 0.125–0.365 (minimum's 90%: 0–0.185) |

Masking lowers illiquid's noise by about 10% at τ = 0.25, and by 20–30% at τ = 0.

### 50.3 Implementation

**Code.**
- **`optionA.py`:**
  - `MASKABLE`, and `add_imputation_mask`: each simulated household takes the whole mask of a PSID couple drawn uniformly, wave for wave, from its own seed stream, independent of θ and of the noise.
  - `transform(x, masked=True)`: a missing value becomes 0, plus a 0/1 channel per feature. Unmasked runs are exactly as before.
  - `Spec.imputation_mask` records (file, τ, sha256), and `train --mask_patterns` sets it.
  - `evaluate` and `psid`: PSID's own values are masked after the consumption correction, by `psid_missing` and `set_missing`.
- **`psid_accuracy_codes.py`:** `collect`, `imputed_share`, `masks`, `--tau`, `--write_mask`.
- **`noise_calibration.py`:** `--mask_tau`.
- **Masks passed through to:** `check_optionA2_heldout.py`, `sbc_optionA2.py` and `plot_optionA2_households.py`. The household figures print a masked value as "missing".

**Assumption.** Imputation is unrelated to θ given what the household reported, because simulated masks are drawn independently of θ. The network can therefore only learn to discount a masked value, never to read it as evidence.

**Tests:** `tests/test_imputation_mask.py` (8). They check that:
- masks touch only the three features, at PSID's rates, as whole patterns;
- missing values become 0 with a flag, and everything else is unchanged;
- an unmasked transform is unchanged;
- the mask stream leaves the noise alone;
- Spec round-trips;
- the rule is monotone in τ.

With the noise, strip and weighting tests, 58 pass.

**Smoke test** (one member, one shard, two epochs, τ = 0.25): training gets nine channels and records the mask file's sha256. The PSID couples are masked at 1.8%, 6.3% and 5.2%, and the held-out check and household figures run.

### 50.4 Run plan, gates stated before running

`scripts/run_optionA2m_model.sh 0.25`, about 3.5 GPU-hours (A2n's five members took 2.9 h). It runs:
- five members two at a time (A2n's setup plus masks and the recalibrated noise);
- PSID couples;
- the held-out check;
- SBC on A2n's SBC set (figure 57);
- figures 58–60.

**Gates.**
- Held-out 90% coverage 0.87–0.93 per parameter, with masks and noise as in training.
- SBC as in §43.11.
- Only if both pass: PSID couples are compared with A2n (medians, widths, the floors). The headline changes only after the user reviews them.

**Expected effect: modest.**
- §43.10's arm with every noise range scaled by 2/3 (illiquid 0.117–0.303) raised β's contraction only from 0.366 to 0.415, and these ranges are about 0.9 of A2n's.
- Masking also removes some values.
- The main gain is that the network no longer reads PSID's filled-in values as the household's behaviour.

**Reproduce the preparation.**

    PYTHONPATH=. .venv/bin/python scripts/psid_accuracy_codes.py --tau 0 0.1 0.25
    PYTHONPATH=. .venv/bin/python scripts/psid_accuracy_codes.py --write_mask 0.25 --out outputs/psid_accuracy/mask_tau0.25.json
    PYTHONPATH=. .venv/bin/python scripts/noise_calibration.py --mask_tau 0.25 --out outputs/optionA2m/noise_calibration_tau0.25.json

## 51. A2m results: calibrated, but no more precise than A2n, and PSID couples barely move

**Run.** `scripts/run_optionA2m_model.sh 0.25`, launched 14:21 UTC on 2026-10-14.
- **Training:** the five members finished between 15:11 and 16:53 (56 epochs for seed 1), every rc = 0. The run took 2.7 h of GPU time in all, PSID rerun included.
- **First PSID pass failed** (rc = 1). nflows' rational-quadratic spline inverse asserted a negative discriminant in float32, the failure §46 met in `hierarchical_summary`.
  - **Fix:** `weighted._sample_batch` now redraws a batch that asserts, up to three times. Without an assertion nothing changes, so earlier results reproduce bit for bit. Test: `test_a_batch_whose_spline_inverse_asserts_is_drawn_again`.
  - **Rerun:** PSID then passed, with one redraw on one batch of 32 couples. The held-out check, which had stopped only at its PSID-floors step, was rerun. SBC and the figures passed in the run itself.
- **Figure 57's title** said "Option A2n" because it was hardcoded in `sbc_optionA2.py`. It is now named after the run (`title`) and was redrawn from the saved ranks.

### 51.1 Gates

**Held-out** (§43.6's 1,536 draws, weighted by p / q_held, ESS 758; windows carry A2m's noise and masks). A2n in brackets:

| 5-member ensemble | 90% coverage | corr | MAE / prior sd | contraction |
|---|---|---|---|---|
| β | 0.912 (0.908) | 0.596 (0.602) | 0.668 | 0.343 (0.363) |
| δ | 0.906 (0.894) | 0.719 (0.722) | 0.548 | 0.519 (0.538) |
| ρ | 0.906 (0.905) | 0.763 (0.773) | 0.517 | 0.583 (0.598) |
| R_gamma | 0.904 (0.896) | 0.710 (0.722) | 0.540 | 0.510 (0.529) |

- **Coverage passes the gate** (0.87–0.93): 0.904–0.912. Single members cover 0.872–0.900.
- **Every parameter's contraction is 0.015–0.020 lower than A2n's.** The weighted held-out log q is 4.61, against 4.87; the windows differ, so this is a description, not a model comparison.

**SBC** (A2n's SBC set: 1,024 uniform-prior draws, 16 households each, with A2m's noise and masks; figure 57):

| | 90% coverage (90% CI) | KS p, one household per draw |
|---|---|---|
| β | 0.904 (0.898–0.910) | 0.706 |
| δ | 0.900 (0.892–0.907) | 0.493 |
| ρ | 0.902 (0.894–0.910) | 0.277 |
| R_gamma | 0.900 (0.864–0.930) | 0.036 (A2n 0.103) |

- **Coverage passes**, and by posterior-mean region it is 0.895–0.954.
- **R_gamma's KS p of 0.036 is not a failure** after a Bonferroni correction for four parameters (0.0125). Its rank ECDF stays inside the KS band.
- **The liquidation-penalty checks** behave as in §43.11.

**Both gates pass.**

### 51.2 PSID couples, A2m against A2n

Uncorrected arm; A2n in brackets:

| | couples' median of means | median posterior sd | median 90% width | Laibson's value inside the 90% interval |
|---|---|---|---|---|
| β | 0.603 (0.600) | 0.171 (0.164) | 0.546 (0.524) | 94% (93%) |
| δ | 0.9859 (0.9847) | 0.0119 (0.0115) | 0.0330 (0.0336) | 71% (71%) |
| ρ | 2.62 (2.72) | 1.00 (0.98) | 3.26 (3.23) | 96% (94%) |
| R_gamma | 1.0534 (1.0538) | 0.0107 (0.0100) | 0.0344 (0.0326) | 79% (73%) |

- **Per-couple correlation of the means with A2n's:** β 0.93, δ 0.94, ρ 0.90, R_gamma 0.88. A2n's own disjoint member pairs agree to β 0.88–0.91, δ 0.89–0.95, ρ 0.79–0.89 and R_gamma 0.92–0.95 (§43.10). So the agreement is as close as A2n's seed-to-seed agreement, except for R_gamma, where it is a little lower.
- **The floors are nearly the same.**

  | share of couples | A2m | A2n |
  |---|---|---|
  | ρ mean < 1 | 0.007 | 0.007 |
  | ρ's lower 5% < 0.55 | 0.012 | 0.017 |
  | R_gamma's lower 5% within 0.0025 of its floor | 0.147 | 0.159 |

- **Corrected arm:** medians β 0.600, δ 0.9769, ρ 2.59 and R_gamma 1.0559.
- **Figures:** 58 (held-out simulated household), 59 (the typical couple) and 60 (couples' means, A2m against A2n; the two clouds nearly coincide).

### 51.3 Reading

- **Treating PSID's imputed values as missing changes neither the estimates nor their precision in any way that matters.**
  - Couples' medians move by at most 0.1 in ρ.
  - Posterior widths are 2–7% wider, as held-out contraction predicted. Masking removes about 5% of values, and the lower illiquid noise (0.155–0.41 against 0.175–0.455) does not make up for it.
- **So A2n's conclusions are robust to how PSID's imputations are handled.**
- **What option (a) was meant to answer, it answers: A2n's width is not an artefact of PSID's imputations.** It comes from reporting noise, which the masks cannot remove.
- **A2n stays the headline.** A2m is the imputation-robustness check, unless the user prefers A2m's principled treatment of the imputed values at a 2–7% cost in width.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/psid_accuracy_codes.py --write_mask 0.25 --out outputs/psid_accuracy/mask_tau0.25.json
    PYTHONPATH=. .venv/bin/python scripts/noise_calibration.py --mask_tau 0.25 --out outputs/optionA2m/noise_calibration_tau0.25.json
    ./scripts/run_optionA2m_model.sh 0.25

## 52. Illiquid noise off: it barely widens simulated households' posteriors, but PSID couples need it

**Question (user, 2026-10-15).** "the reason of the rho's wider width was the noise method. wasnt it?" Then: "run the illiquid noise off test" (§48.2's proposed test).

**Run.** `scripts/run_optionA2n_illiquid_off.sh`, 02:45–04:06 UTC on 2026-10-15, every step rc = 0.
- **Run by hand afterwards, now in the script:** the arm scored on A2n's windows and coverage by holder group (`--illiquid_off` rerun twice; the numbers it had already printed came out identical), figure 62 and the noise-arm table.
- **The arm:** A2n with the illiquid noise set to 0. Consumption stays 0–0.15, liquid 0–0.08 and income 0. The data, R_gamma strip, logit β and R_gamma, and seeds (0, 1) are A2n's.
- **Only the illiquid noise differs.** `add_obs_noise` draws every feature's z and σ whatever its range, so the arm's consumption and liquid noise is A2n's draw for draw. `compare_optionA2_widths.py --illiquid_off` checks this on the held-out windows.
- **Reference:** A2n's members 0 and 1 (§43.10's `a2n_2m`). A2w enters at members 0 and 1 too, so every comparison is at two members.

### 52.1 Simulated households: the illiquid noise costs almost no width

The same 1,024 held-out households as §48, each ensemble on its own windows. "Holders" (421) have illiquid wealth ≥ 0.5 × mean income in every wave (§44.2).

| median 90% width | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| A2w (no noise) | 0.351 | 0.0377 | 1.84 | 0.0166 |
| illiquid off | 0.502 | 0.0740 | 2.65 | 0.0253 |
| A2n | 0.511 | 0.0780 | 2.67 | 0.0269 |
| holders: A2w / illiquid off / A2n | 0.352 / 0.487 / 0.506 | 0.0187 / 0.0359 / 0.0408 | 1.92 / 2.73 / 2.84 | 0.0114 / 0.0207 / 0.0241 |

| per-household width ratio, median (share wider) | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| illiquid off ÷ A2w: consumption and liquid noise | 1.33 (0.90) | 1.45 (0.92) | 1.34 (0.91) | 1.39 (0.82) |
| A2n ÷ illiquid off: illiquid noise | 1.02 (0.59) | 1.02 (0.62) | 1.00 (0.51) | 1.02 (0.64) |
| same, holders | 1.02 (0.62) | 1.08 (0.73) | 1.04 (0.66) | 1.13 (0.74) |
| illiquid's share of the mean log gap A2w → A2n | 0.09 | 0.11 | 0.04 | 0.17 |
| same, holders | 0.13 | 0.18 | 0.12 | 0.21 |

- **The jump from A2w to A2n is the consumption and liquid noise.** For ρ it is all of it: ×1.34, then ×1.00.
- **The illiquid noise matters only for holders, and only for δ and R_gamma** (×1.08 and ×1.13). Even for holders, ρ's ratio is 1.04.
- **Consumption is the likely part, not liquid.** Consumption's noise is 51% of its one-wave variance and liquid's 4% (§48.2), and §43.10's consumption arms moved ρ's held-out contraction (0.587–0.620). This run does not separate the two.
  - *Update (§53):* the consumption-off arm removes 55–59% of the A2w → A2n gap for β, δ and ρ. The other 30–44% is the liquid noise or the noises together.
- **Calibrated on its own windows.** The held-out check gives 90% coverage of 0.892–0.905 and contraction β 0.391, δ 0.555, ρ 0.611, R_gamma 0.556 (A2n's members 0, 1: 0.366, 0.550, 0.604, 0.535). Weighted log q is 4.93 against 4.75; the windows differ, so this is description, not model comparison.

**The arm on windows that carry the illiquid noise.** These are A2n's windows, noisy as PSID's illiquid amounts are. The arm was trained without illiquid noise and given them:

| 90% coverage, unweighted | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| illiquid off, own windows | 0.920 | 0.884 | 0.880 | 0.902 |
| illiquid off, A2n's windows | 0.784 | 0.789 | 0.837 | 0.692 |
| same, holders | **0.634** | **0.717** | 0.808 | **0.430** |
| same, non-holders | 0.889 | 0.839 | 0.857 | 0.876 |
| A2n, own windows (holders) | 0.921 (0.917) | 0.877 (0.910) | 0.878 (0.884) | 0.899 (0.900) |

Weighted by p / q_held (ESS 658) the arm's coverage on A2n's windows is 0.76–0.84. Its holders' widths there fall to β 0.421 and δ 0.0248, against 0.487 and 0.0359 on its own windows. **Without the illiquid noise, the network reads noise in illiquid wealth as information: narrower and wrong**, worst for R_gamma and β among holders. This is §49.1's finding for A2 and A2w, now traced to the illiquid feature.

**Figure 61** (`61_illiquid_off_fig{36,39,42}.png`): each figure household's posterior under A2w, the arm and A2n (members 0, 1). In all three the arm and A2n largely coincide and A2w is the one that differs. It is narrower for figure 36's household; for figure 39's it leaves the true δ–ρ outside its 68% region.

### 52.2 PSID couples: the illiquid noise moves the estimates

Uncorrected arm, two members each:

| | β | δ | ρ | R_gamma | ρ, known-ρ scale |
|---|---|---|---|---|---|
| couples' median of means, illiquid off | 0.472 | 0.9884 | 2.53 | 1.0420 | 1.69 |
| A2n (members 0, 1) | 0.591 | 0.9852 | 2.78 | 1.0552 | 2.07 |
| *A2n member pairs (10), min–max* | *0.591–0.612* | *0.9831–0.9864* | *2.63–2.82* | *1.0529–1.0552* | *1.83–2.23* |
| median 90% width, illiquid off | 0.413 | 0.0225 | 2.85 | 0.0297 | |
| A2n (members 0, 1) | 0.517 | 0.0332 | 3.12 | 0.0299 | |
| per-couple correlation of means with A2n | 0.73 | 0.84 | 0.56 | 0.68 | |
| *disjoint A2n member pairs* | *0.88–0.91* | *0.89–0.95* | *0.79–0.89* | *0.92–0.95* | |

- **Couples move by more than A2n's seeds ever move them.**
  - β falls 0.12 and R_gamma 0.013, both outside every member pair's range.
  - Known-ρ falls to 1.69, below the lowest pair (1.83).
  - Per-couple correlations with A2n are all below the seed-to-seed range.
- **The R_gamma floor fills.** Couples whose R_gamma lower 5% is within 0.0025 of the floor: 0.337, against 0.144. R_gamma mean below 1.025: 0.090, against 0.032. ρ's floors barely change (ρ mean < 1: 0.007 against 0.010).
- **PSID widths shrink** by 20% for β, 32% for δ and 9% for ρ. That is more than clean illiquid data ever bought on simulated households: 2% overall, and for holders 4% for β and 12% for δ (§52.1). It matches what §52.1 shows on noisy windows instead: overconfidence.
- **Corrected arm:** medians β 0.475, δ 0.9847, ρ 2.48 and R_gamma 1.0440.
- **Figure 62** (`62_optionA2n_illoff_psid.png`): couples' means, the arm against A2n. The arm's cloud shifts to lower β and spreads down to R_gamma's floor.

### 52.3 Reading

- **Yes, ρ's extra width is the observation noise, but the consumption (and liquid) noise, not the illiquid noise.** §48.2's guess was wrong. On simulated households the illiquid noise costs 0% of ρ's median width and 2% of the others' (holders: ρ 4%, δ 8%, R_gamma 13%).
- **Removing the illiquid noise would not narrow A2n's honest intervals; it would make them wrong.** Clean illiquid data add little. Noisy illiquid data read as clean pull PSID couples to lower β and onto R_gamma's floor, with false precision (holders' coverage 0.43–0.81).
- **The illiquid noise stays, whatever PSID's illiquid volatility is.** It is needed whether that volatility is measurement error or movement the model does not have (durables, housing; §44.2), since the noise-free model cannot produce it (one-wave variance 0.015 against PSID's 0.179).
- **For precision, the lever is consumption, not illiquid.** §43.10's consumption 0–0.10 arm narrowed PSID's δ by 29%, but it moved ρ down 0.2 and left β, ρ and R_gamma 0–5% wider, not narrower. A narrower consumption range has to be earned by evidence on PSID consumption's reporting error. PSID's accuracy codes did not give it: the consumption signature without imputed waves was not distinguishable from the full one (§49).

**Limits.**
- Two members, one seed pair.
- Consumption and liquid noise are not separated.
- The noise's form (iid, multiplicative) is A2n's.

**Reproduce.**

    ./scripts/run_optionA2n_illiquid_off.sh
    PYTHONPATH=. .venv/bin/python scripts/compare_optionA2_widths.py --illiquid_off outputs/optionA2n_sens/illoff
    PYTHONPATH=. .venv/bin/python scripts/optionA2n_noise_sensitivity.py

## 53. Consumption noise off: the largest single cost to ρ's width, and what keeps PSID couples off the ρ floor

**Question (user, 2026-10-15).** "ok but I think the noise range of other features were very low. are they making rho's posterior width wider?" Then: "run the consumption noise off test".

**Run.** `scripts/run_optionA2n_noise_off.sh consumption`, 05:25–06:53 UTC on 2026-10-15, every step rc = 0.
- **The arm (`consoff`):** A2n with the consumption noise set to 0. Liquid stays 0–0.08, illiquid 0.175–0.455 and income 0. Data, setup and seeds (0, 1) are A2n's. The other noise is A2n's draw for draw, as checked by `compare_optionA2_widths.py --noise_off`.
- **One script for both arms.** `run_optionA2n_noise_off.sh FEATURE` now runs §52's arm too: `run_optionA2n_illiquid_off.sh` calls it with `illiquid_assets` and writes the same outputs. `--illiquid_off DIR` became `--noise_off FEATURE=DIR`, keeping the old flag. Rerun through the new code, §52's comparison output is identical to the one reported.

### 53.1 Simulated households

The same 1,024 held-out households as §48 and §52, each ensemble at two members on its own windows:

| median 90% width | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| A2w (no noise) | 0.351 | 0.0377 | 1.84 | 0.0166 |
| consumption off (liquid and illiquid noise only) | 0.421 | 0.0488 | 2.22 | 0.0222 |
| illiquid off (consumption and liquid noise only; §52) | 0.502 | 0.0740 | 2.65 | 0.0253 |
| A2n | 0.511 | 0.0780 | 2.67 | 0.0269 |

| share of the mean log width gap A2w → A2n | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| removed by turning the consumption noise off | **0.55** | **0.59** | **0.58** | 0.39 |
| removed by turning the illiquid noise off (§52) | 0.09 | 0.11 | 0.04 | 0.17 |
| neither: liquid noise, or the noises together | 0.36 | 0.30 | 0.38 | 0.44 |

- **The consumption noise is the largest single cost: 55–59% of the gap for β, δ and ρ.** Per household, A2n is ×1.16 (β), ×1.23 (δ), ×1.17 (ρ) and ×1.15 (R_gamma) wider than the arm, for 73–85% of households.
- **A small σ is not a small noise for consumption.** Its range is 0–0.15, but model consumption is smooth: the noise is 51% of its one-wave change variance (§48.2). How much a household smooths is what ρ governs.
- **About 30–44% is in neither arm.** That is the liquid noise (0–0.08, only 4% of liquid's one-wave variance), or the noises acting together: each arm keeps the other noisy features. A liquid-off arm would separate them; it was not run.
- **The arm is calibrated on its own windows.** Held-out 90% coverage is 0.888–0.910. Contraction is β 0.553, δ 0.671, ρ 0.713, R_gamma 0.574, against A2n's 0.366, 0.550, 0.604, 0.535 (members 0, 1). Weighted log q is 6.00 against 4.75; the windows differ, so this is description, not model comparison.

**The arm on windows that carry the consumption noise** (A2n's windows, noisy as PSID's consumption is, §43.9):

| 90% coverage, unweighted | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| consumption off, own windows | 0.924 | 0.873 | 0.893 | 0.911 |
| consumption off, A2n's windows | **0.762** | **0.726** | **0.737** | 0.806 |
| same, illiquid holders / non-holders | 0.819 / 0.721 | 0.789 / 0.682 | 0.684 / 0.774 | 0.793 / 0.814 |

Weighted by p / q_held (ESS 658), it is 0.72–0.82. Its widths stay near those on its own windows (ρ 2.32 against 2.22). **Without the consumption noise, the network reads noise in consumption as information.** This is §49.1's A2w finding, now traced to consumption.

**Figure 63** (`63_consumption_off_fig{36,39,42}.png`): each figure household under A2w, the arm and A2n (members 0, 1). For figure 36's household, the arm's β width is A2w's (0.38 against 0.36; A2n 0.58). Its δ and ρ widths lie between A2w's and A2n's: δ 0.038 against 0.028 and 0.044, ρ 2.96 against 2.01 and 3.22.

### 53.2 PSID couples: without the consumption noise they fall to the ρ floor

Uncorrected arm, two members each:

| | β | δ | ρ | R_gamma | ρ, known-ρ scale |
|---|---|---|---|---|---|
| couples' median of means, consumption off | 0.789 | 0.9759 | **1.01** | 1.0571 | **0.83** |
| A2n (members 0, 1) | 0.591 | 0.9852 | 2.78 | 1.0552 | 2.07 |
| *A2n member pairs (10), min–max* | *0.591–0.612* | *0.9831–0.9864* | *2.63–2.82* | *1.0529–1.0552* | *1.83–2.23* |
| median 90% width, consumption off | 0.495 | 0.0305 | 1.49 | 0.0292 | |
| A2n (members 0, 1) | 0.517 | 0.0332 | 3.12 | 0.0299 | |
| per-couple correlation of means with A2n | 0.20 | 0.61 | 0.29 | 0.73 | |

- **Half the couples sit on ρ's floor.** ρ mean < 1 for 49.1% of couples (A2n 1.0%), and ρ's lower 5% < 0.55 for 61.9% (A2n 1.5%). The known-ρ scale reads couples at a true ρ of 0.83.
- **β rises to 0.79.** Per-couple correlations with A2n are 0.20 for β and 0.29 for ρ, far below seed-to-seed (0.88–0.91, 0.79–0.89).
- **ρ's 90% width halves to 1.49.** That is the floor squeezing the posterior, not information.
- **This is A2w's PSID result (§43.8: 69% of couples with ρ mean < 1), and the consumption noise is what removed it.** PSID's consumption moves more from wave to wave than the model's noise-free consumption can (signature a = 0.046, 90% 0.034–0.056; §43.9, §49). Without noise to absorb that, the network reads it as weak smoothing, which means low ρ.
- **Corrected arm:** medians β 0.791, δ 0.9674, ρ 0.93 and R_gamma 1.0605.
- **Figure 64** (`64_optionA2n_consoff_psid.png`): couples' means, the arm against A2n. The arm's 68% region of couples' means lies at ρ below about 2.2 and β 0.5–0.95; A2n's lies at ρ 1.9–3.8 and β 0.37–0.8.

### 53.3 Reading

- **Yes: the consumption noise, small as its range looks, is the largest single source of ρ's (and β's and δ's) extra width.** Consumption is the smoothest series the model makes, so a few percent of reporting noise hides much of what it says about ρ. The illiquid noise, large as its range is, costs almost nothing (§52). About a third is still unassigned (liquid noise or the noises together).
- **It cannot be dropped.** PSID's consumption carries a measured noise signature. Without the noise, the network is overconfident on noisy consumption (coverage 0.73–0.81) and puts half the PSID couples on the ρ floor.
- **A2n's ρ width is therefore the price of PSID consumption's reporting noise.** Narrowing it honestly needs a smaller consumption-noise range justified by evidence on PSID consumption error. §43.10's 0–0.10 arm already moved couples' ρ down 0.2 (known-ρ 1.85).
- **A2n's calibrated ranges stand.**

**Limits.**
- Two members, one seed pair.
- No liquid-off arm, so the unassigned third is not split.
- The noise's form (iid, multiplicative) is A2n's.

**Reproduce.**

    ./scripts/run_optionA2n_noise_off.sh consumption
    PYTHONPATH=. .venv/bin/python scripts/compare_optionA2_widths.py --noise_off consumption=outputs/optionA2n_sens/consoff
    PYTHONPATH=. .venv/bin/python scripts/optionA2n_noise_sensitivity.py

## 54. Simulation audit: three ways, against Laibson et al.'s own code

**Question (user, 2026-10-15).** "So, the result of the previous headline is made by abnormal simulation. therefore, the A2w step was inevitable. to make the process robust, I want to double check that there aren't any error left on the simulation. check all simulation code and read generated data file whether there is some perculiar behavior." Then: "on every step, compare with the original Laibson's code. do not believe everything on the original code. do the double check just like making new simulation code from Laibson's simulation with python".

**Design.** Every check compares up to three solvers.
- **L, their code, run.** Laibson et al.'s `LifecycleSim.m`, `_BackwardInduct.m` and `_ForwardIter.m`, unmodified, under GNU Octave 8.4 (`scripts/laibson_octave/run_lifecycle.m`, set up as `EDFbatch_baseline.m` does). Octave has no `griddedInterpolant`, so a shim (`scripts/laibson_octave/shim/`) supplies the one form they use: nearest neighbour, nearest extrapolation, midpoints to the higher index (asserted at start-up). MATLAB's own midpoint rule cannot be checked here; it is the one the port assumes.
- **R, a new reference.** `src/hh_npe/simulator/reference.py`, written from the model's equations and sharing no code with the port: one loop per state, float64, its own grids, the first stage read straight from the package's `.mat` and CSV files. Options the port lacks: utility centred or not, MATLAB's tie order or the port's, income rounded in the expectation step or not. Its tests (`tests/test_reference_model.py`) check it by other routes: MATLAB's budget assertion on every policy, the naive value algebra, and a Monte Carlo of the lifetime payoff against the value function.
- **P, our port.** `twoasset.solve` (CPU) and `twoasset_gpu.solve_batch` (the production solver).

All checks are subcommands of `scripts/audit_simulation.py`; outputs in `outputs/audit/`.

### 54.1 R against the frozen inputs

R's first stage, read from the package, equals `laibson_calibration.py` exactly (difference 0.0), mortality included. Its age-specific X grids, Z grid, credit limits, mean income, household size and transitory discretisation equal `grids.py` on the coarse, mid and full grids; Tauchen's matrix to 1.1e-16.

### 54.2 The three solvers, solution by solution

**Coarse grid** (their 50/10 cells per step are hard-coded, so L runs at xjump $6,000, zjump $24,000: 72 × 49 points), 10 θ, 2,000 households on L's own uniforms (`three_way`, `attribute`):

| θ (β, δ, ρ; R_gamma; card) | L = R (MATLAB arithmetic) | uncentred: choices at float resolution | centred R vs production, x' same | production vs L: window paths differ (ages 25–59) |
|---|---|---|---|---|
| Laibson (0.5305, 0.9891, 1.9355; 1.05) | 100% of states; V to 3e-15 | — | 99.88% | 1.3% |
| (0.3, 0.95, 2) | 100%; 3e-15 | — | 99.64% | 8.4% |
| (1, 0.99, 1) log | 100%; 1e-14 | — | 99.91% | 0 |
| (0.6, 0.97, 0.5) | 100%; 4e-15 | — | 99.80% | 0 |
| (0.8, 0.98, 3.5) | V to 4e-15 but only **91.5%** of x' | 8.5% of states | 99.92% | 17% |
| (0.8, 0.98, 4.6) | **degenerate**: 13.6% of x' | most states | 99.93% | 100% |
| (0.7, 0.999, 2) | 100% | — | 99.95% | 0 |
| (0.7, 0.85, 2; 1.075) | 100% | — | 99.14% | 12.7% |
| (0.7, 0.97, 2; 1.021; no card) | 100% | — | 100% | 0 |
| (0.5, 0.99, 5; no card) | **degenerate**: 90.2% of x' | most states | 100% | 100% |

- **R reproduces their code exactly** wherever their arithmetic is well posed. R's forward pass on L's policies and uniforms reproduces L's income, cash, illiquid and consumption panels exactly.
- **RESULTS 40's bug is in Laibson et al.'s own code.** Uncentred, at ρ = 3.5, 8.5% of choices are already decided at float resolution: L and R agree on values to 4e-15 but not on those choices. At ρ = 4.6 and 5 the uncentred solvers each produce a different degenerate economy:

| ρ = 4.6, (0.8, 0.98) | illiquid / mean income | share in debt | sd Δlog c |
|---|---|---|---|
| L (their code) | 0.00 | 0.63 | 0.53 |
| R uncentred | 0.00 | 0.69 | 0.50 |
| P uncentred (the pre-fix port) | 0.42 | 0.68 | 0.54 |
| R centred | 2.49 | 0.21 | 0.154 |
| **production (centred)** | **2.49** | **0.21** | **0.154** |

  No-card at ρ = 5: uncentred, households are hand-to-mouth with no wealth of either kind; centred (R = production), illiquid 2.04 × mean income. Their published ρ of 1.94 is below the failure; any search above ρ ≈ 3.5 with their code is not.
- **Two places where the port departs from their code:**
  - *Tie order.* MATLAB's `max` then `max` takes the lowest z' among exact ties, then the lowest x'; the port's flat argmax the lowest x' (most borrowing) first. 0.013% of states on this grid, no window path.
  - *u(0).* For ρ ≥ 1 MATLAB's utility of zero consumption is −∞, so any plan with a positive probability of a year forced to zero consumption is −∞. The port clamps consumption at 1e-9 and gives impossible choices −1e30, a large but finite penalty. MATLAB's best payoff is −∞ at 0.06% of states and never at a visited one, so its choices are not arbitrary there: it avoids such plans, while the port tolerates risks below roughly 1e-9. All of the "production vs L" column at θ below 3.5 is this. Paths part late: median age 66–70 over the lifecycle. Within the window (ages 25–59) it touches 1.3% of households at their θ and 8–13% at the impatient, present-biased corners, all indebted cardholders. The mean feature change is 0.1–0.7% of a between-household sd.

**Full grid**, the one every dataset uses, at Laibson et al.'s θ (`fullgrid_l`; L took 3,580 s; 10,000 households on L's uniforms):

| | x' same | z' same | household paths differ: ever / ages 25–59 |
|---|---|---|---|
| R (centred, port's tie order) vs production | 99.97% | 99.98% | **0 / 0** |
| L vs production | 98.9% | 99.93% | 36.8% / 29.0% |
| L vs R with MATLAB's arithmetic and tie order (uncentred, z' first) | 98.96% | 99.95% | 36.8% / 29.0% |
| R: uncentred vs centred, either tie order | ≥ 99.998% | ≥ 99.998% | 0 / 0 |
| **L vs R with MATLAB's arithmetic and Octave's own income levels** | **99.9999%** | **100%** | **0 / 0** |

- **The whole full-grid gap between their code and ours is H7 (§54.6) acting through the maths library.** Income levels are `exp(log(k · $1,000))`. numpy and Octave put 7 of the 440 levels on different sides of the lattice. At every grid midpoint one of those incomes reaches, the expectation step snaps differently. That changes about 1% of liquid choices and 29% of household paths in the window. Given Octave's own levels (`fullgrid_ref --octave_levels`), R reproduces L exactly. MATLAB's own library would give yet another pattern, so their published simulations depend on it too.
- **Tie order and centring change nothing on the full grid at their θ:** every R variant has the same paths as production.
- **Their 16 moments.** MATLAB as shipped, with their own random numbers, gives q = 77.2. L under Octave gives 83.7, as does R with Octave's levels. R with numpy's levels and production give 84.3. Moment by moment they agree within simulation noise (e.g. wealth given debt, ages 41–50: 2.639 / 2.608 / 2.588, standard error 0.227).

### 54.3 The production solver's numerics

- **The stored data are what the current code produces.** One block of 16 draws from each of the main run's pilot (shard 0) and switched part (shard 40), the strip and the SBC set, re-solved on this V100 with the recorded configuration: panels **bit-identical**, through the generation path and through `solve_batch(margins=...)` alike (`reproduce`).
- **No decision is made at float resolution** (`margins`). For 60 corner θ — ρ 0.5–5, β 0.3–1, δ up to 0.99999 (bequest weight 5e4), both card types, R_gamma 1.021–1.075 — the gap between the best and second-best payoff, over the payoff's scale, at every state households visit at ages 20–60: none below 1e-12, no exact ties, 1st percentile at least 2e-7 (nine orders above float64's resolution). The pre-fix solver's failure mode is absent everywhere in the box.
- **Batch invariance.** Each of the 60 θ solved alone and in its batch of 12: 100% of visited choices identical, panels identical.
- **CPU parity** (`parity`). At the six θ of `refine`, on the full grid, the production GPU solver and the CPU reference choose identically at **100% of solvable states**. Consumption differs by at most 6e-11 dollars of float rounding. The forward pass reads only the policy indices and income, so the household paths are identical too.

### 54.4 The stored data

All five A2 datasets (main 32,768 draws, strip 3,072, SBC 1,024 and its two penalty variants; 43.0M household-years):
- **Integrity** (`integrity`): every stored θ equals its proposal's regeneration, card type and R_gamma their per-block draws, `init_wealth` and `init_state` their seed-pool draws; `x` equals the aggregated panel; nothing non-finite; shards contiguous.
- **Invariants** (`invariants`): income always positive and on the $1,000 lattice; cash always on its grid, illiquid on its; cash = liquid + income everywhere; no cardholder at the credit floor.
- **The budget identity holds exactly.** MATLAB's own assertion, with next year's x' recovered from consecutive years and each set's penalty scale: 0 failures in 42.4M transitions, recovered x' within 1.2e-10 dollars of a grid point.
- **Zero consumption: 2 household-years**, both at age 90 with nothing: the last period's no-Ponzi rule forces it. Outside every window.
- **Phantom debt.** Cash is snapped to the nearest grid point; above $50k the grid is coarser than the income lattice, so cash can snap *below* the household's own choice. 3,000 no-card household-years (0.014%) show a small negative liquid balance they cannot hold, and 254 cardholder-years sit just below their limit. Inherited (their `simL` has it), and negligible.
- **Caps**: cash at the $400k top in 0.068% of household-years, illiquid at the $3.5M top in 0.093%. None at ages 35–44 at any δ, even δ ≥ 0.999 (`statics`).

### 54.5 Behaviour across θ

Figure 65 (`plot_statics`): each statistic the network reads against each parameter, on the 81,920 households of uniform draws.
- Every direction economics fixes holds: wealth rises with δ, β and R_gamma; debt falls with β and δ (Spearman over bins +0.83 to +0.98, −1.00, −0.95).
- No cliff anywhere. Consumption volatility falls smoothly with ρ; illiquid wealth rises with ρ at the top of the box (the fixed solver, §41.5), where the pre-fix solver collapsed it.

### 54.6 Inherited flaws and design choices, measured

**H7: unrounded income in the expectation step (inherited; affects all data).** Income levels are `exp(log(k·xjump))`, which misses the lattice by an ulp, below it for 216 of the 440 levels (`h7_levels`). The forward pass rounds them (`simY__ = round(simY__)`); the backward induction does not. Wherever cash plus income lands exactly midway between two grid points — common above $50k, where the grid is coarser than the lattice — the expectation then rounds down while the realised path rounds up: 9.5% of cash queries at incomes up to $150k. Full grid, R with and without rounding (production = R exactly):

| | illiquid / mean income (median) | liquid / mean income (median) | share in debt | share in debt > 2% of mean income | mean debt / mean income: all, debtors | sd Δlog c |
|---|---|---|---|---|---|---|
| Laibson θ, as generated | 2.016 | −0.069 | 0.563 | 0.549 | 0.123, 0.218 | 0.211 |
| Laibson θ, rounded | 1.973 | −0.036 | 0.538 | 0.512 | 0.116, 0.215 | 0.210 |
| PSID couples' region (0.6, 0.98, 2.7), as generated | 1.449 | −0.036 | 0.525 | 0.513 | 0.113, 0.215 | 0.211 |
| same, rounded | 1.392 | −0.017 | 0.503 | 0.483 | 0.108, 0.215 | 0.210 |

Two thirds of liquid choices stay the same, but almost every path changes. As generated, more households borrow than the consistent model says: +2.2–2.5 points of debt share, +3.0–3.7 points counting only debt above 2% of mean income. Mean debt is 4–6% higher, and debtors' mean debt is unchanged. The median balance halves when rounded only because the median household sits at zero. Illiquid wealth is 2–4% higher. Consumption volatility does not move. Fixing it means regenerating. (Corrected 2026-10-15: this paragraph first read "about twice the average debt", a misreading of the median column.)

**Grid adequacy (H4, H6; `refine`).** Six θ at the full grid, each axis at twice its resolution, and the caps doubled:
- the caps bind nowhere except 0.01% of household-years at (0.35, 0.9995, 4.8; 1.075), and doubling them removes it;
- consumption volatility moves by about 1% and wealth ratios by about 2%;
- **The share in debt depends on the grid.** With X at twice the resolution it rises by 4–8 points, but mostly through tiny debts the $1,000 grid cannot hold.
  - Counting only debt above 2% of mean income, the share moves +1.2 points in PSID couples' region (0.506 → 0.518), and −4 to −5 points (Z ×2) or +2 to +3 points (X ×2) at the other cardholder θ. Debtors' mean debt moves by about 10%.

**H1: stocks and flows are a year apart from PSID's (`timing`).** A PSID wave reports wealth and age at the interview but income for the year before. The simulator reads both in one year, and its stocks are start-of-year positions — already the interview's date — so its flows are a year late. On 24,816 households in PSID couples' region, re-reading flows a year earlier leaves levels and volatilities nearly unchanged but moves one dynamic relation: the correlation of liquid wealth over income with the next wave's income change is −0.05 as generated and −0.18 under PSID's timing (wealth then already holds the year's saving out of a transitory shock that reverses). SIMULATOR_SPEC §6.2 described the stocks as end-of-year; corrected. Fixable by re-windowing from the stored panels and retraining, with no regeneration.

**H2: seed-pool scale (`pool_scale`).** The pool stores wealth over mean income at the person's own age (20–24); the forward pass multiplies by age-20 mean income, so a person seen at 24 starts with 0.80 of their wealth. Started with their own-age dollars instead, 47% of paths differ at 20 and 6–13% at 59, but window statistics barely move: illiquid wealth +0.7% to +8% in level, debt share ±0.001, consumption volatility −0.001.

*Reclassified 2026-10-16 (§55): not a bug.* Every pool member is started at age 20, whatever age they were seen at. Their wealth relative to mean income at their own age is the age-normalised position, and it is Laibson et al.'s own seed convention: the median wealth over income at ages 20–24, times age-20 mean income (§42.2). It is also the convention of the pool's income column, which is relative to the own-age mean log income. Own-age dollars would start 20-year-olds with 24-year-olds' wealth while their income starts from a relative position. Left as is.

**H8: β and R_gamma are not independent in the generated design (`h8_design`, `h8_impact`).** R_gamma is a 1-D Sobol value per block of 16 draws. The likely mechanism (not proved): within a block, the mixture's concentrated rows put β on [0.4, 1], where its Sobol strata do not line up with cells, and their offsets within the strata are set by the same bits of the block index as R_gamma. Permuting R_gamma across blocks, 400 times, never reproduces the observed imbalance (largest 4×4 cell deviation 0.0081 against at most 0.0022; p < 0.0025). On an 8 × 8 grid the switched part's weighted density over the assumed one runs 0.74–1.22; the uniform pilot is exactly 1. Reweighting PSID couples' A2n draws by its inverse moves posterior means by a median 0.002–0.005 posterior sd (90th percentile ≤ 0.013), medians not at all.

*Corrected 2026-10-22 (§56.4): this understated H8.* The dependence is fine-grained; the cell tests above saw only a trace of it. On v1's main run, a held-out draw's R_gamma is predicted from its β by the 10 nearest training draws with R² 0.43, and from (β, δ) with R² 0.59. A2n's flows learned it: moving the true β by 0.005 lowers held-out log q by 0.69 nats (v2: 0.007). A2n's held-out log q is inflated by it, and its PSID posteriors carry ridges that come from the design. Coverage and SBC are unaffected. v2's permutation removes the dependence.

**Seeds and streams.** Main run draw j uses seed j + 1 (1–32,768), the strip 100,001–103,072, the SBC set 40,000,001 onward; the pool's own stream is separate. No overlap.

### 54.7 Verdict

| item | inherited from their code? | effect on what the network reads | fix | cost |
|---|---|---|---|---|
| RESULTS 40 float-resolution bug | yes, already at ρ = 3.5 in their code | removed: production = independent centred reference; no visited decision below 1e-12 | done (§41) | — |
| H7 unrounded income in the expectation step | yes | debt share +2–2.5 points (+3–3.7 above 2% of mean income), mean debt +4–6%, illiquid +2–4%; results depend on the maths library (29% of window paths, L vs P) | round income in the backward induction | regeneration |
| grid resolution of the debt margin | yes (their grid) | material debt share +1 point in PSID couples' region, ±3–5 elsewhere; debtors' debt ±10% | finer X/Z grid | regeneration, about 3–4× cost |
| H1 flow timing vs PSID | no (our windowing) | levels unchanged; corr(liquid/income, next Δlog y) −0.05 vs −0.18 | read flows a year earlier | retraining only |
| u(0) finite in the port | no (port) | ≤ 0.7% of an sd; window paths of 1–13% of indebted cardholders | −∞ as MATLAB | regeneration |
| tie order | no (port) | none below ρ = 3.5 | MATLAB's order | regeneration |
| H2 seed-pool scale | no (our seed pool) | illiquid +1–8% at 35–44; other statistics < 1% | none: on reflection the shared age-normalised convention, not a bug (reclassified in §55) | — |
| H8 β × R_gamma design | no (our generation) | posteriors ≤ 0.013 sd at the coarse scale; *§56.4: a fine-scale dependence the flows learned, inflating held-out log q by about 0.7 nats* | permute R_gamma across blocks | done in v2 |
| phantom debt, caps | yes | ≤ 0.1% of household-years | — | — |

**Reading.**
- **No error of RESULTS 40's kind is left.**
  - L, R and P implement the same model: given the same arithmetic, they produce the same households.
  - The production solver decides every choice households make with nine orders of magnitude to spare, its data are what it produces, and those data obey the model's rules exactly.
- **The largest thing found is inherited: H7.** The expectation step does not round income the way the forward pass does. That biases simulated borrowing up by about 2.5 points, and it makes the simulation depend on the last bit of a library function. Its fix is one line, but every dataset would have to be regenerated.
- **Smaller:**
  - the grid's resolution of the debt margin;
  - our window's flow timing against PSID's (H1; retraining only);
  - our seed pool's scale (H2; reclassified as a convention in §55);
  - the port's finite u(0);
  - our generation design (H8).

  None moves what the network reads by more than a few percent of a between-household sd, except H1's one dynamic relation.
- **The user decides** whether to regenerate for H7 (and with it the grid, H2 and u(0)), and whether to retrain for H1.

**Reproduce.** (all `PYTHONPATH=.:src .venv/bin/python scripts/audit_simulation.py ...`)

    integrity; invariants; statics; plot_statics; timing; h8_design; h7_levels
    three_way --octave outputs/audit/octave/<name>.mat; attribute --octave ...
    reproduce; margins; parity; refine --n 4000; pool_scale; h8_impact
    fullgrid_ref; fullgrid_ref --matlab; fullgrid_ref --octave_levels; fullgrid_compare; fullgrid_l
    octave --no-gui --eval "run_lifecycle('cfg.json')"   # in scripts/laibson_octave

## 55. Regeneration v2: the audit's fixes, launched unattended

*Finished 2026-10-22; results in §56.*

**Decision (user, 2026-10-16).** "let's regenerate the whole dataset. I can't stick to this work for 6days anyway bcs of the vacation. make sure everything is fixed that we found." The user's choices:
- keep Laibson et al.'s grid;
- train and evaluate automatically once the data exist;
- no restart watchdog;
- audit fixes only, no parked model change, so v2 pairs with v1 draw by draw.

The noise-method discussion comes after the user returns. Noise enters at training (`--obs_noise`), so generation does not depend on it.

### 55.1 What changed

Each fix is a `ModelSpec` field or a generation flag, defaulting to the fixed behaviour. `twoasset.LEGACY_FIXES` restores the solver every earlier dataset came from. `solver_config.json` records every key, so no v1 directory can be resumed under v2.

| item (§54) | v2 | where |
|---|---|---|
| H7, income unrounded when planning | `round_income`: the expectation step uses the rounded levels the forward pass realises | `solve_batch`, `twoasset._expectation_step` |
| u(0) finite in the port | `matlab_infinities`: their `_BackwardInduct.m` exactly. u(0) = −∞ for ρ ≥ 1; impossible choices are `u(max(c + dividend, 0)) − 1e100`; dying in debt and unaffordable X' are −∞; where every choice is −∞, the first point of next age's grid, as their `max` returns | both solvers |
| tie order | `tie = "z_first"`, their `max` then `max` | `_first_argmax` keys; `twoasset._choice` |
| H8, β and R_gamma dependent | `--rgamma_permute`: the per-block Sobol R_gamma values are shuffled across blocks (seed + 3); same values, independent of the block index | `generate_dataset._per_block_rgamma` |
| H1, flows a year late against PSID | `--flow_lag 1`: income and consumption are read a year before the stocks. The lag is recorded with the shards, and every consumer cuts windows with its shards' lag (`optionA.windows_raw`); members record it, and `check_flow_lag` refuses to score them on shards of another timing | `waves.aggregate_waves`, `windows.py`, `optionA.py` |

**Guards that the infinities need.** 0 · −∞ is NaN, so:
- the naive value's `(1 − β̂)·δ·EV` term is skipped at β̂ = 1;
- a β = 1 draw inside a present-biased batch adds 0 · EV only where it is finite;
- every income weight and Tauchen probability is asserted positive;
- V is checked for NaN at every age;
- the illiquid valuation shock of §44 (option A3's branch) has exact zeros in its matrix, so its contraction sums the finite terms and restores −∞ wherever a −∞ is reached with positive weight.

`solvable` now means an affordable choice with a finite payoff.

### 55.2 Not changed, and why

- **H2 is reclassified: not a bug.** Every pool member starts at age 20, whatever age they were seen at. Their wealth over mean income at their own age is an age-normalised position. That is Laibson et al.'s own seed convention (median wealth over income at 20–24, times age-20 mean income, §42.2), and the convention of the pool's income column. Own-age dollars would start 20-year-olds with 24-year-olds' wealth while their income starts from a relative position. §54.6 and §54.7 are amended.
- **Grid:** kept, the user's decision. One doubling does not converge, and the two axes move the debt share in opposite directions (§54.6).
- **Caps** (no effect when doubled) and **phantom debt** (0.014% of household-years): inherited and negligible.

### 55.3 Gates before launch

All pass. Commands are under *Reproduce*.

1. **Tests.** The whole suite passes; GPU tests ran with the card free. New: `tests/test_regen_v2_fixes.py`.
   - On the coarse grid, CPU v2 equals R with the same options (centred, z_first, rounded income) at ρ 4.6 and at no-card ρ 5: identical choices, identical paths.
   - GPU equals CPU in a present-biased batch that holds a β = 1 draw.
   - `LEGACY_FIXES` reproduces the solver at commit 988cba2, by fingerprint.
   - `flow_lag` reads flows at `t1 − 2` and stocks at `t1 − 1`.
   - The R_gamma shuffle keeps the values and is independent of the block index.

   Updated: two tests whose premise v2 changes. Unsolvable states may now sit at zero cash, where every plan forces a −∞ year. A fake-shard test now stubs the lag.
2. **Coarse grid, the 10 θ of §54.2** (`v2_coarse`), on L's own shocks:
   - R's forward pass on L's policies still reproduces L's panels at every θ.
   - L = R where MATLAB's arithmetic resolves the choice: 100% at seven θ, and the float-resolution failures at ρ 3.5, 4.6 and no-card ρ 5, exactly as in §54.2.
   - **R v2 = P v2 (CPU) at 100% of states and 0 of 2,000 paths at all 10 θ.**
   - GPU v2 = CPU v2 at 100% of solvable states; consumption within 6e-11 dollars.
3. **Full grid** (`v2_fullgrid`), at Laibson et al.'s θ and at (0.6, 0.98, 2.7) in PSID couples' region, 3.2M states: **R v2 = production v2 at 100% of choices; 0 of 4,000 households' paths differ.** The window statistics equal §54.6's rounded-income rows to the last digit, so at these θ the tie order and the infinities change nothing H7 does not.

   | | illiquid / mean income | share in debt | > 2% of mean income | mean debt, all / debtors | sd Δlog c |
   |---|---|---|---|---|---|
   | Laibson θ, v1 production | 2.016 | 0.563 | 0.549 | 0.123 / 0.218 | 0.211 |
   | Laibson θ, v2 | 1.973 | 0.538 | 0.512 | 0.116 / 0.215 | 0.210 |
   | couples' region, v1 production | 1.449 | 0.525 | 0.513 | 0.113 / 0.215 | 0.211 |
   | couples' region, v2 | 1.392 | 0.503 | 0.483 | 0.108 / 0.215 | 0.210 |
4. **Margins, v2** (`--solver v2 margins`), at the 60 corner θ of §54.3:
   - no visited decision below 1e-12 of its payoff's scale, behaviour or value, and no exact ties;
   - the smallest 1st percentile is 5.6e-8 (no card, δ 0.9995), eight orders above float64's resolution;
   - each θ solved alone and in its batch is identical at 100%;
   - no NaN.
5. **Legacy reproduction** (`reproduce`). The 4 stored v1 blocks re-solve **bit-identically** under `LEGACY_FIXES`, through generation and through `margins`. v1's results stay reproducible.
6. **Smoke run of the whole chain** (`SMOKE=<dir> scripts/run_regen_v2.sh`): shards of 32 draws, 1 member, 1 epoch.
   - Every stage ran to `DONE`.
   - Integrity: OK. Invariants: budget exact (largest gap 5.8e-11 dollars), no zero-consumption year.
   - The SBC set ran at 11.0 s per draw.
   - Two fixes came out of it:
     - the invariants gate had counted cardholders snapped below their limit as a failure, but this is §54.4's inherited phantom debt (v1: 254 household-years). It is now bounded at 0.1% of household-years (v1: 0.015%);
     - the noise calibration needs at least 400 windows per cell, which only the full run has, so the smoke run used A2n's file there. Rerun on v1's shards through the new `--shards` argument, the calibration reproduces A2n's σ ranges and per-feature results exactly.

### 55.4 The run

| directory (`data/processed/`) | draws | proposal, seed | R_gamma |
|---|---|---|---|
| `couples_v2_dataset_shards` | 32,768 | a2_switched, 0 | 1.025–1.075 |
| `couples_v2_strip_dataset_shards` | 3,072 | a2_strip, 100000 | 1.021–1.025 |
| `optionA2v2_sbc16_shards` | 1,024 | uniform, 40,000,000 | 1.021–1.075 |
| `optionA2v2_sbc16_liqpen{050,150}_shards` | 512 each | as the SBC set, penalty ×0.5 and ×1.5 | as the SBC set |

The θ sequences, card draws, seeds, seed pool and generation settings are all v1's: full grid, V100, theta_batch 16, chunk 16, 16 households per draw, stored panels. v2 therefore pairs with v1 draw by draw in (β, δ, ρ), card, shocks and starting states; only R_gamma per block is re-assigned (H8). v1's data are untouched.

`scripts/run_regen_v2.sh` runs the whole chain:
1. The SBC and penalty sets first (about 7 h), then the audit's `integrity` and `invariants` on them, strict. A flaw stops the chain before the long run.
2. The main run (about 4.85 d) and the strip (about 11 h), then both checks on all five sets.
3. `noise_calibration.py` on v2, then five members in A2n's configuration (logit β and R_gamma, noise from step 3).
4. PSID posteriors for couples and all 889, the held-out check, and SBC with the paired penalty shifts.
5. Figures:
   - 66, simulated household, 68/95% contours;
   - 67, PSID household;
   - 68, per-household posterior means against A2n;
   - 69, SBC.
6. `compare_regen_v2.py`: RESULTS 1's headline rows and the paired per-household shifts against A2n.

Every stage appends to `outputs/regen_v2/STATUS`, and a failure writes `FAILED <stage>` and stops. Rerunning the launch command resumes from finished shards and checkpoints.

**Expected.**
- Generation: about 5.5 days at the smoke run's 11–13 s per draw.
- Calibration, training and evaluation: about 6 h.

If the machine or the job dies, nothing restarts it (the user declined a watchdog); the launch command resumes.

**On return:**
- `outputs/regen_v2/STATUS`, and the logs `logs/regen_v2_*.log`;
- `outputs/audit/integrity_{sbc,all}.json` and `invariants_{sbc,all}.json`;
- `outputs/optionA2v2/` (`noise_calibration.json`, `heldout_check.json`, `sbc/`, `comparison.json`);
- figures 66–69.

The posteriors are written up after that review. Figure 67's `.npz` holds PSID-derived values and stays uncommitted, like 59's.

**Reproduce.**

    nohup setsid ./scripts/run_regen_v2.sh >> logs/regen_v2.log 2>&1 &     # the run (resumes)
    SMOKE=<dir> ./scripts/run_regen_v2.sh                                      # gate 6
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_regen_v2_fixes.py   # gate 1, new tests
    PYTHONPATH=.:src .venv/bin/python scripts/audit_simulation.py --solver v2 v2_coarse      # gate 2
    PYTHONPATH=.:src .venv/bin/python scripts/audit_simulation.py --solver v2 v2_fullgrid    # gate 3
    PYTHONPATH=.:src .venv/bin/python scripts/audit_simulation.py --solver v2 margins        # gate 4
    PYTHONPATH=.:src .venv/bin/python scripts/audit_simulation.py reproduce                  # gate 5

## 56. v2 results: calibrated; PSID couples' ρ 0.17 lower and R_gamma 0.005 higher; H8 was larger than §54 measured

**Run.** `scripts/run_regen_v2.sh` (§55), launched 03:26 UTC on 2026-10-16, `DONE` at 01:00 UTC on 2026-10-22. Every stage returned rc = 0; nothing was restarted.

| stage | time |
|---|---|
| SBC set, penalty ×0.5, penalty ×1.5 | 3.7 h, 1.7 h, 1.7 h |
| main run, 32,768 draws | 121.1 h (13.3 s per draw) |
| strip, 3,072 draws | 10.9 h (12.8 s per draw) |
| checks, noise calibration | 3 min |
| five members (47–51 epochs, two at a time) | 2.2 h |
| PSID, held-out, SBC, figures, comparison | 7 min |

### 56.1 The data

**Gates.** `integrity`: all five sets OK; the proposal's ESS is 25,271 of 35,840. `invariants` over 43.0M household-years:
- the budget closes everywhere (largest gap 1.2e-10 dollars);
- no zero-consumption year before age 90 (2 after it);
- phantom debt 0.006% of household-years (v1 0.007%); 251 cardholder-years below their limit (v1 254).

**v2 against v1, draw by draw** (`regen_v2_diagnostics.py data`; ages 35–44, over the run's mean income at each age, as `audit_simulation.panel_stats`):

| main run, 32,768 draws | v1 | v2 |
|---|---|---|
| share in debt | 0.251 | 0.243 |
| share in debt > 2% of mean income | 0.246 | 0.235 |
| mean debt / mean income, all / debtors | 0.058 / 0.231 | 0.056 / 0.230 |
| illiquid / mean income, mean / median | 2.017 / 0.376 | 1.990 / 0.343 |
| sd Δlog c, 2 years | 0.280 | 0.279 |

- The per-draw debt share falls by 0.008 on average, by 0.007 at ρ < 1 and 0.009 at ρ ≥ 4. The median draw does not move: 47% of draws hold no debt at these ages, in v1 and in v2 alike. Gate 3's −2 points (§55.3) were at two θ where about half of household-years are in debt.
- The strip (R_gamma 1.021–1.025) moves less: debt share −0.001.
- The SBC set: −0.003.

**Noise, recalibrated on v2** (`noise_calibration.py`, as A2n): consumption 0–0.15 and income 0, as A2n; liquid 0–0.10 (A2n 0–0.08); illiquid 0.175–0.47 (A2n 0.175–0.455). Rerun on v1, the same script reproduces A2n's ranges exactly (§55.3, gate 6), so the change comes from the data. v2 against A2n therefore includes this small change of noise.

### 56.2 Gates

**Held-out** (§43.6's 1,536 draws, weighted by p / q_held, ESS 758; windows carry v2's noise). A2n in brackets:

| 5-member ensemble | 90% coverage | corr | MAE / prior sd | contraction |
|---|---|---|---|---|
| β | 0.910 (0.908) | 0.648 (0.602) | 0.625 (0.665) | 0.401 (0.363) |
| δ | 0.904 (0.894) | 0.754 (0.722) | 0.511 (0.546) | 0.541 (0.538) |
| ρ | 0.899 (0.905) | 0.780 (0.773) | 0.499 (0.507) | 0.614 (0.598) |
| R_gamma | 0.919 (0.896) | 0.716 (0.722) | 0.515 (0.524) | 0.530 (0.529) |

- **Coverage passes** (0.87–0.93): 0.899–0.919. Single members cover 0.885–0.912.
- **Recovery is equal or better on every parameter,** β most: corr +0.046, contraction +0.038.
- **The weighted held-out log q is 4.100, against A2n's 4.872.** That is not a loss of information; §56.4 shows A2n's figure was inflated by H8.
- **By posterior-mean R_gamma,** coverage is 0.740 in [1.021, 1.025) (n = 118; A2n 0.974) and 0.958 in [1.025, 1.030) (A2n 0.854). Split by run (`floor`), the low bin's 113 strip draws cover 0.930. Its 5 main-run draws (true R_gamma about 1.026, just above the seam between the runs) carry 28% of the bin's weight, and 4 of them fall above the 95th percentile. A2n's 0.854 in the next bin is the mirror case: strip draws whose posterior mean sits just above the seam. It is a small-sample effect at the seam in both runs, not a regression.

**SBC** (the v2 SBC set: 1,024 uniform-prior draws, 16 households each, with v2's noise; figure 69). A2n on its own SBC set in brackets:

| | 90% coverage (90% CI) | KS p, one household per draw |
|---|---|---|
| β | 0.904 (0.901) | 0.699 (0.795) |
| δ | 0.898 (0.893) | 0.732 (0.941) |
| ρ | 0.899 (0.902) | 0.907 (0.625) |
| R_gamma | 0.895 (0.895) | 0.024 (0.103) |

- **Coverage passes,** and by posterior-mean region it is 0.888–0.951.
- **R_gamma's KS p of 0.024 is not a failure:**
  - it is above the Bonferroni threshold for four parameters (0.0125);
  - R_gamma is shared by the 16 draws of a block, so its 1,024 ranks are not independent, and the test overstates its evidence; *(corrected in 66.3: the test already takes one draw per block, so its ranks are independent and it does not overstate; it is the ECDF band that is too narrow for R_gamma)*
  - its rank ECDF stays inside the KS band (figure 69).
- **The liquidation-penalty checks match A2n's.** At ×0.5 and ×1.5, the median shift and its p10 and p90 are within 0.08 prior sd of A2n's on every parameter, and coverage within 0.02. R_gamma moves most (p90 +0.84 prior sd at ×0.5; A2n +0.87).

**Both gates pass.**

### 56.3 PSID

Couples (409), uncorrected arm; A2n in brackets:

| | median of means | p10 / p90 of means | median posterior sd | median 90% width | Laibson's value inside the 90% interval |
|---|---|---|---|---|---|
| β | 0.572 (0.600) | 0.425 / 0.763 (0.438 / 0.785) | 0.164 (0.164) | 0.531 (0.524) | 93% (93%) |
| δ | 0.9837 (0.9847) | 0.9428 / 0.9964 (0.9429 / 0.9971) | 0.0121 (0.0115) | 0.0351 (0.0336) | 74% (71%) |
| ρ | 2.547 (2.718) | 1.721 / 3.336 (1.955 / 3.519) | 0.896 (0.984) | 2.94 (3.23) | 95% (94%) |
| R_gamma | 1.0584 (1.0538) | 1.0360 / 1.0699 (1.0308 / 1.0672) | 0.0095 (0.0100) | 0.0306 (0.0326) | 66% (73%) |

- **Corrected arm:** medians β 0.575 (0.594), δ 0.9757 (0.9766), ρ 2.510 (2.663) and R_gamma 1.0593 (1.0564).
- **All 889:** medians β 0.663 (0.683), δ 0.9834 (0.9840), ρ 2.462 (2.603) and R_gamma 1.0560 (1.0535). ρ's median posterior sd is 0.927 (1.001). Laibson's values are inside the 90% interval for β 87% (86%), δ 78% (77%), ρ 96% (94%) and R_gamma 78% (81%).
- **Posterior mass inside the box:** median 0.999; median ESS / kept 0.73. No household is unrepresentable.
- **Paired, household by household** (`compare_regen_v2.py`), v2 − A2n:

  | | median shift | median \|shift\| / A2n's posterior sd | median ratio of posterior sds | correlation of means |
  |---|---|---|---|---|
  | couples, β | −0.018 | 0.24 | 0.99 | 0.89 |
  | δ | −0.0004 | 0.25 | 1.03 | 0.93 |
  | ρ | −0.182 | 0.29 | 0.90 | 0.81 |
  | R_gamma | +0.0034 | 0.46 | 0.95 | 0.89 |
  | all 889, β | −0.014 | 0.25 | 1.00 | 0.91 |
  | δ | −0.0003 | 0.25 | 1.00 | 0.92 |
  | ρ | −0.126 | 0.29 | 0.93 | 0.80 |
  | R_gamma | +0.0017 | 0.36 | 0.96 | 0.87 |

  A2n's own disjoint member pairs agree to β 0.88–0.91, δ 0.89–0.95, ρ 0.79–0.89 and R_gamma 0.92–0.95 (§43.10). So v2 re-ranks couples about as much as a change of seeds would, except in R_gamma.
- **Fewer couples sit near the floors:**

  | share of households | couples, v2 | couples, A2n | all 889, v2 | all 889, A2n |
  |---|---|---|---|---|
  | ρ mean < 1 | 0.005 | 0.007 | 0.006 | 0.007 |
  | ρ's lower 5% < 0.55 | 0.005 | 0.017 | 0.031 | 0.047 |
  | R_gamma's lower 5% within 0.0025 of 1.021 | 0.117 | 0.159 | 0.163 | 0.184 |
  | either | 0.120 | 0.174 | 0.187 | 0.219 |
  | corr(ρ, R_gamma means) | −0.33 | −0.09 | −0.25 | −0.18 |

- **Figures:**
  - 66, the held-out simulated household (68/95% contours; every parameter covered);
  - 67, the typical couple;
  - 68, couples' and all 889's means, v2 against A2n. A2n's couples' 68% region reaches down to R_gamma 1.03; v2's stops near 1.04.

The fixes come together (H7, the infinities, the tie order, H1's timing, H8, and the recalibrated noise), so these shifts are not attributed to any one of them.

### 56.4 H8 was larger than §54 measured: A2n learned the v1 design's fine structure

v2's lower held-out log q led here. **On v1's design, a held-out draw's R_gamma can be predicted from its (β, δ, ρ) alone** (`design`; mean R_gamma of the 10 nearest training draws, held-out R²):

| | β | δ | (β, δ) | (β, δ, ρ) | β, 20 quantile bins | β, 100 bins |
|---|---|---|---|---|---|---|
| main, v1 | 0.43 | 0.07 | 0.59 | 0.31 | 0.21 | 0.45 |
| main, v2 | −0.15 | −0.11 | −0.08 | −0.09 | 0.00 | 0.00 |
| strip, v1 | 0.53 | 0.35 | 0.43 | 0.08 | 0.25 | 0.50 |
| SBC set, v1 | 0.86 | −0.03 | −0.06 | −0.06 | 0.24 | — |

All v2 sets are at or below 0. The structure is fine-grained: β's five quantile bins predict nothing (R² 0.02), so §54.6's 4×4 and 8×8 cell tests caught only a trace of it.

**A2n's flows learned it.** The test (`ripple`) moves the true θ by ±ε in one parameter, the others fixed, and measures the drop in mean held-out log q. A smooth posterior loses about ε²/(2σ²) and grows with ε². A ridge loses most of its density at the smallest ε and then saturates.

| step | main, A2n | main, v2 | strip, A2n | strip, v2 |
|---|---|---|---|---|
| β ± 0.005 | 0.69 | 0.007 | 0.11 | 0.006 |
| β ± 0.02 | 2.05 | 0.11 | 0.73 | 0.11 |
| β ± 0.05 | 2.46 | 0.63 | 1.10 | 0.64 |
| R_gamma ± 0.0005 | 0.095 | 0.035 | 0.33 | 0.16 |
| R_gamma ± 0.002 | 0.89 | 0.51 | 2.27 | 1.45 |

A move of 0.005 in β is 3% of a posterior sd. It costs A2n 0.69 nats at the truth, and v2 0.007. v2's losses grow as ε² (×15 and ×5.9 against 16 and 6.25); A2n's saturate.

**The held-out log q split** (`heldout`; flow space, unweighted). The four one-parameter Gaussian marginals of the network's own q, plus the joint remainder:

| | log q | sum of marginals | joint remainder | of which Gaussian (linear) pairs |
|---|---|---|---|---|
| main, A2n | −2.24 | −5.03 | 2.79 | 0.74 |
| main, v2 | −2.93 | −4.96 | 2.02 | 0.83 |
| strip, A2n | −4.45 | −6.63 | 2.18 | 0.63 |
| strip, v2 | −4.26 | −6.17 | 1.91 | 0.71 |

- Every marginal is equal or better in v2, and so is the linear dependence.
- The whole loss is in the non-linear joint part: 0.77 nats fewer on the main run.
- Paired row by row, log q falls by 0.74 on the main run's held-out draws and by 0.01 on the strip's. There, better marginals (R_gamma's most, +0.30) offset the lost ridge.

**What it means:**
- **A2n's held-out log q is inflated by the ridge.** Held-out draws continue the training design, so their truths sit on it. This applies to every run trained on v1 data: A2, A2w, A2m, and §52–53's ablations. Their log q values remain comparable with one another (the same design and the same held-out draws), but not with v2's.
- **Coverage and SBC are not affected.** Each SBC set has its own scramble and its own fine structure, not the one learned, and A2n's SBC coverage was nominal.
- **For PSID, A2n's posteriors carry ridges** that come from the design, not the data, at a β scale of 0.005–0.02. Means and intervals average over them, and their effect on PSID is inside §56.3's paired shifts. It is not separable from the fixes here.
- **§54.6's H8 estimate (posteriors ≤ 0.013 sd) understated the problem:** it reweighted the coarse imbalance only. Corrected there.
- **v2's permutation removes it.** In v2, R_gamma is unpredictable from the other parameters, and its flows are smooth at fine scale.

### 56.5 Reading

- **The fixed simulation moves PSID couples' estimates by less than their posterior widths.**
  - ρ 2.72 → 2.55, and 9% narrower;
  - R_gamma 1.0538 → 1.0584, and 5% narrower;
  - β 0.600 → 0.572;
  - δ unchanged.

  Laibson et al.'s β, δ and ρ remain inside most couples' 90% intervals (93%, 74%, 95%). R_gamma = 1.05 is inside 66% (A2n 73%).
- **Calibration holds,** on held-out (0.899–0.919) and SBC (0.895–0.904), and recovery is equal or better on every parameter.
- **Fewer households sit at a floor** (couples: 12% against 17%).
- **H8 mattered more than §54 measured,** in A2n's held-out log q and in the fine structure of its posteriors. v2 has neither.
- **v2 is the better-founded run:**
  - Laibson et al.'s rounding (H7);
  - their payoff at zero and impossible choices;
  - their tie order;
  - PSID's flow timing (H1);
  - an R_gamma independent of the other parameters (H8).

  Recommendation: v2 becomes the reference A2 configuration, with A2n kept as its v1 record. The user decides. §1's headline is still the §29 configuration and needs rewriting in any case.

  *Decided 2026-10-24 (user): v2 is the reference. §1 is rewritten for it, with the §29 headline kept there as superseded.*

**Reproduce.**

    nohup setsid ./scripts/run_regen_v2.sh >> logs/regen_v2.log 2>&1 &      # the run, §55
    PYTHONPATH=.:src .venv/bin/python scripts/regen_v2_diagnostics.py data     # 56.1
    PYTHONPATH=.:src .venv/bin/python scripts/regen_v2_diagnostics.py floor    # 56.2, the seam
    PYTHONPATH=.:src .venv/bin/python scripts/regen_v2_diagnostics.py design   # 56.4
    PYTHONPATH=.:src .venv/bin/python scripts/regen_v2_diagnostics.py ripple
    PYTHONPATH=.:src .venv/bin/python scripts/regen_v2_diagnostics.py heldout

## 57. PSID's illiquid wealth reverses and the model's does not; PSID's iid error measured on PSID alone

**Questions (user, 2026-10-30).** First: "what is the main reason that a value of illiquid between two data is very different?", meaning the noise signature a of §43.9 (§56.1 recalibrated it). Then: "yes record it as RESULTS 57. and re calculate the real psid's measure iid error range. give up the un predictable correlation with current model."

### 57.1 Why illiquid's signature is +0.063 in PSID and −0.03 in the model

`illiquid_reversals.py` compares the two series' changes:
- the model is v2, with no noise, in couples' region (§43.9's region; every second shard, 172,640 windows);
- a and V₁ are on the network's input scale, IQR-based, as in §43.9;
- the correlation of consecutive one-wave changes is taken where illiquid wealth is held in all three waves, with changes winsorised at 1/99;
- the shares are of changes between two held waves.

| illiquid | PSID couples (409) | model, v2 |
|---|---|---|
| a = 2V₁ − V₂ | +0.063 | −0.031 |
| V₁ | 0.175 | 0.012 |
| correlation of consecutive changes | **−0.39** | **+0.61** |
| held changes falling by > 0.1 × mean income | 0.35 | 0.09 |
| rising by > 0.1 × mean income | 0.54 | 0.50 |
| within ±0.1 × mean income | 0.12 | 0.41 |
| exactly zero | 0.00 | 0.39 |

How to read the correlation: iid noise around a level gives −0.5, a random walk 0, and steady saving a positive value (`tests/test_psid_iid_error.py`). PSID's "exactly zero" is 0 partly by construction, since each wave is deflated by its own year's prices.

**The model: its changes are zero or a deposit, and deposits come in runs.**
- The illiquid balance moves only by deposits and withdrawals (§44). Its return is paid out as a dividend, and withdrawals pay the liquidation penalty.
- Nothing in it can make a value rise and then fall back.
- That is why no cell of the model reaches PSID's a without noise. It is also why §43.9's rule needs illiquid noise of at least 0.175 at every θ.

**PSID: every component reverses** (correlation of its own consecutive changes, held in all three waves; `psid_illiquid_decomposition.components`):

| home equity | DC pensions | IRAs | stocks | vehicles | other real estate | other assets | unsecured debt |
|---|---|---|---|---|---|---|---|
| −0.27 (1,250 pairs) | −0.17 (325) | −0.19 (112) | −0.44 (32) | −0.42 (1,647) | −0.30 (55) | −0.90 (38) | −0.24 (430) |

**Which component carries the movement:** each component frozen at the couple's own mean over the window (its level kept, its changes removed), then a and V₁ recomputed. 90% intervals are from 200 bootstrap resamples of couples.

| frozen | share of V₁ removed | share of a removed |
|---|---|---|
| home equity | **0.62** (0.56–0.67) | 0.55 (−0.30 to 0.80) |
| vehicles | 0.31 (0.21–0.39) | 0.82 (0.23–1.71) |
| DC pensions | 0.30 (0.21–0.36) | 0.71 (0.06–1.13) |
| IRAs | 0.21 (0.12–0.25) | 0.41 (−0.23 to 0.80) |
| other assets | 0.17 (0.10–0.22) | 0.39 (−0.25 to 0.89) |
| other real estate, unsecured debt, stocks | 0.03–0.08 | −0.11 to 0.16 |
| home equity and vehicles | **0.86** (0.82–0.89) | 0.76 (0.36–0.89) |

The shares do not add up: the freezes interact through the floor at zero and the asinh scale.

**Moves are not the main source.** Changes spanning a change of tenure (a purchase or a sale) are 9.5% of changes and carry 21% of the squared changes. Without them V₁ is 0.148, against 0.175.

**Reading:**
- **The size of the movement is mostly home equity:** 62% of V₁, and 86% together with vehicles.
- **The reversal is spread across components.** No single freeze removes a with any precision.
- **Likely sources** (the extract has no house value or mortgage balance to separate them):
  - owners' own estimates of what their house, car and accounts are worth, made afresh each wave. Home equity is value minus mortgage, so a small error in the value is a large one in equity;
  - imputation (§49.2);
  - true reversals the model lacks: a car bought and then depreciating, refinancing.

### 57.2 PSID's iid error, measured on PSID alone

**Decision (user, 2026-10-30):** the range no longer depends on what the model's own cells produce.

**Method** (`psid_iid_error.py`):
- **Scale.** The training noise multiplies a value by exp(σz). On log|value| it is additive, and it never moves a zero or flips a sign.
- **Changes.** A k-wave change is used only inside a run, where the value is non-zero and of one sign in every wave it spans. Selecting on zeros and signs selects on the true values, so every change used carries the noise's full 2σ².
- **Separating noise from dynamics.** Noise adds the same 2σ² to V_k at every gap k; persistent dynamics add more the longer the gap. Four specifications of the true process:
  - `signature`: a random walk, gaps 1–2 only, σ² = (2V₁ − V₂)/2 (§43.9's statistic on this scale);
  - `rw`: a random walk, gaps 1–6, V_k = 2σ² + k s_η² (the variance of k-period differences regressed on k, Carroll and Samwick 1997);
  - `rw+drift`: adds a household drift, + k² s_g²;
  - `rw+drift+ar`: adds a mean-reverting AR(1) component, + 2s²(1 − φ^k), φ on a grid 0.05–0.95. A short-lived true component is nearly iid itself, so this spec reads σ lowest.
- **Fitting.** Non-negative least squares on V_k relative to V_k.
- **Variance.** IQR-based, as in §43.9, which reads a typical record's error; or winsorised at 1/99, which also counts the occasional gross error.
- **Calendar effects.** Each calendar pair of waves is centred on its median first, so a common year effect is not read as dispersion.
- **Uncertainty.** 200 bootstrap resamples of couples.
- **Imputation.** Also run with PSID's imputed feature-waves treated as missing (`psid_accuracy_codes.masks`, any part imputed). Income has no codes.
- **By size.** Groups of couples by their median |value| over mean income, with at least 50 couples per group.
- **The model's own iid component.** The same estimator on v2's noise-free windows, as context only; it sets nothing.

**What σ holds:** anything iid in levels, which means reporting error, imputation, and true short-lived movements. It is an upper bound on reporting error.

**Tests** (`tests/test_psid_iid_error.py`, 13):
- noise added by `add_obs_noise` is recovered within 0.02 under a random walk with household drift;
- no noise reads as none, and a common year effect is not read as noise;
- zeros and sign changes do not bias it, and the bootstrap interval covers the truth;
- **the range brackets the truth:** 0.149–0.149 around 0.15 for a random walk with drift, and 0.126–0.224 around 0.15 for a mean-reverting true process, where `rw+drift` alone reads 0.225;
- with gross errors (10% of records at sd 0.6), the IQR reads near the typical record's error and the winsorised variance near the overall sd;
- the statistics of §57.1.

**PSID couples (409)**, σ per wave, 90% intervals:

| | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| household-waves non-zero | 0.998 | 1.000 | 0.866 | 0.859 |
| IQR, signature | 0.075 (0.035–0.099) | 0.154 (0.135–0.175) | 0.597 (0.462–0.691) | 0.405 (0.310–0.463) |
| IQR, rw+drift | 0.078 (0.062–0.114) | 0.161 (0.145–0.179) | 0.685 (0.628–0.794) | 0.431 (0.395–0.513) |
| IQR, rw+drift+ar (best φ) | 0.069 (0–0.090; 0.95) | 0.143 (0–0.167; 0.75) | 0.189 (0–0.615; 0.30) | 0.393 (0–0.451; 0.90) |
| winsorised, rw+drift | 0.187 (0.175–0.212) | 0.194 (0.186–0.215) | 0.899 (0.836–0.967) | 0.728 (0.665–0.787) |
| winsorised, rw+drift+ar | 0.182 | 0.194 | 0.000 | 0.641 |
| unimputed, IQR, rw+drift | no codes | rw 0.181 (only 3 gaps have ≥ 100 changes) | 0.709 | 0.402 |
| **range, PSID only** | **0.069–0.187** | **0.143–0.194** | **0.189–0.899** | **0.393–0.728** |
| training now (§56.1) | 0 | 0–0.15 | 0–0.10 | 0.175–0.47 |
| model v2's own iid component, IQR, rw+drift / rw+drift+ar (context) | 0.244 / 0.126 | 0 / 0 | 0.322 / 0.197 | 0 / 0 |

`rw` and `rw+drift` agree to within 0.002 everywhere, so no household drift is detected.

**The range** (`sigma_range_log` in the output, in `noise_calibration.py`'s format) spans what PSID alone allows:
- **low:** `rw+drift+ar` on the IQR, which gives true dynamics the most room and counts only a typical record's error;
- **high:** `rw+drift` winsorised, which counts every reversal and every gross error.

**By size** (`rw+drift`, IQR / winsorised, couples in brackets):

| median \|value\| / mean income | < 0.1 | 0.1–0.5 | 0.5–1 | 1–2 | ≥ 2 |
|---|---|---|---|---|---|
| income | | | 0.094 / 0.194 (223) | 0.081 / 0.202 (186) | |
| consumption | | (30) | 0.154 / 0.193 (321) | 0.192 / 0.221 (57) | |
| liquid | 0.807 / 0.983 (297) | 0.586 / 0.693 (100) | (11) | (0) | (1) |
| illiquid | (64: too few changes inside runs) | 0.648 / 1.011 (64) | 0.551 / 0.768 (68) | 0.360 / 0.636 (112) | 0.344 / 0.501 (101) |

Figure 70: V_k against k for each feature, with the fits. The intercept at k = 0 is 2σ².

**Reading, feature by feature:**
- **Illiquid: 0.39–0.73, above the current 0.175–0.47.**
  - The specifications agree (0.39–0.43 on the IQR).
  - Imputation is a small part of it: unimputed 0.402, 13% of σ². §49.2's larger share was for the asinh-scale signature.
  - The error falls with size: 0.65 for holdings of 0.1–0.5 × income, 0.34 at ≥ 2 × income. One multiplicative σ overstates large holdings' error and understates small ones'.
  - *Corrected 2026-10-30 (§57.4):* "above the current range" holds only with gross errors counted. log|value| weighs small holdings' large relative errors in full, though the network barely sees them. On the network's own scale, illiquid's typical error is 0.32–0.33, inside the current range.
- **Liquid: not identified, 0.19–0.90.**
  - PSID's V_k flattens after two gaps (figure 70). A true component that mostly vanishes within a wave (φ 0.3) fits as well as noise does.
  - It rests on small balances: 297 of 409 couples have a median |liquid| below 0.1 × mean income, where σ reads 0.81.
  - Nothing is measured above half a year's income (12 couples).
- **Consumption: 0.14–0.19; zero is no longer in the range.** §43.9 kept zero on purpose: low ρ alone reproduces PSID's consumption signature, so "no noise, low ρ" stayed open. PSID alone cannot separate true transitory consumption movement from reporting error, and this range counts all of it as error.
- **Income: 0.07–0.19, against 0 now.**
  - The IQR end fits Bound et al.'s "fairly accurate" (§49.2). The winsorised end is the heavy tail (kurtosis 36, §43.7).
  - The model's own income already has an iid component of 0.24 (0.13 under `rw+drift+ar`), more than PSID's.

**What giving up the model costs.** For income, liquid and (at ρ < 1) consumption, PSID's iid component includes true transitory movement that the model already simulates. As noise on top, it is counted twice. Illiquid has no iid component in the model, so nothing there is counted twice.

### 57.3 Reading

- **The main reason the signatures differ:**
  - PSID's illiquid wealth jitters around its trend: consecutive changes correlate at −0.39, and 35% of held changes fall by more than a tenth of income;
  - the model's moves in runs: +0.61, and 9% fall;
  - the movement is mostly home equity; the reversal is spread across components.
- **PSID's own iid error** is larger than the training's current range for illiquid (0.39–0.73), not identified for liquid (0.19–0.90), and above zero for consumption (0.14–0.19) and income (0.07–0.19).
  *Corrected 2026-10-30:* these ranges are on log|value|. On the network's own scale (§57.4), illiquid is 0.32–0.33 for typical errors and 0.49–0.59 with gross errors; liquid is 0.35–0.44 and 0–0.63.
- **Not applied.** Training keeps §56.1's range until the user decides. Retraining v2's five members with the PSID-only range needs no new data and takes about 2.2 GPU-hours; PSID, the held-out check and SBC take minutes more. Expect wider posteriors: consumption noise was the largest single cost to width (§53).
- **PSID's error falls with size** for illiquid wealth. A σ that depends on a value's size relative to income would be a change of the noise model, not of its range. It is not built.

**Reproduce.**

    PYTHONPATH=.:src .venv/bin/python scripts/illiquid_reversals.py     # 57.1 -> outputs/illiquid_reversals/
    PYTHONPATH=.:src .venv/bin/python scripts/psid_iid_error.py         # 57.2 -> outputs/psid_iid_error/, figure 70
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_psid_iid_error.py

### 57.4 The range on the network's own scale

**Questions (user, 2026-10-30).** "why did it get increased even we ignored the several effects? just because we have to cover all noises?" Then: "let's re estimate the range on the network's scale. show me the range whether include the gross errors or not".

**Why §57.2's range was higher than §43.9's.** Not because more kinds of noise are covered. Three choices raised it:
- **The scale.** log|value| weighs every holding's relative error alike. The network sees wealth as asinh(value / mean income), on which a small holding's error nearly vanishes. PSID's relative error is largest for small holdings (§57.2, by size).
- **The upper end counts gross errors** (the winsorised variance). §43.9's upper end was a typical cell's need on the IQR.
- **The lower ends no longer subtract the model** (income, consumption, liquid). This is the intended effect of the user's decision.

**Method** (`psid_iid_error.py`, added to §57.2's):
- **The fits on the network's scale.** The same V_k fits, inside runs, on the network's own input scale (`network_scale`, as `noise_calibration.input_scale`): log of income and consumption over the household's mean income, and asinh of wealth over it. Their intercept is 2τ², with τ the iid sd as the network sees it.
- **Converting τ to the training's σ.** At PSID's own values, `noise_curve` records the variance the training's noise alone has on the network's scale, for each σ (common random numbers, averaged over the gaps). `to_sigma` reads the σ whose noise has 2τ² there.
  - For income and consumption the network's scale is a log scale, so σ = τ.
  - For wealth, small holdings carry little of the noise, so σ > τ.
- **Why the noise alone.** It is not added to PSID's values: PSID's changes are peaked (many households report the same amount twice), so added noise widens their IQR faster than 2σ². An earlier pass that added it turned income's τ of 0.078 into σ 0.057, an effect of PSID's shape, not of the scale.
- **Two ranges,** each [`rw+drift+ar`, `rw+drift`]:
  - *typical errors:* the IQR-based variance, a typical record's error;
  - *with gross errors:* the winsorised variance.
- **Tests** (17 in all): `to_sigma` reads the curve, and a single multiplicative σ is recovered for holdings spread over two orders of magnitude. Income and consumption read the same on both scales. With error 0.6 on holdings below half of income and 0.2 above, the winsorised network-scale σ reads closer to 0.2 than log|value| does.

**PSID couples (409)**, σ in the training's units (90% intervals; τ, the network-scale sd, in brackets):

| | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| typical, rw+drift+ar | 0.070 (0–0.091) [τ 0.069] | 0.145 (0–0.169) [0.143] | 0.347 (0–0.533) [0.031] | 0.323 (0–0.406) [0.213] |
| typical, rw+drift | 0.079 (0.063–0.116) [0.078] | 0.163 (0.147–0.182) [0.161] | 0.437 (0.363–0.589) [0.039] | 0.334 (0.295–0.437) [0.220] |
| **range, typical errors** | **0.070–0.079** | **0.145–0.163** | **0.347–0.437** | **0.323–0.334** |
| with gross errors, rw+drift+ar | 0.189 (0.101–0.212) [0.182] | 0.201 (0.062–0.218) [0.194] | 0 (0–0.747) [0] | 0.487 (0.256–0.554) [0.349] |
| with gross errors, rw+drift | 0.194 (0.181–0.220) [0.187] | 0.201 (0.193–0.223) [0.194] | 0.631 (0.494–0.788) [0.140] | 0.591 (0.531–0.650) [0.421] |
| **range, with gross errors** | **0.189–0.194** | **0.201** | **0–0.631** | **0.487–0.591** |
| unimputed, rw+drift, typical / with gross errors | no codes | signature 0.144 / 0.218 | 0.452 / 0.502 | 0.313 / 0.517 |
| on log\|value\| (§57.2) | 0.069–0.187 | 0.143–0.194 | 0.189–0.899 | 0.393–0.728 |
| training now (§56.1) | 0 | 0–0.15 | 0–0.10 | 0.175–0.47 |

**By size** (network scale, `rw+drift` σ, typical / with gross errors; each group converted at its own values):

| median \|value\| / mean income | < 0.1 | 0.1–0.5 | 0.5–1 | 1–2 | ≥ 2 |
|---|---|---|---|---|---|
| income | | | 0.096 / 0.200 | 0.085 / 0.216 | |
| consumption | | | 0.157 / 0.200 | 0.204 / 0.239 | |
| liquid | 0.628 / 0.626 | 0.487 / 0.633 | | | |
| illiquid | | 0.522 / 0.995 | 0.526 / 0.746 | 0.430 / 0.564 | 0.381 / 0.516 |

Figure 71:
- top: V_k on the network's scale, with the fits;
- bottom: the noise's network-scale variance against σ, and the σ each fit reads off.

**Reading:**
- **Income and consumption are unchanged from §57.2,** since their network scale is a log scale.
  - Typical errors: income 0.07–0.08 and consumption 0.15–0.16.
  - With gross errors: about 0.19 and 0.20.
- **Illiquid: typical errors 0.32–0.33,** inside the current 0.175–0.47. With gross errors it is 0.49–0.59, above it. On log|value| it read 0.39–0.43 (typical) because small holdings weighed in full.
- **Liquid: typical errors 0.35–0.44,** above the current 0–0.10.
  - PSID's liquid balances are tiny (297 of 409 couples have a median below 0.1 × mean income). On the network's scale their iid sd is only 0.03–0.04, but it takes multiplicative noise of 0.35–0.44 to produce that much on such small balances.
  - Training would apply that σ to the model's own balances, which are larger: the median couple's median |liquid| is 0.20 × mean income in v2's couples' region, against PSID's 0.054. 22% of the model's couples hold at least 0.5 × income, against PSID's 3%.
  - So the simulated windows would carry more noise, as the network sees it, than PSID's do. Illiquid holdings are closer: medians 1.59 against 1.08 × mean income.
  - With gross errors the low end is 0 and not identified (§57.2).
- **The IQR does not add up across holdings of different sizes.**
  - The pooled typical σ for illiquid (0.33) and liquid (0.44) is below every size group's own (illiquid 0.38–0.53, liquid 0.49–0.63).
  - The winsorised pooled σ lies within its groups' range, weighted toward large holdings.
  - So the typical range for wealth is a low reading.
- **The error still falls with size** on the network's scale (illiquid 0.52 → 0.38, typical). One σ for every household cannot reproduce that.

*Correction to the chat answer that prompted this:* before the conversion, illiquid's and liquid's network-scale error was stated as 0.18–0.22 and 0.04–0.05 and compared with the training's σ. Those were τ, not σ, and are not comparable with the training's σ.

**Reproduce:** as §57.2. `psid_iid_error.py` also writes `sigma_range_network` (typical, with gross errors), the holding sizes of PSID and the model, and figure 71.

v2 retrained with both ranges: §58.

## 58. v2 retrained with PSID's own error ranges: every arm calibrated; PSID couples' medians move by at most half a posterior sd; too little training noise is what fails

**Question (user, 2026-10-30).** "retrain with the typical errors range and with gross errors range. compare the current result, typical err, and gross err version."

**Run.** `scripts/run_v2_noise_arms.sh`, launched 16:09 UTC on 2026-10-30, `DONE` at 19:36 UTC. Every stage returned rc = 0. Everything is v2's (§55–56): data, logit β and R_gamma, seeds 0–4, the evaluation. Only the training noise differs (σ ranges, `sigma_range_network` of §57.4):

| | income | consumption | liquid | illiquid |
|---|---|---|---|---|
| v2 (§56.1) | 0 | 0–0.15 | 0–0.10 | 0.175–0.47 |
| typical | 0.070–0.079 | 0.145–0.163 | 0.347–0.437 | 0.323–0.334 |
| gross | 0.189–0.194 | 0.201 | 0–0.631 | 0.487–0.591 |

- Ten members, two at a time, 3.2 h; typical 36–40 epochs, gross 35–37 (v2 47–51). PSID, held-out, SBC and figures, 15 min.
- The seed baseline (§58.3) and the cross-noise check (§58.2) were added after the run, by hand. The script now runs both, with the same commands.

### 58.1 Gates, each arm on its own noise

**Held-out** (§56.2's 1,536 draws, ESS 758), v2 / typical / gross:

| | 90% coverage | corr | MAE / prior sd | contraction |
|---|---|---|---|---|
| β | 0.910 / 0.908 / 0.894 | 0.648 / 0.574 / 0.549 | 0.625 / 0.678 / 0.691 | 0.401 / 0.308 / 0.290 |
| δ | 0.904 / 0.897 / 0.906 | 0.754 / 0.702 / 0.692 | 0.511 / 0.567 / 0.577 | 0.541 / 0.482 / 0.461 |
| ρ | 0.899 / 0.898 / 0.894 | 0.780 / 0.732 / 0.716 | 0.499 / 0.545 / 0.559 | 0.614 / 0.556 / 0.545 |
| R_gamma | 0.919 / 0.909 / 0.911 | 0.716 / 0.674 / 0.660 | 0.515 / 0.559 / 0.571 | 0.530 / 0.476 / 0.448 |
| weighted log q | 4.100 / 3.159 / 2.930 | | | |

- **Coverage passes in every arm** (0.894–0.919). Single members cover 0.877–0.912.
- **Recovery falls as the noise grows.** Each arm is scored on windows carrying its own noise, so this table does not rank the networks; §58.2 does. β loses most: contraction 0.40 → 0.31 → 0.29.
- **By posterior-mean R_gamma,** the bin [1.021, 1.025) covers 0.963 (n = 80) and 0.968 (n = 79). v2's 0.740 at the seam (§56.2) does not recur.
- **By posterior-mean ρ,** the bin [0.75, 1.0) covers 0.799 (n = 35) and 0.739 (n = 26); v2's covers 0.909 (n = 34). SBC's larger bin [0.5, 1.0) covers 0.899 and 0.917 (about 130 draws of 16 households each), so this is a small-bin effect.

**SBC** (v2's SBC set; figures 74 and 77), v2 / typical / gross:

| | 90% coverage | KS p, one household per draw |
|---|---|---|
| β | 0.904 / 0.905 / 0.904 | 0.699 / 0.235 / 0.959 |
| δ | 0.898 / 0.890 / 0.896 | 0.732 / 0.752 / 0.877 |
| ρ | 0.899 / 0.903 / 0.900 | 0.907 / 0.922 / 0.431 |
| R_gamma | 0.895 / 0.896 / 0.899 | 0.024 / 0.099 / 0.121 |

- **By posterior-mean region** (bins of 30 draws or more): typical 0.887–0.970, the highest being R_gamma's lowest bin (67 draws); gross 0.892–0.950.
- **Every rank ECDF stays inside the KS band.**

**The liquidation penalty.** The noisier networks are less sensitive to a misspecified penalty. Median shifts are at most 0.033 prior sd in every arm.

| | v2 | typical | gross |
|---|---|---|---|
| ×0.5: β shift p10 / prior sd | −0.53 | −0.41 | −0.37 |
| ×0.5: R_gamma shift p90 | +0.84 | +0.77 | +0.78 |
| ×0.5: R_gamma 90% coverage | 0.832 | 0.883 | 0.893 |
| ×1.5: R_gamma shift p10 | −0.49 | −0.45 | −0.45 |
| ×1.5: R_gamma 90% coverage | 0.803 | 0.843 | 0.846 |

**All gates pass.**

### 58.2 Every network on every arm's noise

`cross_noise_heldout.py` scores each ensemble on held-out windows carrying each arm's noise. The draws, households and noise draws (z and the per-household u) are the same in every cell. Only the range differs: σ = lo + (hi − lo)·u. Each column is one candidate truth for PSID's error. The diagonal reproduces §58.1 exactly.

**90% coverage**, β / δ / ρ / R_gamma:

| network ↓, windows' noise → | v2's | typical | gross |
|---|---|---|---|
| v2 | 0.910 0.904 0.899 0.919 | 0.874 0.858 0.873 0.836 | 0.864 0.847 0.852 0.850 |
| typical | 0.907 0.908 0.899 0.932 | 0.908 0.897 0.898 0.909 | 0.900 0.882 0.878 0.905 |
| gross | 0.908 0.919 0.900 0.930 | 0.902 0.916 0.901 0.910 | 0.894 0.906 0.894 0.911 |

**Weighted log q** (the same windows down a column, so a proper score) **and β's contraction:**

| network ↓, windows' noise → | v2's | typical | gross |
|---|---|---|---|
| v2 | 4.100 · 0.401 | 2.418 · 0.345 | 2.007 · 0.345 |
| typical | 3.434 · 0.313 | 3.159 · 0.308 | 2.805 · 0.308 |
| gross | 3.327 · 0.299 | 3.044 · 0.287 | 2.930 · 0.290 |

- **A network trained with too little noise is overconfident.**
  - On typical windows, v2 covers 0.836–0.874. R_gamma is worst: 11.3% of truths lie above its 95th percentile, so its posterior sits too low. δ's sits too high (9.4% of truths below its 5th percentile).
  - On gross windows, v2 covers 0.847–0.864.
  - Its contraction stays the highest in every column (β 0.345 against 0.308): it is narrower than the data allow.
- **A network trained with too much noise stays calibrated, slightly conservative.**
  - On typical windows, the gross network covers 0.901–0.916; on v2's, 0.900–0.930.
  - Between the two new arms the mismatch is mild either way. Typical on gross windows covers 0.878–0.905, with ρ and δ slightly under.
- **The matching network has the best log q in every column.** The losses from a mismatch are about symmetric in log q: v2's network on typical windows loses 0.74 nats, and the typical network on v2's windows 0.67. Gross on typical loses 0.115, and typical on gross 0.125. The asymmetry is in calibration: too much noise errs wide, too little errs narrow.

### 58.3 PSID

**Couples (409),** uncorrected arm, v2 / typical / gross:

| | median of means | median posterior sd | Laibson's value inside the 90% interval |
|---|---|---|---|
| β | 0.572 / 0.560 / 0.596 | 0.164 / 0.164 / 0.172 | 93% / 95% / 97% |
| δ | 0.9837 / 0.9826 / 0.9779 | 0.0121 / 0.0125 / 0.0164 | 74% / 70% / 74% |
| ρ | 2.547 / 2.591 / 2.556 | 0.896 / 0.941 / 0.965 | 95% / 97% / 98% |
| R_gamma | 1.0584 / 1.0571 / 1.0596 | 0.0095 / 0.0099 / 0.0105 | 66% / 79% / 83% |

- **Corrected arm:** medians β 0.575 / 0.563 / 0.596, δ 0.9757 / 0.9748 / 0.9700, ρ 2.510 / 2.542 / 2.511 and R_gamma 1.0593 / 1.0581 / 1.0600.
- **All 889:**
  - medians β 0.663 / 0.654 / 0.680, δ 0.9834 / 0.9824 / 0.9777, ρ 2.462 / 2.527 / 2.512 and R_gamma 1.0560 / 1.0553 / 1.0583;
  - ρ's median posterior sd 0.927 / 0.982 / 1.005;
  - Laibson's values inside the 90% interval: β 87% / 89% / 88%, δ 78% / 76% / 79%, ρ 96% / 97% / 98%, R_gamma 78% / 86% / 89%.
- **In every arm,** the median posterior mass inside the box is at least 0.998, the median ESS / kept is 0.73–0.76, and no household is unrepresentable.

**Paired, household by household, against v2** (`compare_noise_arms.py`), couples:

| | median shift | median \|shift\| / v2's posterior sd | median ratio of posterior sds | correlation of means |
|---|---|---|---|---|
| typical, β | −0.003 | 0.22 | 1.00 | 0.90 |
| δ | −0.0013 | 0.29 | 1.05 | 0.94 |
| ρ | +0.025 | 0.22 | 1.06 | 0.90 |
| R_gamma | −0.0007 | 0.28 | 1.03 | 0.89 |
| gross, β | +0.026 | 0.29 | 1.05 | 0.85 |
| δ | −0.0042 | 0.45 | 1.27 | 0.90 |
| ρ | +0.023 | 0.26 | 1.08 | 0.84 |
| R_gamma | +0.0008 | 0.35 | 1.08 | 0.84 |

- **All 889:** typical, correlation 0.89–0.95 and \|shift\| 0.20–0.23 sd; gross, 0.83–0.90 and 0.28–0.40 sd. The sd ratios are 1.01–1.05 and 1.03–1.18.
- **The seed baseline.** Two disjoint member pairs of one arm (s0 + s1 against s2 + s3, couples) agree as follows:

  | | v2 | typical | gross |
  |---|---|---|---|
  | correlation of means, β δ ρ R_gamma | 0.92 0.94 0.91 0.93 | 0.94 0.96 0.93 0.96 | 0.96 0.97 0.94 0.96 |
  | median \|shift\| / sd | 0.21 0.24 0.23 0.31 | 0.16 0.19 0.17 0.19 | 0.11 0.16 0.13 0.17 |

  Five-member ensembles agree more closely than these two-member ones, so the true baseline is tighter still.
  - The typical arm re-ranks couples a little more than a change of seeds (β, ρ and R_gamma correlations 0.89–0.90, against at least 0.91–0.93).
  - The gross arm re-ranks them more (0.84–0.90).
  - The noisier networks are themselves more stable across seeds.
- **Fewer households sit near a floor:**

  | share of households | couples: v2 / typical / gross | all 889: v2 / typical / gross |
  |---|---|---|
  | ρ's lower 5% < 0.55 | 0.005 / 0.012 / 0.015 | 0.031 / 0.027 / 0.029 |
  | R_gamma's lower 5% within 0.0025 of 1.021 | 0.117 / 0.083 / 0.066 | 0.163 / 0.135 / 0.110 |
  | either | 0.120 / 0.095 / 0.081 | 0.187 / 0.161 / 0.139 |

- **Figures:**
  - 72 and 75, a held-out simulated household per arm (68/95% contours; each figure picks its own household);
  - 73 and 76, the typical couple (#295) per arm;
  - 78, couples' posterior means in the three arms. The three 68% regions overlap almost entirely. The gross arm's stops higher in R_gamma (about 1.045, against v2's 1.04), and its 95% region stops near 1.025–1.03 where v2's reaches the floor.

### 58.4 Reading

- **The noise does not change PSID couples' answers.**
  - The medians move by at most β 0.024, δ 0.006, ρ 0.04 and R_gamma 0.0013: 0.15, 0.48, 0.05 and 0.14 of v2's median posterior sd. δ's largest move is the gross arm's (0.9779 against 0.9837); the typical arm's are 0.14 sd or less.
  - Posterior sds widen by up to 6% (typical) and 8% (gross); δ's widens 27% in gross.
  - Laibson et al.'s β, δ and ρ stay inside most couples' 90% intervals in every arm. R_gamma = 1.05 rises from 66% to 79% and 83%.
- **v2's training noise is below PSID's measured error, and that matters for calibration more than for the estimates.**
  - If PSID's error is at least §57.4's typical range, v2 covers simulated households only 0.84–0.87, with R_gamma the worst; v2 trained on no income noise, against PSID's measured 0.07.
  - v2's PSID intervals are therefore probably somewhat too narrow, R_gamma's most.
- **Too much training noise is the safe error (§58.2).**
  - The gross arm is calibrated under all three candidate truths (0.894–0.930).
  - When the truth is the typical range, that costs it 0.115 nats and 0.02 of β's contraction.
- **Caveats on both new arms:**
  - **For wealth, the typical range is a low reading** (the IQR does not add up across holding sizes, §57.4), so the truth lies above it.
  - **For liquid, both arms over-noise the model's windows.** The σ is applied to the model's larger balances, which overstates the noise as the network sees it (§57.4). That errs conservative.
  - **For income and consumption,** part of PSID's measured error is transitory movement the model already simulates (§57.4). That also errs conservative.
  - **Neither arm models gross errors as they are,** a few records with large errors. Both spread one Gaussian σ over every record. Windows with a mixture of typical and gross errors were not tested.
- **Recommendation: the gross arm as the reference.**
  - It is calibrated whichever candidate is true.
  - It is the most robust to the liquidation penalty.
  - Its estimates differ from v2's by a median 0.26–0.35 posterior sd, household by household (δ 0.45). Its population medians move by 0.15 sd or less, except δ's (0.48 sd lower).
  - The typical arm is the alternative if the tighter, central reading of PSID's error is preferred. It is nearly calibrated under gross noise (0.878–0.905).
  - The user decides. §1 stays v2 until then.

**Reproduce.**

    nohup setsid ./scripts/run_v2_noise_arms.sh >> logs/v2_noise_arms.log 2>&1 &   # the run; ranges from §57.4
    # its last stages, by hand (outputs/v2_noise_arms/):
    PYTHONPATH=. .venv/bin/python scripts/optionA.py psid --run_dirs outputs/optionA2v2/s0 outputs/optionA2v2/s1 \
        --x data/processed/psid_x_comphs_couples.pt --out outputs/v2_noise_arms/seed_pairs/v2_s01   # and s2 s3, each arm
    PYTHONPATH=. .venv/bin/python scripts/compare_noise_arms.py --arm v2 ... --seed_pair v2 ... \
        --out outputs/v2_noise_arms/comparison.json                                               # 58.1, 58.3
    PYTHONPATH=. .venv/bin/python scripts/cross_noise_heldout.py --arm v2 outputs/optionA2v2 \
        --arm typical outputs/optionA2v2_noise_typical --arm gross outputs/optionA2v2_noise_gross \
        --shards data/processed/couples_v2_dataset_shards data/processed/couples_v2_strip_dataset_shards \
        --out outputs/v2_noise_arms/cross_noise_heldout.json                                      # 58.2

## 59. PSID's reversals leave no trace in the rest of the budget; real ones do, in v2's households

**Questions (user, 2026-10-31).** "how can we make sure that the PSID's variance is error not the real variance and simulation cannot follow it?" Then: "let's run it."

On one series, a reporting error and a real one-wave movement look the same (§57.2: σ is an upper bound on reporting error). They differ in what else moves. A real spending spike is paid for: by income, or by wealth that is lower at the next interview. A real windfall is spent or saved. A misreported amount moves nothing else.

### 59.1 Method

`psid_budget_reversals.py`, in units of the household's mean income. Flows (income y, consumption c, saving S = y − c) refer to the calendar year before the interview; the stock W is measured at the interview.
- Each series is persistent + T + e, with T real and iid across waves and e reporting error. The errors are iid, independent across variables and independent of everything real.
- **The cross-covariances of k-wave changes, C_k(c, y), C_k(y, W), C_k(S, W) and C_k(c, W), carry no reporting error.** Independent errors add nothing to them. Their intercept in k is the shared reversing part; persistent dynamics add terms in k and k².
- **Intercepts:** least squares on 1, k and k², weighted by the number of changes. Each calendar pair is centred on its median; covariances are winsorised at 1/99.
- **The absolute split.** If real transitory saving stayed in W, the intercepts would give the real variance, Var T_c = a(c,y)/2 − a(c,W) and Var T_y = a(y,W) + a(c,y)/2. The real share is that variance over the reversing variance a(x,x)/2.
- **Stores of wealth (PSID).** Cash and card balances come from the family file, the rest from `psid_illiquid_decomposition.components`:
  - *net cash:* checking and savings, minus the card balance;
  - *financial net worth:* net cash, pensions, IRAs, stocks, other assets, minus unsecured debt;
  - *net worth:* all of it.

  The tensor's liquid column (gross definition) drops cash when there is card debt, so it is not used.
- **v2's households,** couples' region, 88,880 noise-free windows from every fourth shard. Every movement in them is real. Their liquid wealth (cash net of card debt) is the analog of net cash.
- **Variants:**
  - consumption without owners' rental value (rebuilt from the family file; it matches the tensor exactly except for 43 fallback cells);
  - imputed consumption waves dropped;
  - a linear fit in k;
  - v2 with noise 0.15 added to income and consumption.

  200 bootstrap resamples of households (20 for v2).
- **Tests** (`tests/test_psid_budget_reversals.py`, 7). Synthetic households live year by year, observed as PSID is: one year's flows per wave, wealth at the interview.
  - Pure error reads a real share of 0.00, and pure real 0.99–1.01.
  - A 50/50 mixture reads 0.50 for consumption, and 0.34 for income against a truth of 0.36.
  - Capital gains and valuation errors in W add noise, not bias.
  - A wandering consumption level reads 0.02.
  - The documented failure: a windfall saved and then spent before the next measured year reads 2.0.

### 59.2 The absolute split fails on v2's households

| real share (truth 1 in v2) | income | consumption | saving |
|---|---|---|---|
| v2, W = net worth | 0.77 | 8.3 | 1.30 |
| v2, W = liquid | 0.29 | 4.0 | 0.27 |

- **Every movement in v2 is real, yet the split does not read 1.** Buffer-stock households break its assumption that saved money stays put: they run a windfall down within a few years, and their consumption follows their wealth. Both put constants into the cross-covariances.
- **PSID's absolute shares are therefore not interpretable.**
  - With net worth and financial net worth, their 90% intervals are 0.7 to 5 wide, because house and portfolio revaluations swamp the change in wealth.
  - Consumption reads below zero (all 889, net worth: −1.15, −1.91 to −0.32), which the assumptions forbid.
  - Removing owners' rental value only weakens that negative reading (−0.69, −1.45 to +0.08).
- **What does hold: error added on top is read as error.** Noise of 0.15 added to v2's income and consumption raises their measured error variance by 0.023 and 0.024 (σ² = 0.0225 times the level's mean square). The real variances stay put: income 0.049 → 0.049, consumption 0.031 → 0.031.

### 59.3 The cross intercepts: real reversals move the budget, PSID's do not

**W = net cash** (PSID) or liquid (v2), in units of mean income², with 90% intervals:

| | a(c, y): consumption and income reversing together | a(y, cash): income reversals in cash | a(S, cash): saving reversals in cash | a(c, cash) |
|---|---|---|---|---|
| v2, every reversal real | **+0.0220** (+0.0216 to +0.0226) | **+0.0080** (+0.0071 to +0.0088) | **+0.0120** (+0.0112 to +0.0128) | −0.0039 (−0.0043 to −0.0036) |
| v2, noise 0.15 added | +0.0225 | +0.0080 | +0.0116 | −0.0036 |
| PSID couples | +0.0024 (−0.0062 to +0.0100) | −0.0021 (−0.0099 to +0.0047) | −0.0046 (−0.0167 to +0.0026) | +0.0015 (−0.0038 to +0.0088) |
| PSID all 889 | +0.0129 (+0.0003 to +0.0271) | −0.0034 (−0.0115 to +0.0026) | −0.0088 (−0.0173 to −0.0014) | +0.0042 (−0.0016 to +0.0102) |

- **Added noise leaves v2's intercepts unchanged,** as the method requires.
- **Saving reversals leave nothing in cash in PSID.** Both samples exclude v2's +0.012. No extrapolation is needed: at the shortest gap, C_1(S, cash) is +0.0018 and −0.0012, against v2's +0.0194.
- **Income reversals leave nothing in cash** either; both samples exclude v2's +0.008.
- **Consumption does not reverse with income.**
  - The correlation of the two reversing parts is 0.04 for couples and 0.09 for all 889, against v2's 0.71.
  - Couples' a(c, y) excludes v2's value.
  - All 889's +0.013 comes from imputed consumption: with imputed waves dropped it is −0.003 (−0.020 to +0.019). PSID imputes missing expenditure items, so those values share income's errors. Couples, unimputed: +0.007 (−0.006 to +0.015).
- **Scale.** Couples' total reversing income variance (0.027) is less than half of v2's real transitory variance (0.065). Scaled down to it, v2's intercepts would be a(c, y) 0.009 and a(S, cash) 0.005. Couples' a(c, y) interval just includes 0.009 (it reaches 0.010); their a(S, cash) interval excludes 0.005 (it reaches 0.003).

Figure 79: C_k of consumption with income and of saving with cash, PSID against v2; and the 68/95% bootstrap contours of the two intercepts. v2's sits at (+0.022, +0.012); PSID couples' at (+0.002, −0.005) and all 889's at (+0.013, −0.009).

### 59.4 Reading

- **PSID's reversals behave like reporting error, not like the model's real movements.** v2's real reversals tie consumption to income and leave saving in cash. PSID's leave nothing in cash in either sample, and their tie to consumption is absent once imputed values are dropped. Independent reporting errors cannot hide such ties. For couples, the consumption–income tie is not distinguishable from a scaled-down version of v2's.
- **What the test cannot exclude:** real one-wave movements that are unrelated to income and financed outside cash and cards.
  - Examples: home-equity borrowing, retirement withdrawals, family help, or durables that stay an asset.
  - The broad wealth stores are too noisy to test these.
  - Errors shared across questions would create cross-covariance, not hide it.
- **The absolute real/error split is not identified this way** (§59.2).
- **For the training noise:**
  - **Consumption:** PSID's reversals are not the income-tied kind that low ρ produces in the model. Treating them as noise is supported, which agrees with §53: without consumption noise, couples fall to the ρ floor.
  - **Income:** PSID's reversals leave no trace in consumption or cash, so income noise is supported too. This revises the chat suggestion, made before the test, to return income noise to 0; that suggestion rested on variances alone.
  - **Illiquid:** nothing changes; the model has no reversals there (§57.1).
  - **Typical against gross:** this test does not choose between them.
- **The income process.** v2's real transitory income variance (0.065) is more than twice PSID couples' whole reversing variance (0.027), and PSID's reversals look mostly like error. So the model gives couples far more transitory income risk than PSID shows. That bears on the parked plan for the couples' income process (§43.6 (c)).

**Reproduce.**

    PYTHONPATH=.:src .venv/bin/python scripts/psid_budget_reversals.py   # -> outputs/psid_budget_reversals/, figure 79
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_psid_budget_reversals.py

## 60. Household resolution: one couple's β or ρ interval is wider than the spread across couples; couples still differ, in β at least; §1's heterogeneity test was invalid

**Questions (user, 2026-10-31).** "does the gross version has the value that can distinguish households with 3 parameters? does this model have enough resolution that we can say it predicts the parameters?" Then: "yes record it as RESULTS 60 and correct §1."

Two questions, kept apart:
1. Can one household be placed against another?
2. Do households differ by more than estimation noise alone would make them?

A calibrated posterior can fail the first and pass the second: a posterior equal to the prior is calibrated and tells nothing.

### 60.1 Method

`household_resolution.py` works on saved outputs only, with no new inference. It uses two inputs per arm:
- **The SBC set** (§55; scored per arm in §58.1): 1,024 draws, uniform on the box, with 16 households each. A draw's households share θ and card type; each has its own start age, seed-pool start, shocks and training noise.
- **The PSID posteriors,** uncorrected arm.

**Placing households:**
- one household's 90% interval over the 5–95% range of households' posterior means;
- the share of household pairs whose 90% intervals do not overlap;
- the share of pairs whose order has posterior probability ≥ 0.9 (normal approximation);
- the households at the 10th and 90th percentile of the posterior means.

On SBC households the same scores are taken against the truth.

**Null 1, households sharing θ.**
- The spread of posterior means among a draw's 16 households is the spread that estimation noise alone produces.
- Draws are weighted toward PSID. Each draw gets the density of PSID's posterior means (a Gaussian KDE in standardised β, log(1 − δ), ρ, R_gamma) at its average posterior mean. That leaves 470–640 effective draws.
- **Card types.** PSID households differ in card access, which the null holds fixed. Card shifts a draw's average posterior mean by 0.004–0.015 in β and 0.015–0.044 in ρ (a quadratic in the truth plus card terms). A 50/50 mix, the largest it can add, changes the null's sd by under 0.001.

**Null 2, households sharing one parameter.**
- A household's estimate of one parameter also moves with the other three. Null 2 shares parameter k and lets the other three vary as independent draws over the box do.
- **Estimation.** Draws are sorted by k's truth and taken two by two; the two share k to within 1/500 of its range. Half the squared difference of their average posterior means, less those averages' own noise, is the variance the other three add.
- **No model of the map from θ to the posterior mean is assumed.** A cubic in the truth left 4–9 times the averages' noise variance unexplained, and understated this variance by half or more.
- **Null 2 is conservative** to the extent couples vary less in the other three than the whole box does. Their posterior means suggest they do in δ and ρ: under gross, sd 0.023 and 0.62, against 0.029 and 0.95 for SBC households over the box.

**Reading the nulls.**
- PSID's spread beyond null 1 means households differ. Beyond null 2, it means they differ in k itself.
- The real share of PSID's spread lies between the two readings.
- The bootstrap (1,000 replicates) resamples PSID households, SBC draws and neighbour pairs.

**Tests** (`tests/test_household_resolution.py`, 6), on synthetic SBC-like sets. Posterior means are shrunk functions of θ plus noise:
- the neighbour-pair estimate recovers what ρ adds to β's mean (within 20%) and finds nothing for a parameter that depends on itself only;
- a card shift of 0.03 is recovered;
- in a conjugate normal population, Var(means) + E[posterior var] equals Var(truth), and the difference is negative;
- households sharing θ read a share within ±0.3 of 0;
- households differing in β only read real under both nulls; households differing in ρ only read real in β under null 1 and not under null 2.

### 60.2 One couple cannot be placed against another in β or ρ

| PSID couples | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| one couple's 90% interval ÷ 5–95% range of couples' means: gross | **1.54** | 0.66 | **1.63** | 1.04 |
| typical | 1.31 | 0.53 | 1.59 | 0.92 |
| v2 | 1.31 | 0.47 | 1.38 | 0.75 |
| pairs with 90% intervals apart: gross | 0.000 | 0.069 | 0.000 | 0.031 |
| v2 | 0.007 | 0.102 | 0.006 | 0.108 |
| pairs ordered at p ≥ 0.9: gross | 0.074 | 0.215 | 0.065 | 0.164 |
| v2 | 0.133 | 0.233 | 0.097 | 0.307 |
| simulated households sharing θ, falsely ordered: gross | 0.001 | 0.017 | 0.006 | 0.033 |
| 10th against 90th percentile couple, P(order): gross | 0.91 | 0.97 | 0.88 | 0.94 |

All 889 under gross: interval ratios 1.39, 0.72, 1.61 and 1.20, with 12%, 19%, 6% and 13% of pairs ordered.

**With the truth known** (SBC over the box):

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| corr(posterior mean, truth): gross | 0.55 | 0.68 | 0.74 | 0.68 |
| v2 | 0.64 | 0.74 | 0.79 | 0.72 |
| R²: gross | 0.31 | 0.46 | 0.55 | 0.46 |
| v2 | 0.42 | 0.55 | 0.62 | 0.52 |
| held-out contraction (§58.1): gross | 0.29 | 0.46 | 0.55 | 0.45 |
| corr, draws reweighted toward PSID: gross | 0.51 | 0.67 | 0.58 | 0.49 |
| pairs ordered at p ≥ 0.9, and right: gross | 0.07, 92% | 0.24, 96% | 0.29, 95% | 0.21, 95% |

- **For β and ρ, one couple's 90% interval is wider than the spread of all couples' means.**
  - No two couples have non-overlapping intervals.
  - 7% of pairs (gross) or 10–13% (v2) are ordered with probability 0.9.
  - Even the 10th and 90th percentile couples are ordered only at 0.91 and 0.88.
- **δ is the best resolved:** its interval is two-thirds of the couples' range, and 7–10% of pairs have intervals apart. R_gamma is in between.
- **The β and ρ estimates are confounded.**
  - Under gross, a β estimate correlates 0.55 with the true β and 0.53 with the true ρ; a ρ estimate correlates 0.38 with the true β. Under v2 the figures are 0.64, 0.43 and 0.34.
  - In the typical couple's posterior (figure 76's), β and ρ correlate −0.42, and β and log(1 − δ) +0.71. The data mostly fix a combination, how much the household saves, which both β and ρ raise; the parameters trade off along it.
- **Gross resolves least, by design:** it assumes the noisiest data. If PSID's errors are that large, v2's extra resolution is not real; networks trained with too little noise under-cover (§58.2).

### 60.3 Couples still differ by more than households sharing θ

| sd of posterior means, PSID couples | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| PSID couples, gross | 0.112 | 0.0232 | 0.620 | 0.0096 |
| null 1, sharing θ | 0.060 | 0.0152 | 0.412 | 0.0062 |
| null 2, sharing only that parameter | 0.101 | 0.0223 | 0.718 | 0.0088 |

**The share of PSID's spread that is real,** from null 2 (low) to null 1 (high). In brackets: the 5th percentile of the low end and the 95th of the high end (bootstrap):

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| gross, couples | 0.19–0.72 (0.09; 0.75) | 0.07–0.57 (−0.09; 0.62) | none–0.56 (−0.51; 0.60) | 0.17–0.59 (0.03; 0.64) |
| gross, all 889 | 0.36–0.78 (0.31; 0.80) | 0.14–0.64 (0.04; 0.67) | none–0.59 (−0.37; 0.62) | 0.09–0.56 (−0.00; 0.59) |
| typical, couples | 0.31–0.76 (0.22; 0.79) | 0.12–0.62 (−0.04; 0.67) | none–0.55 (−0.66; 0.60) | 0.34–0.68 (0.25; 0.71) |
| v2, couples | 0.32–0.67 (0.24; 0.70) | 0.14–0.55 (−0.03; 0.62) | none–0.58 (−0.50; 0.63) | 0.51–0.74 (0.44; 0.77) |
| v2, all 889 | 0.43–0.73 (0.38; 0.75) | 0.23–0.62 (0.13; 0.66) | none–0.64 (−0.25; 0.67) | 0.45–0.71 (0.40; 0.74) |

- **Couples are not alike.** In every arm, sample and parameter, PSID's posterior means spread 1.5–2.3 times as much as those of households sharing θ.
- **β differs between couples:** its spread exceeds both nulls in every arm and sample.
- **R_gamma's spread exceeds both nulls** except gross's all 889, whose lower bound touches 0.
- **δ's exceeds null 2 for all 889 only;** couples' lower bound includes 0 in every arm.
- **ρ's spread never exceeds null 2.** Variation in the other three parameters alone produces more spread in ρ's estimates than couples show. This agrees with the population layer (§47.2: ρ cannot be told from one common value).
- **Not all of the spread need be preferences.**
  - Null 1 carries the training noise. Errors heavier than training's, or behaviour the model lacks, would spread PSID's posterior means too and read as real here.
  - Card access is the one omitted difference that was measured, and it adds almost nothing.

### 60.4 §1's heterogeneity test was invalid

§11.3's test, Var(true θ) = Var(means) − E[posterior var], treats a posterior mean as the truth plus independent noise whose variance is the posterior variance. A Bayesian posterior mean is shrunk toward the prior instead. When the population is the prior, the identity that holds is the law of total variance: Var(θ) = Var(means) + E[posterior var].

**On the SBC set, where the population is the prior:**

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| Var(truth) | 0.0408 | 0.00187 | 1.688 | 0.00024 |
| Var(means) + E[posterior var], v2 / gross | 0.0408 / 0.0412 | 0.00186 / 0.00186 | 1.674 / 1.658 | 0.00024 / 0.00025 |
| Var(means) − E[posterior var] (§1's test), v2 / gross | **−0.0085 / −0.0170** | +0.00011 / −0.00017 | +0.391 / +0.144 | +0.00001 / −0.00002 |

- **The sum matches the truth within 2.5%** in every arm. The difference reads β as "none detectable" for households whose true β spans the whole box.
- **On the draws reweighted toward PSID** (true β sd 0.19–0.20), the difference is −0.012 to −0.022 in every arm and sample, against a true variance of 0.035–0.040.
- **So the test cannot detect β heterogeneity of any size inside the box.** Its sign for δ and R_gamma changes between arms even when the population is fixed.
- **Withdrawn as evidence:** "β heterogeneity is not demonstrated" (§11.3, §20.2, the superseded §29 headline) and §1's v2 heterogeneity table. §1 is corrected; §11.3, §20.2 and the superseded block carry notes.
- **Neither the sum nor the difference measures PSID's spread.** The sum needs the population to be the prior, and PSID's is narrower. The null comparison of §60.3 needs neither.
- `heterogeneity_test.py` and `compare_regen_v2.py` still compute the difference; the former's docstring now says it is invalid here.

### 60.5 Reading

- **"Can the gross version distinguish households in β, δ and ρ?"**
  - **Individual couples:** not in β or ρ. A couple's 90% interval covers the whole spread of couples' means, and fewer than 1 pair in 13 can be ordered.
  - **δ:** partly, the best of the three.
  - **Couples as a population:** they do differ, by more than estimation noise, and in β at least.
- **"Does it predict the parameters?"**
  - Its intervals are honest: calibrated in held-out and SBC checks (§58.1).
  - But for one household it removes only 29% (β), 46% (δ) and 55% (ρ) of the prior's variance. Its estimate captures 31–55% of the true variance over the box, and less within PSID's range.
  - A β estimate carries as much of the household's ρ as of its β.
  - So it predicts populations and coarse groups (the 10th against the 90th percentile), not an individual couple's β or ρ.
- **The limit is the data,** seven noisy waves per household. Households sharing θ tighten around the truth as they are pooled (§23).
- **For the choice of reference arm,** gross costs resolution: 7% of couple pairs ordered in β against v2's 13%. That cost is real only if PSID's errors are as small as v2 assumes, which §57–58 argue against.

Figure 80 has four panels:
- (a, b) gross arm: the typical couple's posterior (figure 76's) against couples' posterior means, and against the posterior means of households sharing θ, placed at couples' median, in (β, ρ) and (β, δ), 68/95%;
- (c) the bounds of §60.3 per arm;
- (d) §60.4's identity per arm.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/household_resolution.py   # -> outputs/household_resolution/, figure 80
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_household_resolution.py

## 61. Against Laibson et al.: under v2, PSID couples' representative θ has their β and δ with 2–6 times smaller standard errors; ρ and R_gamma are lower; the error model moves β by 0.2

**Questions (user, 2026-10-31).** "ok let's compare with the Laibson's result. of course it is hard to compare because the features and targets are different. but let's try and find out whether our research is worth it or not. It looks like that our model has about 2x sd value. is it right?" Then: "yes run the simulation and record it as RESULTS 61".

`laibson_comparison.py`. The replication package is local and git-ignored; the script reads it. Three parts:
- their standard errors, recomputed from their own matrices;
- what our networks estimate for households that truly have their θ;
- a representative θ from PSID couples, the same kind of object as their estimate, with standard errors.

### 61.1 Their estimate, recomputed

| table 3, comphs | β | δ | ρ |
|---|---|---|---|
| estimate | 0.5305 | 0.9891 | 1.9355 |
| se, moment sampling only | 0.0503 | 0.00204 | 0.2045 |
| se, + simulation | 0.0536 | 0.00217 | 0.2188 |
| se, + first stage | 0.1128 | 0.00506 | 0.4280 |
| se, reported (all three) | 0.1143 | 0.00511 | 0.4350 |

- **All four variants reproduce to 1e-4.** They follow `MSMfunction.m`'s formula, with their saved moment and first-stage Jacobians, first-stage covariances, moment covariance and a simulated population of 10,000.
- **The first stage is more than half of the reported error.** That stage is the income process, demographics and credit limits; our posteriors hold all of it fixed. The like-for-like row is sampling only.
- **Their β and δ errors correlate −0.95.** Their table does not show this.
- **The data:** 16 moments, four age groups × four statistics (share borrowing on cards, mean card debt over income, and wealth over income for borrowers and for non-borrowers), from 5,710 SCF households. R_gamma is calibrated at 1.05.
- **Their model fails its own overidentification test:** J = 96.8 on 13 degrees of freedom, p = 7×10⁻¹⁵.

### 61.2 One couple against their whole estimate

| | β | δ | ρ |
|---|---|---|---|
| one couple's posterior sd (median over couples), v2 | 0.164 | 0.0121 | 0.896 |
| ÷ their reported / ÷ their sampling-only se: v2 | 1.43 / 3.26 | 2.37 / 5.92 | 2.06 / 4.38 |
| gross | 1.51 / 3.42 | 3.20 / 8.02 | 2.22 / 4.72 |
| couples with as much information as their whole estimate, reported / sampling only: v2 | 6.0 / 31 | 6.1 / 38 | 8.2 / 37 |
| typical | 6.0 / 31 | 6.6 / 41 | 10 / 45 |
| gross | 8.4 / 44 | 12 / 75 | 11 / 50 |

- **"About 2×" holds against their reported errors** (1.4–3.2). Against their sampling-only errors it is 3.3–8.
- **The objects differ.** Theirs is the error of one population θ from 5,710 households' moments. Ours is the uncertainty for one couple from its own seven waves.
- **The information count** takes a couple's data precision as its posterior precision less the uniform prior's. It assumes information adds across couples, as §23's pooling found, and their one-θ assumption. On it, their whole estimate carries as much as 6–12 couples' panels against their reported errors, or 31–75 against sampling only.

### 61.3 What the networks report for households that truly have their θ

**Simulation.** v2's generation is used throughout: solver, settings, seed pool and flow lag (`simulate_batch_twoasset_gpu` defaults are v2's fixes, checked against its `solver_config.json`).
- 2,048 households per card type, at their (β, δ, ρ) with R_gamma 1.05.
- One window each, starting where a PSID couple's first wave does.
- Each arm's ensemble scores them with its own training noise, seeded the same everywhere.
- **The statistic:** the mean of posterior means, cardholders weighted at 85%. 325 of 409 couples are seen borrowing (§45.4).

| mean of posterior means | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| their θ | 0.5305 | 0.9891 | 1.94 | 1.05 |
| v2's estimate for households at their θ | 0.591 | 0.975 | 2.80 | 1.058 |
| typical | 0.626 | 0.969 | 2.82 | 1.059 |
| gross | 0.641 | 0.967 | 2.80 | 1.060 |
| PSID couples, v2 / typical / gross | 0.586 / 0.581 / 0.613 | 0.976 / 0.975 / 0.971 | 2.53 / 2.55 / 2.55 | 1.056 / 1.055 / 1.057 |
| se of PSID's mean | 0.006 | 0.0011 | 0.031 | 0.0006 |

- **ρ:** households at their ρ of 1.94 come out at 2.8 in every arm. PSID couples' 2.53–2.55 is 8–9 standard errors lower, so §1's "ρ reads 2.55, above their 1.94" had the direction wrong.
- **R_gamma:** households at 1.05 come out at 1.058–1.060, above PSID couples' 1.055–1.057. §1's "couples' R_gamma reads higher" was the network's own upward pull.
- **β and δ:** under v2, PSID couples are where their θ puts them (0.586 against 0.591, 0.976 against 0.975). Under typical and gross, couples' β is 5–8 standard errors below.
- **Card type:** under v2, cardholders at their θ come out at β 0.588 and ρ 2.84; households without a card at 0.604 and 2.56.
- **Spread:** v2's posterior means at their θ have sd 0.094, 0.0175, 0.556 and 0.0064. PSID couples' are 0.127, 0.0224, 0.636 and 0.0126: couples differ more than households sharing their θ (§60).
- **Reading the medians as θ moves further from PSID.** Households at v2's median estimate, (0.572, 0.984, 2.55, 1.058), come out at (0.619, 0.969, 3.08, 1.062).
- A provisional local fit on the SBC set (β 0.62, ρ 2.4–2.6), given in chat before this run, is superseded. The SBC set differs in start ages and card mix.

### 61.4 A representative θ from PSID couples

**Method: indirect inference.**
- The statistic is the one above. Its Jacobian in (β, log(1 − δ), ρ, R_gamma) comes from central differences at their θ, with half-steps 0.03, 0.15, 0.25 and 0.005.
- Every point simulates the same households (common random numbers): seed-pool draws, shocks, start ages and noise.
- Up to three Newton steps follow, each checked by a simulation at the new point; the estimate is one further, unsimulated step. The bootstrap (1,000) resamples PSID couples and simulated households, which also resamples the Jacobian.
- **Why shrinkage does not matter here:** the same network scores PSID and the simulations, so its bias cancels. What the method needs is a correct simulator, noise included.

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| Laibson et al. | 0.5305 | 0.9891 | 1.94 | 1.05, calibrated |
| PSID couples, v2 (90% bootstrap) | **0.531** (0.495–0.566) | **0.9901** (0.9885–0.9915) | **1.44** (1.29–1.60) | **1.043** (1.040–1.046) |
| gross | 0.335 (0.301–0.395) | 0.9957 (0.9945–0.9967) | 1.42 (1.09–1.75) | 1.038 (1.034–1.041) |
| typical | ≤ 0.30: at the floor (0.246 extrapolated) | 0.9972 | 1.65 | 1.039 |

| standard error | β | δ | ρ |
|---|---|---|---|
| theirs, reported / sampling only | 0.114 / 0.050 | 0.0051 / 0.0020 | 0.435 / 0.204 |
| PSID couples, v2 | 0.022 | 0.0009 | 0.098 |
| their reported ÷ ours / their sampling-only ÷ ours | 5.2 / 2.3 | 5.9 / 2.3 | 4.4 / 2.1 |
| PSID couples, gross | 0.031 | 0.0007 | 0.20 |
| their reported ÷ ours / their sampling-only ÷ ours | 3.7 / 1.6 | 7.8 / 3.1 | 2.1 / 1.0 |

**How well each fit converged** (the last simulated point's misfit, in PSID standard errors):
- **v2:** within 0.85 (β −0.27, δ +0.34, ρ +0.85, R_gamma −0.07).
- **gross:** within 1.8 (−1.81, −0.71, −1.15, −0.03).
- **typical:** stops at β's floor with misfits −5.4, −4.0, −2.7 and +0.9. No θ inside the box reproduces PSID couples under typical noise, and 94% of its bootstrap lies below the floor. Its standard errors are not reported.

**Against theirs:**
- **v2:** β +0.001 and δ +0.001. ρ is 0.50 lower: z −1.1 against both errors combined, −2.2 against their sampling-only error combined with ours.
- **gross:** β −0.20 (z −1.7 / −3.3), δ +0.007 (z 1.3 / 3.1), ρ −0.52 (z −1.1 / −1.8).
- **R_gamma:** 1.038–1.043 in every arm, 4.4–5.3 of our standard errors below their calibrated 1.05.
- **Ridges:** in v2's bootstrap β and δ correlate −0.86, β and ρ −0.83, δ and ρ +0.71. Theirs: β and δ −0.95. The arms move along the shared ridge, lower β with higher δ.

**What the estimate rests on:**
- **One θ for everyone,** as theirs does. Couples differ (§60), so for both it is the best single-θ summary, not the population's mean.
- **The first stage, held fixed,** like their sampling-only error. Theirs doubles when it is added; ours was not computed.
- **The error model.** v2 against gross moves β by 0.2, 6–9 of our standard errors: the dominant uncertainty. §59 supports income noise, which v2 does not have.
- **85% cardholders.** At 50% (linearised), ρ rises by 0.24–0.26 and β falls by 0.02–0.03.
- **Both models are misspecified:** theirs fails its J test; ours misses parts of PSID (§22, §47, §57).

### 61.5 Reading

- **Is it about 2×?** Per couple, yes against their reported errors (1.4–3.2). But that compares one couple's seven waves with 5,710 households' moments. Their whole estimate carries the information of 6–12 couples, or 31–75 against their sampling-only errors.
- **At the population level, the 409 couples' representative θ is tighter than theirs:**
  - 2.1–2.3 times smaller standard errors than their sampling-only ones under v2, and 4–6 times smaller than their reported ones;
  - 1.0–3.1 and 2.1–7.8 times smaller under gross.
- **Under v2 the panel data replicate their β and δ to within 0.001,** with a different estimator and different information. ρ (1.44) and R_gamma (1.043) come out lower. *(Superseded, §63.6: on the box extended to β 0.10, v2's representative β is 0.437; the old floor had held it up.)*
- **Corrections to §1:**
  - ρ is lower than theirs, not higher;
  - R_gamma is lower than 1.05, not higher;
  - the medians of posterior means cannot be compared with their point at all.
- **The error model now decides the population β.**
  - v2 gives their 0.53. Gross gives 0.335, at the floor's edge, and typical has no fit above 0.3.
  - That spread is far larger than any standard error.
  - The β floor (§47.3) and PSID's noise level (§57–59) are the open questions it rests on. The choice of reference arm is the user's.
- **So the research is worth it on information:** at the population level it is several times as precise as their estimate, and it shows heterogeneity their single θ cannot (§60). Its population β is only as good as the error model, and v2's lacks the income noise §59 supports.

Figure 81 has four panels:
- (a–c) their point with its 68/95% region, from the reported covariance (solid/dashed) and the sampling-only one (dotted); each arm's representative θ with its 68/95% bootstrap region; PSID couples' mean estimates (×); and arrows from their θ to what each network reports for it;
- (d) standard errors over their reported ones: theirs, the representative θ's, and one couple's.

**Tests** (`tests/test_laibson_comparison.py`, 5):
- the (β, log(1 − δ), ρ, R_gamma) map round-trips;
- their standard errors reproduce from their matrices (skipped without the package);
- card mixing;
- central differences and a Newton step recover a linear map exactly;
- the bootstrap matches the delta method within 15%.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/laibson_comparison.py   # -> outputs/laibson_comparison/, figure 81; GPU, ~35 min uncached
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_laibson_comparison.py

## 62. The noise-free and noise-unknown arms: the noise-free network fails on noisy data; the network that estimates the noise reads PSID couples as noisy as gross or more, and at that noise no population θ in the box fits, with β at the floor

**Questions (user, 2026-11-01).** "ok how about the non-error applied version? does it estimate the population's parameters well, too? … I think it means that model is currently not able to distinguish the noise and real signal. because in population's data the iid noise should have been eliminated." Then: "ok try both model and show me the result." And on figure 81: "the arrows are far from the black star even if it's the simulated household which is generated from black star's 3 parameters … the model is currently not able to estimate the simulated household's parameter properly?"

Two new arms. Everything else is v2's (§56): data, windows, logit β and R_gamma, architecture, five members.
- **none:** no observation noise in training. 82–124 epochs.
- **unknown:** each training household gets its own noise level per feature, uniform on [0, 1.3 × the gross arm's upper ends] = [0.252, 0.261, 0.820, 0.768] for income, consumption, liquid and illiquid wealth. The network estimates those four levels alongside θ: eight targets, the noise levels as logit(σ / upper end). 42–46 epochs. `scripts/noise_unknown.py`.

The chain is `scripts/run_v2_noise_none_unknown.sh`. The unknown arm's SBC and PSID steps ran by hand, with the chain's commands, while the none arm trained; the chain skips steps whose outputs exist. The population step's figure first failed on a bootstrap clipped flat at the β floor; `laibson_comparison.plot` now skips such a region, and the step was rerun from its caches.

### 62.1 The noise-free arm

| | β | δ | ρ | R_gamma |
|---|---|---|---|---|
| held-out 90% coverage (1,536 draws, ESS 758) | 0.910 | 0.907 | 0.907 | 0.908 |
| SBC 90% coverage (16,384 households) | 0.914 | 0.901 | 0.902 | 0.902 |
| share of prior variance removed, held-out: none / v2 | 0.676 / 0.401 | 0.730 / 0.541 | 0.798 / 0.614 | 0.611 / 0.530 |
| held-out 90% coverage on noisy windows (v2's, typical's, gross's noise) | 0.67–0.70 | 0.60–0.64 | 0.46–0.59 | 0.60–0.66 |
| PSID couples: median of posterior means, none / v2 | 0.669 / 0.572 | 0.9855 / 0.9837 | 0.85 / 2.55 | 1.037 / 1.058 |
| one couple's posterior sd (median), none / v2 | 0.152 / 0.164 | 0.0077 / 0.0121 | 0.41 / 0.90 | 0.0100 / 0.0095 |

- **Calibrated on noise-free households, and much sharper there.** Held-out log q is 6.82, against v2's 4.10 on its own noise.
- **It breaks on any noisy data, even v2's light noise:** coverage falls to 0.46–0.70 and log q to between −3.3 and −8.1. v2's network on noise-free windows stays calibrated (0.909–0.927). This repeats §49.
- **On PSID couples, ρ falls to the floor.** 59% of couples' posterior means are below 1, and 74% of their 5th percentiles are below 0.55. 56% have R_gamma's 5th percentile within 0.0025 of its floor. Their narrower intervals are the overconfidence the row above measures.
- **Couple by couple** it agrees with v2 at r = 0.54 (β), 0.58 (δ), 0.29 (ρ) and 0.54 (R_gamma). All 889: β 0.721, ρ 0.99.

### 62.2 The noise-unknown arm on simulated households

SBC on v2's set: 16,384 households from 1,024 uniform-prior draws, each household with its own noise levels drawn from the training range (figure 85).

| | 90% coverage (90% CI) | KS p, one per draw | corr(mean, truth) | share of prior variance removed |
|---|---|---|---|---|
| β | 0.903 (0.899–0.908) | 0.87 | 0.58 | 0.325 |
| δ | 0.894 (0.886–0.901) | 0.62 | 0.70 | 0.486 |
| ρ | 0.904 (0.897–0.912) | 0.65 | 0.76 | 0.563 |
| R_gamma | 0.894 (0.861–0.923) | 0.004 | 0.69 | 0.489 |
| σ income | 0.902 (0.898–0.907) | 0.039 | 0.54 | 0.273 |
| σ consumption | 0.907 (0.903–0.910) | 0.62 | 0.80 | 0.630 |
| σ liquid wealth | 0.903 (0.900–0.906) | 0.35 | 0.63 | 0.379 |
| σ illiquid wealth | 0.901 (0.897–0.904) | 0.75 | 0.60 | 0.352 |

- **All eight targets are calibrated in coverage.** Two rank tests are weak:
  - R_gamma (p 0.004): it varies only by block of 16 draws, and v2's own was 0.024;
  - income noise (p 0.039): intervals slightly narrow mid-range.
- **How well it tells low from high noise.** The mean posterior mean by true-noise quintile:

  | | lowest quintile | highest quintile | true range |
  |---|---|---|---|
  | consumption | 0.060 | 0.190 | 0–0.26 |
  | liquid wealth | 0.28 | 0.53 | 0–0.82 |
  | illiquid wealth | 0.26 | 0.48 | 0–0.77 |
  | income | 0.099 | 0.154 | 0–0.25 |

  Income noise is the hardest to read.
- **Estimating the noise does not distort θ.**
  - Within a posterior, θ and the noise levels correlate at |r| ≤ 0.017.
  - θ's coverage is 0.885–0.909 in every tercile of the estimated noise.
- **The cost is precision.** It removes less of the prior variance than v2 on v2's noise (0.401, 0.541, 0.614, 0.530) and more than gross on gross's (0.290, 0.461, 0.545, 0.448). Its own SBC noise spans zero to 1.3 × gross.

### 62.3 PSID couples under the noise-unknown arm

| noise sd | couples' median / mean of posterior means (se) | median 90% interval | v2's training range | gross's range |
|---|---|---|---|---|
| income | 0.177 / 0.173 (0.002) | 0.05–0.25 | 0 | 0.189–0.194 |
| consumption | 0.204 / 0.194 (0.002) | 0.13–0.26 | 0–0.15 | 0.201 |
| liquid wealth | 0.444 / 0.476 (0.006) | 0.06–0.78 | 0–0.10 | 0–0.631 |
| illiquid wealth | 0.566 / 0.541 (0.007) | 0.34–0.75 | 0.175–0.47 | 0.487–0.591 |

- **On average, couples read as noisy as gross or noisier** (figure 86).
  - For income, consumption and illiquid wealth, the couples' average posterior mean is at or above what the noisiest fifth of SBC households give (0.154, 0.190, 0.476).
  - Gross's ranges overlap 87–99% of couples' 90% intervals.
- **One couple at a time the evidence is weaker.** 37% (consumption), 35% (liquid) and 26% (illiquid) of couples' 90% intervals lie entirely above v2's range, and 31% have income noise above 0.10 at their 5th percentile.
- **The box binds for a few:** 3–14% of couples' noise means, by feature, are within 10% of its upper end.
- **θ barely moves from v2.**
  - Median of means: β 0.590, δ 0.9787, ρ 2.59, R_gamma 1.060 (v2: 0.572, 0.9837, 2.55, 1.058).
  - Couple-by-couple correlation with v2: 0.86, 0.91, 0.87, 0.81.
  - One couple's posterior sd: 0.165, 0.0153, 0.99, 0.0102, against v2's 0.164, 0.0121, 0.90, 0.0095.
  - Within a couple's posterior, θ and the noise levels correlate at |r| ≤ 0.064.
- **All 889:** β 0.660, ρ 2.45. The noise readings are similar: 0.189, 0.208, 0.440, 0.542.
- **Anything PSID has that the model cannot produce is read as noise too,** so these levels are upper readings of the measurement error.

### 62.4 A representative θ under each arm

**The noise-unknown arm.** §61.4's indirect inference with eight unknowns: θ and the four noise levels, matched on couples' mean posterior means of all eight targets.
- **Method:**
  - an 8 × 8 Jacobian at their θ, with the noise at couples' own readings;
  - noise half-steps 0.02, 0.02, 0.06 and 0.06;
  - common random numbers, three Newton steps.
- **No θ in the box fits.**

  | last simulated point | β | δ | ρ | R_gamma | σ inc | σ cons | σ liq | σ illiq |
  |---|---|---|---|---|---|---|---|---|
  | value | 0.301 (floor) | 0.9975 | 2.09 | 1.047 | 0.249 (box top) | 0.222 | 0.548 | 0.667 |
  | misfit ÷ PSID se | −8.4 | −5.4 | −3.2 | +1.0 | +11.4 | 0.0 | +1.9 | −1.8 |

  - The final unsimulated step goes to β 0.19 and σ income 0.34.
  - Every bootstrap draw lies beyond the box in both.
- **Income noise cannot be matched.** With income noise at the box top, simulated households' average estimate is 0.151–0.155, against PSID couples' 0.173 (se 0.0019). PSID couples' income varies in ways the model's income process plus 25% noise does not produce. That points at the couples' income process (§60's parked list) more than at measurement error.
- **That is not what pulls β down.** One linear step from their θ (diagnostic, not simulated):
  - all eight targets: β 0.32;
  - without the income-noise target: β 0.33;
  - θ alone, with the noise held at couples' own readings: β 0.36, δ 0.9946, ρ 1.81.
- **What does pull β down:** households at their θ with noise at PSID's level come out at β 0.645 on average, 7 PSID standard errors above couples' 0.604. Under v2 the gap was 0.591 against 0.586. Closing it along the β–δ ridge lowers β and raises δ, as for gross and typical (§61.4).

**The noise-free arm.** The Newton steps oscillate near the ρ floor:
- (0.71, 0.983, 0.51, 1.031), then (0.66, 0.996, 0.51, 1.022), then (0.77, 0.984, 0.93, 1.039);
- the last misses PSID by −13.6 (β), +0.5 (δ), −7.8 (ρ) and −8.8 (R_gamma) standard errors.

Its statistic is strongly nonlinear there, and the Jacobian is held at their θ. The reading does not depend on the solver: couples' average ρ under this network (1.08) comes from its response to PSID's noise, which noise-free simulated households do not have.

| representative θ | β | δ | ρ | R_gamma | fit |
|---|---|---|---|---|---|
| Laibson et al. | 0.5305 | 0.9891 | 1.94 | 1.05, calibrated | |
| v2 (§61) | 0.531 (se 0.022) | 0.9901 | 1.44 | 1.043 | misfit ≤ 0.85 se |
| gross (§61) | 0.335 (se 0.031) | 0.9957 | 1.42 | 1.038 | misfit ≤ 1.8 se |
| typical (§61) | floor (0.246 extrapolated) | 0.9972 | 1.65 | 1.039 | none: misfit 5.4 se |
| unknown | floor (0.19 extrapolated) | 0.9978 | 2.29 | 1.049 | none: misfit 11.4 se |
| none | (0.77 last simulated) | (0.984) | (0.93) | (1.039) | none: misfit 13.6 se |

Figure 87 is figure 81 with the two new arms. It now applies one rule to every arm: an arm whose last simulated point misses PSID by more than 3 PSID standard errors (`FIT_TOL`) shows that point hollow, with no region and no bars. Figure 81 itself is unchanged.

### 62.5 How each network's estimate moves when the true noise moves

The change in the mean of posterior means at their θ for 0.1 more noise sd, every arm on the same households and noise (couples' readings ± the half-steps):

| | β per 0.1 σ consumption | ρ per 0.1 σ consumption | ρ per 0.1 σ income | β per 0.1 σ illiquid |
|---|---|---|---|---|
| none | +0.062 | −0.29 | +0.000 | −0.005 |
| v2 | +0.012 | −0.046 | +0.018 | −0.001 |
| gross | +0.004 | −0.040 | +0.015 | −0.001 |
| unknown | +0.006 | −0.021 | +0.022 | −0.000 |

- **The noise-free network's ρ falls by 0.29 for each 0.1 of consumption noise.** Networks trained with noise move 6–14 times less.
- **The response is systematic, so it survives averaging.** Averaging 409 couples removes the noise's randomness, not this shift.

### 62.6 Households simulated at their θ (figure 81's question)

The households are §61.3's: 2,048 per card type at their θ, with each arm's own training noise. The unknown arm's row has noise at couples' readings.

| | 90% coverage: β | δ | ρ | R_gamma | mean of posterior means (85% cards): β | δ | ρ | R_gamma |
|---|---|---|---|---|---|---|---|---|
| their θ | | | | | 0.5305 | 0.9891 | 1.94 | 1.05 |
| none (noise-free households) | 0.918 | 0.894 | 0.883 | 0.918 | 0.517 | 0.987 | 2.44 | 1.053 |
| v2 | 0.992 | 0.913 | 0.956 | 0.863 | 0.591 | 0.975 | 2.80 | 1.058 |
| typical | 0.998 | 0.886 | 0.986 | 0.903 | 0.626 | 0.969 | 2.82 | 1.059 |
| gross | 0.999 | 0.880 | 0.993 | 0.933 | 0.641 | 0.967 | 2.80 | 1.060 |
| unknown | not run | | | | 0.645 | 0.967 | 2.82 | 1.059 |

- **Each household's interval usually contains their θ:** 86–100% of households under the noisy arms, 88–92% without noise.
  - The misses are one-sided: their δ lies above the 95th percentile for 9–12% of households, and R_gamma below the 5th for 7–14%.
  - Calibration is an average over the prior, so one θ need not give 0.90.
- **The average posterior mean lands further from their θ the noisier the data.**
  - Without noise it is within 0.013 of their β, 0.0025 of δ and 0.003 of R_gamma.
  - ρ is 0.5 high even without noise, and 0.86–0.88 high with it. Behaviour changes little at high ρ, so ρ's posterior has a long upper tail.
- **So figure 81's arrows are mostly noise.** Noise widens each posterior and pulls its mean toward the middle of the box. The households' parameters are not misestimated: their intervals contain the truth.

### 62.7 Reading

- **Does the noise-free model estimate the population?**
  - No. It is calibrated only on noise-free data.
  - On PSID couples it reads ρ at the floor.
  - No noise-free simulated population reproduces what it reads from PSID.
- **"In population data the iid noise should be eliminated."** Averaging eliminates the noise's randomness, not its effect.
  - The networks respond to noise systematically (62.5), so the shift survives averaging over couples.
  - The noise-free arm is the clearest case: its PSID average comes from PSID's noise.
- **Can the network tell noise from signal?**
  - On simulated households, for consumption well, for the wealth items moderately, for income weakly.
  - Estimating the noise leaves θ calibrated and uncorrelated with it.
- **What noise PSID couples have.**
  - The network that estimates it reads them, on average, as noisy as the gross arm or noisier, far above v2's training noise. One couple at a time, a third or fewer exclude v2's range.
  - Income reads noisier than any noise the box allows. That more likely reflects the model's income process, which is not a couples' process, than reporting error.
- **The population β.**
  - Every arm whose noise matches PSID's readings puts the representative β at or near the 0.3 floor: gross 0.335, typical at the floor, and unknown at the floor (0.19 extrapolated).
  - v2's 0.531, Laibson et al.'s 0.53, holds only under v2's light noise, which couples' own readings reject on average.
  - Under `CONCLUSION_DIRECTION.md` this is the case in which extending the β floor becomes necessary for a population claim. That needs regeneration and is the user's decision.
- **The precision comparison stands where a fit exists.** Gross's standard errors are still 1.0–3.1 times smaller than their sampling-only ones (§61.4).

**Figures:**
- 82: a simulated household, none, 68/95%;
- 83: a PSID couple, none, 68/95%;
- 84: SBC ranks, none;
- 85: SBC ranks of all eight targets, and each noise level's posterior mean against its truth, 68/95%;
- 86: PSID couples, all eight targets, couples' means and the couple nearest the median, 68/95%, with v2's and gross's noise ranges shaded;
- 87: figure 81 with none and unknown.

`contour_corner` no longer shades a band over a panel it would cover entirely; figure 86 had been shading every θ-only panel.

**Tests:**
- `tests/test_noise_unknown.py` (4):
  - the noise is drawn on its box and applied per feature;
  - a given noise level reuses the stream;
  - the targets round-trip and stay in the flow's box;
  - the weighted correlation matches numpy.
- `tests/test_laibson_comparison.py` (6): §61's five, and the no-fit rule.

**Reproduce.**

    nohup setsid ./scripts/run_v2_noise_none_unknown.sh >> logs/v2_noise_none_unknown.log 2>&1 &   # ~5 h training, ~1 h after
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_noise_unknown.py tests/test_laibson_comparison.py

---

## 63. The β strip below 0.3: under v2's noise the population β is 0.437, inside the wider box and 0.094 below theirs; under PSID-level noise it is 0.13–0.16 (63.10); one household's β below 0.3 is not resolved

*Launched 2026-11-02 12:39 UTC, finished 2026-11-03 22:25 UTC. 63.0–63.1 are the launch record, as committed then, with three corrections marked; the results start at 63.2. 63.10 (2026-11-04) refits the population with the Jacobian recomputed at each point; it supersedes 63.6's standard errors and 63.7's "do not converge".*

**Decision (user, 2026-11-02).** "let's generate data including beta below 0.3 to try the models. I think v2 looks best until now." So v2 stays the reference noise arm (§1). RESULTS 62 found that every arm whose noise matches PSID's readings puts the population β at or near the box floor of 0.3:
- gross 0.335;
- typical at the floor, with the unclipped Newton step at 0.246;
- noise-unknown at the floor, unclipped 0.190.

Under `CONCLUSION_DIRECTION.md`, a population claim then needs the floor extended.

### 63.0 Design

**A strip, not a regeneration.** It works like the R_γ strip of §43.5:
- new draws cover only β ∈ [0.10, 0.30);
- the v2 main run and R_γ strip are reused unchanged;
- training weights the three runs back to a uniform prior on [0.10, 1] × [0.85, 1] × [0.5, 5] × [1.021, 1.075].

0.10 leaves room below the lowest unclipped fit (0.19) and its bootstrap spread. If a fit reaches 0.10 again, this section reports it, and the floor is not moved again without the user.

| directory (`data/processed/`) | draws | β | (δ, ρ) | R_γ | seed |
|---|---|---|---|---|---|
| `couples_v2_betastrip_dataset_shards` | 6,144 (12 shards of 512; the last held out) | uniform on [0.10, 0.30) | v2's mixture: half uniform, half δ uniform on [0.95, 1) | 1.021–1.075, per block of 16, shuffled (H8) | 200000 |
| `optionA2v2_sbc16_betastrip_shards` | 288 (3 shards of 96) | uniform on [0.10, 0.30) | uniform | 1.021–1.075 | 41000000 |

Every other setting is v2's (§55):
- the full grid, the V100, theta_batch 16 and chunk 16;
- 16 households per draw;
- card types 50/50 and the PSID seed pool;
- stored panels, 7 waves 2 years apart, from age 30;
- `--rgamma_permute` and `--flow_lag 1`.

**Training density.** The strip trains on 5,632 draws, 28,160 per unit of β. The main run has 25,600 per unit at β 0.3–0.4, all from its uniform part, since its concentrated part starts at 0.4.
- In δ ≥ 0.95, where most PSID couples sit, the strip is about twice as dense as the main run at β 0.3–0.4.
- Below δ 0.95 it is about half as dense.

The importance weights account for both. Every run is at least half uniform, so the largest weight is 3.15, in the strip below δ 0.95.

**SBC.** The 288-draw strip and the 1,024-draw SBC set together approximate a uniform prior on the new box. Per unit of β, the strip has 1,440 draws against the set's 1,463, a 1.6% step. The penalty sets stay at β ≥ 0.3.

**Code.**
- `prior.a2_beta_strip` is the proposal.
- `prior._parts_log_weight` weights runs on (β, R_γ) rectangles. Each run's density is zero outside its own rectangle, and `check_tiling` requires the rectangles to tile their bounding box with no gap or overlap.
- A part without `beta_range` covers [0.3, 1]. The earlier two-run weights are bit-identical, so every RESULTS 56–62 ensemble evaluates exactly as before.
- `generate_dataset --beta_range` records the range in `solver_config.json`. The box (`optionA.box_of`) and every consumer read it from there:
  - the held-out weights;
  - SBC over several sets (`sbc_optionA2.load_sets`);
  - the population fit's bounds (`laibson_comparison.box_bounds`, exactly the old constants on the old box);
  - the noise-unknown arm (`--shards`, `--sbc`, `--psid_name`, `--tag`).
- `optionA train --train_frac` takes the first share of every run's training shards, for the learning curve. *(Corrected after the run: rounded to whole shards, so 0.5 took 0.50, 0.40 and 0.55 of the three runs; 63.8.)*

### 63.1 Gates before launch

All pass. Commands are under *Reproduce*.

1. **Tests.** The whole suite passes: 579 with the GPU hidden, then the GPU tests with the card free (171 in the files with GPU tests; the 7 skips are scripts with no plain argument parser). New: `tests/test_beta_strip.py` (13):
   - the strip's draws and density;
   - the three runs' weights restore the uniform prior on the union: β below 0.3 gets its 0.2 / 0.9 share, R_γ below 1.025 its 0.004 / 0.054, and E_q[w] = 1;
   - a run has no density outside its rectangle;
   - a gap or overlap is refused;
   - **the two-run weights of every earlier ensemble are bit-identical** to the code before this change;
   - three runs combine with their offsets and rectangles, and the two earlier runs alone return exactly what they did;
   - `--train_frac` takes a share of every run, in whole shards;
   - strip draws outside the recorded range are refused;
   - coverage-region cuts and the population bounds follow the box (the old bounds exactly on the old box);
   - SBC sets must tile the box.
2. **Against Laibson et al.'s code at low β.** `run_lifecycle.m` runs their code unmodified under Octave. It ran on the coarse grid (xjump 6,000, zjump 24,000, 2,000 households) at five θ. `v2_coarse --runs` compared each run on its own shocks:

   | run | θ | card, R_γ | L = R (MATLAB arithmetic) | R v2 = P v2 | paths differ | GPU = CPU |
   |---|---|---|---|---|---|---|
   | beta010 | (0.10, 0.95, 2.0) | yes, 1.05 | 100% | 100% | 0 | 100% |
   | beta010_nocard | (0.10, 0.99, 1.0) | no, 1.021 | 100% | 100% | 0 | 100% |
   | beta020_rho46 | (0.20, 0.97, 4.6) | yes, 1.075 | 13.7% | 100% | 0 | 100% |
   | beta010_delta999 | (0.10, 0.999, 3.5) | yes, 1.05 | 95.9% | 100% | 0 | 100% |
   | beta010_rho05 | (0.10, 0.90, 0.5) | yes, 1.03 | 100% | 100% | 0 | 100% |

   - R's forward pass on L's own policies reproduces L's panels at every θ.
   - L ≠ R only at ρ ≥ 3.5. That is the float-resolution failure of MATLAB's uncentred utility (§40, §54.2): §55's ρ 3.5 and 4.6 runs gave 91.5% and 13.6%.
   - **Behaviour at β 0.10 is what extreme present bias predicts.**
     - Cardholders borrow to the limit: 100% in debt, mean debt 0.30 of mean income, no illiquid wealth, consumption 97% of income.
     - Without a card, households live hand to mouth: no wealth, consumption equal to income.
     - At δ 0.999 and ρ 3.5, 75% are in debt.

     So below β 0.3 behaviour flattens toward the borrowing limit, and windows there carry less about the other parameters.
3. **Margins at the strip's corners** (`--solver v2 margins --corners low_beta`). There are 60 θ: β 0.1 and 0.2, δ up to 0.99999, the six ρ of §54.3, both card types and the ends of R_γ.
   - No visited decision is below 1e-12 of its payoff's scale, in behaviour or value, and there are no exact ties.
   - The smallest 1st percentile is 6.9e-8 (value) and 9.8e-8 (behaviour; no card, β 0.1, δ 0.9995, ρ 0.5).
   - Each θ solved alone and in its batch gives identical panels.
   - No NaN.
4. **Smoke run of the whole chain** (`SMOKE=<dir> scripts/run_beta_strip.sh`).
   - Every stage ran to `DONE` in an hour.
   - Integrity: OK on both new sets. Invariants:
     - the budget closes to 5.8e-11 dollars;
     - no zero-consumption year;
     - phantom debt is 0.03% of household-years, inside the 0.1% bound.

     Both smoke sets happened to draw only no-card blocks. Cardholders at β 0.10 are covered by gate 2.
   - **Generation ran at 10.9–11.0 s per draw**, as v2's SBC set did (§55). That puts the strip at about 18.7 h.
   - Training members recorded the three parts with the strip's `beta_range`, the box β 0.1–1, and `train_frac`.
   - The population stage simulated Newton points clipped at β 0.101 without trouble. Its fits are meaningless on one-epoch networks, as expected.
   - The smoke wrote nothing into the real caches; it uses its own simulation cache (`laibson_comparison --cache`).
   - **On the real held-out set** (1,024 main, 512 R_γ-strip and 512 β-strip draws), the weights run from 0.10 to 2.88, an ESS of 1,060 of 2,048 (v2's: 758 of 1,536).
   - One fix came out of it: the spec's description now names the β range when it is not the A box's.

**The chain** (`scripts/run_beta_strip.sh`; estimated at 1.3 days, it took 1.4: 1.1 h for the SBC strip, 22.5 h for the β strip, 9.0 h of training and 1.2 h of evaluation):
1. the SBC strip, then the audit's integrity and invariants on it;
2. the β strip, the same checks, `optionA verify` on the three runs, and the three runs' weighted draws against the uniform prior;
3. training, two members at a time:
   - v2 (its noise), typical and gross (§58's ranges), and noise-unknown (§62), five members each;
   - v2 members 0–1 on half the training draws (each run's first shards, rounded as above);
4. per arm:
   - PSID couples and all 889;
   - the held-out check;
   - SBC on the set plus the strip;
   - household figures 88–96, 68/95%;
   - for noise-unknown, SBC and PSID (figures 97–98);
5. the learning curve: half- against full-data members 0–1 on one held-out set;
6. the population fits, figure 99, then noise-unknown's eight-unknown fit, figure 100.

### 63.2 The run

Every stage ran to `DONE`; no stage failed or was rerun.
- **Generation.** The SBC strip ran at 14.1 s per draw. The β strip took 22.5 h, 12.4–14.0 s per draw by shard (mean 13.2), slower than the smoke's 11, which had drawn no cardholders.
- **Integrity:** OK on both sets (12 shards, 6,144 draws, 98,304 households; 3 shards, 288 draws).
- **Invariants on the β strip** (6,979,584 household-years):
  - the budget closes to 1.2e-10 dollars;
  - one zero-consumption year, at age 90, none before (v2's earlier sets: two, also at 90);
  - debt the model does not allow (no-card below zero, or a cardholder past its limit) in 0.018% of household-years, against the 0.1% bound (v2's earlier sets: 0.007–0.011%);
  - the SBC strip: 0.018%, the budget to 5.8e-11, half its household-years cardholders.
- **The three runs** (`optionA verify`): 41,984 draws in 82 shards; θ matches each run's recorded sequence; cardholder share 0.495. Their weighted draws against the uniform prior on the union: largest |z| of a bin's mass 0.71 (bound 4), ESS 27,782 of 41,984.
- **Training:** all 22 members converged, in 35–52 epochs (v2 44–52, typical 35–45, gross 35–40, noise-unknown 41–47, half-data 48–51).

### 63.3 Calibration on the wider box

Held-out: 2,048 draws (1,024 main, 512 R_γ strip, 512 β strip), weighted to the uniform prior. SBC: v2's 1,024-draw set and the 288-draw strip, 20,992 households.

| 90% coverage | β | δ | ρ | R_γ |
|---|---|---|---|---|
| v2, held-out / SBC | 0.908 / 0.908 | 0.907 / 0.895 | 0.913 / 0.903 | 0.903 / 0.889 |
| typical | 0.905 / 0.905 | 0.899 / 0.891 | 0.907 / 0.901 | 0.895 / 0.889 |
| gross | 0.913 / 0.904 | 0.902 / 0.896 | 0.908 / 0.896 | 0.893 / 0.887 |
| noise-unknown, SBC | 0.903 | 0.891 | 0.898 | 0.887 |

- **Every arm is calibrated on average, as on the old box** (§56.2, §58.1, §62.2).
  - SBC rank tests, one household per draw: KS p 0.11–1.00 for θ in every arm.
  - R_γ's SBC interval is wide (v2: 0.850–0.921), since R_γ varies only per block of 16 draws.
  - Noise-unknown's four noise levels: 0.901, 0.909, 0.908 and 0.906 (KS p 0.10–0.76). Within a posterior, θ and the noise levels correlate at |r| ≤ 0.016.
- **Households whose posterior mean β is below 0.3** are covered 0.900 (v2, 742 households), 0.895 (typical) and 0.904 (gross).
- **Shares of prior variance removed (held-out) cannot be set against the old box's.**
  - β's prior is wider, so the same posterior removes a larger share: v2 0.522 (old box 0.401).
  - For δ, ρ and R_γ the held-out set now includes the β strip, whose households carry less about them. v2: 0.464, 0.526 and 0.463 (old 0.541, 0.614, 0.530).
  - By true β on the SBC households (v2), δ: 0.31 below 0.3 against 0.51 above; R_γ: 0.24 against 0.53; ρ: 0.55 against 0.52.

### 63.4 One household's β below 0.3 is not resolved

*Corrected in 64.12 (2026-11-07). The table stands; the reading does not. At seven waves β below 0.3 is resolved as well as any band of the box 0.2 wide: corr 0.20–0.24 in every such band, posterior sd 0.16–0.19. The 0.25 against 0.73 below compared a narrow band with the whole box. No household anywhere has an interval narrow enough to put its 95th percentile below 0.3; at the top, 0.9% have their 5th percentile above 0.8. Cardholders below 0.3 are at the limit in 66–79% of years, not all of them, and behaviour keeps moving with β.*

The SBC households by true β (v2; the other arms alike):

| true β | households | mean of posterior means | median posterior sd | 90% coverage | 95th percentile below 0.3 |
|---|---|---|---|---|---|
| 0.1–0.2 | 2,304 | 0.353 | 0.183 | 0.782 | 0 |
| 0.2–0.3 | 2,304 | 0.387 | 0.185 | 0.936 | 0 |
| 0.3–0.4 | 2,336 | 0.434 | 0.187 | 0.950 | 0 |
| 0.4–0.6 | 4,688 | 0.510 | 0.184 | 0.965 | 0 |
| 0.6–0.8 | 4,672 | 0.628 | 0.177 | 0.953 | 0 |
| 0.8–1.0 | 4,688 | 0.739 | 0.155 | 0.832 | 0 |

- **Seven waves cannot tell β 0.15 from 0.35 for one household.**
  - Below 0.3, posterior means correlate 0.25 with the truth (0.73 over the whole box).
  - No simulated household in any arm, at any β, has its 95th percentile below 0.3 (0 of 20,992 per arm).
  - Households at true β 0.1–0.2 have their interval cover the truth 0.72–0.78 of the time. Coverage by true value need not be 0.90 (§62.6); the average is.
- **This is gate 2's behaviour seen through the network.** Below 0.3, cardholders sit at the credit limit and households without a card live hand to mouth, so many (β, δ, ρ) combinations give the same panel. *(Withdrawn, 64.12: gate 2 was one θ at β 0.10; across the strip behaviour keeps moving with β.)*
- **Populations are another matter.** A mean over hundreds of households still moves with β, which is what 63.6 uses.

### 63.5 PSID couples

| couples (409), median of posterior means | β | δ | ρ | R_γ |
|---|---|---|---|---|
| v2, β strip / old box | 0.480 / 0.572 | 0.9867 / 0.9837 | 2.54 / 2.55 | 1.0571 / 1.0584 |
| typical | 0.495 / 0.560 | 0.9858 / 0.9826 | 2.74 / 2.59 | 1.0561 / 1.0571 |
| gross | 0.551 / 0.596 | 0.9796 / 0.9779 | 2.71 / 2.56 | 1.0587 / 1.0596 |
| noise-unknown | 0.541 / 0.590 | 0.9820 / 0.9787 | 2.69 / 2.59 | 1.0598 / 1.0601 |
| v2's median posterior sd, β strip / old box | 0.183 / 0.164 | 0.0123 / 0.0121 | 0.93 / 0.90 | 0.0102 / 0.0095 |

- **β falls by 0.05–0.09, mostly for couples who were near the old floor.** Under v2 the couples in the lowest third of old-box means fall by 0.12, the middle third by 0.08, the top third by 0.03. The other arms are alike.
- **The floor had held their posteriors up.** Under v2:
  - 75% of couples' 5th percentiles are now below 0.3 (old box: 39% within 0.02 of the floor);
  - 14% of couples' means are below 0.3.
  - no couple's 95th percentile is below 0.3, in any arm, couples or all 889, as for every simulated household (63.4);
  - the new floor touches some tails: 8% of couples' 5th percentiles are below 0.11.
- **Couples' spread in β grows:** sd of means 0.175 under v2, against 0.127.
- **δ, ρ and R_γ barely move.** Couple by couple, the new and old estimates correlate 0.93–0.96 (β), 0.96–0.98 (δ), 0.88–0.94 (ρ) and 0.95–0.98 (R_γ) across the arms.
- **All 889 under v2:** β 0.601 (0.663), δ 0.9856, ρ 2.43, R_γ 1.0563.
- **Noise-unknown's readings of couples' noise are unchanged:** mean posterior means 0.168, 0.193, 0.474 and 0.539 for income, consumption, liquid and illiquid wealth (§62.3: 0.173, 0.194, 0.476, 0.541).

### 63.6 The population: v2's representative θ

§61.4's indirect inference, unchanged except for the bounds:
- the Jacobian at their θ;
- common random numbers;
- three Newton steps, then one unsimulated step;
- a 1,000-draw bootstrap.

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| Laibson et al. (reported se; sampling-only se) | 0.5305 (0.114; 0.050) | 0.9891 (0.0051; 0.0020) | 1.94 (0.435; 0.204) | 1.05, calibrated |
| **v2, β strip** (bootstrap se; superseded by 63.10's 0.027, 0.0009, 0.085, 0.0014) | **0.437** (0.021) | **0.9927** (0.0006) | **1.58** (0.096) | **1.0423** (0.0015) |
| 90% bootstrap | 0.402–0.471 | 0.9916–0.9936 | 1.43–1.74 | 1.0401–1.0450 |
| v2, old box (§61.4) | 0.531 (0.022) | 0.9901 (0.0009) | 1.44 (0.098) | 1.043 (0.0016) |

- **It fits better than the old box's.** The last simulated point misses PSID couples by at most 0.32 of their standard errors (β −0.32, δ −0.21, ρ +0.15, R_γ +0.05; old box: 0.85).
- **The box does not bind.** No bootstrap draw is beyond any edge.
- **The precision comparison stands.** *(63.10: with the Jacobian at the estimate, the ratios are 4.3, 5.9, 5.1 and 1.9, 2.4, 2.4.)*
  - Their reported errors are 5.4, 8.1 and 4.5 times ours (β, δ, ρ), and their sampling-only errors 2.4, 3.2 and 2.1 times.
  - Old box: 5.2 / 2.3, 5.9 / 2.3, 4.4 / 2.1.
- **Against theirs:**
  - β is 0.094 lower: z −0.81 against both errors combined, −1.72 against their sampling-only error combined with ours.
  - δ is 0.0036 higher: z +0.71 / +1.71.
  - ρ is 0.35 lower: z −0.79 / −1.56.
  - R_γ is 5.1 of our standard errors below their calibrated 1.05.
- **The ridges:** in the bootstrap, β and δ correlate −0.87, β and ρ −0.78, δ and ρ +0.67.
- **At card share 0.5** (linearised): β 0.419, δ 0.9932, ρ 1.73.

**Why the estimate moved by 0.094, 4.3 of its standard errors.** The method matches couples' mean posterior mean with that of simulated households sharing one θ.
- Couples' mean β estimate fell by 0.084 (0.586 to 0.502).
- Simulated households at their θ fell by only 0.033 (0.591 to 0.558).
- The gap at their θ widened from −0.005 to −0.055 (−6.4 PSID standard errors).

Couples spread more than households sharing one θ (§60; here sd 0.175 against 0.111). More of them sat near the old floor, and the floor held their estimates up more than it held up households sharing their θ. **§61's "under v2, couples' representative β and δ are theirs, to within 0.001" was partly the floor's work, and is withdrawn.** On a box whose floor no longer binds, v2's representative β is 0.437.

What it still rests on is §61.4's list:
- one θ for everyone, though couples differ, and with heterogeneity a one-θ estimate depends on the statistic matched;
- the first stage held fixed;
- the error model (63.7);
- 85% cardholders;
- two misspecified models.

### 63.7 The PSID-level noise arms: β 0.16–0.23, and the method does not converge there

*Superseded by 63.10: with the Jacobian recomputed at each point, typical and gross converge, at β 0.132 and 0.157.*

| last simulated point (misfit ÷ PSID se) | β | δ | ρ | R_γ | σ income |
|---|---|---|---|---|---|
| typical | 0.157 (+3.5) | 0.9987 (+5.7) | 2.23 (−1.8) | 1.038 (−0.3) | |
| gross | 0.229 (+0.2) | 0.9976 (+4.0) | 1.41 (−4.2) | 1.036 (+0.5) | |
| noise-unknown (θ and noise, §62.4) | 0.200 (+1.3) | 0.9983 (+3.7) | 2.43 (−1.4) | 1.048 (+0.4) | 0.249, box top (+7.8) |

- **None is a fit by §62.4's rule** (misfit above 3 PSID standard errors), so figures 99–100 show them hollow, with no region.
- **The floor binds none of them.** β's last points are 0.16–0.23, well above 0.10.
  - 0.7–2.4% of their linearised bootstraps fall below 0.10; with no fit, that bootstrap is not an interval.
  - So no fit reached the new floor; under 63.0's rule, the floor stays at 0.10.
- **Unlike §62.4, the failure is the method's, not the box's.**
  - The Jacobian is held at their θ, and down the β–δ ridge (δ near 0.998) it no longer predicts the statistic.
  - Typical's last two steps were predicted to move δ's statistic by 8.5 PSID standard errors each and moved it by −0.1 and +2.8. Gross's last step: 7.0 predicted, 3.0 moved.
  - Under v2, whose steps stayed nearer their θ, the predictions were off by at most 2 standard errors on moves of up to 10, and by under 1 in the last two steps.
- **Whether some θ fits couples under PSID-level noise is open.** A Jacobian recomputed at the last point (8 simulated points per arm, 16 for noise-unknown) would settle it. *(Settled in 63.10.)*
- **What does hold:** under every PSID-level arm, the population β goes well below v2's.
  - Households at their θ are read 0.05–0.09 higher than couples: typical 0.600 against 0.511, gross 0.611 against 0.558, noise-unknown 0.608 against 0.543.
  - Closing that gap along the β–δ ridge takes β to about 0.15–0.25 and δ to about 0.998.
- **Noise-unknown's income noise is again at the box top** and misses by 7.8 standard errors, as in §62.4. The model's income process plus 25% noise does not produce couples' income variation.

### 63.8 The learning curve: a denser dataset would add little

v2 members 0 and 1 trained on half the training draws, scored with the full-data members 0 and 1 on one held-out set (2,048 draws):
- 19,968 draws against 39,936;
- by run, 0.50, 0.40 and 0.55 of the main run, R_γ strip and β strip (whole shards, rounded);
- the importance weights use the counts taken, so both target the same prior.

| two-member ensemble | log q | prior variance removed: β / δ / ρ / R_γ | mean abs error ÷ prior sd | corr(mean, truth) | 90% coverage |
|---|---|---|---|---|---|
| half data | 3.427 | 0.518 / 0.463 / 0.537 / 0.468 | 0.569 / 0.582 / 0.559 / 0.582 | 0.716 / 0.680 / 0.725 / 0.653 | 0.891–0.898 |
| full data | 3.615 | 0.528 / 0.465 / 0.526 / 0.465 | 0.561 / 0.567 / 0.554 / 0.569 | 0.725 / 0.695 / 0.733 / 0.660 | 0.900–0.913 |
| gain from doubling | +0.19 | +0.010 / +0.002 / −0.011 / −0.003 | −0.008 / −0.015 / −0.005 / −0.013 | +0.009 / +0.015 / +0.008 / +0.007 | |

- **Doubling the data sharpens nothing.** The share of prior variance removed is unchanged, within ±0.011. The gain is in accuracy: log q +0.19 (members +0.18 and +0.25), errors 1–3% smaller, and correlations up by 0.007–0.015.
- **Half the data is slightly overconfident** (coverage 0.891–0.898); the full data is calibrated.
- **Against §19.5** (+0.26 log q and +0.022 in β's correlation for the doubling from 9.5k to 19k panels), this doubling buys a little less, in line with that saturating curve (its units were panels of a different model, so the two are not on one scale).
- **Another doubling would buy about +0.1 log q and +0.005 in correlation, and no sharpness.** It would take about 40,000 more draws, about 6 GPU-days at 13 s per draw.
- **So no denser dataset is needed.** What limits one household's precision is its seven waves (63.4), not the training set's size. This answers the user's question of 2026-11-02 with a measurement.

### 63.9 Reading

- **Under v2's noise model, the reference, the population estimate is a fit inside the wider box:** β 0.437 (se 0.027, 63.10), δ 0.9928, ρ 1.58, R_γ 1.042.
  - It is 1.9–2.4 times as precise as Laibson et al.'s sampling-only errors, and 4.3–5.9 times as precise as their reported ones (63.10; 63.6's Jacobian at their θ gave 2.1–3.2 and 4.5–8.1).
  - It is lower in β and ρ and higher in δ than theirs, within their reported errors (|z| ≤ 0.81). Against their sampling-only errors, β, δ and ρ are each 1.6–1.7 combined standard errors away.
- **The old box's agreement with their β was partly the floor's work.** §61.4's and §1's "replicates their β and δ to within 0.001" is superseded.
- **Under PSID-level noise, β goes to about 0.15–0.25.** The method does not converge there, because its Jacobian, held at their θ, fails far from it. Whether a θ fits is open. The noise model still decides the population β, by 0.2 or more. *Superseded by 63.10: with the Jacobian recomputed, typical and gross fit at β 0.132 and 0.157, and the noise model moves β by about 0.3.*
- **One household's β below 0.3 cannot be told apart** from the 0.3–0.4 range with seven waves: no household, simulated or PSID, has its 95th percentile below 0.3.
  - For the waves experiment this is the first thing to measure: whether longer panels resolve low β for one household.
  - The behaviour at the credit limit suggests that more waves of the same behaviour may add little there.
  - *Corrected in 64.12: at seven waves this band is no worse resolved than any other band 0.2 wide. With more waves it gains less than the rest, because those households spend most years at the limit.*
- **The data are dense enough** (63.8). The waves experiment can train on this box as it is.
- **Calibration holds in every arm on the wider box,** so the new box costs nothing in validity. In δ and R_γ it costs some precision for low-β households.

**Figures** (68/95% contours on every estimate):
- 88, 91, 94: a held-out simulated household under v2, typical and gross;
- 89, 92, 95: the PSID couple nearest the median, same arms;
- 90, 93, 96: SBC ranks, same arms;
- 97: noise-unknown's SBC on all eight targets, and each noise level's posterior mean against its truth;
- 98: PSID couples under noise-unknown, all eight targets;
- 99: Laibson et al.'s point against v2's representative θ, with typical and gross's last points;
- 100: figure 99 with noise-unknown.

**Fixes after the run** (titles only; no number changed):
- SBC figures said "1,024 uniform-prior draws" whatever the sets were. `sbc_optionA2.title` and noise-unknown's SBC title now give the draws and the β range.
- Figure 98's title said RESULTS 62; `noise_unknown.arm_head` now names the box.
- Long titles in `laibson_comparison.plot` and noise-unknown's SBC figure now wrap; figure 100's and 97's ran off the edges.
- Figures 90, 93, 96, 97 and 100 were redrawn from the saved ranks and results. Figure 98 was redrawn by rerunning its PSID step into a scratch directory; the posteriors reproduced the chain's exactly (largest difference 0).
- `--train_frac`'s help and comment now say it rounds to whole shards.

**Reproduce.**

    # their code at the five θ (configs: prefs, R_gamma, card as in the table; xjump 6000,
    # zjump 24000, pop 2000), one JSON each under outputs/audit/octave/
    octave --no-gui --eval "addpath('scripts/laibson_octave'); run_lifecycle('outputs/audit/octave/beta010.json')"
    PYTHONPATH=. .venv/bin/python scripts/audit_simulation.py --solver v2 v2_coarse \
        --runs beta010 beta010_nocard beta020_rho46 beta010_delta999 beta010_rho05 --tag low_beta
    PYTHONPATH=. .venv/bin/python scripts/audit_simulation.py --solver v2 margins --corners low_beta
    SMOKE=<dir> ./scripts/run_beta_strip.sh
    nohup setsid ./scripts/run_beta_strip.sh >> logs/beta_strip.log 2>&1 &
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_beta_strip.py
    # 63.2-63.8 read the chain's outputs: outputs/beta_strip/ (STATUS, learning curve, population),
    # outputs/optionA2v2_b010*/heldout_check.json and sbc/, outputs/psid_optionA2v2_b010*_{couples,all}/,
    # outputs/noise_unknown_b010/population.json, outputs/audit/{integrity,invariants}_betastrip_*.json

### 63.10 The Jacobian recomputed at each point: under PSID-level noise the population β is 0.13–0.16 (typical and gross converge; noise-unknown stops there with its income noise unmatched); typical's interval reaches the new floor; v2's 0.437 holds, with β's standard error 0.027, not 0.021

The user asked on 2026-11-04 for 63.7's open check: "rerun the noisy fits with the updated Jacobian".

**Method** (`laibson_comparison.py --refresh 4`, `noise_unknown.py population --refresh 4`):
- §63.6's three fixed-Jacobian steps come first, unchanged.
- Then up to four Newton steps, each with the Jacobian recomputed by central differences at the current point. That costs 8 simulated points; noise-unknown needs 9 simulations and 8 rescorings, because a noise perturbation only rescores.
- A step that does not lower the se-weighted sum of squared misfits is halved, twice at most. If none does, the refinement stops there.
- A component that a step would push past its bound is held there, and the others solve se-weighted least squares.
- The stencil's centre is moved inside the box: at the β floor it sits at 0.131, so the minus point is 0.101.
- The unsimulated last step and the 1,000-draw bootstrap use the Jacobian at the last simulated point, not the one at their θ.
- `--refresh 0` is §61–63.6's method: rerunning §63.6 from its cache reproduced `laibson_comparison_b010.json` exactly.
- Tests, in `tests/test_laibson_comparison.py`:
  - on a curved map where the fixed Jacobian stalls above 3 se, the refreshed one reaches 0.25 se;
  - a step that overshoots is halved;
  - a component at its bound is held, and only it is flagged as at the edge;
  - the stencil stays inside the box.
- Run time: the three known arms took 1 h 27 min, and noise-unknown 1 h 7 min.

| representative θ (bootstrap se) | β | δ | ρ | R_γ | last simulated point's misfit ÷ PSID se |
|---|---|---|---|---|---|
| Laibson et al. (reported se; sampling-only se) | 0.5305 (0.114; 0.050) | 0.9891 (0.0051; 0.0020) | 1.94 (0.435; 0.204) | 1.05, calibrated | |
| **v2** | **0.437** (0.027) | **0.9928** (0.0009) | **1.58** (0.085) | **1.0423** (0.0014) | ≤ 0.02 |
| 90% bootstrap | 0.394–0.479 | 0.9912–0.9940 | 1.44–1.72 | 1.0402–1.0449 | |
| **typical** | **0.132** (0.019) | **0.9991** (0.0003) | **1.95** (0.34) | **1.0382** (0.0017) | ≤ 0.18 |
| 90% bootstrap | 0.101 (the floor)–0.165 | 0.9986–0.9995 | 1.35–2.45 | 1.0353–1.0409 | |
| **gross** | **0.157** (0.011) | **0.9986** (0.0002) | **1.11** (0.079) | **1.0364** (0.0009) | ≤ 0.15 |
| 90% bootstrap | 0.139–0.175 | 0.9983–0.9989 | 0.98–1.24 | 1.0348–1.0379 | |
| noise-unknown, last simulated point (θ and noise, §62.4; no fit) | 0.143 | 0.9989 | 1.96 | 1.048 | θ ≤ 1.85; income noise 0.249, at the box top: +7.9 |

**The three known arms converge.** Every target's misfit at a simulated point is under 0.25 PSID standard errors.
- **v2.** One refreshed step took the misfit from 63.6's 0.32 se to 0.02.
- **Typical.** It took two refreshed steps; the second was halved once.
- **Gross.** It used all four steps. The first was quartered: the full step went to β 0.101, and the half step to 0.123, and neither lowered the misfit. The second was halved.

63.7's question is answered for both arms: under PSID-level noise there is a θ that fits couples, and it lies inside the box.

**Noise-unknown stops at β 0.143 without a fit.**
- **Its path.** It took three refreshed steps; the first and third were halved. Every try at a fourth (the full step, half and quarter) raised the misfit, so it stopped there.
- **Its misfit.** θ's statistics miss by up to 1.85 PSID standard errors: β +1.39, δ +1.85, ρ +1.17, R_γ +0.29. Consumption, liquid and illiquid noise match within 0.26.
- **Income noise is the obstacle.** It is held at the box top (0.249) and still misses by 7.9 standard errors, as in §62.4 and 63.7.
  - By §62.4's 3-se rule there is no fit, so figure 102 shows the point hollow.
  - It is also what holds θ back. The bounded step's least squares weighs the income statistic, which no point in the box can match.
  - So the second step's point (β 0.127) had θ within 1.45 se (sum of squares 2.8) and income at 8.3. The third traded θ's fit (sum of squares 6.8) for income's (7.9).
- **Its "one more step" is not used.** The unsimulated step (β 0.132) is the fourth step, which was simulated and rejected. So neither it nor its bootstrap (21% of it below the floor) is an estimate.
- **Where it lands.** Its β along the path, 0.127–0.143, is where typical and gross fit.

**v2's point does not move:** 0.4366 against 63.6's 0.4367. Its standard errors change, because the bootstrap now uses the Jacobian at the estimate:

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| bootstrap se, refreshed Jacobian | 0.027 | 0.0009 | 0.085 | 0.0014 |
| bootstrap se, Jacobian at their θ (63.6) | 0.021 | 0.0006 | 0.096 | 0.0015 |

- The Jacobian at the estimate is the one the sampling error goes through, so **63.6's standard errors are superseded.**
- Their sampling-only errors are now 1.9, 2.4 and 2.4 times ours (β, δ, ρ), down from 2.4, 3.2 and 2.1.
- Their reported errors are 4.3, 5.9 and 5.1 times ours, down from 5.4, 8.1 and 4.5.
- Against theirs:
  - β: z −0.80 against both errors combined, −1.65 against their sampling-only error combined with ours;
  - δ: +0.71 / +1.66;
  - ρ: −0.79 / −1.59.
- R_γ is 5.3 of our standard errors below their calibrated 1.05.
- In the bootstrap, β and δ correlate −0.94, β and ρ −0.79, and δ and ρ +0.71.
- At card share 0.5 (linearised): β 0.429, δ 0.9931, ρ 1.69.

**Under PSID-level noise, couples' representative β is 0.13–0.16, with δ 0.9986–0.9991.**
- **β** is 0.37–0.40 below theirs. That is z −3.4 (typical) and −3.3 (gross) against their reported errors combined with ours, and −7.4 / −7.3 against their sampling-only errors combined with ours.
- **δ** is 0.010 above theirs (z +2.0 / +1.9 against reported).
- **ρ:** typical's 1.95 is theirs (z +0.02); gross's 1.11 is lower (z −1.9).
- **R_γ** is 1.036–1.038.
- **The two arms agree on β, δ and R_γ, not on ρ:** 1.95 against 1.11, 2.5 of typical's standard errors apart.
- **β and δ trade off along one ridge** (bootstrap correlation −0.93 / −0.97). The short-run discount factor βδ is 0.13 / 0.16, against their 0.52.

**Typical's interval reaches the new floor.**
- 7.2% of its bootstrap falls below β 0.101 and is clipped there, so its 90% interval starts at the floor.
- The point itself is 0.03 above the floor.
- Gross's bootstrap does not reach it: its lowest draw is 0.125.
- **Under 63.0's rule this is reported, and the floor is not extended again without the user.**

**Precision under PSID-level noise:**
- β and δ are more precise than under v2. Their sampling-only errors are 2.6 (typical) and 4.6 (gross) times ours in β, and 7.9 and 12.7 in δ.
- **Typical's ρ is less precise than their sampling-only error:** se 0.34, against their sampling-only 0.20 (reported 0.44). Gross's ρ is 2.6 times more precise than their sampling-only error.

**Why the fixed Jacobian failed (63.7).** At the fit, the β column differs most from the one at their θ. In PSID standard errors per unit of β:

| | couples' mean δ estimate, at the fit | at their θ | couples' mean β estimate, at the fit | at their θ |
|---|---|---|---|---|
| typical | 296 | 82 | 248 | 112 |
| gross | 423 | 84 | 312 | 115 |

So couples' mean δ estimate responds to β 3.6–5.0 times as steeply as the fixed Jacobian said, and their mean β estimate 2.2–2.7 times. Those are the δ predictions 63.7 found wrong.

**What it rests on**, besides §61.4's list (one θ for everyone, the first stage fixed, 85% cardholders, two misspecified models):
- **A root, not the root.** The fit matches four statistics with four parameters, and the root was found from their θ along one path. No other start was tried, so another root elsewhere in the box is not excluded.
- **Couples differ.** With heterogeneity, a one-θ estimate depends on the statistic matched (§61.4). Here it sits where one household's β is not resolved (63.4). The fit there rests on how the network's average reading responds to the population's θ, which the simulation measures directly; it does not rest on resolving any household.
- **The noise model.** It now moves the population β by 0.28–0.31: v2's 0.437 against 0.13–0.16. That is 10–11 of v2's standard errors, and larger than 63.7's estimate of "0.2 or more".

**Reading.**
- **Every PSID-level noise arm puts the population β at 0.13–0.16, with δ near 0.999.** Typical and gross are fits, and noise-unknown's path ends there. The PSID-level arms are the noise that the noise-estimating network reads in couples (§62.3).
- **Under v2's noise, the reference, the estimate is unchanged at 0.437.** It is now 1.9–2.4 times as precise as their sampling-only errors.
- **The population claim therefore splits by noise model:**
  - under v2's noise, within their errors and more precise;
  - under PSID-level noise, more precise in β and δ, and 0.37–0.40 below their β (z about −3.3 against their reported errors);
  - typical's ρ is less precise than their sampling-only error.
- **Typical's interval reaching the floor of 0.10 is the user's call.** The floor would have to go lower for that arm's interval to be read in full.
  - *Decided 2026-11-05 (user): "keep the floor at 0.10".* Typical's interval is reported as clipped at the floor.

**Figures** (68/95% contours):
- 101: Laibson et al.'s point against the refreshed fits of v2, typical and gross;
- 102: figure 101 with noise-unknown.

**Fixes after the run:**
- **The standard-error panel's axis.** Its log axis started at 0.05 of their reported error, so typical's and gross's δ errors (0.06 and 0.04 of theirs) fell below it and showed no bar. It now starts at half the smallest ratio.
- **Noise-unknown's `at_box_edge`** read True for all eight targets.
  - It compared the estimate with the plain Newton step, which differs in every component once a bounded step holds one.
  - Both scripts now flag the components that sit on a box edge (`laibson_comparison.at_edge`). Under clipping this matches the old flag, so earlier results are unchanged; the test is `test_only_the_held_component_is_flagged_at_the_edge`.
- **Regenerated from the cached simulations.** Both result files and figures 101–102 were regenerated this way. Every number reproduced, and the only change is that flag: income noise alone is at the box edge.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python scripts/laibson_comparison.py --arms --refresh 4 \
        --cache outputs/laibson_comparison --out outputs/beta_strip/laibson_comparison_b010_refresh.json \
        --figure figures/101_laibson_comparison_b010_refresh.png \
        --arm v2_b010 outputs/optionA2v2_b010 outputs/psid_optionA2v2_b010_couples \
        --arm typical_b010 outputs/optionA2v2_b010_noise_typical outputs/psid_optionA2v2_b010_noise_typical_couples \
        --arm gross_b010 outputs/optionA2v2_b010_noise_gross outputs/psid_optionA2v2_b010_noise_gross_couples \
        --title "Laibson et al.'s MSM point against PSID couples' representative θ, the box with the β strip down to 0.1, the Jacobian recomputed at each Newton point (RESULTS 63.10)"
    PYTHONPATH=. .venv/bin/python scripts/noise_unknown.py population --refresh 4 \
        --run outputs/optionA2v2_b010_noise_unknown --tag unknown_b010 --root outputs \
        --psid_name psid_optionA2v2_b010_noise_unknown --known v2_b010 gross_b010 \
        --out outputs/noise_unknown_b010 --result population_refresh.json --sim_cache outputs/laibson_comparison \
        --with_arms outputs/beta_strip/laibson_comparison_b010_refresh.json \
        --figure figures/102_population_noise_arms_b010_refresh.png \
        --title "Laibson et al.'s MSM point against PSID couples' representative θ under each noise arm, the box with the β strip down to 0.1, the Jacobian recomputed at each Newton point (RESULTS 63.10; unknown: θ and noise fitted together)"
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_laibson_comparison.py

## 64. The waves experiment: from 7 to 20 waves one household's data carry 2.1–2.3 times the information and 44% of pairs can be ordered instead of 26%, all calibrated; β below 0.3 gains less than the rest of the box (64.12); PSID couples' population standard error falls by 19–72% depending on how much of it is couples differing

*64.0–64.1 are the launch record, written before the run; the results are 64.2–64.11; 64.12 corrects the reading of low β (2026-11-07).*

**Decisions (user, 2026-11-05).**
- "let's plan the waves experiment with plan mode." The plan was approved as it stands here.
- **Every window lies inside the same ages** (24–64), so longer windows start earlier: "Same age range … and try Run forward later if the result is weird."
  - The alternative was to keep PSID couples' start ages (24–45) and run forward to 83. It is the fallback, if these results look odd.

**Why the age range is matched.** SIMULATOR_SPEC §6.1.2 found that the 7- against 10-wave comparison had confounded length with depth into life.

**Retirement is not a regime switch in the model.** Laibson et al.'s `retireage = 64` is used only by their income-split robustness option (`LifecycleSim.m` lines 88–127, read in their package). The baseline income is one cubic age profile from 20 to 90. So the bound keeps windows out of the old ages, where rising mortality in the backward induction and the falling income profile drive decumulation, and where the forward pass, which has no mortality (their design, SIMULATOR_SPEC §4), describes survivors only.

### 64.0 Design

**The arms.** Everything is v2 on the box with the β strip (§63, §1):
- v2's noise;
- logit β on [0.10, 1], logit R_γ;
- the three runs (main, R_γ strip, β strip) and their weights;
- 5 members per arm, seeds 0–4.

Only the window changes. Its last wave starts by 63, so it holds the stocks at the start of 64 and the flows of 63: start ∈ U{24 … 65 − 2n} (`waves_experiment.start_high`).

| arm | waves (years) | start ages | output |
|---|---|---|---|
| w07 | 7 (14) | 24–51 | `outputs/waves/w07/` |
| w10 | 10 (20) | 24–45 | `outputs/waves/w10/` |
| w14 | 14 (28) | 24–37 | `outputs/waves/w14/` |
| w20 | 20 (40) | 24–25 | `outputs/waves/w20/` |

- **v2_b010 stays §1's model for PSID** (start 24–45). w07 is the 7-wave point on the matched range.
- **w07 also scores PSID couples and all 889**, to check that the wider start range leaves PSID's seven waves where v2_b010 put them.
- **No new data.** The stored panels cover ages 20–90, so every window is cut from the existing shards. Held-out and SBC sets are §63's.

**Measures, per arm:**
- **Calibration** (the gate): held-out and SBC 90% coverage, 0.88–0.92.
- **One household:**
  - share of prior variance removed;
  - median posterior sd;
  - held-out log q (the same draws in every arm, as in SIMULATOR_SPEC §6.1.2);
  - correlation of posterior mean with truth.
- **Telling households apart** (SBC households, truth known):
  - one household's 90% interval against the 5–95% range of households' means;
  - pairs ordered at p ≥ 0.9, and the share of those that are right;
  - households sharing θ falsely ordered.
- **Low β:** §63.4's table by true β, including the share whose 95th percentile is below 0.3.
- **The population:** the representative θ's standard error for 409 households at θ₀, v2_b010's PSID estimate (0.437, 0.9928, 1.58, 1.042), with 85% cardholders.
  - It uses §61/63.10's statistic and a Jacobian by central differences at θ₀, with common random numbers: 9 simulations, each keeping its annual panels, from which every arm cuts its own windows.
  - The households share θ₀, so this understates PSID's standard error (couples differ, §60). The ratio across waves is the result.
  - v2_b010 is scored on the same households too, to scale PSID's 7-wave standard error into a projection. *Corrected in 64.8:* the single projection assumed that couples' differences shrink with waves; two cases are reported.
- **Underfitting:** each member's loss curves (new `training_summary.json`). If training loss is still falling while validation has stopped, I report it and ask before adding a wider-embedder arm. *Corrected in 64.9:* that is what every early-stopped run looks like; the test of capacity is whether the two losses end flat with no gap.

**Figures** (68/95% contours on every estimate):
- 104: precision against waves;
- 105: one held-out simulated household, the same panel from age 24, under each arm;
- 106: the population's 68/95% regions against Laibson et al.'s;
- 107–110: SBC ranks per arm.

**Code.**
- **`optionA.py`**
  - `train --start_high` records the start range in the members' `window`.
  - `window_of(cfg)` reads a run's window back, falling back to `WINDOW` for older configs.
  - `windows` / `windows_raw` take `window=`; by default every earlier call is bit-identical.
  - `load_members` reads the window length from the members, and refuses members whose windows differ.
  - `training_summary.json` keeps the loss curves and epoch times.
- **`sbc_optionA2`, `check_optionA2_heldout`, `plot_optionA2_households`** cut the members' own windows. `check_optionA2_heldout --psid` may be empty.
- **`laibson_comparison.simulate(..., return_panel=True)`** adds the annual panels; its default output is unchanged.
- **`household_resolution`'s** measures are reused on each arm's SBC households.
- **New:**
  - `scripts/waves_experiment.py` (start ages, population, measures, figures);
  - `scripts/run_waves.sh` (the chain);
  - `tests/test_waves_experiment.py` (14 tests, 3 of them on v2's shards).

### 64.1 Gates before launch

All pass. Commands are under *Reproduce*.

1. **Tests.**
   - The whole suite passes with the GPU hidden: 579 passed, 37 skipped. That run had the new tests in place of `tests/test_waves.py`'s 17 wave-aggregation tests, which the first commit overwrote; restored, they pass with the new file's 14 (31). With the card visible, the 14 files with GPU tests pass: 135.
   - New: `tests/test_waves_experiment.py` (14) and the edge flag's test (§63.10).
   - **Existing runs evaluate exactly as before.**
     - v2_b010's held-out check and SBC, rerun through the new code, are identical in every field and every array.
     - `laibson_comparison.simulate` at their θ returns its cached output exactly. Windows recut from the panels it now also returns reproduce its windows exactly.
2. **The windows against the stored panels, read by hand** (`test_every_arms_windows_are_the_stored_panels_read_by_hand`). One held-out shard per run (main, R_γ strip, β strip), each arm's windows, every 97th household. Each wave's stocks are the panel's at the start of the wave's second year, and its flows the year before (flow_lag 1).
   - 0 mismatches.
   - Start ages span 24–51, 24–45, 24–37 and 24–25 (28, 22, 14 and 2 values).
   - The last wave's age is at most 64 in every arm.
3. **Smoke run of the whole chain** (`SMOKE=<dir> scripts/run_waves.sh`: 1 member per arm, 1 epoch on one shard per run, 500 draws).
   - Every stage ran to `DONE` in 29 minutes, and every table and figure 104–110 filled.
   - The 9 population simulations it made at θ₀ are kept for the run; they are the same simulations by construction.
   - In it, v2_b010's 7-wave population se on households sharing θ₀ was 0.016 against PSID couples' 0.027. That 1.65 is what couples' differences, and anything else the simulation lacks, add (couples spread 1.4–2.0 times as much as households sharing θ, §1). 64.8 splits it out.
4. **Timing**, one epoch per arm on the full training data (`optionA.py train --max_epochs 1`), alone on the card.
   - 58–63 s per epoch at every length: the cost does not grow with the window.
   - Peak GPU memory 0.9–1.7 GB.
   - After two epochs the validation loss already falls with length: 4.10, 3.71, 3.41 and 2.80 (unweighted, in flow space, indicative only).

### The chain

About 11–12 hours, from gate 4: about 1 h per member two at a time (v2_b010 trained 52 epochs in 61 min), so about 10 h for 20 members, then about 1.5 h of evaluation.
1. **Training,** 2 members at a time: w07, w10, w14, w20, seeds 0–4.
2. **Per arm:** held-out check; SBC on the set plus the strip (figures 107–110); for w07, PSID couples and all 889.
3. **The population:** `waves_experiment.py population --with_psid_arm`.
4. **The measures and figures 104–106,** then `DONE`.

**If the results look odd,** I report them and propose the run-forward arms (the user's fallback). Nothing more runs without the user.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python -m pytest tests/test_waves_experiment.py
    SMOKE=<dir> ./scripts/run_waves.sh
    nohup setsid ./scripts/run_waves.sh >> logs/waves.log 2>&1 &

### 64.2 The run

`run_waves.sh` ran from 2026-11-05 05:59 to 18:09 UTC and reached `DONE`; no stage failed (`outputs/waves/STATUS`).
- **Training:** 20 members in 11.7 h, two at a time. Each stopped on validation loss after 43–71 epochs, 51–93 minutes. Longer windows train more epochs before stopping (64.9).
- **Evaluation:** per arm, the held-out check (2,048 draws) and SBC (1,312 draws, 16 households each: 20,992 households); for w07, PSID couples and all 889. Then the population (9 simulations at θ₀, 5 arms × 9 scorings), the measures and figures 104–110.
- `waves_experiment.py measures` and `figures` were rerun after the chain, from its outputs, with the additions of 64.8–64.10 (`logs/waves_measures_2.log`). Every number the chain printed is unchanged.

### 64.3 Calibration: every arm passes

| 90% coverage, held-out / SBC | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| β | 0.900 / 0.904 | 0.917 / 0.907 | 0.914 / 0.908 | 0.922 / 0.912 |
| δ | 0.902 / 0.894 | 0.908 / 0.901 | 0.892 / 0.895 | 0.912 / 0.902 |
| ρ | 0.910 / 0.904 | 0.918 / 0.901 | 0.906 / 0.903 | 0.908 / 0.906 |
| R_γ | 0.906 / 0.888 | 0.902 / 0.894 | 0.897 / 0.893 | 0.907 / 0.896 |

- **SBC coverage is 0.888–0.912 in every arm,** inside the 0.88–0.92 band.
- **Held-out coverage is 0.892–0.922.** One cell is outside the band: β at 20 waves, 0.922 (2,048 draws, binomial se 0.007). It errs on the wide side, so if anything 20 waves' precision is understated.
- **SBC rank tests,** one household per draw: KS p 0.30–1.00 (β), 0.058–0.87 (δ), 0.47–0.93 (ρ).
  - R_γ's are 0.0003, 0.099, 0.002 and 0.004. As in §63.5, R_γ is shared by the 16 draws of a block, so its ranks are not independent and the test overstates its evidence. *(Corrected in 66.3: the test takes one draw per block, 82 independent ranks, so it does not overstate. The arms share those 82 values; the low p is open.)*
  - R_γ's coverage interval contains 0.90 in every arm (0.849–0.925).
  - R_γ's rank ECDF touches the one-per-draw band at 7 waves and crosses it at 20 (−0.049 against ±0.038, figures 107 and 110), under the same caveat.
- **At the box's edge,** households with true β ≥ 0.95 are covered 0.60, 0.64, 0.68 and 0.70. Coverage by true value need not be 0.90 (§62.6); it rises as the prior pulls less.

### 64.4 One household: precision grows steadily and has not levelled off by 20 waves

| | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| held-out log q | 3.648 | 4.410 | 4.985 | 5.690 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.504 / 0.469 / 0.523 / 0.470 | 0.578 / 0.542 / 0.592 / 0.552 | 0.627 / 0.607 / 0.639 / 0.608 | 0.695 / 0.652 / 0.704 / 0.675 |
| the data's information ÷ 7 waves' (Gaussian reading) | 1 | 1.32–1.39 | 1.62–1.75 | 2.12–2.34 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.714 / 0.689 / 0.735 / 0.687 | 0.787 / 0.754 / 0.792 / 0.743 | 0.808 / 0.780 / 0.807 / 0.781 | 0.842 / 0.817 / 0.843 / 0.824 |
| median posterior sd (SBC): β | 0.181 | 0.168 | 0.154 | 0.138 |
| δ | 0.0327 | 0.0298 | 0.0263 | 0.0233 |
| ρ | 0.888 | 0.826 | 0.763 | 0.692 |
| R_γ | 0.0097 | 0.0083 | 0.0067 | 0.0053 |

- **Every measure improves at every step, for every parameter.** Held-out log q gains 2.0 nats from 7 to 20 waves (the same held-out θ draws in every arm). β's correlation with the truth rises from 0.71 to 0.84.
- **The information grows almost in proportion to the waves.**
  - Read as Gaussian, a share s of prior variance removed means the data carry s/(1 − s) times the prior's precision. From 7 to 20 waves (2.9 times the waves) that grows 2.24 (β), 2.12 (δ), 2.17 (ρ) and 2.34 (R_γ) times.
  - So each wave beyond the seventh adds 0.60–0.72 of what an average one of the first seven does.
  - Per wave, the last step (14 to 20) adds 15–23% less than the first (7 to 10) for β, ρ and R_γ, and half as much for δ. The gain is slowing, but it has not stopped.
- **The posterior sd falls more slowly** than the information grows: β by 24%, ρ by 22%, δ by 29%, R_γ by 45%. The sd goes with the square root of the total precision, which includes the prior's: at 7 waves the prior holds half of it, at 20 a third. For β the Gaussian reading gives 0.78 for the 0.76 measured.

### 64.5 Telling households apart

SBC households, truth known; they span the whole prior box, wider than PSID couples do.

| | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| one 90% interval ÷ 5–95% range of means: β / δ / ρ / R_γ | 1.09 / 1.06 / 1.03 / 0.84 | 0.96 / 0.92 / 0.92 / 0.68 | 0.85 / 0.79 / 0.82 / 0.53 | 0.72 / 0.68 / 0.70 / 0.40 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.26 / 0.25 / 0.26 / 0.24 | 0.32 / 0.31 / 0.32 / 0.30 | 0.37 / 0.37 / 0.37 / 0.37 | 0.44 / 0.43 / 0.43 / 0.45 |
| of which right | 0.95–0.97 | 0.96–0.97 | 0.96–0.97 | 0.97–0.98 |
| households sharing θ falsely ordered: β / δ / ρ / R_γ | 0.014 / 0.026 / 0.009 / 0.045 | 0.028 / 0.037 / 0.017 / 0.050 | 0.036 / 0.049 / 0.023 / 0.062 | 0.046 / 0.059 / 0.035 / 0.076 |
| households with ≥ 1 / ≥ 2 of 4 parameters outside their central 95% | 0.173 / 0.035 | 0.163 / 0.038 | 0.162 / 0.040 | 0.153 / 0.039 |

- **At 20 waves, 43–45% of pairs can be ordered, against 24–26% at 7,** and the ordered pairs are right more often (97–98%).
- **One household's interval becomes narrower than the spread of households:** β's from 1.09 times the 5–95% range of means to 0.72.
- **Households sharing θ are falsely ordered more often** (β: 1.4% to 4.6%). That is what calibrated posteriors do as the prior pulls less.
  - Two households with the same θ have posterior means that differ by noise. When the prior shrinks those means less, the gap reaches p ≥ 0.9 more often.
  - With no prior at all, in a Gaussian model, 20% of such pairs would. The rising share of ordered pairs that are right shows the orderings remain trustworthy.
- **The joint tail does not grow with length:** 3.5–4.0% of households have two or more parameters outside their 95% interval in every arm. That is 1.4% if the four were independent; posterior errors correlate across parameters (β with ρ, §1).

### 64.6 Low β: still not resolved for one household at 20 waves

*Corrected in 64.12 (2026-11-07). The table stands. The correlation below 0.3 is a within-band correlation; every band 0.2 wide has a similar one. Measured like for like, β below 0.3 is resolved as well as the rest of the box at seven waves. With more waves it gains less: its 90% interval narrows 16% by 20 waves, against 32% at the top. The curve is slower, not flat.*

| true β: mean posterior mean / 90% coverage / share whose 95th percentile is below 0.3 | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| 0.1–0.2 | 0.359 / 0.752 / 0.000 | 0.343 / 0.781 / 0.000 | 0.329 / 0.788 / 0.002 | 0.307 / 0.815 / 0.014 |
| 0.2–0.3 | 0.393 / 0.937 / 0.000 | 0.372 / 0.935 / 0.000 | 0.359 / 0.940 / 0.001 | 0.338 / 0.951 / 0.004 |
| 0.3–0.4 | 0.439 / 0.941 / 0 | 0.420 / 0.952 / 0 | 0.409 / 0.951 / 0 | 0.386 / 0.963 / 0 |
| 0.4–0.6 | 0.515 / 0.969 / 0 | 0.503 / 0.955 / 0 | 0.502 / 0.948 / 0 | 0.484 / 0.949 / 0 |
| 0.6–0.8 | 0.626 / 0.955 / 0 | 0.635 / 0.942 / 0 | 0.646 / 0.929 / 0 | 0.650 / 0.915 / 0 |
| 0.8–1.0 | 0.735 / 0.830 / 0 | 0.762 / 0.851 / 0 | 0.787 / 0.868 / 0 | 0.808 / 0.874 / 0 |
| corr(mean, truth) below β 0.3 | 0.239 | 0.222 | 0.239 | 0.254 |

- **This is the flat curve.** Forty years of one household's data do not tell β 0.15 from 0.35. *(Withdrawn, 64.12: the network ranks β 0.1–0.2 against 0.3–0.4 the right way round 0.70 of the time at 7 waves and 0.74 at 20.)*
  - Below 0.3, posterior means correlate 0.22–0.25 with the truth at every length.
  - At true β 0.1–0.2, the mean posterior mean falls only from 0.36 to 0.31, and 1.4% of households have their 95th percentile below 0.3 at 20 waves (none at 7).
- **It is a property of the model, not of the panel's length.** §63.4 traced it to behaviour at the credit limit: below 0.3, cardholders sit at the limit and households without a card live hand to mouth, so many (β, δ, ρ) give the same panel. More waves of the same behaviour add little. CONCLUSION_DIRECTION item 3 anticipated this, and the conclusion says so. *(Corrected, 64.12: what holds is that cardholders mostly at the limit barely sharpen with more waves, sd 0.179 → 0.160 against 0.177 → 0.109 for those rarely there, and below 0.3 that is 63–67% of them.)*
- **Above 0.3 the means follow the truth more closely with length:** at true β 0.8–1.0 they rise from 0.74 to 0.81. Coverage at both ends rises (0.75 to 0.82 at 0.1–0.2; 0.83 to 0.87 at 0.8–1.0) as the pull to the box's centre weakens.

### 64.7 PSID: the 7-wave arm on the matched range agrees with v2_b010

w07 (start 24–51) and v2_b010 (start 24–45, §1) on the same PSID panels, uncorrected:

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| couples (409): median of means, v2_b010 / w07 | 0.4801 / 0.4832 | 0.9867 / 0.9877 | 2.539 / 2.685 | 1.0571 / 1.0573 |
| couples: correlation of means, couple by couple | 0.950 | 0.960 | 0.928 | 0.957 |
| couples: median posterior sd, v2_b010 / w07 | 0.183 / 0.185 | 0.0123 / 0.0113 | 0.928 / 0.956 | 0.0102 / 0.0101 |
| all 889: median of means, v2_b010 / w07 | 0.6010 / 0.6019 | 0.9856 / 0.9860 | 2.435 / 2.535 | 1.0563 / 1.0544 |
| all 889: correlation of means | 0.956 | 0.951 | 0.941 | 0.942 |

- **The wider start range leaves PSID's seven waves where §1 put them.**
  - Medians move by at most 0.003 in β, 0.001 in δ and 0.002 in R_γ.
  - ρ moves by +0.15 for couples and +0.10 for all 889, a sixth of a posterior sd.
  - Posterior widths are the same.
- **So w07 is a fair 7-wave anchor for the curve,** and PSID's couples sit at its left end (figure 104).
- On households sharing θ₀, the two give the same population se (β 0.0158 and 0.0163, 64.8).

### 64.8 The population: households sharing θ₀ gain a lot; PSID couples gain less

**409 households sharing θ₀** (85% cardholders; `waves_experiment.py population`):

| | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| se: β | 0.0158 | 0.0119 | 0.0074 | 0.0044 |
| δ | 0.0005 | 0.0004 | 0.0003 | 0.0002 |
| ρ | 0.060 | 0.042 | 0.032 | 0.024 |
| R_γ | 0.0009 | 0.0006 | 0.0005 | 0.0004 |
| se ÷ 7 waves': β / δ / ρ / R_γ | 1 | 0.75 / 0.80 / 0.70 / 0.71 | 0.47 / 0.57 / 0.54 / 0.61 | 0.28 / 0.41 / 0.40 / 0.47 |

- **At 20 waves the standard error is 0.28–0.47 of 7 waves'.** That is a much faster fall than one household's posterior sd, for two reasons, both in `population.json`:
  - one household's posterior mean scatters less (β's sd 0.122 to 0.071);
  - the mean of the posterior means follows θ more closely as the prior pulls less, so less is lost in inverting it. The Jacobian's diagonal for ρ rises from 0.72 to 1.19, and for R_γ from 0.49 to 0.99.
- **v2_b010 on the same households** gives 0.0163 (β), 0.0006, 0.065 and 0.0009, against w07's 0.0158, 0.0005, 0.060 and 0.0009. The matched range changes nothing at 7 waves.

**Correction to the launch plan's projection.** PSID couples' 7-wave standard error (§63.10: β 0.0269) is larger than households sharing θ₀ give (0.0163). The difference is the remainder, `V_PSID − V_hom(v2_b010)`.
- **It is positive definite** (smallest eigenvalue 1.9×10⁻⁸). It carries 63% of β's variance, 58% of δ's, 41% of ρ's and 63% of R_γ's.
- **It is what simulated households sharing θ₀ lack:** chiefly couples' differences (they spread 1.4–2.0 times as much as households sharing θ, §1), and possibly noise beyond v2's model (§62.3).
- **Couples' differences do not shrink with waves.** To first order they enter the representative θ as their own spread in θ, which more waves do not narrow. That holds exactly if each couple's posterior mean follows its own θ as the population's does (the Jacobian).
- **The plan's projection,** PSID's se times the homogeneous ratio, assumes the remainder shrinks like noise. Both cases are now reported (`waves_experiment.psid_scale`):
  - (a) the remainder shrinks like the noise;
  - (b) the remainder is held at its 7-wave size.

| PSID couples (409), se (a) / (b) | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| β | 0.0269 | 0.0201 / 0.0246 | 0.0126 / 0.0227 | 0.0074 / 0.0219 |
| δ | 0.0009 | 0.0007 / 0.0008 | 0.0005 / 0.0007 | 0.0004 / 0.0007 |
| ρ | 0.085 | 0.059 / 0.071 | 0.046 / 0.064 | 0.034 / 0.060 |
| couples to match Laibson et al.'s sampling-only se: β / δ / ρ | 117 / 73 / 70 | 66–98 / 46–62 / 35–49 | 26–84 / 23–52 / 20–41 | 9–77 / 12–48 / 11–35 |

- **At 20 waves, couples' β se falls by 72% under (a) and by 19% under (b).** δ falls by 59% or 19%, ρ by 60% or 29%.
- **Case (b) is the nearer one if the remainder is mostly couples' differences,** as §1's heterogeneity table suggests for β and R_γ. It is first-order; measuring it directly needs a simulated population whose θ differ as couples' do (64.11).
- **So for the population, more waves help less than the households-sharing-θ curve suggests.**
  - With 409 couples, the precision of the representative θ is limited by how much couples differ, and only more couples reduce that. More waves mainly sharpen each household.
  - Under both cases the estimate stays more precise than Laibson et al.'s. Couples' β se is 0.53 of their sampling-only se at 7 waves, and 0.15 (a) to 0.44 (b) at 20.
- **Figure 106** shows PSID couples' 7-wave region (§63.10) and its 20-wave region under (b), beside the households sharing θ₀. Couples' region barely shrinks.

### 64.9 Training: no arm is short of capacity

| each arm's 5 members | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| epochs | 43–50 | 46–61 | 49–65 | 58–71 |
| training loss, slope over the last 5 epochs (mean) | −0.011 | −0.011 | −0.010 | −0.010 |
| validation loss, slope over the last 5 epochs (mean) | +0.005 | +0.005 | +0.002 | +0.009 |
| training − validation loss at the end (mean) | −0.55 | −0.64 | −0.59 | −0.71 |
| best validation loss (mean) | 3.28 | 2.65 | 1.98 | 1.24 |
| minutes per member (mean) | 56 | 66 | 69 | 82 |

- **Every member stopped on validation loss** with training loss still falling, ending 0.55–0.71 below validation.
- **The launch plan's test was mis-stated.** "Training loss still falling while validation has stopped" is what every early-stopped run looks like, and every member of every arm meets it.
  - A network short of capacity would end with both losses flat and no gap. These end with a gap: the networks fit their training households better than new ones, so capacity is not the limit.
  - No wider-embedder arm is indicated. `underfit`'s docstring, which carried the same mistake, is corrected.
- **The gap grows a little with length** (0.55 at 7 waves, 0.71 at 20). So the longer arms may gain a little more from more training data than §63.8 measured at 7 waves (+0.19 log q per doubling). If anything, 20 waves' precision is slightly understated.

### 64.10 One household (figure 105)

The held-out household nearest θ₀ (draw 31833, picked by a rule fixed before the run), with its panel from age 24 under each arm and the noise drawn once.
- **Its regions move, not only narrow.** At 7 and 10 waves the truth is inside every marginal. At 14 and 20 waves its rank is 0.018 and 0.035 in ρ, and 0.004 and 0.001 in R_γ (δ 0.988 at 20; printed by `figures`). Its later waves, ages 38–63, pull ρ and R_γ up.
- **That is the 4% tail, not a defect.** Across SBC households, 3.5–4.0% have two or more parameters outside their 95% interval at every length (64.5). The household is kept as chosen.
- The δ axis now shows the whole box (0.85–1) in both panels; the chain's version had cut the β–δ panel at 0.90.

### 64.11 Reading

- **One household: more waves sharpen every parameter, steadily, and the curve has not levelled off at 20 waves.**
  - From 7 to 20 waves the data carry 2.1–2.3 times the information, the share of pairs that can be ordered rises from 26% to 44%, and every arm stays calibrated.
  - This supports CONCLUSION_DIRECTION's "with more waves it might predict much more precisely", measured on simulated households under our model.
- **β below 0.3 gains less than the rest of the box** (64.12; this read "that curve is flat").
  - At seven waves it is resolved as well as anywhere.
  - By 20 waves its 90% interval has narrowed 16%, against 32% at the top, because those households spend most years at the borrowing limit.
- **The population gains less than households sharing θ suggest.** With 409 couples their differences dominate: β's se falls from 0.027 to 0.022 at 20 waves under (b), or to 0.007 under (a). More couples, not more waves, is what narrows it. Under both cases the population estimate stays more precise than Laibson et al.'s.
- **None of this looks odd, so the run-forward fallback is not needed.**
  - The curves are smooth and monotone, every arm is calibrated, and w07 reproduces §1's PSID results.
  - The fallback (PSID's start ages, run forward to 83) remains available if the curve is wanted at PSID's own ages.
- **Caveats (CONCLUSION_DIRECTION):** these are simulated households under our model. Real longer panels also bring attrition, changes of household head and more measurement error.
- **Proposed, not run:** a simulated population whose θ differ as PSID couples' do, scored by each arm. It would measure case (a) against (b) directly.
  - It needs about 409 lifecycle solves, a few GPU-hours.
  - It also needs a choice of how to spread θ, for example couples' posterior means (too narrow) or one posterior draw per couple (too wide), as a bracket.

**Figures:**
- 104: precision against waves; panel (d) shows PSID couples' population se in both cases against the households sharing θ₀;
- 105: one held-out household under each arm, 68/95%;
- 106: the population's 68/95% regions against Laibson et al.'s;
- 107–110: SBC ranks per arm.

**Reproduce** (from the chain's outputs):

    PYTHONPATH=. .venv/bin/python scripts/waves_experiment.py measures      # the tables of 64.3-64.9
    PYTHONPATH=. .venv/bin/python scripts/waves_experiment.py figures       # 104-106, and 105's ranks
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_waves_experiment.py tests/test_waves.py

### 64.12 Correction: at seven waves, one household's β below 0.3 is resolved like the rest of the box; with more waves it gains less, because those households spend most years at the borrowing limit

**Asked by the user (2026-11-06):** "the beta below 0.3 is not predictable even its just simulated data? are the kodels not able to learn below 0.3 beta?" `scripts/low_beta_check.py` checks the reading of 63.4 and 64.6 on each arm's SBC households. The truth is known and the prior is uniform on the box. It runs on CPU, with no new training.

**What 63.4 and 64.6 said, and what was wrong with it:**
- **"Below 0.3, posterior means correlate 0.25 with the truth (0.73 over the whole box)."** That compares a correlation inside a band 0.2 wide with one over a box 0.9 wide. Any band 0.2 wide gives 0.20–0.24 at seven waves (table below).
- **"No household has its 95th percentile below 0.3."** With a 90% interval 0.5–0.6 wide, that is near zero anywhere. At the top, 0.9% of households at true β 0.9–1.0 have their 5th percentile above 0.8.
- **"Cardholders sit at the credit limit and households without a card live hand to mouth, so many (β, δ, ρ) give the same panel."** This generalised from gate 2's single θ at β 0.10 (δ 0.95, ρ 2.0). Across the strip, behaviour keeps moving with β.
- **"The flat curve."** The correlation inside the band does stay at 0.22–0.25. But the band's intervals narrow and its ranking improves with waves, only more slowly than higher up.

**Bands of true β, 0.2 wide** (SBC households, 4,600 or more per band; corr(posterior mean, truth) / median posterior sd / median 90% width):

| true β | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| 0.1–0.3 | 0.239 / 0.186 / 0.590 | 0.222 / 0.176 / 0.558 | 0.239 / 0.169 / 0.534 | 0.254 / 0.157 / 0.498 |
| 0.3–0.5 | 0.230 / 0.188 / 0.600 | 0.239 / 0.177 / 0.567 | 0.286 / 0.166 / 0.531 | 0.314 / 0.151 / 0.485 |
| 0.5–0.7 | 0.203 / 0.183 / 0.588 | 0.236 / 0.171 / 0.552 | 0.267 / 0.155 / 0.504 | 0.324 / 0.142 / 0.462 |
| 0.7–0.9 | 0.196 / 0.172 / 0.556 | 0.242 / 0.155 / 0.500 | 0.278 / 0.138 / 0.446 | 0.336 / 0.122 / 0.397 |
| 0.8–1.0 | 0.236 / 0.160 / 0.509 | 0.261 / 0.141 / 0.448 | 0.288 / 0.124 / 0.396 | 0.370 / 0.108 / 0.347 |

**The network's ranking of bands 0.2 apart:** the probability that a household from the higher band has the higher posterior mean. 0.5 is a coin flip.

| bands | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|
| 0.1–0.2 vs 0.3–0.4 | 0.696 | 0.707 | 0.723 | 0.740 |
| 0.3–0.4 vs 0.5–0.6 | 0.695 | 0.717 | 0.739 | 0.771 |
| 0.5–0.6 vs 0.7–0.8 | 0.708 | 0.738 | 0.769 | 0.811 |
| 0.7–0.8 vs 0.9–1.0 | 0.725 | 0.764 | 0.797 | 0.846 |
| edge yardstick: true β 0.1–0.2 with 95th percentile below 0.3 / true β 0.9–1.0 with 5th percentile above 0.8 | 0.000 / 0.009 | 0.000 / 0.029 | 0.002 / 0.068 | 0.014 / 0.133 |

- **At seven waves, β below 0.3 is resolved as well as anywhere in the box.**
  - Its ranking is 0.70, against 0.70–0.73 for the other bands.
  - Its posterior sd is 0.186, against 0.160–0.188.
- **More waves help it less.** From 7 to 20 waves its ranking rises by 0.044 and its 90% interval narrows by 16%. At the top of the box the figures are 0.12 and 32%.

**Behaviour below 0.3 keeps moving with β.** These are the SBC sets' annual panels, noise-free, ages 24–64, while the original head is alive. Each household's mean over its years, then the mean across households. All δ; 59 draws or more per row.

| true β | cardholders: years at the limit | years in debt | debt / limit | illiquid / mean income | no card: years with no wealth | illiquid / mean income |
|---|---|---|---|---|---|---|
| 0.1–0.2 | 0.786 | 0.898 | 0.844 | 0.13 | 0.776 | 0.25 |
| 0.2–0.3 | 0.655 | 0.826 | 0.742 | 0.31 | 0.641 | 0.62 |
| 0.3–0.4 | 0.534 | 0.737 | 0.634 | 0.88 | 0.569 | 0.91 |
| 0.4–0.6 | 0.417 | 0.649 | 0.531 | 1.11 | 0.413 | 1.27 |
| 0.6–0.8 | 0.245 | 0.489 | 0.359 | 2.11 | 0.272 | 1.86 |
| 0.8–1.0 | 0.119 | 0.372 | 0.234 | 2.22 | 0.140 | 2.83 |

- **Below 0.3, cardholders are at the limit in 66–79% of years, not in all of them.**
  - The share falls by 0.12–0.13 per 0.1 of β up to 0.4, and by 0.06–0.09 per 0.1 above that.
  - So it moves more steeply below 0.3, not less.
- **Households without a card are not all hand to mouth either:** they have no wealth in 78% and 64% of years.
- **With δ ≥ 0.95, where PSID couples sit, the pattern is the same** (in the json). That subset has 19–60 draws per row, so it is noisier: 0.354 against 0.362 at β 0.3–0.4 and 0.4–0.6.
- *(These panels carry no measurement noise; the network's windows do. The next table uses the windows as scored.)*

**The network uses that signal, and simple summaries add nothing to it.**
- **The summaries:** nine per household, from the windows as each arm scored them (same rows, same noise; also noise-free):
  - shares of waves at the limit and in debt;
  - liquid wealth / mean income, mean and minimum;
  - illiquid wealth / mean income, mean and slope;
  - consumption / income, mean and sd;
  - income / mean income.
- **The method:** out-of-fold AUC, with five folds grouped by draw, since a draw's 16 households share θ.
- **The table:** the network's β mean (no fitting); a logistic regression on the network's four posterior means; a spline logistic regression on the summaries; the same on noise-free summaries; a logistic regression on the network's means plus the summaries.

| | 0.1–0.2 vs 0.3–0.4 | 0.3–0.4 vs 0.5–0.6 | 0.5–0.6 vs 0.7–0.8 | 0.7–0.8 vs 0.9–1.0 |
|---|---|---|---|---|
| 7 waves: network β mean / network's means / summaries / noise-free / network + summaries | 0.696 / 0.697 / 0.670 / 0.676 / 0.703 | 0.695 / 0.685 / 0.617 / 0.612 / 0.679 | 0.708 / 0.670 / 0.567 / 0.569 / 0.665 | 0.725 / 0.697 / 0.595 / 0.591 / 0.688 |
| 20 waves: the same | 0.740 / 0.751 / 0.683 / 0.683 / 0.754 | 0.771 / 0.765 / 0.620 / 0.624 / 0.762 | 0.811 / 0.787 / 0.576 / 0.573 / 0.780 | 0.846 / 0.834 / 0.595 / 0.594 / 0.831 |

- **Summaries alone rank the low band at 0.67–0.68,** below the network's 0.70–0.75, and the other bands far lower (0.56–0.63).
  - Below 0.3 the signal is mostly in levels (debt, years at the limit), which summaries capture.
  - Higher up, the network reads more than levels.
- **Added to the network's means, the summaries gain at most 0.006** in any band at any length, the low band included, and 0.006 noise-free. In the other bands they lose up to 0.009, which is fitting noise.
- **Gradient boosting, the flexible check, is too noisy to resolve a gain that small.** Under grouped folds it loses up to 0.12 even on the network's own means. On the summaries it reaches 0.64–0.67 in the low band; the network plus summaries moves by −0.005 to +0.026 against the network's means alone (in the json).
- **This does not prove the network extracts everything.** It shows that nothing simple is left over, below 0.3 or anywhere else.

**Why more waves help less below 0.3: years at the limit.** Cardholders' median posterior sd of β, by the share of their window's waves at the limit (noise-free window):

| true β, share of waves at the limit | households (7 / 20 waves) | 7 waves | 10 waves | 14 waves | 20 waves |
|---|---|---|---|---|---|
| 0.1–0.3, under ⅓ | 485 / 351 | 0.177 | 0.151 | 0.130 | 0.109 |
| 0.1–0.3, ⅓–⅔ | 276 / 507 | 0.184 | 0.153 | 0.139 | 0.118 |
| 0.1–0.3, over ⅔ | 1,543 / 1,446 | 0.179 | 0.171 | 0.168 | 0.160 |
| 0.3–0.5, under ⅓ | 744 / 698 | 0.179 | 0.163 | 0.144 | 0.125 |
| 0.3–0.5, ⅓–⅔ | 286 / 482 | 0.185 | 0.162 | 0.151 | 0.131 |
| 0.3–0.5, over ⅔ | 858 / 708 | 0.182 | 0.175 | 0.171 | 0.162 |

- **At seven waves the three groups are equally wide.** By 20 waves, in both bands:
  - households rarely at the limit narrow by 30–38% (0.177 → 0.109 below 0.3);
  - households mostly at the limit narrow by 11%.
- **So it is the limit, not β itself.** In a year at a binding limit the limit, not the household's choice, sets its borrowing, so that year says little about preferences.
- **Below 0.3, 63–67% of cardholders spend most of their window at the limit,** against 38–45% at β 0.3–0.5. That is why the band gains less with length.
- **This is an association:** households at the limit also differ in δ and ρ.

**Reading.**
- **The networks learn β below 0.3.** What no arm can do, anywhere in the box, is place one household's β inside a band 0.2 wide: at seven waves its 90% interval is 0.5–0.6 wide everywhere.
- **More waves help less below 0.3 because those households spend most years at the borrowing limit.** That is a property of the model's data, not of training. The slower gain is real; "flat" was wrong.
- **The population results are untouched.** They never rested on resolving one household (63.10).
- **Corrected in place:**
  - RESULTS: 63.4, 63.9, 64.6 and 64.11 (with notes), §1, and the heading of §64;
  - CONCLUSION_DIRECTION: the evidence rows, items 2–3 and the more-waves caveat.

**Figure 111:**
- (a) the network's ranking of bands 0.2 apart against waves;
- (b) one household's 90% interval by band;
- (c) the edge yardstick at both ends;
- (d) behaviour by true β;
- (e) the network against simple summaries;
- (f) cardholders' posterior sd by years at the limit.

**Reproduce** (CPU, about 15 minutes, from the chain's SBC outputs and the SBC sets):

    PYTHONPATH=. .venv/bin/python scripts/low_beta_check.py              # outputs/waves/low_beta_check.json, figure 111
    PYTHONPATH=. .venv/bin/python scripts/low_beta_check.py --from_json  # the tables and figure from the json
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_low_beta_check.py

## 65. Annual waves: in about the same years, one household's data carry 1.9 times the information on β (an upper bound: fresh noise every wave); at the same number of waves annual beats biennial for β and ρ but not R_γ, and the longer biennial span gives the population the smaller se for β and δ

*65.0–65.1 are the launch record, written before the run; 65.2–65.9 are the results (2026-11-07).*

**Decision (user, 2026-11-07).** "also is it able to test with 1-year unit wave data? currently we are using per 2 year data to match with PSID."
- It needs no new data: the stored panels are annual (ages 20–90), `aggregate_waves` takes `wave_years=1`, and each arm's transformer sizes its positional embedding to its own window.
- The user chose "two arms with 14, 20 annual waves", and approved the plan as it stands here.

### 65.0 Design

| arm | waves | start ages | years read | the same number of waves | about the same years |
|---|---|---|---|---|---|
| a14 | 14 annual | 25–51 | 15 | w14 (14 biennial, 28 years) | w07 (14 years; a14 reads those and one more) |
| a20 | 20 annual | 25–45 | 21 | w20 (20 biennial, 40 years) | w10 (20 years; a20 reads those and one more) |

- **Every year a window reads lies inside ages 24–64,** the user's rule of RESULTS 64.
  - An annual wave at age s reads its stocks at the start of s and its flows of s − 1 (flow_lag 1, PSID's timing), as a biennial wave's second year does.
  - So annual windows start at 25 (`waves_experiment.start_low(1)`) and end with the stock at 64 (`start_high(n, 1)` = 65 − n).
  - Biennial ranges are unchanged.
- **Two comparisons**, against RESULTS 64's arms on the same held-out and SBC households:
  - **the same number of waves** (a14 against w14, a20 against w20): more years against more frequent observations;
  - **about the same years** (a14 against w07, a20 against w10): what the years between biennial waves add.
- **Everything else is v2_b010, as in RESULTS 64:**
  - the box β 0.10–1, logit β and R_γ, v2's noise;
  - the main run, R_γ strip and β strip;
  - five members, seeds 0–4;
  - the same held-out and SBC sets.
- **Measures:**
  - 64's tables per arm, beside the biennial arms: calibration, one household, telling households apart, the population at 409 households sharing θ₀ and PSID couples' cases (a) and (b), training;
  - 64.12's bands for low β;
  - the comparisons above.
- **Figures** (68/95% contours on every estimate):
  - 112: precision against waves and against years read;
  - 113–114: SBC ranks;
  - 115: figure 105's household under the six arms.
- **Caveats the results will carry:**
  - The noise model draws fresh error every wave, so an annual window gets twice as many independent errors. Real survey errors persist from year to year, so the simulated annual gain is an upper bound.
  - There is no PSID counterpart: PSID was annual until 1997, but records card debt on its own only from 2011.
  - a14 reads w07's years and one more (a20, w10's), so the same-years comparison is close, not exact.
- **Code:**
  - `optionA.py train --start_low --wave_years`. The defaults are `WINDOW`'s, so every earlier config is unchanged.
  - `waves_experiment.py`:
    - arm labels (`w14` biennial, `a14` annual: `arm_label`, `parse_arm`, `arm_dir`);
    - `start_low` and `start_high(n, wave_years)`, and `check_window` with the wave length;
    - `population --arms --out`, with the annual arms' window starts on their own seeds;
    - `arm_measures`, `psid_cov` and `psid_cases`, moved out of `measures` so both experiments share them.
  - New: `scripts/annual_waves.py` (measures, figures 112 and 115) and `scripts/run_annual.sh`.
  - Tests: in `tests/test_waves_experiment.py` and the new `tests/test_annual_waves.py`.

### 65.1 Gates before launch

All pass.
1. **Tests.**
   - The whole suite passes with the GPU hidden: 621 passed, 37 skipped. With the card visible, the 16 files with GPU tests pass: 150.
   - New tests:
     - the annual ranges (25–51, 25–45), with the biennial ones unchanged;
     - a window that reads before 24 is refused;
     - arm labels round-trip;
     - an annual window is checked as annual;
     - annual windows read only ages 24–64 and step one year;
     - the population's biennial seeds are unchanged;
     - the years each arm reads, and which biennial arm each annual one is compared with.
   - **RESULTS 64 reproduces from the new code:**
     - w07's held-out check, rerun, is identical in every key;
     - the population for the four biennial arms and v2_b010, recomputed from the cache, is identical, with nothing re-scored;
     - `waves_experiment.py measures` writes the identical json.
2. **The windows against the stored panels, by hand,** on a held-out shard of each run (64.1's gate-2 test, extended to a14 and a20):
   - an annual wave's stocks are the panel's at the start of its year, and its flows the year before;
   - every start is inside the arm's range;
   - the first flow year is 24 or later, and the last stock 64 or earlier.
3. **The smoke chain** (`SMOKE=<dir> scripts/run_annual.sh`) ran every stage to DONE in 11 minutes. RESULTS 64's arms and population scorings were linked in read-only, and nothing was written into `outputs/waves`.
4. **Timing.** One full-data epoch per arm, both training at once as in the chain:
   - a14 took 64–93 s and a20 63–77 s per epoch, against 75 and 77 s for w14's and w20's members in RESULTS 64. The window lengths are the same.
   - That is about 69 and 82 minutes per member, so training takes about 6.3 h and the chain about 6.5 h.
   - Peak GPU memory with both training was 3.0 GB of 16.

**The chain** (`scripts/run_annual.sh`):
1. training, two members at a time;
2. per arm, the held-out check (no PSID) and SBC (figures 113–114);
3. the population, the six arms and v2_b010, to `population_annual.json`. The biennial scorings come from RESULTS 64's cache;
4. `annual_waves.py` measures, then figures 112 and 115.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python -m pytest tests/test_waves_experiment.py tests/test_annual_waves.py
    SMOKE=<dir> ./scripts/run_annual.sh
    nohup setsid ./scripts/run_annual.sh >> logs/annual.log 2>&1 &

### 65.2 The run

`run_annual.sh` ran from 2026-11-07 03:07 to 12:13 UTC and reached `DONE`; no stage failed (`outputs/waves/STATUS_annual`).
- **Training:** 10 members in 8.9 h, two at a time. Each stopped on validation loss: a14 after 68–78 epochs (84–95 minutes), a20 after 79–105 (101–132 minutes).
  - That is longer than gate 4's 6.3 h. Epochs took the 74 s it measured; the annual members trained more of them before stopping (65.7).
- **Evaluation:** per arm, the held-out check (2,048 draws, no PSID) and SBC (1,312 draws, 16 households each). Then the population (two new arms × 9 scorings; the biennial ones from RESULTS 64's cache), the measures and figures 112–115.
- **After the chain,** `annual_waves.py population_check` (CPU, from the cached scorings): the population se's intervals and where β's comes from (65.6; `logs/annual_population_check.log`).

### 65.3 Calibration: both arms pass

| 90% coverage, held-out / SBC | a14 | a20 |
|---|---|---|
| β | 0.914 / 0.909 | 0.918 / 0.913 |
| δ | 0.910 / 0.900 | 0.917 / 0.903 |
| ρ | 0.918 / 0.901 | 0.919 / 0.907 |
| R_γ | 0.899 / 0.893 | 0.909 / 0.893 |

- **SBC coverage is 0.893–0.913 and held-out coverage 0.899–0.919,** inside the 0.88–0.92 band. The biennial arms are in 64.3.
- **SBC rank tests,** one household per draw: KS p for a14 is 0.93 (β), 0.58 (δ), 0.54 (ρ) and 0.12 (R_γ); for a20 it is 0.18, 0.34, 0.91 and 0.073. R_γ is shared within blocks of 16 draws, so its test overstates its evidence (64.3; *corrected in 66.3: it does not, the test takes one draw per block*). Every rank ECDF stays inside the one-per-draw band (figures 113–114).
- **At the box's edge,** households with true β ≥ 0.95 are covered 0.70 (a14) and 0.78 (a20), against 0.68 (w14) and 0.70 (w20).

### 65.4 One household: the years between biennial waves add almost a full wave each for β; at the same number of waves, annual beats biennial for β and ρ, not for R_γ

| | w07 | a14 | w14 | w10 | a20 | w20 |
|---|---|---|---|---|---|---|
| waves × years each | 7 × 2 | 14 × 1 | 14 × 2 | 10 × 2 | 20 × 1 | 20 × 2 |
| years read | 14 | 15 | 28 | 20 | 21 | 40 |
| held-out log q | 3.648 | 5.346 | 4.985 | 4.410 | 6.165 | 5.690 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.504 / 0.469 / 0.523 / 0.470 | 0.663 / 0.595 / 0.656 / 0.556 | 0.627 / 0.607 / 0.639 / 0.608 | 0.578 / 0.542 / 0.592 / 0.552 | 0.727 / 0.666 / 0.728 / 0.626 | 0.695 / 0.652 / 0.704 / 0.675 |
| the data's information ÷ w07's: β / δ / ρ / R_γ | 1 | 1.93 / 1.67 / 1.74 / 1.41 | 1.66 / 1.75 / 1.62 / 1.75 | 1.34 / 1.34 / 1.32 / 1.39 | 2.62 / 2.26 / 2.44 / 1.89 | 2.24 / 2.12 / 2.17 / 2.34 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.714 / 0.689 / 0.735 / 0.687 | 0.830 / 0.781 / 0.815 / 0.731 | 0.808 / 0.780 / 0.807 / 0.781 | 0.787 / 0.754 / 0.792 / 0.743 | 0.865 / 0.822 / 0.866 / 0.782 | 0.842 / 0.817 / 0.843 / 0.824 |
| median posterior sd (SBC): β | 0.181 | 0.147 | 0.154 | 0.168 | 0.124 | 0.138 |
| δ | 0.0327 | 0.0267 | 0.0263 | 0.0298 | 0.0224 | 0.0233 |
| ρ | 0.888 | 0.742 | 0.763 | 0.826 | 0.652 | 0.692 |
| R_γ | 0.0097 | 0.0078 | 0.0067 | 0.0083 | 0.0059 | 0.0053 |

**About the same years** (a14 against w07, a20 against w10): what the years between biennial waves add.
- **The information grows 1.93 and 1.95 times for β,** 1.67–1.69 for δ, 1.74–1.85 for ρ and 1.36–1.41 for R_γ. Held-out log q gains 1.70 and 1.76 nats.
- **So each in-between wave adds, for β, 0.93–0.95 of what an average wave of the biennial arm does;** for ρ 0.74–0.85, δ 0.67–0.69, R_γ 0.36–0.41.
  - Extending the span instead (w07 to w14, w10 to w20) adds 0.66–0.67 per wave for β, 0.62–0.64 for ρ, 0.58–0.75 for δ and 0.69–0.75 for R_γ (64.4).
  - So for β and ρ a year in between is worth more than a year further on, and for R_γ less. δ is mixed: 0.67 against 0.75 from seven waves, 0.69 against 0.58 from ten.
- **This is an upper bound** (65.0's first caveat): every wave draws fresh observation error, so an annual window gets twice as many independent errors, and errors that persist from year to year would cut the gain.

**The same number of waves** (a14 against w14, a20 against w20): every year against every other year over twice the span.
- **Annual beats biennial for β and ρ:** information 1.17 and 1.17 times (β), 1.07 and 1.13 (ρ). β's correlation with the truth is 0.830 against 0.808, and 0.865 against 0.842. Held-out log q gains 0.36 and 0.48 nats.
- **δ is about even** (0.95 and 1.07).
- **R_γ needs the span:** 0.81 times at both lengths, and its correlation falls (0.731 against 0.781; 0.782 against 0.824).

### 65.5 Telling households apart, and low β

| | w07 | a14 | w14 | w10 | a20 | w20 |
|---|---|---|---|---|---|---|
| one 90% interval ÷ 5–95% range of means: β / δ / ρ / R_γ | 1.09 / 1.06 / 1.03 / 0.84 | 0.79 / 0.79 / 0.79 / 0.63 | 0.85 / 0.79 / 0.82 / 0.53 | 0.96 / 0.92 / 0.92 / 0.68 | 0.63 / 0.64 / 0.66 / 0.46 | 0.72 / 0.68 / 0.70 / 0.40 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.26 / 0.25 / 0.26 / 0.24 | 0.41 / 0.35 / 0.38 / 0.32 | 0.37 / 0.37 / 0.37 / 0.37 | 0.32 / 0.31 / 0.32 / 0.30 | 0.48 / 0.42 / 0.45 / 0.39 | 0.44 / 0.43 / 0.43 / 0.45 |
| of which right | 0.95–0.97 | 0.97–0.98 | 0.96–0.97 | 0.96–0.97 | 0.97–0.98 | 0.97–0.98 |
| households with ≥ 2 of 4 parameters outside their central 95% | 0.035 | 0.040 | 0.040 | 0.038 | 0.042 | 0.039 |
| β 90% width (median), true β 0.1–0.3 | 0.590 | 0.533 | 0.534 | 0.558 | 0.488 | 0.498 |
| β 90% width (median), true β 0.8–1.0 | 0.509 | 0.360 | 0.396 | 0.448 | 0.289 | 0.347 |
| ranking, β 0.1–0.2 against 0.3–0.4 | 0.696 | 0.719 | 0.723 | 0.707 | 0.741 | 0.740 |
| ranking, β 0.7–0.8 against 0.9–1.0 | 0.725 | 0.824 | 0.797 | 0.764 | 0.876 | 0.846 |

- **At 20 annual waves, 48% of pairs can be ordered on β,** against 44% at 20 biennial waves and 26% at seven. The ordering follows 65.4: annual leads for β and ρ, biennial for R_γ (0.39 against 0.45).
- **The joint tail does not grow:** 4.0–4.2% of households have two or more parameters outside their 95% interval, as in every biennial arm.
- **Below β 0.3, what counts is the number of waves, not their spacing** (64.12's bands).
  - a14 and w14 give the same interval width (0.533 against 0.534) and ranking (0.719 against 0.723); a20 and w20 nearly so (0.488 against 0.498; 0.741 against 0.740).
  - At the top of the box, annual waves gain more: width 0.360 against 0.396, and 0.289 against 0.347.
  - So the gap 64.12 found widens. By 20 annual waves the low band's interval is 17% narrower than at seven biennial waves, the top's 43% (20 biennial: 16% and 32%).
  - That fits 64.12's mechanism: a household that sits at the limit shows much the same in the next year as two years on.

### 65.6 The population: in the same years annual waves cut the se; at the same number of waves the longer biennial span gives the smaller se for β and δ

**409 households sharing θ₀** (`waves_experiment.py population`, the six arms; 90% intervals from 1,000 resamplings of households within card type, paired across arms, `annual_waves.py population_check`):

| se [90% interval] | w07 | a14 | w14 | w10 | a20 | w20 |
|---|---|---|---|---|---|---|
| β | 0.0158 [0.0145, 0.0175] | 0.0103 [0.0095, 0.0113] | 0.0074 [0.0070, 0.0079] | 0.0119 [0.0109, 0.0129] | 0.0073 [0.0068, 0.0080] | 0.0044 [0.0041, 0.0046] |
| δ | 0.0005 | 0.0004 | 0.0003 | 0.0004 | 0.0003 | 0.0002 |
| ρ | 0.060 [0.055, 0.067] | 0.029 [0.028, 0.031] | 0.032 [0.031, 0.034] | 0.042 [0.040, 0.045] | 0.023 [0.022, 0.024] | 0.024 [0.024, 0.025] |
| R_γ | 0.0009 | 0.0005 | 0.0005 | 0.0006 | 0.0004 | 0.0004 |

| se ratio [90% interval] | β | δ | ρ | R_γ |
|---|---|---|---|---|
| about the same years: a14 ÷ w07 | 0.65 [0.57, 0.73] | 0.83 [0.74, 0.93] | 0.49 [0.44, 0.54] | 0.53 [0.49, 0.56] |
| a20 ÷ w10 | 0.62 [0.56, 0.68] | 0.83 [0.74, 0.92] | 0.55 [0.51, 0.59] | 0.62 [0.59, 0.64] |
| the same number of waves: a14 ÷ w14 | 1.39 [1.27, 1.53] | 1.47 [1.33, 1.61] | 0.91 [0.86, 0.96] | 0.86 [0.83, 0.91] |
| a20 ÷ w20 | 1.68 [1.55, 1.84] | 1.63 [1.46, 1.84] | 0.95 [0.91, 1.00] | 0.92 [0.88, 0.96] |

- **In about the same years, annual waves cut the se** by 35–38% for β, 17% for δ, 45–51% for ρ and 38–47% for R_γ. Every interval is below 1.
- **At the same number of waves, the biennial arm gives the smaller se for β and δ** (annual 1.39–1.68 times). Annual gives the smaller one for ρ and R_γ (0.86–0.95).
  - That is the opposite of one household's β, where annual leads (65.4). The resampling intervals exclude 1, so it is not the 409 households' sampling noise.

**Why, for β** (`annual_population_check.json`). Two reasons:
1. **Where the windows sit.** Under the rule that every year read lies inside 24–64, a14's 15-year windows start anywhere from 25 to 51, while w14's 28-year windows all start by 37.
   - At θ₀, later windows give more scattered β means in every arm. Among cardholders, the spread of one household's posterior mean across households rises from 0.099 (starts 24–31) to 0.137 (45–51) at w07, and from 0.075 to 0.135 at a14.
   - On the starts both arms share (24–37), a14 scatters less than w14: 0.075–0.079 against 0.091–0.106. a14's se is raised by its later windows (38–51, half of its households), which never see the years before 38.
2. **δ.** The representative β is solved jointly with δ (J⁻¹), and with annual windows more of β's variance comes through δ's mean.
   - δ's own variance carries 31% and 37% of β's variance at a14 and a20, against 19% and 9% at w14 and w20. The rest is β's own (43%, 33% against 58%, 76%) and the covariances.
   - δ is pinned worse by the shorter span: among cardholders starting 24–37, δ's means spread 0.012–0.014 at a14 against 0.010–0.011 at w14. δ's population se is 1.47–1.63 times.
- **So for the representative β at θ₀ the 28 or 40 years matter more than seeing every year;** for one household over the whole box, every year matters more.
  - The two measures differ in θ (one point, δ 0.993, near the top of δ's box, against the whole box) and in what they weight, as in 64.8.
  - Both comparisons also differ in which ages are read, which the same-count design cannot separate from the spacing.

**PSID couples (409), scaled from their 7-wave se** (64.8's cases: (a) the remainder shrinks like the noise, (b) it is held):

| se, (a) / (b) | w07 | a14 | w14 | w10 | a20 | w20 |
|---|---|---|---|---|---|---|
| β | 0.0269 | 0.0176 / 0.0239 | 0.0126 / 0.0227 | 0.0201 / 0.0246 | 0.0125 / 0.0227 | 0.0074 / 0.0219 |
| δ | 0.0009 | 0.0007 / 0.0008 | 0.0005 / 0.0007 | 0.0007 / 0.0008 | 0.0006 / 0.0008 | 0.0004 / 0.0007 |
| ρ | 0.085 | 0.041 / 0.063 | 0.046 / 0.064 | 0.059 / 0.071 | 0.033 / 0.060 | 0.034 / 0.060 |
| β ÷ Laibson et al.'s sampling-only se, (a) / (b) | 0.53 | 0.35 / 0.48 | 0.25 / 0.45 | 0.40 / 0.49 | 0.25 / 0.45 | 0.15 / 0.44 |

- **These are hypothetical:** PSID has no annual counterpart (65.0), and the scaling is first-order (64.8).
- **Under (b), couples' β se stays at 0.022–0.025 in every arm,** annual or biennial. As in 64.8, with 409 couples their differences dominate. Neither more waves nor more frequent ones narrow that; more couples would.

### 65.7 Training: no arm is short of capacity

| each arm's 5 members | a14 | a20 | w14 (64.9) | w20 (64.9) |
|---|---|---|---|---|
| epochs | 68–78 | 79–105 | 49–65 | 58–71 |
| training loss, slope over the last 5 epochs (mean) | −0.009 | −0.007 | −0.010 | −0.010 |
| validation loss, slope over the last 5 epochs (mean) | +0.002 | +0.007 | +0.002 | +0.009 |
| training − validation loss at the end (mean) | −0.64 | −0.78 | −0.59 | −0.71 |
| best validation loss (mean) | 1.69 | 0.85 | 1.98 | 1.24 |
| minutes per member (mean) | 90 | 112 | 69 | 82 |

- **Every member stopped on validation loss with a gap** (64.9's criterion), so capacity is not the limit.
- **Annual members train 30% (a14) and 42% (a20) more epochs on average than w14's and w20's, and end with a wider gap.** a20's −0.78 is the widest of any arm, so it may gain a little more from more training data than the biennial arms. If anything, its precision is understated.

### 65.8 One household (figure 115)

Figure 105's household (held-out draw 31833, nearest θ₀; true β 0.477, δ 0.989, ρ 1.21, R_γ 1.041).
- Its biennial panel runs from 24 with figure 105's noise, its annual panel from 25 with its own noise draw. Each row compares about the same years against the same waves: w07, a14, w14; then w10, a20, w20.
- **The biennial ranks reproduce 64.10 exactly:** ρ 0.018 and 0.035, R_γ 0.004 and 0.001 at 14 and 20 waves.
- **The annual arms do not show that pull.** At a20 the truth is inside every marginal 95% (ranks 0.34–0.97). At a14, δ's rank is 0.981, just outside.
  - 64.10 traced the pull to the biennial windows' later waves, ages 38–63. The annual windows end with the stock at 38 and 44, so they never read those ages.
- **δ's truth sits in its posteriors' upper tail under every arm** (ranks 0.948–0.988). That is expected at δ 0.989, close to the box's top at 1.

### 65.9 Reading

- **The years between biennial waves are worth almost as much as the waves themselves, for one household's β.**
  - In about the same years, annual waves carry 1.9 times the information on β, 1.7–1.9 on ρ and δ, and 1.4 on R_γ. 41–48% of pairs can be ordered on β, against 26–32%.
  - Every arm is calibrated. This is an upper bound: the simulated noise is fresh every wave.
- **At the same number of waves, every year beats every other year for β and ρ** (1.07–1.17 times the information), is even for δ, and loses for R_γ (0.81). R_γ reads the long run.
  - *Note (66.5): without observation noise biennial wins every parameter at the same count (annual 0.74–0.82 times), so this win comes from separating fresh noise. In about the same years annual waves still carry 1.53 times the information on β without noise.*
- **β below 0.3 gains with the number of waves, not their spacing,** so annual waves widen the top's lead found in 64.12.
- **The population at θ₀ needs years.**
  - In about the same years, annual waves cut the se by 17–51%.
  - At the same number of waves, the longer biennial span gives the smaller se for β (1.39–1.68 times) and δ. The annual arms' later windows and the β–δ link explain it.
- **For PSID couples the population se is set by how much couples differ** (64.8), not by how often they are observed. Under (b), annual waves leave β's se at 0.023–0.024.
- **Nothing looks odd,** so nothing more is run.
- **Caveats:**
  - **Fresh noise every wave:** the annual gain is an upper bound.
  - **No PSID counterpart:** PSID was annual until 1997, but records card debt on its own only from 2011.
  - **Years read:** a14 reads w07's years and one more (a20, w10's), so the same-years comparison is close, not exact.
  - **Age coverage:** the same-count comparison also changes which ages are read (the age rule lets annual windows start later).
  - **One θ₀:** the population se is measured at one point, δ 0.993.
  - **Simulated households under our model:** real panels bring attrition, changes of household head and more measurement error (64.11).

**Figures:**
- 112: precision against waves and against years read; biennial arms as lines, annual as squares;
- 113–114: SBC ranks for a14 and a20;
- 115: figure 105's household under the six arms, 68/95%.

**Reproduce** (from the chain's outputs):

    PYTHONPATH=. .venv/bin/python scripts/annual_waves.py measures            # the tables of 65.3-65.7
    PYTHONPATH=. .venv/bin/python scripts/annual_waves.py population_check    # 65.6's intervals and decomposition (CPU)
    PYTHONPATH=. .venv/bin/python scripts/annual_waves.py figures             # 112 and 115, and 115's ranks
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_annual_waves.py tests/test_waves_experiment.py

## 66. Noise-free arms: measured exactly, seven waves would tell as much as 20 noisy ones about β, δ and ρ; part of RESULTS 65's annual advantage was the noise; on PSID the noise-free network reads consumption noise as ρ near the floor, and no noise-free population fits couples

*66.0–66.1 are the launch record, written before the run; 66.2–66.11 are the results (2026-11-08).*

**Request (user, 2026-11-07).** "let's also compare the non-noise model. train the model without any noise, too. and compare with other models."
- **The user chose:**
  - the core three arms: w07, a14 and w14;
  - five members each;
  - the noise-free 7-wave arm on PSID couples, with a population fit beside v2, typical and gross.
- The plan was approved as it stands here.

### 66.0 Design

| arm, no noise | waves | start ages | years read | against |
|---|---|---|---|---|
| w07 | 7 biennial | 24–51 | 14 | w07 with v2's noise (64); the 7-wave noise ladder: v2_b010, typical, gross (63.10) |
| a14 | 14 annual | 25–51 | 15 | a14 with v2's noise (65); w07 and w14 with no noise |
| w14 | 14 biennial | 24–37 | 28 | w14 with v2's noise (64) |

**Why:**
1. **RESULTS 65's annual gain is an upper bound.** Every simulated wave draws fresh noise, so an annual window averages twice as many independent errors. With no noise only the behaviour is left. a14 against w07 and against w14 with no noise show how much of the 1.93 (β, about the same years) and the 1.17 (β, the same count) was averaging noise.
2. **The cost of noise, arm by arm:** information, ordering, low β (64.12's bands), and the population se at θ₀ on the same simulated households and window starts. That comparison is paired.
3. **The noise ladder at seven waves on the β 0.10 box.** RESULTS 62's noise-free arm was on the old 0.3 box. On this box: none, v2, typical, gross, and unknown from 63.10.

**Setup:**
- **Everything else is v2_b010, as the RESULTS 64–65 arms:**
  - the box β 0.10–1, logit β and R_γ;
  - the main run, R_γ strip and β strip;
  - seeds 0–4;
  - the same held-out and SBC sets;
  - every year read inside ages 24–64.
- **Training omits `--obs_noise`,** whose default is no noise, as for RESULTS 62's arm.
- **Each ensemble is graded with its own training noise,** so the noise-free arms are graded on noise-free windows: what the data would tell, under our model, if measured exactly.

**Measures:**
- RESULTS 65's tables for each arm with and without noise;
- the cost of noise (no noise ÷ v2);
- the annual gain under each noise;
- population se ratios with 90% intervals from households resampled within card type, paired across arms;
- cross-noise: each arm's noisy and noise-free networks on each noise's held-out windows;
- PSID couples at seven waves: medians, widths, couple-by-couple agreement of none_w07 with w07, and the representative θ for none_w07, w07, v2_b010, typical and gross.

**Figures** (68/95% contours on every estimate):
- 116: precision with and without noise;
- 117–119: SBC ranks;
- 120: figure 115's household under the six networks;
- 121: the representative θ under each noise arm against Laibson et al.'s point;
- 122–123: a simulated and a PSID household under none_w07.

**Caveats the results will carry:**
- No noise is a benchmark (perfect measurement under our model), not a candidate model for PSID.
- RESULTS 62 found a noise-free network overconfident on noisy data (coverage 0.46–0.70). So none_w07's PSID numbers are read as overconfident if cross-noise says so.
- w07's window (24–51) differs from v2_b010, typical and gross's (24–45). 64.7 found that changes nothing material, and w07 with v2's noise is in the fit for a like-for-like pair.
- Everything else is simulated households.

**Code:**
- `cross_noise_heldout.py` cuts windows with the ensembles' own window (`optionA.window_of`). Configs that record none get `WINDOW`, as before.
- `laibson_comparison.py`: colours for `w07` and `none_w07`.
- `annual_waves.py`: figure 115's household code split into `household`, `household_draws` and `print_ranks`, which figure 120 reuses.
- New:
  - `scripts/noise_free_waves.py` (measures, figures 116 and 120);
  - `scripts/run_noise_free.sh`;
  - `tests/test_noise_free_waves.py`.

### 66.1 Gates before launch

All pass.
1. **Tests.** The whole suite passes with the GPU hidden: 631 passed, 37 skipped.
   - The affected files (`test_laibson_comparison`, `test_waves_experiment`, `test_annual_waves`, `test_noise_free_waves`) skip nothing.
   - **The cross-noise change reproduces RESULTS 62.** v2 against none, on the old box's shards, gives the stored cells of `outputs/v2_noise_none_unknown/cross_noise_heldout.json` exactly (1,536 draws, ESS 758).
2. **RESULTS 63.10 reproduces from cache.** `laibson_comparison.py --refresh 4` with v2_b010, typical and gross gives `laibson_comparison_b010_refresh.json`'s arms exactly. Nothing new was simulated or scored.
   - After the refactor, figure 115, its ranks and its npz are identical byte for byte.
3. **The smoke chain** (`SMOKE=<dir> scripts/run_noise_free.sh`) ran every stage to DONE in 32 minutes.
   - Nothing was written into `outputs/` or `figures/`.
   - Every arm's window is recorded as designed: cross-noise and the population read a14 at 14 annual waves from 25–51, and w14 at 24–37.
   - The noisy arms' comparisons reproduce RESULTS 65: a14 ÷ w07 information 1.93, 1.67, 1.74, 1.41.
4. **Timing.** One full-data epoch per arm with two training at once (a14 with w14, then w07 with w14) takes 80–85 s, and peak GPU memory is 2.6 GB of 16.
   - If the noise-free members again train about 2.1 times v2's epochs (RESULTS 62: 82–124 against about 45), members take about 2.2 h (w07), 2.7 h (w14) and 3.5 h (a14).
   - That puts training at **about 21 h** (15–27 h, the epochs being uncertain) and the chain at about 22.5 h.

**The chain** (`scripts/run_noise_free.sh`):
1. training, two members at a time;
2. per arm, the held-out check and SBC (figures 117–119); w07 also scores PSID couples and all 889;
3. the population at 409 households sharing θ₀, on RESULTS 64's simulations and window starts;
4. cross-noise, three runs;
5. PSID couples' representative θ (`--refresh 4`; figure 121);
6. none_w07's household figures (122–123);
7. `noise_free_waves.py` measures, then figures 116 and 120.

**Reproduce.**

    PYTHONPATH=. .venv/bin/python -m pytest tests/test_noise_free_waves.py tests/test_waves_experiment.py tests/test_annual_waves.py
    SMOKE=<dir> ./scripts/run_noise_free.sh
    nohup setsid ./scripts/run_noise_free.sh >> logs/noise_free.log 2>&1 < /dev/null &

### 66.2 The run

`run_noise_free.sh` ran from 2026-11-08 00:35 to 20:43 UTC and reached `DONE`; no stage failed (`outputs/waves_none/STATUS`).
- **Training:** 15 members in 19.2 h, two at a time, inside gate 4's 15–27 h. Every member stopped on validation loss: w07 after 100–136 epochs, a14 after 111–175, w14 after 89–152 (66.10).
- **Evaluation:** 1.0 h, as designed (66.0's chain). The population fit took 32 minutes.
- **After the chain,** `noise_free_rho.py households` and `recovery` (GPU, about 15 and 10 minutes) checked where PSID couples' low ρ comes from (66.9).

### 66.3 Calibration: all three noise-free arms pass

| 90% coverage, held-out / SBC | w07, no noise | a14, no noise | w14, no noise |
|---|---|---|---|
| β | 0.927 / 0.911 | 0.922 / 0.916 | 0.916 / 0.919 |
| δ | 0.915 / 0.906 | 0.909 / 0.907 | 0.902 / 0.906 |
| ρ | 0.915 / 0.907 | 0.906 / 0.905 | 0.912 / 0.911 |
| R_γ | 0.915 / 0.894 | 0.920 / 0.908 | 0.903 / 0.903 |

- **SBC coverage is 0.894–0.919,** inside the 0.88–0.92 band. The noisy arms are in 64.3 and 65.3.
- **Held-out coverage is 0.902–0.927.** β at w07 (0.927) and a14 (0.922) are just outside the band, on the wide side (binomial se 0.007), so if anything their precision is understated.
- **SBC rank tests,** one household per draw: KS p for β is 0.29, 0.46 and 0.26 (w07, a14, w14); for δ 0.39, 0.29 and 0.16; for ρ 0.96, 0.94 and 0.92. Every β, δ and ρ rank ECDF stays inside the band (figures 117–119).
- **R_γ's KS p is 0.49, 0.30 and 0.003.**
  - The test takes one draw per block of 16 draws that share R_γ (`sbc_households.score`), so its 82 ranks are independent.
  - That makes 56.2's, 64.3's and 65.3's reading wrong: they said shared ranks make the test overstate its evidence. It is the plotted one-per-draw ECDF band that is too narrow for R_γ; a14's R_γ curve crosses it (figure 118).
  - Every arm is scored on the same 82 values of R_γ, and the noisy w07 and w14 give p 0.0003 and 0.002 on them (64.3). So these low p values are one finding, not several, and the noise-free arms did not introduce it.
  - On the held-out check's 2,048 independent draws, R_γ's truth is below the 5th and above the 95th percentile 0.04–0.06 of the time in every arm (66.7's own-noise cells): no lean there.
  - This is left open.

### 66.4 The cost of noise for one household: more than half the information on β, δ and ρ

| | w07 v2 | w07 none | a14 v2 | a14 none | w14 v2 | w14 none |
|---|---|---|---|---|---|---|
| held-out log q | 3.648 | 6.238 | 5.346 | 7.537 | 4.985 | 8.149 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.504 / 0.469 / 0.523 / 0.470 | 0.713 / 0.647 / 0.720 / 0.544 | 0.663 / 0.595 / 0.656 / 0.556 | 0.792 / 0.727 / 0.803 / 0.618 | 0.627 / 0.607 / 0.639 / 0.608 | 0.823 / 0.769 / 0.847 / 0.669 |
| information, none ÷ v2: β / δ / ρ / R_γ | | 2.44 / 2.07 / 2.35 / 1.34 | | 1.93 / 1.81 / 2.14 / 1.29 | | 2.77 / 2.16 / 3.11 / 1.31 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.714 / 0.689 / 0.735 / 0.687 | 0.860 / 0.811 / 0.863 / 0.743 | 0.830 / 0.781 / 0.815 / 0.731 | 0.901 / 0.856 / 0.895 / 0.775 | 0.808 / 0.780 / 0.807 / 0.781 | 0.904 / 0.884 / 0.923 / 0.818 |
| median posterior sd (SBC): β / ρ | 0.181 / 0.888 | 0.125 / 0.650 | 0.147 / 0.742 | 0.093 / 0.517 | 0.154 / 0.763 | 0.074 / 0.431 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.26 / 0.25 / 0.26 / 0.24 | 0.48 / 0.43 / 0.45 / 0.34 | 0.41 / 0.35 / 0.38 / 0.32 | 0.55 / 0.50 / 0.54 / 0.42 | 0.37 / 0.37 / 0.37 / 0.37 | 0.61 / 0.57 / 0.61 / 0.48 |
| one 90% interval ÷ 5–95% range of means: β | 1.09 | 0.63 | 0.79 | 0.45 | 0.85 | 0.35 |
| β 90% width (median), true β 0.1–0.3 | 0.590 | 0.523 | 0.533 | 0.489 | 0.534 | 0.458 |
| β 90% width (median), true β 0.8–1.0 | 0.509 | 0.260 | 0.360 | 0.193 | 0.396 | 0.162 |
| ranking, β 0.1–0.2 against 0.3–0.4 | 0.696 | 0.722 | 0.719 | 0.756 | 0.723 | 0.779 |
| ranking, β 0.7–0.8 against 0.9–1.0 | 0.725 | 0.865 | 0.824 | 0.926 | 0.797 | 0.964 |

- **Removing v2's noise multiplies one household's information on β, δ and ρ by 1.8–3.1,** and on R_γ by 1.29–1.34. Held-out log q gains 2.2–3.2 nats.
- **w14 loses most to noise** (2.77 for β, 3.11 for ρ), a14 least (1.93, 2.14). That fits 66.5: consecutive annual waves help the network tell fresh noise from behaviour.
- **Seven noise-free waves tell as much as 20 noisy ones about β, δ and ρ.**
  - The share removed is 0.713, 0.647 and 0.720, against a20's 0.727, 0.666 and 0.728 and w20's 0.695, 0.652 and 0.704 (65.4).
  - 48% of pairs can be ordered on β, against 48% (a20) and 44% (w20).
  - Not for R_γ: 0.544 against 0.63–0.68. R_γ is limited more by the span the window covers than by measurement.
- **Noise is not what holds β below 0.3 back** (64.12's bands).
  - Without noise the low band's interval narrows 8–14% (0.458–0.523 wide, about half the box), the top's 46–59%. Ranking in the low band moves from 0.70–0.72 to 0.72–0.78, at the top from 0.73–0.82 to 0.87–0.96.
  - That is 64.12's mechanism: households at the borrowing limit show the same behaviour across a range of β, and exact measurement does not change that.

### 66.5 The annual gain without noise: part of RESULTS 65's is noise; at the same number of waves the biennial span wins

| a14 against | | log q gain | information: β / δ / ρ / R_γ | pairs ordered: β / δ / ρ / R_γ | population se [90%]: β / δ |
|---|---|---|---|---|---|
| w07 (about the same years) | v2's noise | +1.70 | 1.93 / 1.67 / 1.74 / 1.41 | 1.57 / 1.40 / 1.44 / 1.32 | 0.65 [0.57, 0.73] / 0.83 [0.74, 0.93] |
| | none | +1.30 | 1.53 / 1.46 / 1.59 / 1.36 | 1.16 / 1.18 / 1.21 / 1.21 | 0.60 [0.52, 0.71] / 0.78 [0.68, 0.88] |
| w14 (the same number of waves) | v2's noise | +0.36 | 1.17 / 0.95 / 1.07 / 0.81 | 1.08 / 0.97 / 1.03 / 0.86 | 1.39 [1.27, 1.53] / 1.47 [1.33, 1.61] |
| | none | −0.61 | 0.82 / 0.80 / 0.74 / 0.80 | 0.91 / 0.89 / 0.89 / 0.87 | 2.41 [2.18, 2.70] / 2.01 [1.72, 2.43] |

What each wave added to w07's seven, as a share of an average w07 wave (information ratio − 1), from the table and 65.4's w14 ÷ w07:

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| a year in between (a14), v2's noise | 0.93 | 0.67 | 0.74 | 0.41 |
| a year in between (a14), none | 0.53 | 0.46 | 0.59 | 0.36 |
| two years further on (w14), v2's noise | 0.66 | 0.75 | 0.62 | 0.74 |
| two years further on (w14), none | 0.87 | 0.82 | 1.15 | 0.70 |

- **In about the same years, every year still beats every other year without noise:** 1.53 times the information on β and 1.36–1.59 on the rest, against 1.93 and 1.41–1.74 with v2's noise. 65's upper bound was 0.93 of a wave per in-between year for β. Without noise 0.53 remains, 57% of it; for ρ 80%, for δ 69%, for R_γ 88%.
- **At the same number of waves, the ranking reverses.** Without noise biennial wins every parameter: annual has 0.74–0.82 times the information and orders 0.87–0.91 times the pairs. With v2's noise annual won for β and ρ (1.17, 1.07).
  - Both windows carry 14 waves, so they carry the same number of errors. What annual waves had was neighbours: wealth moves little in one year, so consecutive waves let the network tell a measurement error from a real change. With nothing to separate, the 28 years and their extra ages win.
  - Per wave, without noise a wave two years further on is worth more than a year in between for every parameter (0.70–1.15 against 0.36–0.59). With noise the in-between year won for β and ρ.
- **For the population at θ₀,** annual waves in the same years still cut the se without noise (β 0.60, δ 0.78). At the same count biennial's lead widens: annual's se is 2.41 times for β and 2.01 for δ, against 1.39 and 1.47 with noise.
- **So 65.9's "at the same number of waves, every year beats every other year for β and ρ" holds only with fresh measurement error every wave.** Errors that persist from year to year, as PSID's may, would give consecutive waves less to separate.

### 66.6 The population at θ₀: removing noise cuts β's se by 24–59%; δ's rises at w07 and a14

409 households sharing θ₀ (v2_b010's representative θ: 0.437, 0.9928, 1.58, 1.042), on RESULTS 64's simulations and window starts, so every pair is compared on the same households (`noise_free_waves.py measures`; 90% intervals from 1,000 resamplings of households within card type, paired across arms):

| se, v2 → none; ratio [90% interval] | β | δ | ρ | R_γ |
|---|---|---|---|---|
| w07 | 0.0158 → 0.0121; 0.76 [0.67, 0.88] | 0.0005 → 0.0006; 1.19 [1.06, 1.34] | 0.060 → 0.042; 0.70 [0.60, 0.83] | 0.0009 → 0.0006; 0.74 [0.66, 0.83] |
| a14 | 0.0103 → 0.0073; 0.70 [0.63, 0.79] | 0.0004 → 0.0005; 1.12 [1.01, 1.22] | 0.029 → 0.024; 0.82 [0.74, 0.92] | 0.0005 → 0.0002; 0.49 [0.46, 0.53] |
| w14 | 0.0074 → 0.0030; 0.41 [0.38, 0.44] | 0.0003 → 0.0002; 0.81 [0.68, 0.93] | 0.032 → 0.023; 0.70 [0.65, 0.75] | 0.0005 → 0.0003; 0.61 [0.57, 0.65] |

- **β's se falls 24% at w07, 30% at a14 and 59% at w14.** At w07 that is less than one household's information suggests (2.44 times would give 0.64).
  - At θ₀ the 409 households' estimates differ mostly because their incomes, shocks and window starts differ (64.8). Exact measurement removes none of that.
- **δ is the exception at w07 and a14** (1.19 and 1.12; both intervals exclude 1).
  - The noise-free network's population mean of δ moves less with δ at θ₀: its Jacobian entry, ∂ mean δ / ∂ log(1 − δ), is −0.016 against −0.037 at w07, and −0.010 against −0.020 at a14 (`population.json`).
  - That more than offsets its smaller spread of means: 0.0144 against 0.0183 at w07.
  - θ₀'s δ, 0.993, is near the top of δ's box. Both se values are below 0.001.

### 66.7 Cross-noise: every noise-free network breaks on v2's noise, and reads it as low ρ

Held-out draws, households and noise draws are the same in every cell; only the noise differs (`cross_noise_heldout.py`, each arm's own window):

| | w07 | a14 | w14 |
|---|---|---|---|
| noise-free network on v2's noise: 90% coverage β / δ / ρ / R_γ | 0.73 / 0.63 / 0.61 / 0.66 | 0.76 / 0.63 / 0.60 / 0.63 | 0.73 / 0.58 / 0.60 / 0.63 |
| its log q (on noise-free windows) | −4.19 (6.24) | −5.70 (7.54) | −3.47 (8.15) |
| ρ's truth above its 95th percentile / below its 5th | 0.34 / 0.05 | 0.36 / 0.03 | 0.37 / 0.03 |
| R_γ's truth above its 95th / below its 5th | 0.30 / 0.04 | 0.24 / 0.12 | 0.35 / 0.03 |
| δ's truth below its 5th / above its 95th | 0.31 / 0.06 | 0.32 / 0.04 | 0.37 / 0.05 |
| v2's network on noise-free windows: coverage | 0.91–0.93 | 0.92–0.94 | 0.92–0.94 |
| its log q (on v2's noise) | 4.34 (3.65) | 6.00 (5.35) | 6.04 (4.99) |

- **Every noise-free network breaks on v2's light noise:** coverage 0.58–0.76, log q −3.5 to −5.7. This repeats 62.1 (0.46–0.70) on the β 0.10 box and at every length and spacing.
- **The misses are one-sided.** ρ's truth is above the 95th percentile for 34–37% of households, R_γ's for 24–35%, and δ's is below the 5th for 31–37%. The noise-free network reads noise as low ρ, low R_γ and high δ.
- **The noisy networks stay calibrated on noise-free windows** (0.91–0.94) and gain 0.65–1.05 nats. They stay below the noise-free networks' own log q: a network trained with noise discounts what could be noise.

### 66.8 PSID couples at seven waves: ρ at the floor under the noise-free network, and no population fits

| PSID couples (409): median of posterior means / median posterior sd | β | δ | ρ | R_γ |
|---|---|---|---|---|
| none_w07 (no noise, starts 24–51) | 0.596 / 0.196 | 0.9860 / 0.0086 | 0.76 / 0.31 | 1.039 / 0.0097 |
| w07 (v2's noise, starts 24–51) | 0.483 / 0.185 | 0.9877 / 0.0113 | 2.69 / 0.96 | 1.057 / 0.0101 |
| v2_b010 (v2's noise, starts 24–45) | 0.480 / 0.183 | 0.9867 / 0.0123 | 2.54 / 0.93 | 1.057 / 0.0102 |
| typical_b010 | 0.495 / 0.184 | 0.9858 / 0.0126 | 2.74 / 0.96 | 1.056 / 0.0106 |
| gross_b010 | 0.551 / 0.190 | 0.9796 / 0.0165 | 2.71 / 1.00 | 1.059 / 0.0107 |

- **Under none_w07, 69% of couples' ρ means are below 1** (w07: 0.5%), and 80% of their 5th percentiles are below 0.55 (w07: 1.7%). 42% have R_γ's 5th percentile within 0.0025 of its floor (w07: 11%; `heldout_check.json`'s PSID floors). All 889 households: ρ 0.90 against 2.53.
- **Its ρ posteriors are a third as wide** (sd 0.31 against 0.93–1.00). That is the overconfidence 66.7 measures, not information.
- **The flow puts mass outside the prior box** for many couples: the median share inside is 0.925 (10th percentile 0.63), against 0.999 under w07. Couples' windows are unlike what the network trained on.
- **Couple by couple** none_w07 agrees with w07 at r = 0.53 (β), 0.57 (δ), 0.20 (ρ) and 0.60 (R_γ).
- **This repeats 62.1 on the old box:** ρ 0.85; 59% below 1; 74% of 5th percentiles below 0.55; r 0.54, 0.58, 0.29 and 0.54.

**The representative θ** (`laibson_comparison.py --refresh 4`, figure 121; bootstrap se):

| | β | δ | ρ | R_γ | |
|---|---|---|---|---|---|
| Laibson et al. (reported se) | 0.5305 (0.114) | 0.9891 (0.0051) | 1.94 (0.435) | 1.05, calibrated | |
| none_w07 | — | — | — | — | no fit: the last simulated point (0.446, 0.9888, 0.86, 1.043) misses PSID by 14.5, 6.5, −10.7 and −11.9 se; the next step goes to the box's edges, with 98% of the bootstrap past β's top |
| w07 | 0.384 (0.031) | 0.9941 (0.0010) | 1.84 (0.13) | 1.0448 (0.0016) | converged; misfit ≤ 0.19 se |
| v2_b010 | 0.437 (0.027) | 0.9928 (0.0009) | 1.58 (0.085) | 1.0423 (0.0014) | 63.10, reproduced from cache |
| typical_b010 | 0.132 (0.019) | 0.9991 (0.0003) | 1.95 (0.34) | 1.0382 (0.0017) | 63.10 |
| gross_b010 | 0.157 (0.011) | 0.9986 (0.0002) | 1.11 (0.079) | 1.0364 (0.0009) | 63.10 |
| unknown_b010 | 0.143 | 0.9989 | 1.96 | 1.048 | 63.10's last simulated point; no fit |

- **Under none_w07 no θ in the box reproduces PSID couples.** Noise-free couples simulated at Laibson et al.'s θ give a median ρ of 2.40, at v2's median estimate a mean of 2.98; PSID couples give 0.76. The Newton steps head for the box's edges and stop 6–14 se away.
- **w07 on its own window (24–51) differs from v2_b010 (24–45):** β is 0.053 lower (1.7–2.0 of their se) and ρ 0.25 higher (1.9–3.0 se). 64.7 found the window changes nothing material per household. For the representative θ it moves β and ρ by about two se, which 66.0's caveat did not expect. Both arms carry v2's noise; the difference is the training window and the members. *(Revised in 67.8: v2_k8, on w07's window, lands within 0.016 of v2_b010's β, so most of the gap can be the members.)*

### 66.9 Why ρ falls: PSID-level consumption noise, read as preference

**Question (user, 2026-11-08).** "everything is done. it has the exact result that we expected. precision got increased but the rho estimation on PSID data gets extremly low. check the result."

Two checks (`scripts/noise_free_rho.py`, `outputs/waves_none/noise_free_rho.json`).

**1. Simulated couples with noise added.**
- 4,096 couples are simulated at the θ where the noisy w07 fit settles: its last Newton point, β 0.384, δ 0.9941, ρ 1.84, R_γ 1.0446. Scored by w07 with v2's noise, these couples reproduce PSID couples within 0.2 se.
- Here none_w07 scores them with each noise added (seeded as the population fit's scoring).

| medians of couples' posterior means under none_w07 | β | δ | ρ | R_γ | ρ means below 1 |
|---|---|---|---|---|---|
| no noise added | 0.366 | 0.9941 | 2.31 | 1.0481 | 0.00 |
| v2's noise | 0.428 | 0.9911 | 1.54 | 1.0410 | 0.25 |
| typical's noise | 0.588 | 0.9834 | 0.92 | 1.0409 | 0.55 |
| gross's noise | 0.617 | 0.9825 | 0.79 | 1.0372 | 0.64 |
| **PSID couples** | **0.596** | **0.9860** | **0.76** | **1.0393** | **0.69** |
| consumption noise only: v2 / typical / gross | 0.412 / 0.549 / 0.608 | 0.9910 / 0.9822 / 0.9787 | 1.55 / 0.89 / 0.72 | 1.0475 / 1.0476 / 1.0475 | 0.26 / 0.57 / 0.67 |
| illiquid noise only: v2 / typical / gross | 0.361 / 0.361 / 0.362 | 0.9939–0.9940 | 1.95 / 1.95 / 1.86 | 1.0419 / 1.0415 / 1.0366 | 0.08–0.09 |
| income or liquid noise only (each arm's) | 0.369–0.379 | 0.9938–0.9942 | 2.20–2.33 | 1.0469–1.0480 | 0.00–0.04 |

- **Measurement noise alone takes simulated couples to PSID couples' numbers.**
  - With no noise their ρ means sit near the truth: a median of 2.31 for a true 1.84, the prior's pull (w07 gives 2.56–2.59).
  - With typical's or gross's noise, PSID's own error ranges (§57–58), the median falls to 0.92 and 0.79, and 55–64% of means go below 1. PSID couples give 0.76 and 69%.
  - β (0.59–0.62 against 0.60), δ (0.9825–0.9834 against 0.9860) and R_γ (1.037–1.041 against 1.039) follow too.
- **Consumption noise is what moves ρ.** On its own it gives 1.55, 0.89 and 0.72 at v2's, typical's and gross's level, as much as all the noise together.
  - Income and liquid-wealth noise leave ρ within 0.15 of its noise-free value (at both θ).
  - Illiquid noise lowers ρ by 0.36–0.63, and it is what moves R_γ (1.036–1.043, against 1.048–1.053 with no noise).
- **The same at Laibson et al.'s θ** (β 0.531, ρ 1.94): ρ is 2.40 with no noise, 1.49 with v2's, 0.93 with typical's and 0.77 with gross's; consumption noise alone gives 1.53, 0.87 and 0.71. Under none_w07 the noise level sets couples' ρ, more than θ does.
- **v2's level goes only part of the way** (1.54). To this network PSID couples look as noisy as typical or gross, which is also how 62.3's noise-unknown arm read them.

**2. Across the box** (2,048 held-out households, one per draw):

| median posterior mean of ρ, by true ρ | 0.5–1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | 4–5.5 |
|---|---|---|---|---|---|---|
| true median | 0.75 | 1.25 | 1.75 | 2.50 | 3.50 | 4.50 |
| none_w07, no noise | 1.32 | 1.47 | 1.92 | 2.73 | 3.53 | 4.11 |
| none_w07, v2's noise | 1.47 | 1.57 | 1.67 | 1.93 | 2.09 | 2.31 |
| w07, no noise | 1.47 | 1.72 | 2.35 | 2.96 | 3.53 | 3.84 |
| w07, v2's noise | 1.52 | 1.84 | 2.34 | 2.94 | 3.48 | 3.78 |

- **With v2's noise the noise-free network's ρ curve flattens.** True ρ from 0.75 to 4.5 maps to 1.5–2.3, and the median error is −0.59 (+0.07 without noise).
- **The noisy network's curve is the same with and without noise** (median error +0.10 and +0.11).

**Reading.**
- In the model a household with low ρ (high elasticity of intertemporal substitution, weak precautionary motive) lets consumption move with its income; a household with high ρ smooths it.
- A network that never saw measurement error has one way to explain consumption that jumps from wave to wave: a weak motive to smooth. That is what PSID couples' ρ near the floor under none_w07 is: PSID's consumption error read as preference.
- So it is not evidence of low risk aversion, and it is why the noise-free arm cannot be used on PSID. The arms trained with noise give couples ρ 2.5–2.7 per couple, and representative values of 1.1–1.95 (66.8).

### 66.10 Training: no arm is short of capacity

| each arm's 5 members | w07 v2 | w07 none | a14 v2 | a14 none | w14 v2 | w14 none |
|---|---|---|---|---|---|---|
| epochs | 43–50 | 100–136 | 68–78 | 111–175 | 49–65 | 89–152 |
| training − validation loss at the end (mean) | −0.55 | −0.66 | −0.64 | −0.74 | −0.59 | −0.60 |
| minutes per member (mean) | 56 | 134 | 90 | 174 | 69 | 140 |

- **Every member stopped on validation loss with a gap** (64.9's criterion), so capacity is not the limit.
- **Noise-free members train 1.9–2.4 times as long,** as RESULTS 62's did (82–124 epochs).

### 66.11 Reading

- **Measured exactly, seven waves would tell as much as 20 noisy ones** about one household's β, δ and ρ. Information grows 1.8–3.1 times, and 48% of pairs can be ordered on β instead of 26%. Every noise-free arm is calibrated on noise-free data.
- **Part of RESULTS 65's annual advantage was the noise.**
  - In about the same years, annual waves still carry 1.53 times the information on β without noise, against 1.93 with it.
  - At the same number of waves the biennial span wins without noise (annual 0.74–0.82 times), so 65's same-count win for β and ρ came from separating fresh noise.
- **β below 0.3 stays the weakest band even without noise.** Its interval narrows 8–14%, the top's 46–59%: the limit is behaviour at the borrowing limit (64.12), not measurement.
- **For the population at θ₀, noise costs β's se 24–59%.** At seven waves most of the se is households differing (64.8).
- **On PSID the noise-free network fails, as the user expected.**
  - It breaks on even v2's noise (66.7), reading noise as low ρ.
  - It puts PSID couples' ρ near the floor (0.76; 69% below 1). Simulated couples given PSID-level consumption noise come out the same (0.72–0.92, 66.9).
  - No noise-free population in the box reproduces couples (66.8).
  - So the low ρ measures PSID's noise, not couples' preferences. Training with noise stays necessary, and the noise-free arms are a benchmark of what better measurement would buy.
- **New:** w07's 24–51 window moves the representative β by −0.05 and ρ by +0.25 against v2_b010's 24–45 (66.8), about two se. §1 keeps v2_b010. *(Revised in 67.8: most of that can be the members.)*
- **Nothing more is run.** The R_γ rank test (66.3) is an open point that predates this run.
- **Caveats:**
  - **No noise is a benchmark** (perfect measurement under our model), not a model of PSID.
  - **Our noise model:** iid log-normal, fresh every wave, its own range per feature. Errors that persist across years would change both the annual comparison (66.5) and how much consumption noise moves ρ (66.9).
  - **66.9 checks two θ** (w07's fit and Laibson et al.'s); they agree.
  - **One θ₀** for the population se, with δ near its box's top.
  - **Simulated households** under our model, except the seven-wave PSID ladder.

**Figures:**
- 116: precision with and without noise (share removed, pairs ordered, population se);
- 117–119: SBC ranks, noise-free w07, a14 and w14 (their titles name the arm, not the noise);
- 120: figure 115's household under the six networks, 68/95%;
- 121: PSID couples' representative θ under every noise against Laibson et al.'s point, 68/95%;
- 122–123: a simulated and a PSID household under none_w07, 68/95%;
- 124: none_w07's couples' posterior means, PSID against simulated couples with no noise, v2's and gross's, 68/95%, and ρ's distribution with typical's too.

**Reproduce** (from the chain's outputs):

    PYTHONPATH=. .venv/bin/python scripts/noise_free_waves.py measures    # 66.3-66.8, 66.10 (logs/noise_free_measures.log)
    PYTHONPATH=. .venv/bin/python scripts/noise_free_waves.py figures     # 116 and 120
    PYTHONPATH=. .venv/bin/python scripts/noise_free_rho.py households    # 66.9's first check and figure 124 (GPU, about 15 min)
    PYTHONPATH=. .venv/bin/python scripts/noise_free_rho.py recovery      # 66.9's second check (GPU, about 10 min)
    PYTHONPATH=. .venv/bin/python scripts/noise_free_rho.py figure        # 124 from the saved means
    PYTHONPATH=. .venv/bin/python -m pytest tests/test_noise_free_waves.py

## 67. Noisy copies of clean households, and the methodology file's noise model: eight copies help a little under v2's noise (+0.115 log q) and not at all under the file's; the file's noise puts couples' representative β at 0.15–0.18, with the PSID-level arms; the representative θ moves about two se between ensembles

*67.0–67.1 are the launch record, written before the run.*

**Request (user, 2026-11-09).** After the comparison of "psid noise methodology.md" with our noise: "ok let's try the file's noise method. heavy tail sounds plausible. but at this time, I want to try differently. the current model's bottleneck is distinguishing the noise from signal. So, let's make multi data from one non noise clean data. we can add noise differently while keeping the same original data. with this method, we can duplicate many data and give the model more information about the noise vs signal. Additionally, pls show me the training process via csv fil. save metrics per csv like usual ML does, and save the csv where that I can see."
- **The user chose:**
  - K fixed noisy copies first ("my first idea was K fixed copies. let try K fixed copies first and try new noise every epoch later if K fixed dont work");
  - the file's noise model as written;
  - three arms (below), five members each.
- The plan was approved as it stands here.

### 67.0 Design

| arm | noise | copies of each clean window | against |
|---|---|---|---|
| v2_k8 | v2's (w07's) | 8 | w07 (64): the copies alone, on identical held-out windows |
| file_k1 | the methodology file's | 1 | w07: the noise model alone |
| file_k8 | the methodology file's | 8 | file_k1: the copies under the file's noise, on identical held-out windows |

**Why copies may help.** w07's five members reach their best validation loss at epoch 23–30, with training loss still falling, and stop 20 epochs later. At the best epoch, training loss is 0.14–0.23 below validation. Each household carries one fixed noise draw, which the network can fit. With eight draws on the same clean window, fitting a draw is eight times harder.

**What copies cannot do.** They add no information about θ to any one household's data. At best the network gets closer to the posterior those data allow. For scale, doubling the number of households bought +0.19 in held-out log q and no sharpness (63.8), and copies of the same clean windows should buy less than new households. So the main test is held-out log q, paired on identical windows, not posterior width.

**The file's noise model** (`scripts/psid_noise.py`, built from the file's text; the module the file names is not on this machine). Every error multiplies the magnitude, x·exp(u): zeros stay zero, signs are kept and age is never touched. The four errors are independent, and each household (and each copy) draws its own parameters from the file's priors.
- **Income:** u_t = b(log y*_t − ref_t) + σ_v z_t, z an AR(1) across waves, with σ_v ~ U(0.08, 0.14), b ~ U(−0.20, 0) and ρ ~ U(0, 0.3).
  - ref_t is the file's "wave's cross-sectional mean of log y*". For windows it is the mean clean log income at each window position over w07's 638,976 training windows: 10.724, 10.755, 10.779, 10.795, 10.803, 10.804, 10.799. It is fixed once, so every scoring uses the same reference.
- **Consumption:** iid normal, σ_c ~ U(0.12, 0.25).
- **Liquid and illiquid wealth:** u = σ t_ν, a unit-variance Student t clipped at |u| ≤ 3 (the file's "≈ 20×", read as log points), iid across waves, ν ~ U(3, 8).
  - σ² = s V / 2, with s ~ U(0.3, 0.7) and V the file's `calibrate_asset_sigma(observed=True)` on PSID couples: ((p75 − p25)/1.349)² of one-wave changes in log wealth, over pairs where both waves are positive.
  - **PSID couples (409):** liquid V 1.517 over 675 pairs, so σ 0.48–0.73; illiquid V 0.553 over 1,955 pairs, so σ 0.29–0.44.
  - Liquid's pairs are few because the gross definition makes card debt negative; negative balances still get the noise on their magnitude, as the file specifies.
- **Not built, as in the file:**
  - transfers' non-reporting and the income timing offset (its TODOs);
  - illiquid wealth by component (the model has one illiquid asset);
  - any conversion to the network's input scale (57.4's).

**Copies.** `optionA.windows_raw(..., copies=K)` cuts the clean windows once and noises them K times. Copy k draws from its own streams, k × 10⁷ above copy 0's, clear of every other window seed.
- θ and the draw id repeat, so the grouped split keeps all copies of a household on the same side.
- Copy 0 is exactly the windows of `copies=1`. Held-out and SBC windows are cut as before, so v2_k8 is scored on w07's own held-out windows and file_k8 on file_k1's.
- An epoch over 8 copies is 8 passes over the clean windows. Patience and the cap are scaled to keep about today's passes: 3 and 25 epochs (24 and 200 passes, against 20 and 200).

**The training CSVs** (`hh_npe.npe.train.EpochCSV`). Every `optionA.py train` now writes one row per epoch, flushed as the epoch ends:
- to `training_metrics/<run>/s<seed>.csv` in the repository, where `<run>` is the output path after `outputs/` (here `training_metrics/noise_copies/<arm>/w07/`);
- and to `metrics.csv` beside the checkpoint.

Columns: epoch, passes, train_loss, val_loss, best_val_loss, is_best, epochs_since_best, epoch_sec, elapsed_min, grad_norm_mean, grad_norm_max, lr, n_train_rows, n_val_rows, gpu_mem_gb.
- They are read from sbi's own loop: a wrapper on `_converged`, which sbi calls once per epoch, and the norms its `clip_grad_norm_` returns. Training is unchanged; the same seed gives bit-identical losses with and without the logger.
- `scripts/training_metrics.py backfill` writes the same layout for w07 and none_w07 from their `training_summary.json`. The losses are there; the columns sbi did not store are empty.

**Measures:**
- **Calibration:** held-out and SBC 90% coverage (gate 0.88–0.92), each arm on its own noise.
- **The main test:** held-out log q paired on identical windows: v2_k8 against w07, and file_k8 against file_k1. Weighted mean difference, with a 95% interval over resampled households.
  - **Fixed copies "work"** if v2_k8 beats w07 and the interval is above 0. If they don't, the next run draws new noise every epoch.
- **One household:** information, ordering, β below 0.3.
- **The population se at θ₀**, against w07's, with paired resampling.
- **Training, from the CSVs:** passes to the best epoch, the best validation loss, and the training − validation gap there (w07: 0.14–0.23).
- **Cross-noise:** the four networks on each other's held-out windows.
- **PSID couples:** medians, the share of ρ below 1 (does the file's noise move 66.9's reading?), and the representative θ beside w07, v2_b010, typical and gross.

**Figures** (68/95% contours on every estimate):
- 125: training curves from the CSVs;
- 126–128: SBC ranks for v2_k8, file_k1 and file_k8;
- 129: paired log q and precision;
- 130: PSID couples' representative θ under every arm against Laibson et al.'s point;
- 131–132: a simulated and a PSID household under file_k8.

**Caveats the results will carry:**
- The file's priors are literature numbers and its own judgment calls (its [A] tags).
- Its asset σ is on log|value|, with no conversion to the network's scale (57.4).
- Its income noise adds to a model income already more volatile than PSID's (43.7, 57.2).
- The file's noise is not PSID's measured noise: the diagnostic in 67.1 shows where they differ.
- Simulated households, except the PSID rows.

**Code:**
- New:
  - `scripts/psid_noise.py`;
  - `scripts/training_metrics.py`;
  - `scripts/noise_copies.py`;
  - `scripts/run_noise_copies.sh`;
  - tests `test_psid_noise.py`, `test_noise_copies.py`, `test_training_metrics.py`.
- `optionA.py`:
  - `add_obs_noise` dispatches to the file's model;
  - `Spec`, `spec_of` and the config carry it as `noise_model`; older configs give the same Spec as before;
  - `windows_raw(copies=)`;
  - `train --noise_model --noise_copies --metrics_dir`;
  - `metrics_paths`, `noise_record`.
- `hh_npe/npe/train.py`: `EpochCSV`, and `train_npe(metrics_csv=, passes_per_epoch=)`.
- `cross_noise_heldout.py`: ensembles may differ in how they were trained (`optionA.TRAINING_KEYS`), and `--per_row` saves each household's log q.
- `laibson_comparison.py`: colours for the three arms.

### 67.1 Gates before launch

All pass.
1. **Tests.** The whole suite passes with the GPU hidden: 664 passed, 37 skipped (33 new).
   - **v2's path is unchanged.** w07's held-out check, rerun through the changed noise and window code, gives `outputs/waves/w07/heldout_check.json` exactly (log q 3.647954).
2. **The file's noise, calibrated** (`psid_noise.py calibrate`): the V, σ and reference of 67.0.
   - **Diagnostic** (`psid_noise.py check`, not a pass or fail): 989 held-out simulated couples, one window each, read with 57.2's estimator. σ on log|value|, rw+drift, typical / with gross errors:

| | the model alone | v2's noise | the file's noise | PSID couples (57.2) |
|---|---|---|---|---|
| income | 0.229 / 0.301 | 0.229 / 0.301 | 0.239 / 0.291 | 0.078 / 0.187 |
| consumption | 0 / 0.094 | 0.071 / 0.131 | 0.188 / 0.211 | 0.161 / 0.194 |
| liquid | 0.193 / 0.579 | 0.218 / 0.581 | 0.747 / 0.832 | 0.685 / 0.899 |
| illiquid | 0 / 0 | 0.279 / 0.266 | 0.306 / 0.308 | 0.431 / 0.728 |

   - **What it shows:**
     - The file's noise reproduces PSID's consumption and liquid readings.
     - It stays below PSID's illiquid readings, most with gross errors counted.
     - Income is set by the model's own volatility, with or without the file's income error.
3. **The smoke chain** (`SMOKE=<dir> scripts/run_noise_copies.sh`) ran every stage to DONE.
   - **Two fixes came out of it:**
     - The population fit takes RESULTS 64's w07. The smoke's own w07, under the same name, clashed with the fit's cached Newton points.
     - `noise_copies.py measures` reads its inputs under `--root`. It had defaulted to `outputs/noise_copies` even in smoke.
   - Nothing was written into `outputs/`, `figures/` or `training_metrics/`.
   - The cross-noise columns for w07's and v2_k8's noise agree exactly, as do file_k1's and file_k8's: the copies leave the held-out windows unchanged.
4. **Timing.** Two real 8-copy members trained at once, each with 5,111,808 rows (8 × 638,976).
   - An epoch took 573–593 s.
   - Allocated GPU memory was 3.6 GB per member (9.2 GB reserved for both), and RAM about 12 GB.
   - They were stopped after one epoch.
   - **Expected cost:**
     - 8-copy members take 1–4 h each (cap 25 epochs, patience 3);
     - file_k1's take about 1 h, like w07's;
     - training is about 12 h (8–23 h) two at a time, and evaluation about 1.5 h.

### 67.2 The run

- **The chain** (`scripts/run_noise_copies.sh`, pid 1478186) ran every stage to DONE in 11 h 16 min, inside the 10–25 h estimate.
  - Training took 9.0 h for the 15 members, two at a time.
  - Evaluation took 2.3 h, 1.75 h of it the population fit.
  - No stage failed. The logs hold no errors, only a torch deprecation warning.
- **Minutes per member:** v2_k8 87–114, file_k1 38–53, file_k8 56–76 (w07: 51–60).
- **Every per-epoch CSV matches sbi's own record.** All 15 files in `training_metrics/noise_copies/<arm>/w07/` agree with each member's `training_summary.json`, epoch for epoch.
- **Fixed after the run: the SBC figure titles.** Figures 126–128 were titled "w07", because every arm's run directory is named `w07`.
  - `sbc_optionA2.py` now takes `--name`, and the chain passes the arm.
  - `noise_copies.py figures` redraws 126–128 from each arm's saved `sbc16.npz`. The ranks are unchanged; only the titles differ.

### 67.3 Calibration: all three arms pass

| 90% coverage, held-out / SBC | w07 (64) | v2_k8 | file_k1 | file_k8 |
|---|---|---|---|---|
| β | 0.900 / 0.904 | 0.906 / 0.902 | 0.900 / 0.902 | 0.901 / 0.901 |
| δ | 0.902 / 0.894 | 0.895 / 0.893 | 0.891 / 0.893 | 0.886 / 0.889 |
| ρ | 0.910 / 0.904 | 0.903 / 0.903 | 0.892 / 0.898 | 0.898 / 0.900 |
| R_γ | 0.906 / 0.888 | 0.902 / 0.889 | 0.900 / 0.889 | 0.900 / 0.891 |

- **Every cell is inside the 0.88–0.92 gate** (0.886–0.906). Each arm is scored on its own noise.
- **SBC rank tests,** one household per draw:
  - **β, δ and ρ pass.** KS p is 0.85, 0.94 and 0.52 for v2_k8; 0.96, 0.82 and 0.70 for file_k1; 0.74, 0.46 and 0.78 for file_k8. Every rank ECDF stays inside the band (figures 126–128).
  - **R_γ's KS p is 0.009, 0.001 and 0.001.** These are the same 82 values of R_γ on which w07 gives 0.0003 (66.3), so this is the open point that predates the run, not a new finding.

### 67.4 Training, from the CSVs: copies delay the overfit to one noise draw

| each arm's 5 members | w07 | v2_k8 | file_k1 | file_k8 |
|---|---|---|---|---|
| epochs | 43–50 | 9–12 | 35–41 | 6–8 |
| passes over the clean windows at the best epoch | 23–30 | 48–72 | 15–21 | 24–40 |
| best validation loss | 3.275–3.290 | 3.158–3.198 | 4.299–4.317 | 4.295–4.312 |
| rise in validation loss from the best to the stop | 0.07–0.15 | 0.02–0.07 | 0.12–0.19 | 0.00–0.04 |
| training − validation loss at the best | −0.23 to −0.14 | −0.29 to −0.16 | −0.13 to −0.06 | −0.16 to −0.06 |

Losses are on the flow's scale (−log q); a lower validation loss is better.

**Under v2's noise the copies let training run longer** (figure 125, left).
- w07's validation loss turns after 23–30 passes and rises 0.07–0.15 by the stop. v2_k8's keeps falling to 48–72 passes and then stays nearly flat.
- **v2_k8's best validation loss is 0.08–0.13 lower,** and every v2_k8 member beats every w07 member.

**The training − validation gap at the best epoch did not shrink** (−0.16 to −0.29, against −0.14 to −0.23).
- v2_k8 has seen each clean household 48–72 times by its best epoch, and it still fits them. What the copies remove is the overfit to the single noise draw, which turned w07's validation loss.
- If anything, the copy arms' gap is understated. sbi averages an epoch's training loss while the weights move, and an 8-copy epoch spans 8 passes.

**Under the file's noise the copies change nothing at the best epoch** (figure 125, middle).
- file_k1 overfits sharply after 15–21 passes: its validation loss rises 0.12–0.19.
- file_k8 stays flat to 48–64 passes.
- Both reach the same best, 4.30–4.32. Early stopping had already caught file_k1 at the best its data allow.

### 67.5 The main test: fixed copies work under v2's noise, and do nothing under the file's

Held-out log q per household, paired on identical windows (2,048 draws), with a 95% interval from resampled households (`noise_copies.py measures`, figure 129):

| | difference in log q [95%] | members |
|---|---|---|
| v2_k8 − w07 (v2's noise) | **+0.115 [+0.085, +0.142]** | v2_k8 3.534–3.632 against w07 3.423–3.498 |
| file_k8 − file_k1 (the file's noise) | −0.005 [−0.036, +0.023] | 2.469–2.519 against 2.481–2.510 |

- **By the rule set before the run (67.0), fixed copies work:** v2_k8 beats w07 and the interval is above 0. The gain is the same for single members as for the ensemble.
- **Its size:**
  - 63.8's doubling of the training draws bought +0.19, and it projected about +0.1 for another doubling, which would take about 6 GPU-days of simulation.
  - Eight noisy copies buy +0.115, about what that next doubling would, for 1.7–1.9 times the training time and no new simulation. (63.8 used two-member ensembles on v2's 24–45 window, so the scales are close, not identical.)
  - For scale, a 5-member ensemble beats its own members by about +0.18, in both arms.
- **Under the file's noise the copies buy nothing.** The interval is centred on 0.

### 67.6 One household and the population at θ₀

| | w07 | v2_k8 | file_k1 | file_k8 |
|---|---|---|---|---|
| held-out log q | 3.648 | 3.763 | 2.587 | 2.582 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.504 / 0.469 / 0.523 / 0.470 | 0.519 / 0.482 / 0.536 / 0.473 | 0.405 / 0.400 / 0.453 / 0.411 | 0.410 / 0.406 / 0.454 / 0.413 |
| information ÷ w07's: β / δ / ρ / R_γ | | 1.06 / 1.06 / 1.05 / 1.01 | 0.67 / 0.76 / 0.76 / 0.79 | 0.68 / 0.78 / 0.76 / 0.79 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.714 / 0.689 / 0.735 / 0.687 | 0.724 / 0.697 / 0.743 / 0.690 | 0.643 / 0.626 / 0.667 / 0.644 | 0.648 / 0.630 / 0.670 / 0.644 |
| median posterior sd (SBC): β / ρ | 0.181 / 0.888 | 0.179 / 0.877 | 0.198 / 0.954 | 0.197 / 0.957 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.26 / 0.25 / 0.26 / 0.24 | 0.27 / 0.26 / 0.28 / 0.24 | 0.16 / 0.20 / 0.20 / 0.18 | 0.17 / 0.20 / 0.20 / 0.18 |
| β 90% width (median), true β 0.1–0.3 / 0.8–1.0 | 0.590 / 0.509 | 0.589 / 0.498 | 0.643 / 0.587 | 0.636 / 0.587 |
| population se at θ₀ ÷ w07's: β / δ / ρ / R_γ [90%] | | 1.04 [1.00, 1.09] / 1.06 [1.01, 1.10] / 0.98 [0.94, 1.01] / 0.93 [0.91, 0.96] | 1.23 / 1.24 / 1.62 / 1.59 | 1.22 / 1.24 / 1.49 / 1.47 |

**The copies sharpen one household's posterior a little.**
- The share of prior variance removed rises 0.013–0.015 for β, δ and ρ, and information 5–6%. 63.8's doubling sharpened nothing (±0.011).
- **β below 0.3 is unchanged** (width 0.589 against 0.590). Its limit is behaviour at the borrowing limit (64.12, 66.4), which no training change reaches.

**The population se at θ₀ does not improve for β and δ** (1.04 and 1.06). R_γ improves (0.93).
- At θ₀, the spread of one household's estimate barely changes (β 0.123 against 0.122), and neither does the Jacobian (β 0.967 against 0.974). R_γ's Jacobian is 8% steeper.
- At seven waves most of this se is households differing (64.8), which training cannot change.

**The file's noise costs one household 21–33% of its information,** most for β (0.67–0.68).
- It is heavier than v2's in consumption (0.12–0.25 against 0–0.15) and liquid wealth (σ 0.48–0.73 against 0–0.10), and it adds income noise, mean reversion and t tails (67.0–67.1).
- The population se rises 22–24% for β and δ and 47–62% for ρ and R_γ.
- file_k8 against file_k1: information 1.00–1.03; population se 0.99 and 1.00 for β and δ, 0.92 for ρ and R_γ (intervals 0.88–0.97).

### 67.7 Cross-noise: v2's networks are overconfident on the file's noise; the file's stay calibrated on v2's

The held-out draws and households are the same in every cell. Only the noise differs (`cross_noise_heldout.py --per_row`):

| network, 90% coverage β / δ / ρ / R_γ (log q) | on v2's noise | on the file's noise |
|---|---|---|
| w07 | 0.90 / 0.90 / 0.91 / 0.91 (3.648) | 0.87 / 0.86 / 0.89 / 0.83 (1.509) |
| v2_k8 | 0.91 / 0.90 / 0.90 / 0.90 (3.763) | 0.86 / 0.85 / 0.88 / 0.82 (1.451) |
| file_k1 | 0.91 / 0.91 / 0.90 / 0.92 (2.925) | 0.90 / 0.89 / 0.89 / 0.90 (2.587) |
| file_k8 | 0.91 / 0.90 / 0.91 / 0.92 (2.923) | 0.90 / 0.89 / 0.90 / 0.90 (2.582) |

- **v2's networks are overconfident on the file's noise:** coverage 0.82–0.89, lowest for R_γ and δ, and they score 1.1 nats below the file's own networks.
  - v2_k8 does slightly worse there than w07 (1.451 against 1.509). Fitting v2's noise more closely costs a little off it.
- **The file's networks stay calibrated on v2's lighter noise** (0.90–0.92) and gain 0.34 nats from it. They still score 0.72–0.84 below v2's networks: a network trained on heavier noise discounts what could be noise, as 66.7's noisy networks did on noise-free windows.
- The columns for w07's and v2_k8's noise are identical, and so are those for file_k1's and file_k8's. Copy 0 is the one-copy window (67.1).

### 67.8 PSID couples: the file's noise puts the representative β at 0.15–0.18, with the PSID-level arms

| PSID couples (409): median of posterior means / median posterior sd | β | δ | ρ | R_γ | ρ means below 1 |
|---|---|---|---|---|---|
| w07 (66.8) | 0.483 / 0.185 | 0.9877 / 0.0113 | 2.69 / 0.96 | 1.057 / 0.0101 | 0.5% |
| v2_k8 | 0.485 / 0.181 | 0.9879 / 0.0108 | 2.66 / 0.95 | 1.057 / 0.0101 | 0.7% |
| file_k1 | 0.521 / 0.192 | 0.9833 / 0.0141 | 2.76 / 0.99 | 1.059 / 0.0102 | 0% |
| file_k8 | 0.522 / 0.188 | 0.9831 / 0.0138 | 2.73 / 0.98 | 1.060 / 0.0102 | 0% |

- **The copies leave couples' estimates where they were.**
- **The file's noise raises couples' median β by 0.04 and lowers δ by 0.005.** The posteriors are slightly wider.
- **Its heavier consumption noise does not bring back 66.9's low ρ.** A network trained on that noise reads couples' ρ at 2.73–2.76, and none of them fall below 1. The low ρ needed a network that never saw noise.

**The representative θ** (`laibson_comparison.py --refresh 4`, figure 130; bootstrap se):

| | β | δ | ρ | R_γ | |
|---|---|---|---|---|---|
| Laibson et al. (reported se) | 0.5305 (0.114) | 0.9891 (0.0051) | 1.94 (0.435) | 1.05, calibrated | |
| w07 | 0.384 (0.031) | 0.9941 (0.0010) | 1.84 (0.13) | 1.0448 (0.0016) | 66.8, reproduced from cache |
| **v2_k8** | **0.453** (0.026) | **0.9921** (0.0009) | **1.60** (0.085) | **1.0428** (0.0014) | converged; misfit ≤ 0.12 se |
| **file_k1** | **0.151** (0.023) | **0.9989** (0.0003) | **1.94** (0.21) | **1.0466** (0.0036) | converged; misfit ≤ 0.24 se; 1.9% of the bootstrap past β's floor |
| **file_k8** | **0.179** (0.056) | **0.9987** (see below) | **2.34** (0.31) | **1.0503** (0.0053) | converged; misfit ≤ 0.21 se; 6.7% past β's floor |
| v2_b010 | 0.437 (0.027) | 0.9928 (0.0009) | 1.58 (0.085) | 1.0423 (0.0014) | 63.10, reproduced |
| typical_b010 | 0.132 (0.019) | 0.9991 (0.0003) | 1.95 (0.34) | 1.0382 (0.0017) | 63.10, reproduced |
| gross_b010 | 0.157 (0.011) | 0.9986 (0.0002) | 1.11 (0.079) | 1.0364 (0.0009) | 63.10, reproduced |

**The file's noise model gives the PSID-level answer.** Couples' representative β is 0.15–0.18, beside typical's and gross's 0.13–0.16 and 0.2–0.3 below v2's arms (0.38–0.45).
- The file's model was written from the literature, independently of our calibration. A third noise model of PSID's size gives the same answer as the two calibrated on PSID, so 61's and 63.10's finding holds: the error model decides the population β.
- It works as before: a network's bias on simulated couples depends on the noise it was trained for.
  - At Laibson et al.'s θ, simulated couples come out at mean β 0.608–0.609 and δ 0.969–0.970 under the file's networks. Under v2's they come out at 0.552–0.566 and 0.977–0.978.
  - PSID couples come out at 0.532–0.538 and 0.975–0.976 under the file's networks, and 0.495–0.501 and 0.979–0.980 under v2's.

**file_k8's se for δ is set by one bootstrap draw.**
- One of its 1,000 draws ran to the box's corner (β 0.999, δ 0.851, ρ 0.51). The bootstrap takes one Newton step per draw with a resampled Jacobian, and on that draw the Jacobian was near singular.
- With it, δ's se is 0.0048; without it, about 0.0007 (1.48 × the median absolute deviation). Its 90% interval is 0.9967–0.9995.
- **β's wider interval is not that draw.** It runs 0.101–0.269, against file_k1's 0.112–0.188.

**New: the representative θ depends on the ensemble by about two bootstrap se.**
- v2_k8 and w07 share the window, the noise model and the training draws; they differ only in how they were trained. Yet v2_k8's β is 0.069 higher (2.2–2.6 se) and its ρ 0.24 lower (1.9–2.8 se).
  - Per couple the two agree (medians 0.485 against 0.483). What moves the fit is a small difference in bias on simulated couples (mean β at Laibson et al.'s θ: 0.552 against 0.566).
  - The ridge between β and δ amplifies that difference: their bootstrap correlation is −0.93 to −0.96.
- file_k8 and file_k1 differ by 0.028 in β (0.5–1.2 se) and 0.40 in ρ (1.3–1.9 se).
- The bootstrap resamples households, not networks, so it leaves this out.
- **This revises 66.8's reading.** There, w07 against v2_b010 (β −0.053, ρ +0.25) was put down to "the training window and the members". v2_k8, on w07's window, lands within 0.016 of v2_b010's β and 0.01 of its ρ, so most of that gap can be the members.
- The noise model still moves β 0.2–0.3: three to four times the spread between ensembles.

### 67.9 Reading

- **Fixed noisy copies work under v2's noise, by the rule set before the run.**
  - Held-out log q rises +0.115 [+0.085, +0.142], every member improves, and one household's information on β, δ and ρ rises 5–6%.
  - They work by delaying the overfit to one noise draw, so the networks train 2–3 times as many passes before validation turns.
  - That is about what another doubling of the training draws would buy (63.8's projection, about 6 GPU-days of simulation), for 1.7–1.9 times the training time and no new simulation.
- **They do nothing under the file's noise** (−0.005 [−0.036, +0.023]). There, the one-draw arm's best already sits where its data allow.
- **The population se and PSID couples barely move.**
  - The population se at θ₀ does not fall for β and δ (1.04 and 1.06); R_γ's falls (0.93).
  - PSID couples' estimates are unchanged.
- **So the user's premise holds, in a small way.** The network was losing some information to memorised noise draws, but only a small part. The larger limits are a household's seven waves (63.4, 64) and the noise itself: removing it would multiply the information on β, δ and ρ by 2.1–2.4 at seven waves (66.4).
- **New noise every epoch:**
  - The user's plan was to try it if fixed copies failed. They passed the test, so the plan does not call for it; whether to try it anyway is the user's decision.
  - I expect a small gain at most. The training gap at the best epoch stays, because the clean households are memorised, and fresh noise does not address that. Under the file's noise even eight copies add nothing.
- **The methodology file's noise model:**
  - It costs one household 21–33% of its information against v2's.
  - Both kinds of network stay calibrated on their own noise. v2's networks are overconfident on the file's noise (coverage 0.82–0.89).
  - It puts couples' representative β at 0.15–0.18, with the PSID-level arms: a third noise model gives the same answer.
  - Its heavier consumption noise does not bring back low ρ.
- **New caveat for §1:** two ensembles trained for the same noise and window differ by about two bootstrap se in the representative θ. The noise model still dominates (0.2–0.3 in β against 0.07). §1 keeps v2_b010 and carries the caveat.
- **Nothing more is run.**
- **Caveats:**
  - **The file's priors** are literature numbers and its own judgment calls (its [A] tags). Its asset σ is on log|value|, with no conversion to the network's scale (57.4).
  - **Its income noise** adds to a model income already more volatile than PSID's (43.7, 57.2). It reproduces PSID's consumption and liquid readings and stays below its illiquid ones (67.1).
  - **One K (8), and fixed draws.**
  - **The copy arms' patience and cap** are scaled to keep the passes (3 and 25 epochs). No v2_k8 or file_k8 member reached the cap.
  - **One θ₀** for the population se.
  - **Simulated households,** except the PSID rows.

**Figures:**
- 125: training curves from the CSVs, validation and training loss against passes, with none_w07 for reference;
- 126–128: SBC ranks, v2_k8, file_k1 and file_k8;
- 129: paired log q, information and population se against w07;
- 130: PSID couples' representative θ under every arm against Laibson et al.'s point, 68/95%;
- 131–132: a simulated and a PSID household under file_k8, 68/95%.

**Training CSVs:** `training_metrics/noise_copies/<arm>/w07/s<seed>.csv`, beside w07's and none_w07's in `training_metrics/waves/w07/` and `training_metrics/waves_none/w07/`.

**Reproduce** (from the chain's outputs):

    PYTHONPATH=. .venv/bin/python scripts/noise_copies.py measures    # 67.3-67.8 (logs/noise_copies_measures.log)
    PYTHONPATH=. .venv/bin/python scripts/noise_copies.py figures     # 125-129
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_noise_copies.py tests/test_psid_noise.py tests/test_training_metrics.py

## 68. A new noise draw every epoch: no gain over fixed copies under v2's noise, a small one under the file's (+0.027 log q); a third v2-noise ensemble puts couples' representative β at 0.444, beside v2_k8's 0.453

*68.0–68.1 are the launch record, written before the run.*

**Request (user, 2026-11-10).** "let's try new noise every epoch". In RESULTS 67 the user's rule was "let try K fixed copies first and try new noise every epoch later if K fixed dont work".
- Fixed copies passed under v2's noise (+0.115 log q, 67.5) and failed under the file's (−0.005).
- **The user chose both noises.**
- The plan was approved as it stands here.

### 68.0 Design

| arm | noise | training data | against |
|---|---|---|---|
| v2_fresh | v2's (w07's) | a new noise draw every epoch | v2_k8 (8 fixed copies) and w07 (one draw), on identical held-out windows |
| file_fresh | the methodology file's (67.0) | a new noise draw every epoch | file_k1 (one draw) and file_k8 (8 fixed copies), on identical held-out windows |

Everything else is w07's: the window, box, training runs, seeds 0–4, batch and learning rate.

**Why.** Under fixed copies the network still sees each noise draw once per epoch. With a new draw every epoch no draw is ever seen twice, so the overfit to a noise draw that turned w07's validation loss (67.4) cannot happen.
- **What it cannot change:** each clean household is still seen every epoch, and 67.4 found the train − validation gap at the best epoch unchanged under copies. So a small gain over v2_k8 at most is expected.
- Under the file's noise even eight copies added nothing, but that arm is where the user's rule called for this test.

**The draws.** Epoch e trains on draw e − 1. Draw e is RESULTS 67's copy e: noise from `NOISE_SEED + seed + offset + e × 10⁷`, the mask likewise.
- Draw 0 is w07's (file_k1's) training data, so epoch 1 is exactly w07's first epoch.
- Draws 0–7 are v2_k8's (file_k8's) eight copies, seen one per epoch instead of all eight every epoch.
- Seeds for draws up to 200 stay below 2³¹ and clear of every other window seed.
- **The validation rows keep draw 0**, which is w07's own validation set, households and noise alike. Early stopping runs on a fixed set, and the validation curve sits on w07's scale.
- Patience is 20 epochs and the cap 200, the same passes as w07 and v2_k8.
  - sbi keeps the last weights when the cap is reached. The fresh path then restores the best ones and records it (`fresh_noise_restored_best_at_cap`).

**How.** sbi's loop has no callback. It calls `_converged` once before each epoch, and trains from one concatenated copy of the data on the training device.
- `hh_npe.npe.train.FreshNoise` keeps a handle on that copy by wrapping `get_dataloaders`, on top of the grouped split.
- It also wraps `_converged`: after sbi's own check, when training goes on, it writes the next draw into the training rows in place.
- The redraw comes before sbi starts its epoch timer, so `epoch_sec` stays training time.
- It draws nothing from torch's global generator. A redraw that returns the same data gives bit-identical losses (test).
- `optionA.windows_raw` is split into `clean_windows` and `noisy_copy` with unchanged output, and `fresh_redraw` builds draw e (`train --fresh_noise`).

**Measures:**
- **Calibration:** held-out and SBC 90% coverage (gate 0.88–0.92).
- **The main tests:** held-out log q paired on identical windows, with a 95% interval over resampled households.
  - **v2_fresh − v2_k8:** a new draw every epoch "beats fixed copies" if the interval is above 0.
  - **file_fresh − file_k1:** it "works under the file's noise" if the interval is above 0.
  - Also v2_fresh − w07 and file_fresh − file_k8.
- **Training (CSVs):**
  - passes to the best epoch and the best validation loss (v2_fresh's on exactly w07's validation set);
  - the rise after the best;
  - the train − validation gap at the best;
  - members at the cap.
- **One household:** information, ordering, β below 0.3.
- **The population se at θ₀:** paired resampling.
- **Cross-noise:** the six networks on both noises.
- **PSID couples:**
  - medians and the share of ρ below 1;
  - the representative θ beside w07, v2_k8, file_k1, file_k8, v2_b010, typical and gross;
  - and 67.8's new question: where a third v2-noise ensemble lands against w07's 0.384 and v2_k8's 0.453.

**Figures** (68/95% contours on every estimate):
- 133: training curves from the CSVs;
- 134–135: SBC ranks for v2_fresh and file_fresh;
- 136: paired log q and precision;
- 137: PSID couples' representative θ under every arm against Laibson et al.'s point;
- 138–139: a simulated and a PSID household under v2_fresh.

**Caveats the results will carry:**
- one noise schedule (a new draw every epoch, the validation set fixed at draw 0);
- the file's noise caveats (67.0);
- simulated households, except the PSID rows.

**Code:**
- New: `scripts/fresh_noise.py`, `scripts/run_fresh_noise.sh` and `tests/test_fresh_noise.py`.
- `optionA.py`:
  - `clean_windows`, `noisy_copy` and `fresh_redraw`;
  - `train --fresh_noise`;
  - `TRAINING_KEYS` gains `fresh_noise`.
- `hh_npe/npe/train.py`: `FreshNoise`, and `train_npe(redraw_x=)`.
- `noise_copies.report` takes its columns.
- `optionA.py train --max_epochs 0` now means one epoch. It had read as "not given" (68.1).

### 68.1 Gates before launch

All pass.
1. **Tests.** The whole suite passes with the GPU hidden: 678 passed, 37 skipped (13 new).
   - **The window code is unchanged.** w07's held-out check, rerun through the split code, gives `outputs/waves/w07/heldout_check.json` exactly (log q 3.647954, no field differs).
2. **The data path, on the real shards** (CPU):
   - draw 0's θ, draw ids and windows are bit-identical to w07's training windows (638,976 rows);
   - draw 1 differs;
   - a redraw takes 1.3 s (v2's noise).
3. **The smoke chain** (`SMOKE=<dir> scripts/run_fresh_noise.sh`, `--max_epochs 2`, so the training rows took new draws) ran every stage to DONE.
   - **One fix came out of it:** `fresh_noise_restored_best_at_cap` joined `optionA.TRAINING_KEYS`, since cross-noise had refused the arms over it.
   - Nothing was written into `outputs/`, `figures/` or `training_metrics/`, and the fit's real cache is unchanged.
4. **Timing:** one real v2_fresh member and one file_fresh member, trained together for 3 epochs (seed 0, with the test suite running alongside).
   - An epoch took 57–73 s (v2_fresh) and 67–89 s (file_fresh). The redraw and its checks added 2.5–3 s per epoch.
   - Allocated GPU memory was 0.50 GB per member, and peak RAM 2.4–2.7 GB.
   - **GPU training is not bit-reproducible, so the planned check "epoch 1 equals w07's" cannot be made.**
     - Two plain w07 runs with seed 0 and the same code and data differ in epoch 1's training loss (4.942 and 4.926) and validation loss (4.416 and 4.405). Both differ from the stored w07's (4.941, 4.452).
     - The fresh members' epoch 1 (4.926 and 4.955) lies in that spread. Check 2 shows the data are the same.
     - Retraining any earlier ensemble would reproduce it only up to this spread. Scoring stored members is deterministic (check 1).
   - The two plain runs and one fresh run of that check were started with `--max_epochs 0`, which then meant the default cap. They were stopped by PID at epoch 21; this is fixed.
   - **Expected cost:** members train for 1–4 h each at about 70 s per epoch (cap 200, patience 20). Training is about 8 h (4–20 h) two at a time, and evaluation about 1.5 h.

### 68.2 The run

- **The chain** (`scripts/run_fresh_noise.sh`, pid 1520556) ran every stage to DONE in 8 h 17 min, against about 9.5 h expected (5.5–21.5 h).
  - Training took 6 h 46 min for the 10 members, two at a time.
  - Evaluation took 1 h 31 min, 1 h 4 min of it the population fit.
  - No stage failed. The logs hold only warnings (torch's deprecations, Sobol' sample sizes).
- **Minutes per member:** v2_fresh 80–103, file_fresh 55–71 (w07 51–60, v2_k8 87–114; file_k1 38–53, file_k8 56–76).
- **Every member stopped on patience,** v2_fresh after 66–84 epochs and file_fresh after 46–58. None reached the cap, so no best weights had to be restored.
- **Every per-epoch CSV matches sbi's own record.** All 10 files in `training_metrics/fresh_noise/<arm>/w07/` agree with each member's `training_summary.json`, epoch for epoch.
- **The redraw ran every epoch.**
  - Every member's config records `fresh_noise`.
  - Wall time beyond the epochs' own is 0.9 s per epoch for v2_fresh and 1.6 s for file_fresh, against 0.0 for w07.
  - Epoch 1 trains on draw 0. Its training loss lies within 0.004–0.033 of the one-draw twin with the same seed (w07, file_k1), the GPU spread of 68.1.
- **Allocated GPU memory** is 0.50 GB per member, against 3.63 GB for the 8-copy members, which hold all eight copies on the device.
- **Fixed after the run:**
  - **Colours.** In figure 133 v2_fresh and file_fresh were shades of w07's blue and file_k1's orange, too close to read; in figure 137 both were the same grey. They now have hues of their own (`fresh_noise.COLOR`, `laibson_comparison.ARM_COLOR`).
    - Figures 133 and 136 were redrawn by `fresh_noise.py figures`.
    - Figure 137 was redrawn by the new `laibson_comparison.py --replot`, which plots the saved fit and fits nothing.
  - **A member-level check** (68.5), added after the run and not part of the rule. `fresh_noise.py measures` now reports it; the rest of `fresh_noise.json` is unchanged.

### 68.3 Calibration: both arms pass

| 90% coverage, held-out / SBC | v2_fresh | file_fresh |
|---|---|---|
| β | 0.913 / 0.902 | 0.900 / 0.900 |
| δ | 0.894 / 0.891 | 0.891 / 0.890 |
| ρ | 0.907 / 0.902 | 0.899 / 0.900 |
| R_γ | 0.910 / 0.886 | 0.900 / 0.891 |

- **Every cell is inside the 0.88–0.92 gate** (0.886–0.913). Each arm is scored on its own noise; 67.3 has the other four arms.
- **SBC rank tests,** one household per draw:
  - **β, δ and ρ pass.** KS p is 0.83, 0.60 and 1.00 for v2_fresh, and 0.95, 0.55 and 0.89 for file_fresh. Every rank ECDF stays inside the band (figures 134–135).
  - **R_γ's KS p is 0.004 and 0.003.** This is the open point on the same 82 values of R_γ, which predates the run (66.3, 67.3).

### 68.4 Training, from the CSVs: the overfit to the noise draw is gone, and the clean households are still memorised

| each arm's 5 members | w07 | v2_k8 | v2_fresh | file_k1 | file_k8 | file_fresh |
|---|---|---|---|---|---|---|
| epochs | 43–50 | 9–12 | 66–84 | 35–41 | 6–8 | 46–58 |
| passes over the clean windows at the best epoch | 23–30 | 48–72 | 46–64 | 15–21 | 24–40 | 26–38 |
| best validation loss | 3.275–3.290 | 3.158–3.198 | 3.120–3.137 | 4.299–4.317 | 4.295–4.312 | 4.241–4.257 |
| rise in validation loss from the best to the stop | 0.07–0.15 | 0.02–0.07 | 0.01–0.04 | 0.12–0.19 | 0.00–0.04 | 0.01–0.05 |
| training − validation loss at the best | −0.23 to −0.14 | −0.29 to −0.16 | −0.21 to −0.12 | −0.13 to −0.06 | −0.16 to −0.06 | −0.10 to −0.05 |

Losses are on the flow's scale (−log q); lower is better (figure 133).

**The validation curves no longer turn** (a rise of 0.01–0.05, against one draw's 0.07–0.19), as with the copies. No noise draw is seen twice, so none can be learned.

**v2_fresh's validation set is exactly w07's,** households and noise. On it every v2_fresh member beats every w07 member, by 0.14–0.17. file_fresh's validation set is file_k1's, and file_fresh is better on it by 0.04–0.08.
- Against the copy arms the best validation loss is not the test. Their validation sets hold all eight copies. The fresh arms take the minimum of a noisier curve, on one eighth of the rows and over more epochs, which favours them. The held-out log q (68.5) is the test.

**The training − validation gap at the best stays** (−0.12 to −0.21, against w07's −0.14 to −0.23).
- Each epoch's training loss is now on noise the network has never seen. What the gap still measures is the clean households, each seen 46–64 times by the best epoch, as 67.4 and 68.0 expected.

**Training time:** v2_fresh runs about as many passes as v2_k8 (46–64 to the best, against 48–72) in about the same time (80–103 min, against 87–114), with one eighth of the data on the device.

### 68.5 The main test: no gain over fixed copies under v2's noise, a small gain under the file's

Held-out log q per household, paired on identical windows (2,048 draws), with a 95% interval from resampled households (`fresh_noise.py measures`, figure 136):

| | difference in log q [95%] | members | member means (se; Welch p) |
|---|---|---|---|
| v2_fresh − v2_k8 (v2's noise) | +0.014 [−0.012, +0.039] | 3.562–3.666 against 3.534–3.632 | +0.029 (0.027; 0.32) |
| file_fresh − file_k1 (the file's noise) | **+0.027 [+0.006, +0.050]** | 2.507–2.553 against 2.481–2.510 | +0.034 (0.012; 0.03) |
| v2_fresh − w07 | +0.129 [+0.098, +0.160] | against 3.423–3.498 | +0.142 (0.022; < 0.001) |
| file_fresh − file_k8 | +0.032 [+0.011, +0.054] | against 2.469–2.519 | +0.032 (0.014; 0.05) |

- **By the rule set before the run (68.0), a new draw every epoch does not beat fixed copies under v2's noise:** the interval spans 0.
  - Against one draw it gains +0.129: v2_k8's +0.115 (67.5) and 0.014 more.
- **Under the file's noise it works by the rule:** the interval is above 0. The gain is small, a quarter of what the copies bought under v2's noise.
  - By its stop the fresh arm had seen 46–58 distinct draws, file_k8 eight.
- **The member-level check** was added after the run and is not part of the rule. It carries the training's own randomness, which the household interval leaves out.
  - It agrees: file_fresh's members beat file_k1's by +0.034 (p 0.03), and v2_fresh's do not separate from v2_k8's (p 0.32).
  - The member ranges still overlap in both: file_fresh's lowest member (2.507) is below file_k1's highest (2.510).
  - With five members per arm the check is weak. It confirms the direction, not the size.

### 68.6 One household and the population at θ₀

| | v2_k8 (67) | v2_fresh | file_k1 (67) | file_k8 (67) | file_fresh |
|---|---|---|---|---|---|
| held-out log q | 3.763 | 3.777 | 2.587 | 2.582 | 2.614 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.519 / 0.482 / 0.536 / 0.473 | 0.519 / 0.485 / 0.538 / 0.478 | 0.405 / 0.400 / 0.453 / 0.411 | 0.410 / 0.406 / 0.454 / 0.413 | 0.417 / 0.410 / 0.447 / 0.411 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.724 / 0.697 / 0.743 / 0.690 | 0.730 / 0.698 / 0.746 / 0.695 | 0.643 / 0.626 / 0.667 / 0.644 | 0.648 / 0.630 / 0.670 / 0.644 | 0.650 / 0.629 / 0.671 / 0.645 |
| median posterior sd (SBC): β / ρ | 0.179 / 0.877 | 0.178 / 0.878 | 0.198 / 0.954 | 0.197 / 0.957 | 0.196 / 0.960 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.27 / 0.26 / 0.28 / 0.24 | 0.27 / 0.26 / 0.27 / 0.25 | 0.16 / 0.20 / 0.20 / 0.18 | 0.17 / 0.20 / 0.20 / 0.18 | 0.18 / 0.20 / 0.20 / 0.18 |
| β 90% width (median), true β 0.1–0.3 | 0.589 | 0.580 | 0.643 | 0.636 | 0.635 |
| population se at θ₀: β / δ / ρ / R_γ | 0.0165 / 0.0005 / 0.059 / 0.0008 | 0.0157 / 0.0005 / 0.056 / 0.0008 | 0.0195 / 0.0006 / 0.097 / 0.0014 | 0.0193 / 0.0006 / 0.090 / 0.0013 | 0.0188 / 0.0006 / 0.089 / 0.0013 |

w07 (64): share removed 0.504 / 0.469 / 0.523 / 0.470, β width 0.590, population se 0.0158 / 0.0005 / 0.060 / 0.0009.

| ratio, β / δ / ρ / R_γ | information (held-out) | population se at θ₀ [90%, paired resampling] |
|---|---|---|
| v2_fresh ÷ v2_k8 | 1.00 / 1.01 / 1.01 / 1.02 | 0.95 [0.92, 0.98] / 0.96 [0.93, 0.98] / 0.95 [0.92, 0.97] / 0.99 [0.97, 1.01] |
| v2_fresh ÷ w07 | 1.06 / 1.07 / 1.06 / 1.03 | 0.99 [0.95, 1.03] / 1.01 [0.97, 1.05] / 0.93 [0.89, 0.96] / 0.92 [0.90, 0.95] |
| file_fresh ÷ file_k1 | 1.05 / 1.04 / 0.97 / 1.00 | 0.96 [0.92, 1.01] / 0.99 [0.94, 1.03] / 0.92 [0.88, 0.96] / 0.92 [0.90, 0.95] |
| file_fresh ÷ file_k8 | 1.03 / 1.02 / 0.97 / 0.99 | 0.97 [0.94, 1.01] / 0.99 [0.96, 1.02] / 1.00 [0.96, 1.03] / 1.00 [0.98, 1.02] |

- **Under v2's noise one household's posterior is v2_k8's:** information 1.00–1.02.
- **Under the file's noise β and δ gain 4–5% information against file_k1, and ρ loses 3%.** The log q gain is in β and δ.
- **β below 0.3 barely moves** (width 0.580 against 0.589–0.590; 0.635 against 0.636–0.643). Its limit is behaviour at the borrowing limit (64.12, 66.4).
- **The population se at θ₀ for β is 0.0157–0.0165 under all three v2-noise ensembles.**
  - v2_fresh is back at w07's for β and δ (0.99 and 1.01), so v2_k8's rise of 4–6% (67.6) was that ensemble's, not the copies'.
  - These intervals resample households, not networks. Between ensembles β's se moves 5% either way (v2_k8 ÷ w07 1.04, v2_fresh ÷ v2_k8 0.95), more than the intervals allow. The network's own error moves the population se by about 5%, and no training change here moves it beyond that.
  - ρ and R_γ are 7–8% below w07's, as R_γ was under v2_k8.
- **file_fresh against file_k1:** the se of ρ and R_γ is 8% lower, as file_k8's was (67.6), and β and δ are within 4%.

### 68.7 Cross-noise: v2_fresh is as overconfident on the file's noise as v2's other networks, without v2_k8's loss there

The held-out draws and households are the same in every cell. Only the noise differs (`cross_noise_heldout.py --per_row`):

| network, 90% coverage β / δ / ρ / R_γ (log q) | on v2's noise | on the file's noise |
|---|---|---|
| w07 | 0.90 / 0.90 / 0.91 / 0.91 (3.648) | 0.87 / 0.86 / 0.89 / 0.83 (1.509) |
| v2_k8 | 0.91 / 0.90 / 0.90 / 0.90 (3.763) | 0.86 / 0.85 / 0.88 / 0.82 (1.451) |
| **v2_fresh** | 0.91 / 0.89 / 0.91 / 0.91 (3.777) | 0.86 / 0.85 / 0.88 / 0.82 (1.509) |
| file_k1 | 0.91 / 0.91 / 0.90 / 0.92 (2.925) | 0.90 / 0.89 / 0.89 / 0.90 (2.587) |
| file_k8 | 0.91 / 0.90 / 0.91 / 0.92 (2.923) | 0.90 / 0.89 / 0.90 / 0.90 (2.582) |
| **file_fresh** | 0.90 / 0.90 / 0.91 / 0.92 (2.950) | 0.90 / 0.89 / 0.90 / 0.90 (2.614) |

- **The four networks of 67.7 reproduce it exactly.**
- **v2_fresh is as overconfident on the file's noise as v2_k8** (coverage 0.82–0.88). It scores there like w07 (1.509), not 0.06 lower like v2_k8.
- **file_fresh keeps its gain on v2's noise** (+0.025 over file_k1) and stays calibrated there (0.90–0.92).
- The columns of the three v2-noise arms are identical, and so are those of the three file arms: draw 0 is copy 0, the one-draw window. `fresh_noise.py measures` checks it.

### 68.8 PSID couples: a third v2-noise ensemble lands beside v2_k8

| PSID couples (409): median of posterior means / median posterior sd | β | δ | ρ | R_γ | ρ means below 1 |
|---|---|---|---|---|---|
| w07 (66.8) | 0.483 / 0.185 | 0.9877 / 0.0113 | 2.69 / 0.96 | 1.057 / 0.0101 | 0.5% |
| v2_k8 (67.8) | 0.485 / 0.181 | 0.9879 / 0.0108 | 2.66 / 0.95 | 1.057 / 0.0101 | 0.7% |
| **v2_fresh** | 0.483 / 0.181 | 0.9876 / 0.0113 | 2.66 / 0.93 | 1.058 / 0.0100 | 1.0% |
| file_k1 (67.8) | 0.521 / 0.192 | 0.9833 / 0.0141 | 2.76 / 0.99 | 1.059 / 0.0102 | 0% |
| file_k8 (67.8) | 0.522 / 0.188 | 0.9831 / 0.0138 | 2.73 / 0.98 | 1.060 / 0.0102 | 0% |
| **file_fresh** | 0.513 / 0.188 | 0.9836 / 0.0141 | 2.73 / 0.99 | 1.060 / 0.0103 | 0.2% |

- **Fresh draws leave couples' estimates where they were.** Median β is within 0.01 of the other arms on the same noise.

**The representative θ** (`laibson_comparison.py --refresh 4`, figure 137; bootstrap se):

| | β | δ | ρ | R_γ | |
|---|---|---|---|---|---|
| Laibson et al. (reported se) | 0.5305 (0.114) | 0.9891 (0.0051) | 1.94 (0.435) | 1.05, calibrated | |
| w07 | 0.384 (0.031) | 0.9941 (0.0010) | 1.84 (0.13) | 1.0448 (0.0016) | 66.8, reproduced from cache |
| v2_k8 | 0.453 (0.026) | 0.9921 (0.0009) | 1.60 (0.085) | 1.0428 (0.0014) | 67.8, reproduced from cache |
| **v2_fresh** | **0.444** (0.024) | **0.9924** (0.0008) | **1.68** (0.090) | **1.0443** (0.0014) | converged; misfit ≤ 0.24 se |
| file_k1 | 0.151 (0.023) | 0.9989 (0.0003) | 1.94 (0.22) | 1.0466 (0.0037) | 67.8's θ; 1.3% of the bootstrap past β's floor |
| file_k8 | 0.179 (0.051) | 0.9987 (0.0013) | 2.34 (0.31) | 1.0503 (0.0054) | 67.8's θ; 6.8% past β's floor |
| **file_fresh** | **0.149** (0.037) | **0.9989** (see below) | **2.10** (0.25) | **1.0487** (0.0041) | converged; misfit ≤ 0.06 se; 9.0% past β's floor |
| v2_b010 | 0.437 (0.027) | 0.9928 (0.0009) | 1.58 (0.085) | 1.0423 (0.0014) | 63.10, reproduced |
| typical_b010 | 0.132 (0.019) | 0.9991 (0.0003) | 1.95 (0.34) | 1.0382 (0.0017) | 63.10, reproduced |
| gross_b010 | 0.157 (0.011) | 0.9986 (0.0002) | 1.11 (0.079) | 1.0364 (0.0009) | 63.10, reproduced |

The bootstrap se of file_k1 and file_k8 differ from 67.8's; the end of this section explains why.

**The answer to 67.8's question: the third v2-noise ensemble lands beside v2_k8.**
- v2_fresh's β is 0.444: 0.009 below v2_k8's (0.4 se) and 0.061 above w07's (2.0–2.5 se). Its ρ, 1.68, lies between theirs (1.60 and 1.84).
- With v2_b010 (0.437, on v2's 24–45 window), three of the four v2-noise ensembles put couples' β at 0.437–0.453, and w07 puts it at 0.384.
- The three on w07's window spread by sd 0.038 (range 0.070), about 1.2–1.6 bootstrap se.
- **w07 is also the weakest of the three** by held-out log q (3.648, against 3.763 and 3.777). Its lower β comes from both sides of the fit:
  - PSID couples come out slightly lower under it (mean β 0.495, against 0.501–0.502);
  - simulated couples at Laibson et al.'s θ come out slightly higher (0.566, against 0.552–0.555).
  - Three ensembles cannot tell whether that is its weaker training or chance.
- **So §1's caveat stands, with the third point.** The bootstrap leaves out the network's own error, which here is about one bootstrap se. The noise model's 0.3 in β is about four times the whole range.

**The file's noise gives 0.15–0.18 under all three of its ensembles** (file_fresh 0.149, file_k1 0.151, file_k8 0.179), beside typical's and gross's 0.13–0.16.

**file_fresh's se for δ is set by one bootstrap draw,** as file_k8's was in 67.8.
- One of its 1,000 draws went to δ 0.926 (β 0.53, ρ 1.52).
- With it δ's se is 0.0024. Without the four draws below 0.995 it is 0.0005, and 1.48 × the median absolute deviation is 0.0004. Its 90% interval is 0.9978–0.9994.

**Found in the run: each arm's bootstrap depends on the arms listed before it.**
- `laibson_comparison.py` draws every arm's bootstrap from one random stream (seed 0), in list order. v2_fresh is listed before the file arms, so their resamples changed.
- Their θ and Jacobians are bit-identical to 67.8's, and the five arms listed before v2_fresh reproduce exactly. Only the file arms' bootstrap se moved:
  - file_k1: β 0.0228 → 0.0229, ρ 0.214 → 0.218;
  - file_k8: β 0.056 → 0.051, δ 0.0048 → 0.0013.
- 67.8's δ se for file_k8 came from one draw at the box's corner, which this stream does not produce. Without the draws below δ 0.995 both streams give 0.0008.
- **So the file arms' β se carries a Monte Carlo error of about 10%** at 1,000 draws, because their bootstraps have heavy tails.
- **Not changed.** Seeding each arm by its name would change every earlier section's bootstrap se. That is the user's call.

### 68.9 Reading

- **A new noise draw every epoch does not beat fixed copies under v2's noise,** by the rule set before the run (+0.014 [−0.012, +0.039]).
  - It removes the overfit to the noise draw as the copies did, and gains as much against one draw (+0.129, against +0.115).
  - It takes the same training time, with one eighth of the data on the GPU (0.50 GB against 3.63 GB) and no K to choose.
- **Under the file's noise it works, in a small way** (+0.027 [+0.006, +0.050]; the member-level check agrees). Eight fixed copies bought nothing there (−0.005). One household's information on β and δ rises 4–5%, and on ρ falls 3%.
- **Nothing downstream moves.**
  - The population se at θ₀ stays within the 5% by which the ensembles themselves differ.
  - PSID couples' medians are unchanged.
  - Couples' representative β is 0.444 under v2's noise and 0.149 under the file's.
- **67.8's question is answered.** A third v2-noise ensemble lands beside v2_k8 (0.444 against 0.453), not w07 (0.384), and three of the four v2-noise ensembles give 0.437–0.453. §1 keeps v2_b010 and the caveat, now with three ensembles on one window.
- **What is left of the training gap is the clean households.** With no noise draw ever repeated, the training − validation gap at the best is still 0.12–0.21. Only more simulated households close that: 63.8's doubling bought +0.19, and it projected about +0.1 for the next, at about 6 GPU-days.
- **Fresh noise as the default** would give future training the copies' gain without their memory, and a small gain where they gave none. Whether to retrain §1's reference with it is the user's decision. My expectation is that couples' representative β would move within the ensemble spread (0.437–0.453), as v2_fresh's did.
- **Nothing more is run.**
- **Caveats:**
  - **One noise schedule:** a new draw every epoch, with the validation set fixed at draw 0.
  - **The member-level check was added after the run,** and five members per arm make it weak.
  - **GPU training is not bit-reproducible** (68.1). Epoch 1 lies within 0.004–0.033 of its one-draw twin.
  - **The bootstrap's shared stream** (68.8): the file arms' β se carries about 10% Monte Carlo error.
  - **The file's noise caveats** (67.9).
  - **One θ₀** for the population se.
  - **Simulated households,** except the PSID rows.

**Figures:**
- 133: training curves from the CSVs, validation and training loss against passes;
- 134–135: SBC ranks, v2_fresh and file_fresh;
- 136: paired log q, information and population se;
- 137: PSID couples' representative θ under every arm against Laibson et al.'s point, 68/95%;
- 138–139: a simulated and a PSID household under v2_fresh, 68/95%.

**Training CSVs:** `training_metrics/fresh_noise/<arm>/w07/s<seed>.csv`, beside RESULTS 67's in `training_metrics/noise_copies/` and w07's in `training_metrics/waves/w07/`.

**Reproduce** (from the chain's outputs):

    PYTHONPATH=.:src .venv/bin/python scripts/fresh_noise.py measures    # 68.3-68.8 (logs/fresh_noise_measures.log)
    PYTHONPATH=.:src .venv/bin/python scripts/fresh_noise.py figures     # 133, 136
    PYTHONPATH=.:src .venv/bin/python scripts/laibson_comparison.py --replot \
        --out outputs/fresh_noise/laibson_comparison.json \
        --figure figures/137_laibson_comparison_fresh_noise.png --title "..."   # 137; the title is stage 5's in run_fresh_noise.sh
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_fresh_noise.py

## 69. Reduce-on-plateau and a harder early stop: the schedule raises held-out log q by 0.03–0.05 for three arms of four, the harder stop adds nothing; v2's networks lose more on the file's noise; couples' representative β 0.428 under both v2-noise arms

*69.0–69.1 are the launch record, written before the run. 69.2–69.9 are the results.*

**Request (user, 2026-11-11).** "let's try fresh & fixed copies on both v2 and file's noise with reduce-on-plateau and make early stop harder". Asked, the user chose:
- **fixed copies as RESULTS 67,** all 8 in one epoch;
- **patience 60 passes and a cap of 600.**

The plan was approved as it stands here.

### 69.0 Design

| arm | noise | training data | against (same arm, constant rate, patience 20) |
|---|---|---|---|
| v2_k8_rop | v2's (w07's) | 8 fixed copies in one epoch | v2_k8 (67) |
| v2_fresh_rop | v2's | a new noise draw every epoch | v2_fresh (68) |
| file_k8_rop | the methodology file's (67.0) | 8 fixed copies in one epoch | file_k8 (67) |
| file_fresh_rop | the file's | a new noise draw every epoch | file_fresh (68) |

Everything else is the counterpart's:
- w07's window, box, training runs and seeds 0–4;
- batch 1024, starting learning rate 1e-3;
- for the fresh arms, the draws and the validation set at draw 0 (68.0).

**Why.** RESULTS 64–68 trained at a constant learning rate of 1e-3. Near the best, the validation loss jumps 0.02–0.06 from epoch to epoch (v2_fresh s0: 3.135, 3.134, 3.156, 3.136, 3.144, …), about the size of the late gains. The stop after 20 passes without a gain can then fire on that jitter while a lower rate would still improve.

**The schedule** (`optionA.py train --lr_plateau 5 --patience 60 --cap 600`). All rules are in passes over the clean windows. An 8-copy epoch is 8 passes, so they become epochs by rounding up, as 67.0 did (patience 20 → 3 epochs) (`optionA.schedule`).
- **Reduce-on-plateau:** torch's `ReduceLROnPlateau` on sbi's validation loss.
  - Factor 0.5, floor 1e-5, no cooldown.
  - `threshold=0`, so a gain is exactly sbi's (a loss below the best so far), and the schedule's count runs with sbi's patience count.
  - The rate halves at the 5th pass in a row without a gain, and the count restarts. With 8 copies that is the first 8-pass epoch without a gain.
- **The stop:** 60 passes without a gain (8 epochs, 64 passes, with 8 copies).
- **The cap:** 600 passes (75 epochs with 8 copies). At the cap the best weights are restored, now also without fresh noise.
- **Before the first cut** a member trains as its counterpart: same data, seed and split, up to the GPU's nondeterminism (68.1).
- **The floor** (1e-3/2⁷ < 1e-5) comes at the 7th cut:
  - for the fresh arms, at the 35th pass without a gain, leaving 25 passes there before the stop;
  - for the copy arms, at the 7th epoch without one (56 passes), leaving one epoch.

**How.** sbi builds its Adam optimizer just before its first `_converged` call and has no scheduler.
- `hh_npe.npe.train.PlateauLR` wraps `_converged`. At epoch 0 it builds the scheduler on that optimizer. After each epoch that training goes on from, it steps the scheduler on the epoch's validation loss, so the next epoch trains at the new rate.
- It is attached after the per-epoch CSV, so each CSV row carries the rate that epoch trained at.
- A plateau never reached gives bit-identical losses to no schedule (test).
- **What a member's schedule did** (the epochs after which the rate fell, and whether the best weights were restored at the cap) is recorded in its `training_summary.json`. The config records only the setting (`lr_plateau`).
  - Members of one ensemble must agree in their config apart from the seed, and these outcomes differ between members.
  - RESULTS 68's `fresh_noise_restored_best_at_cap` was such an outcome in the config. It only matched because no member reached the cap. `optionA.load_members` now ignores it (`MEMBER_KEYS`).

**Measures** (`lr_plateau.py measures`):
- **Calibration:** held-out and SBC 90% coverage (gate 0.88–0.92).
- **The main tests,** set now: held-out log q paired on identical windows, with a 95% interval over resampled households. "Helps" means the interval is above 0.
  - **Does the schedule help?** v2_k8_rop − v2_k8, v2_fresh_rop − v2_fresh, file_k8_rop − file_k8, file_fresh_rop − file_fresh. Each pair shares its validation set.
  - **Fresh against fixed under the schedule:** v2_fresh_rop − v2_k8_rop and file_fresh_rop − file_k8_rop.
  - The member-level check (68.5) is reported beside each, set now this time.
  - These are six tests, and the reading will say so.
- **Training (CSVs):**
  - passes to the best and to the stop;
  - the cuts and the rate at the best;
  - the best validation loss;
  - the rise after the best and the train − validation gap there;
  - members at the cap.
  - **An independent check of the schedule:** each member's rate, rebuilt from its own validation losses by a separate implementation of the rule (`lr_plateau.expected_lr`), must equal the rate its CSV logged, and the cuts the cuts it recorded. `measures` stops if not.
- **One household:** information, ordering, β below 0.3.
- **The population se at θ₀:** paired resampling.
- **Cross-noise:** ten networks (the four, w07, v2_k8, v2_fresh, file_k1, file_k8 and file_fresh) on both noises.
- **PSID couples:**
  - medians and the share of ρ below 1;
  - the representative θ, adding four ensembles to 67.8's and 68.8's spread.
  - RESULTS 68's arms are listed first, in 68's order, so the shared bootstrap stream (68.8) leaves their se unchanged. `measures` checks this against 68's fit.

**Figures** (68/95% contours on every estimate):
- 140: training curves and learning rates from the CSVs;
- 141–144: SBC ranks for the four arms;
- 145: paired log q and precision;
- 146: PSID couples' representative θ under every arm against Laibson et al.'s point;
- 147–148: a simulated and a PSID household under v2_fresh_rop, chosen before the run.

**Caveats the results will carry:**
- one schedule (factor 0.5, a cut at 5 passes, floor 1e-5);
- the copy arms' coarser cuts and their single epoch at the floor;
- the file's noise caveats (67.9);
- the GPU's nondeterminism (68.1);
- six tests;
- simulated households, except the PSID rows.

**Code:**
- New: `scripts/lr_plateau.py`, `scripts/run_lr_plateau.sh` and `tests/test_lr_plateau.py`.
- `hh_npe/npe/train.py`:
  - `PlateauLR`;
  - `train_npe(lr_plateau=)`;
  - `restore_best`, taken out of `FreshNoise` for both paths.
- `optionA.py`:
  - `schedule`;
  - `train --lr_plateau --lr_factor --lr_floor --patience --cap`;
  - `TRAINING_KEYS` gains `lr_plateau`;
  - `MEMBER_KEYS`.
- `laibson_comparison.ARM_COLOR` gains the four arms, in hues apart from typical's purple and gross's red.

### 69.1 Gates before launch

All pass.
1. **Tests.** The whole suite passes with the GPU hidden: 698 passed, 37 skipped (19 new).
   - The CSV's rate is the rule rebuilt from its own validation losses, in two tiny CPU runs that cut the rate and reach the floor.
   - A plateau never reached is bit-identical to no schedule.
   - Patience still stops training under the schedule.
   - The best weights come back at the cap without fresh noise.
   - The pass → epoch conversion gives 67.0's 3 and 25 for patience 20 and cap 200 with 8 copies, and the configs of w07, v2_k8 and v2_fresh on disk agree with it.
   - **The changed code scores stored members as before.** w07's and v2_fresh's held-out checks, rerun, give their `heldout_check.json` exactly (244 fields each, none differs).
2. **The smoke chain** (`SMOKE=<dir> scripts/run_lr_plateau.sh`, one member per arm, `--max_epochs 3` on one shard per run) ran every stage to DONE with no fix.
   - The 8-copy arms' configs record a stop after 8 epochs and plateau patience 0, as designed.
   - Every CSV carries the rate, and the schedule check passed for every new member.
   - Nothing was written into `outputs/`, `figures/` or `training_metrics/`, and the fit's real cache is unchanged.
3. **The real data path:** v2_fresh_rop and v2_k8_rop, seed 0, trained together on the real shards, then stopped by PID (8 fresh epochs, 1 copy epoch).
   - **Epoch 1 matches the counterpart within the GPU's spread** (68.1):
     - v2_k8_rop against v2_k8: training loss 3.967 against 3.976, validation 3.584 against 3.607.
     - v2_fresh_rop against v2_fresh: training loss 4.919 against 4.926, validation 4.457 against 4.558.
     - Epoch 1's validation loss spreads 4.405–4.558 over same-seed runs on these data: w07 stored 4.452, v2_fresh 4.558, two reruns of 68.1 4.405 and 4.416. By epoch 2 v2_fresh_rop is 0.008 from v2_fresh.
   - An epoch took 63–96 s (fresh) and 578 s for 8 passes (copies), as in 67 and 68.
   - Allocated GPU memory was 0.50 and 3.63 GB, and RAM 2.3 and 5.7 GB, with 13 GB free.
   - No cut happened in 8 epochs; no 5 in a row lacked a gain.
   - A first launch of the copy member was mistyped (its flags were lost to a shell slip) and stopped by PID within a minute. It left only a CSV header outside the repository.
4. **Disk:** 2.4 GB free against the chain's 2 GB check; the run adds about 0.2 GB.

**Expected cost:**
- **Members:** about 1.2 min per pass two at a time.
  - v2 arms about 140–210 passes (3–4.3 h);
  - file arms about 110–160 (2.2–3.2 h).
- **Training:** about 20–38 h for the 20 members, about 125 h if every member reached the 600-pass cap.
- **Evaluation:** about 3 h, about 2 of them the population fit.

### 69.2 The run

- **The chain** (`scripts/run_lr_plateau.sh`) ran every stage to DONE 29 h 6 min after launch (2026-11-11 04:40 to 2026-11-12 09:46 UTC), against about 23–41 h expected.
  - **The server shut down at 09:30 UTC on 2026-11-11** and was back at 10:21.
    - Three members had finished: v2_k8_rop, v2_fresh_rop and file_k8_rop, seed 0. Their files load, and their rates pass the schedule check.
    - Two were mid-training. Training keeps no checkpoints, so both retrained from scratch when the same command resumed the chain at 10:28 (pid 1770; the first was 1552171):
      - file_fresh_rop s0, 101 epochs in and 55 past its best;
      - v2_k8_rop s1, just started.
    - Their partial CSVs and logs are kept in `logs/lr_plateau_interrupted_0930/` (not committed). About 2 h 15 min of training was redone.
  - **The rerun of file_fresh_rop s0 is a same-seed replicate.** Its best validation loss is 4.2124 (epoch 42), the interrupted run's 4.2245 (epoch 46). That 0.012 is the GPU's nondeterminism (68.1) at the best epoch; the arm's five members span 4.204–4.232.
  - **Timing:** training took 25 h 30 min of wall time, two members at a time (4 h 50 min before the shutdown, 20 h 40 min after). Evaluation took 2 h 38 min, 1 h 42 min of it the population fit.
  - No stage failed, and the logs hold no errors.
- **Minutes per member:** v2_k8_rop 146–162, v2_fresh_rop 153–168, file_k8_rop 124–136, file_fresh_rop 97–134. That is 1.4–2.0 times their counterparts' (87–114, 80–103, 56–76, 55–71).
- **Every member stopped on patience.** None reached the cap, so no best weights had to be restored.
- **The schedule did what it was set to do in every member.**
  - Each member's rate, rebuilt from its own validation losses by `lr_plateau.expected_lr`, equals the rate its CSV logged (largest relative difference 0). Its cuts equal the cuts it recorded.
  - Every member's rate fell seven times and reached the floor.
  - All 20 CSVs agree with each member's `training_summary.json`, epoch for epoch.
- **GPU memory** is as in 67/68: 0.50 GB per fresh member, 3.63 GB per copy member.
- **RESULTS 68's nine arms come out of the representative-θ fit bit-identical**, θ and se, as the list order was set to ensure (69.0).
- **Added after the run** (`lr_plateau.py measures`; every other field of `lr_plateau.json` is unchanged):
  - per member: the CSV against sbi's record, the lowest rate any gain came at, the passes at the floor, and what a stop after 20 passes would have kept (69.4);
  - the paired interval for the six tests (Bonferroni), and the ensemble's log q over its members' (69.5).

### 69.3 Calibration: all four arms pass

| 90% coverage, held-out / SBC | v2_k8_rop | v2_fresh_rop | file_k8_rop | file_fresh_rop |
|---|---|---|---|---|
| β | 0.911 / 0.902 | 0.904 / 0.898 | 0.899 / 0.899 | 0.898 / 0.897 |
| δ | 0.897 / 0.892 | 0.898 / 0.890 | 0.895 / 0.894 | 0.889 / 0.892 |
| ρ | 0.904 / 0.901 | 0.905 / 0.901 | 0.898 / 0.899 | 0.893 / 0.899 |
| R_γ | 0.911 / 0.885 | 0.901 / 0.882 | 0.898 / 0.888 | 0.897 / 0.888 |

- **Every cell is inside the 0.88–0.92 gate** (0.882–0.911). Each arm is scored on its own noise.
- **SBC rank tests,** one household per draw:
  - **β, δ and ρ pass** (KS p 0.26–0.99). Every rank ECDF stays inside the band (figures 141–144).
  - **R_γ's KS p is 0.015, 0.004, < 0.001 and 0.001.** This is the open point on the same 82 values of R_γ (66.3, 67.3, 68.3).
- R_γ's SBC coverage, 0.882–0.888, is the lowest cell, as it was for the six arms before (0.886–0.891).

### 69.4 Training, from the CSVs: the rate halves seven times, and the harder stop bought nothing

| each arm's 5 members | v2_k8 | **v2_k8_rop** | v2_fresh | **v2_fresh_rop** | file_k8 | **file_k8_rop** | file_fresh | **file_fresh_rop** |
|---|---|---|---|---|---|---|---|---|
| epochs | 9–12 | 15–17 | 66–84 | 126–137 | 6–8 | 13–14 | 46–58 | 99–110 |
| passes at the best epoch | 48–72 | 56–72 | 46–64 | 66–77 | 24–40 | 40–48 | 26–38 | 39–50 |
| passes at the stop | 72–96 | 120–136 | 66–84 | 126–137 | 48–64 | 104–112 | 46–58 | 99–110 |
| rate at the best epoch | 1e-3 | 2.5–5e-4 | 1e-3 | 3.1–6.3e-5 | 1e-3 | 2.5–5e-4 | 1e-3 | 0.6–2.5e-4 |
| best validation loss | 3.158–3.198 | 3.109–3.163 | 3.120–3.137 | 3.018–3.032 | 4.295–4.312 | 4.268–4.284 | 4.241–4.257 | 4.204–4.232 |
| rise from the best to the stop | 0.02–0.07 | 0.02–0.04 | 0.01–0.04 | 0.004–0.008 | 0.00–0.04 | 0.03–0.06 | 0.01–0.05 | 0.01–0.03 |
| training − validation at the best | −0.30 to −0.16 | −0.37 to −0.26 | −0.21 to −0.12 | −0.35 to −0.26 | −0.16 to −0.06 | −0.22 to −0.18 | −0.10 to −0.05 | −0.21 to −0.14 |
| passes trained at the floor | | 16–24 | | 45–50 | | 16–24 | | 35–45 |

Losses are on the flow's scale (−log q); lower is better (figure 140).
- Each pair shares its validation set (the fresh arms' is draw 0, the copy arms' all eight copies; 68.4). So best validation losses compare within a pair, not across.

**The lower rates find better weights.**
- Every pair's best validation loss falls, by 0.044 (v2's copies), 0.100 (v2's fresh draws), 0.027 (the file's copies) and 0.034 (the file's fresh draws) on the members' means.
- Except under v2's copies, every member of the schedule arm beats every member of its counterpart. For v2_fresh_rop the margin is at least 0.088.
- **The fresh arms take their best at much lower rates:** 3e-5 to 2.5e-4, after four to six cuts.
- **The copy arms take theirs at 2.5–5e-4,** after one or two. With 8 copies each epoch is 8 passes at one rate, and the rate is cut after the first epoch without a gain.

**The harder stop bought nothing** (`lr_plateau.patience_kept`, added after the run).
- In all 20 members the longest run without a gain before the final best was 5–11 passes (8, one epoch, for the copy arms).
- The cuts depend only on the validation losses before them. A stop after RESULTS 67/68's 20 passes (3 epochs with copies) would therefore have trained the same way and kept the same best weights in every member, up to the GPU's nondeterminism.
  - It would have stopped at 59–97 passes instead of 99–137.
  - The 40 passes each member trained beyond that, 31–38% of its training, found nothing.
- With that stop the schedule would have cost 1.1–1.3 times the constant-rate arms' passes, instead of the 1.6–2.0 times it took.

**No gain came at a rate below 3.1e-5, and none at the floor.**
- Every member's best came before it reached the floor. The 45–50 passes (fresh) and 16–24 (copies) trained there were spent waiting for the stop.
- The last one or two cuts never helped.

**After the best, the validation curves stay flat for the fresh arms** (rise 0.004–0.03) **and rise as before for the copy arms** (0.02–0.06).
- At the low rates the copy arms keep fitting their eight fixed draws: their training loss falls on, to 2.56–2.65 under v2's noise (figure 140).
- The fresh arms' training loss levels off.

**The training − validation gap at the best widens:** −0.26 to −0.37 against −0.12 to −0.30 under v2's noise, and −0.14 to −0.22 against −0.05 to −0.16 under the file's. The lower rates fit the clean training households more tightly, and the validation loss improves all the same.

### 69.5 The main tests: the schedule helps three arms of four; under it fresh draws beat fixed copies on v2's noise by the 95% rule only

Held-out log q per household, paired on identical windows (2,048 draws). The intervals come from resampled households: 1,000 resamples for 95%, and 10,000 for the six-test (Bonferroni) column, added after the run (`lr_plateau.py measures`, figure 145):

| | difference in log q [95%] | [six tests] | members | member means (se; Welch p) |
|---|---|---|---|---|
| v2_k8_rop − v2_k8 | **+0.039 [+0.017, +0.064]** | [+0.008, +0.072] | 3.585–3.648 against 3.534–3.632 | +0.044 (0.023; 0.11) |
| v2_fresh_rop − v2_fresh | **+0.051 [+0.021, +0.080]** | [+0.008, +0.090] | 3.677–3.716 against 3.562–3.666 | +0.078 (0.019; 0.009) |
| file_k8_rop − file_k8 | **+0.031 [+0.013, +0.049]** | [+0.005, +0.057] | 2.504–2.540 against 2.469–2.519 | +0.029 (0.011; 0.03) |
| file_fresh_rop − file_fresh | −0.010 [−0.038, +0.013] | [−0.053, +0.020] | 2.482–2.556 against 2.507–2.553 | +0.003 (0.016; 0.87) |
| v2_fresh_rop − v2_k8_rop | **+0.026 [+0.001, +0.051]** | [−0.013, +0.062] | 3.677–3.716 against 3.585–3.648 | +0.064 (0.013; 0.002) |
| file_fresh_rop − file_k8_rop | −0.009 [−0.027, +0.008] | [−0.035, +0.014] | 2.482–2.556 against 2.504–2.540 | +0.006 (0.014; 0.68) |

- **By the rule set before the run (69.0), the schedule helps three arms of four.** These are both v2-noise arms (+0.039 and +0.051) and the copies under the file's noise (+0.031). *Under the member-check rule (73.8, the user's decision of 2026-12-05) v2_k8_rop's +0.039 does not count (members p 0.11): two arms of four.*
  - All three intervals stay above 0 after the correction for six tests.
  - The member-level check agrees in direction for all three: p 0.009, 0.03, and 0.11 for v2_k8_rop, whose members overlap v2_k8's.
- **file_fresh_rop does not beat file_fresh** (−0.010 [−0.038, +0.013]; members +0.003, p 0.87).
  - It carries 4–5% more information on β, ρ and R_γ (69.6), but is no better centred: corr with truth 0.651 against 0.650.
  - Its coverage sits 0.002–0.006 below file_fresh's. It sharpened without becoming more accurate.
- **Fresh draws against fixed copies under the schedule:**
  - Under v2's noise v2_fresh_rop beats v2_k8_rop by the 95% rule (+0.026 [+0.001, +0.051]), but not after the correction for six tests (lower end −0.013).
  - The member-level check is clearer: +0.064 (p 0.002), with every v2_fresh_rop member above every v2_k8_rop member.
  - Under the file's noise they tie (−0.009).
- **Against all earlier 7-wave ensembles:**
  - v2_fresh_rop's held-out log q, 3.828, is the highest under v2's noise (w07 3.648, v2_k8 3.763, v2_fresh 3.777, v2_k8_rop 3.802). Every v2 network is scored on the same windows (69.7).
  - Under the file's noise the four ensembles with fresh draws or the schedule sit at 2.604–2.614, above file_k1 and file_k8 (2.582–2.587).
- **The members gain more than the ensembles** (added after the run).

  | held-out log q: the ensemble over its members' mean | w07 | v2_k8 | v2_fresh | v2_k8_rop | v2_fresh_rop | file_k1 | file_k8 | file_fresh | file_k8_rop | file_fresh_rop |
  |---|---|---|---|---|---|---|---|---|---|---|
  | members' mean (sd) | 3.471 (0.029) | 3.584 (0.046) | 3.612 (0.040) | 3.627 (0.025) | 3.691 (0.015) | 2.492 (0.011) | 2.494 (0.020) | 2.526 (0.024) | 2.523 (0.013) | 2.529 (0.028) |
  | ensemble − members' mean | +0.177 | +0.179 | +0.164 | +0.175 | **+0.137** | +0.095 | +0.088 | +0.088 | +0.090 | **+0.075** |

  - Under the schedule the fresh arms' members disagree less at the truth, so the ensemble adds less to them.
  - So part of their gain does not survive ensembling: +0.078 per member becomes +0.051 for the ensemble under v2's noise, and +0.003 becomes −0.010 under the file's.
  - The copy arms' ensembles add as much as before.

### 69.6 One household and the population at θ₀

| | v2_k8_rop | v2_fresh_rop | file_k8_rop | file_fresh_rop |
|---|---|---|---|---|
| held-out log q | 3.802 | 3.828 | 2.613 | 2.604 |
| share of prior variance removed: β / δ / ρ / R_γ | 0.524 / 0.492 / 0.542 / 0.478 | 0.531 / 0.492 / 0.548 / 0.483 | 0.423 / 0.406 / 0.457 / 0.419 | 0.426 / 0.410 / 0.459 / 0.421 |
| corr(posterior mean, truth): β / δ / ρ / R_γ | 0.729 / 0.696 / 0.747 / 0.693 | 0.734 / 0.701 / 0.750 / 0.691 | 0.651 / 0.631 / 0.673 / 0.643 | 0.651 / 0.632 / 0.673 / 0.645 |
| median posterior sd (SBC): β / ρ | 0.177 / 0.873 | 0.175 / 0.864 | 0.195 / 0.952 | 0.194 / 0.948 |
| pairs ordered at p ≥ 0.9: β / δ / ρ / R_γ | 0.28 / 0.27 / 0.28 / 0.25 | 0.29 / 0.27 / 0.28 / 0.26 | 0.18 / 0.20 / 0.21 / 0.19 | 0.19 / 0.21 / 0.21 / 0.19 |
| β 90% width (median), true β 0.1–0.3 | 0.581 | 0.578 | 0.629 | 0.628 |
| population se at θ₀: β / δ / ρ / R_γ | 0.0159 / 0.0005 / 0.056 / 0.0008 | 0.0157 / 0.0005 / 0.056 / 0.0008 | 0.0192 / 0.0006 / 0.086 / 0.0012 | 0.0186 / 0.0006 / 0.086 / 0.0013 |

68.6 has the counterparts.

| ratio, β / δ / ρ / R_γ | information (held-out) | population se at θ₀ [90%, paired resampling] |
|---|---|---|
| v2_k8_rop ÷ v2_k8 | 1.02 / 1.04 / 1.03 / 1.02 | 0.96 [0.93, 1.00] / 0.97 [0.95, 1.00] / 0.96 [0.93, 0.99] / 0.98 [0.97, 1.00] |
| v2_fresh_rop ÷ v2_fresh | 1.05 / 1.03 / 1.04 / 1.02 | 1.00 [0.97, 1.03] / 1.01 [0.98, 1.04] / 1.00 [0.98, 1.03] / 0.98 [0.97, 1.00] |
| file_k8_rop ÷ file_k8 | 1.06 / 1.00 / 1.01 / 1.02 | 0.99 [0.96, 1.03] / 1.00 [0.96, 1.04] / 0.96 [0.93, 0.99] / 0.98 [0.96, 1.00] |
| file_fresh_rop ÷ file_fresh | 1.04 / 1.00 / 1.05 / 1.04 | 0.99 [0.96, 1.03] / 0.99 [0.96, 1.02] / 0.97 [0.94, 1.00] / 0.99 [0.98, 1.01] |
| v2_fresh_rop ÷ v2_k8_rop | 1.03 / 1.00 / 1.02 / 1.02 | 0.99 [0.95, 1.02] / 0.99 [0.96, 1.02] / 0.99 [0.97, 1.02] / 0.99 [0.98, 1.00] |
| file_fresh_rop ÷ file_k8_rop | 1.01 / 1.02 / 1.01 / 1.01 | 0.97 [0.94, 1.00] / 0.97 [0.94, 1.00] / 1.00 [0.98, 1.03] / 1.02 [1.00, 1.03] |

- **One household gains 0–6% information under the schedule.**
  - v2_fresh_rop removes 0.531 of β's prior variance, the most of any 7-wave network so far (w07 0.504, v2_fresh 0.519).
  - It orders 0.286 of pairs on β at p ≥ 0.9 (w07 0.259).
- **β below 0.3 barely moves:** a 90% width of 0.578–0.581 against 0.580–0.589 under v2's noise, and 0.628–0.629 against 0.635–0.636 under the file's. Its limit stays behaviour at the borrowing limit (64.12).
- **The population se at θ₀ stays within the 5% by which ensembles differ** (68.6). β's se under v2's noise is 0.0157–0.0159, inside the earlier 0.0157–0.0165.

### 69.7 Cross-noise: under the schedule v2's networks lose more on the file's noise, and the file's gain on v2's

The held-out draws and households are the same in every cell; only the noise differs (`cross_noise_heldout.py --per_row`):

| network, 90% coverage β / δ / ρ / R_γ (log q) | on v2's noise | on the file's noise |
|---|---|---|
| w07 | 0.90 / 0.90 / 0.91 / 0.91 (3.648) | 0.87 / 0.86 / 0.89 / 0.83 (1.509) |
| v2_k8 | 0.91 / 0.90 / 0.90 / 0.90 (3.763) | 0.86 / 0.85 / 0.88 / 0.82 (1.451) |
| v2_fresh | 0.91 / 0.89 / 0.91 / 0.91 (3.777) | 0.86 / 0.85 / 0.88 / 0.82 (1.509) |
| **v2_k8_rop** | 0.91 / 0.90 / 0.90 / 0.91 (3.802) | 0.86 / 0.84 / 0.88 / 0.82 (1.361) |
| **v2_fresh_rop** | 0.90 / 0.90 / 0.91 / 0.90 (3.828) | 0.86 / 0.84 / 0.88 / 0.81 (1.192) |
| file_k1 | 0.91 / 0.91 / 0.90 / 0.92 (2.925) | 0.90 / 0.89 / 0.89 / 0.90 (2.587) |
| file_k8 | 0.91 / 0.90 / 0.91 / 0.92 (2.923) | 0.90 / 0.89 / 0.90 / 0.90 (2.582) |
| file_fresh | 0.90 / 0.90 / 0.91 / 0.92 (2.950) | 0.90 / 0.89 / 0.90 / 0.90 (2.614) |
| **file_k8_rop** | 0.91 / 0.90 / 0.90 / 0.92 (2.959) | 0.90 / 0.90 / 0.90 / 0.90 (2.613) |
| **file_fresh_rop** | 0.91 / 0.90 / 0.90 / 0.92 (2.977) | 0.90 / 0.89 / 0.89 / 0.90 (2.604) |

- **The six networks of 68.7 reproduce it exactly.**
- **The more closely v2's networks fit v2's noise, the worse they score on the file's.**
  - On the file's noise v2_fresh_rop scores 1.192 and v2_k8_rop 1.361, against 1.451–1.509 for the constant-rate networks.
  - So the network 0.051 above v2_fresh on its own noise is 0.32 below it on the file's.
  - Coverage there is as low as before (0.81–0.88). What falls is the density at the truth.
- **The file's networks gain on v2's noise under the schedule** (2.959 and 2.977, against 2.923–2.950) and stay calibrated there (0.90–0.92).
  - A network trained on the heavier noise loses nothing on the lighter one; one tuned more closely to the lighter noise loses more on the heavier.
- **For PSID, whose noise is neither model's (62.3, 67.8),** the schedule makes v2's networks depend more on v2's noise model being right. The PSID shift in 69.8 is consistent with that, though it does not show it.

### 69.8 PSID couples: the schedule reads couples' β about 0.01 lower; both v2-noise arms put the representative β at 0.428

| PSID couples (409): median of posterior means / median posterior sd | β | δ | ρ | R_γ | ρ means below 1 |
|---|---|---|---|---|---|
| v2_k8 (67.8) | 0.485 / 0.181 | 0.9879 / 0.0108 | 2.66 / 0.95 | 1.057 / 0.0101 | 0.7% |
| v2_fresh (68.8) | 0.483 / 0.181 | 0.9876 / 0.0113 | 2.66 / 0.93 | 1.058 / 0.0100 | 1.0% |
| **v2_k8_rop** | 0.471 / 0.182 | 0.9882 / 0.0112 | 2.57 / 0.92 | 1.057 / 0.0098 | 1.2% |
| **v2_fresh_rop** | 0.473 / 0.178 | 0.9889 / 0.0105 | 2.69 / 0.94 | 1.057 / 0.0095 | 0.7% |
| file_k8 (67.8) | 0.522 / 0.188 | 0.9831 / 0.0138 | 2.73 / 0.98 | 1.060 / 0.0102 | 0% |
| file_fresh (68.8) | 0.513 / 0.188 | 0.9836 / 0.0141 | 2.73 / 0.99 | 1.060 / 0.0103 | 0.2% |
| **file_k8_rop** | 0.505 / 0.186 | 0.9831 / 0.0137 | 2.77 / 0.98 | 1.060 / 0.0099 | 0.2% |
| **file_fresh_rop** | 0.504 / 0.183 | 0.9825 / 0.0140 | 2.75 / 0.97 | 1.060 / 0.0099 | 0.7% |

- **All four schedule arms put couples' median β 0.009–0.017 below their counterparts',** under both noises. The posterior sd barely moves (0.178–0.186).
  - The shift is small, about a twentieth of a posterior sd, but it goes the same way in all four.
  - On simulated households the schedule arms are calibrated and as well centred as before (69.3, 69.6). So the shift lies in how the networks read couples, whose data are unlike either simulated noise (62.3).

**The representative θ** (`laibson_comparison.py --refresh 4`, figure 146; bootstrap se):

| | β | δ | ρ | R_γ | |
|---|---|---|---|---|---|
| Laibson et al. (reported se) | 0.5305 (0.114) | 0.9891 (0.0051) | 1.94 (0.435) | 1.05, calibrated | |
| w07 | 0.384 (0.031) | 0.9941 (0.0010) | 1.84 (0.13) | 1.0448 (0.0016) | 66.8; as in 68.8 |
| v2_k8 | 0.453 (0.026) | 0.9921 (0.0009) | 1.60 (0.085) | 1.0428 (0.0014) | 67.8; as in 68.8 |
| v2_fresh | 0.444 (0.024) | 0.9924 (0.0008) | 1.68 (0.090) | 1.0443 (0.0014) | 68.8 |
| **v2_k8_rop** | **0.428** (0.026) | **0.9926** (0.0009) | **1.67** (0.089) | **1.0441** (0.0015) | converged; misfit ≤ 0.18 se |
| **v2_fresh_rop** | **0.428** (0.027) | **0.9926** (0.0009) | **1.75** (0.093) | **1.0456** (0.0015) | converged; misfit ≤ 0.15 se |
| file_k1 | 0.151 (0.023) | 0.9989 (0.0003) | 1.94 (0.22) | 1.0466 (0.0037) | 68.8; 1.3% of the bootstrap past β's floor |
| file_k8 | 0.179 (0.051) | 0.9987 (0.0013) | 2.34 (0.31) | 1.0503 (0.0054) | 68.8; 6.8% past β's floor |
| file_fresh | 0.149 (0.037) | 0.9989 (0.0024) | 2.10 (0.25) | 1.0487 (0.0041) | 68.8; 9.0% past β's floor |
| **file_k8_rop** | **0.188** (0.047) | **0.9986** (0.0009) | **2.53** (0.37) | **1.0514** (0.0049) | converged; misfit ≤ 0.24 se; 4.9% past β's floor |
| **file_fresh_rop** | **0.191** (0.036) | **0.9984** (0.0007) | **2.34** (0.34) | **1.0503** (0.0036) | converged; misfit ≤ 0.21 se; 1.1% past β's floor |
| v2_b010 | 0.437 (0.027) | 0.9928 (0.0009) | 1.58 (0.085) | 1.0423 (0.0014) | 63.10 |
| typical_b010 | 0.132 (0.019) | 0.9991 (0.0003) | 1.95 (0.34) | 1.0382 (0.0017) | 63.10 |
| gross_b010 | 0.157 (0.011) | 0.9986 (0.0002) | 1.11 (0.079) | 1.0364 (0.0009) | 63.10 |

All nine of 68.8's arms reproduce exactly, θ and se: the four new arms come last in the shared bootstrap stream.

- **Both v2-noise schedule ensembles put couples' representative β at 0.428.**
  - That lies between w07's 0.384 and v2_k8's 0.453, and 0.009 below v2_b010's 0.437 (a third of a bootstrap se). Their ρ is 1.67 and 1.75.
  - The lower β comes from the PSID side of the fit. PSID couples read lower (mean β 0.491–0.492, against 0.501–0.502 for v2_k8, v2_fresh and v2_b010), while simulated couples at Laibson et al.'s θ come out as before (0.553–0.557 against 0.552–0.558).
- **Five 7-wave v2-noise ensembles on one window and one set of draws now give β 0.384–0.453:** sd 0.027, about one bootstrap se (0.024–0.031).
  - Without w07 the four give 0.428–0.453 (sd 0.012).
  - The two best by held-out log q both give 0.428, so better training does not move β one way. 68.8's question, whether w07's low β is its weaker training or chance, finds no trend to answer it.
- **The file's noise gives 0.188 and 0.191,** beside 0.149–0.179 for its other three ensembles and typical's and gross's 0.13–0.16. Five file-noise ensembles span 0.149–0.191 (sd 0.020).
- **§1's reference does not change.** v2_b010's 0.437 lies inside the five ensembles' range, and the noise model's 0.3 in β is still about four times that whole range (0.070). §1's ensemble caveat now cites the five.

### 69.9 Reading

- **Reduce-on-plateau helps; the harder stop does not.**
  - By the rule set before the run, the schedule raises held-out log q for three arms of four: +0.039 (v2's copies), +0.051 (v2's fresh draws) and +0.031 (the file's copies). All three stand after the correction for six tests. Under the file's noise with fresh draws it does nothing (−0.010).
  - The gain is in the lower rates: every best came after one to six halvings.
  - The extra patience bought nothing. In all 20 members a stop after 20 passes would have kept the same weights. Patience 60 cost 40 passes per member, about a third of its training, and the last one or two cuts and the floor never produced a gain.
- **v2_fresh_rop is now the best 7-wave v2-noise network:** held-out log q 3.828, against w07's 3.648 and v2_fresh's 3.777.
  - Under the schedule fresh draws beat fixed copies by the 95% rule (+0.026), but not after the six-test correction. Their members separate clearly (p 0.002).
  - It needs 0.50 GB of GPU memory against the copies' 3.63, and about 2.6 h per member at patience 60.
- **The price is robustness to the noise model.**
  - On the file's noise v2's schedule networks score 0.09–0.32 log q below the constant-rate ones, with coverage as low as before.
  - PSID couples' β reads about 0.01 lower under all four schedule arms, and couples' representative β is 0.428 under both v2-noise arms.
- **Nothing downstream moves beyond the ensemble spread.**
  - One household gains up to 6% information.
  - β below 0.3 and the population se at θ₀ barely move.
  - Five v2-noise ensembles give couples' representative β 0.384–0.453 (sd 0.027, about one bootstrap se). §1 keeps v2_b010 (0.437), and its caveat now cites five ensembles.
- **For a training default the CSVs point to** the schedule with RESULTS 67/68's patience of 20 passes, at about 1.1–1.3 times the constant rate's passes. A floor near 3e-5 would lose nothing. Whether to adopt fresh draws and the schedule as the default, and whether to retrain §1's reference with them, is the user's decision. My expectation is that couples' representative β would land within the better-trained ensembles' 0.428–0.453.
- **Nothing more is run.**
- **Caveats:**
  - **One schedule:** factor 0.5, a cut at 5 passes, floor 1e-5, starting rate 1e-3.
  - **The copy arms' coarser cuts:** one 8-pass epoch per rate, with the cut after the first epoch without a gain. They trained 2–3 epochs at the floor, not the one planned (69.0), because one or two cuts came before their best.
  - **The patience reading is post hoc,** on the trajectories as trained. A run with a shorter patience would follow them only up to the GPU's nondeterminism; a same-seed rerun landed 0.012 away in best validation loss (69.2).
  - **Six tests.** The Bonferroni column, the ensemble-over-members measure and the patience measure were added after the run.
  - **The restart:** two members retrained from scratch after the server's shutdown (69.2).
  - **The file's noise caveats** (67.9).
  - **One θ₀** for the population se.
  - **Simulated households,** except the PSID rows.

**Figures:**
- 140: training curves and learning rates from the CSVs, against passes;
- 141–144: SBC ranks for the four arms;
- 145: paired log q, information and population se;
- 146: PSID couples' representative θ under every arm against Laibson et al.'s point, 68/95%;
- 147–148: a simulated and a PSID household under v2_fresh_rop, 68/95%.

**Training CSVs:** `training_metrics/lr_plateau/<arm>/w07/s<seed>.csv`, beside RESULTS 68's in `training_metrics/fresh_noise/` and 67's in `training_metrics/noise_copies/`. Each row carries the rate its epoch trained at (`lr`).

**Reproduce** (from the chain's outputs):

    PYTHONPATH=.:src .venv/bin/python scripts/lr_plateau.py measures    # 69.2-69.8 (logs/lr_plateau_measures.log)
    PYTHONPATH=.:src .venv/bin/python scripts/lr_plateau.py figures     # 140, 145
    PYTHONPATH=.:src .venv/bin/python scripts/laibson_comparison.py --replot \
        --out outputs/lr_plateau/laibson_comparison.json \
        --figure figures/146_laibson_comparison_lr_plateau.png --title "..."   # 146; the title is stage 5's in run_lr_plateau.sh
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_lr_plateau.py

## 70. v2_fresh_rop becomes §1's reference: PSID couples move by about a quarter of a posterior sd, couples' representative β is 0.428; under it R_γ's SBC rank test fails, and all 889's spread in δ and ρ just exceeds the second null

### 70.0 The decision

- **The user, 2026-11-14,** after a table of RESULTS 67–69's ten 7-wave ensembles: "make v2_fresh_rop as a reference. I think it's the best."
  - Under v2's noise it has the highest held-out log q of any 7-wave network, 3.828 (69.5).
- **Nothing is retrained.** §1 now reads the v2_fresh_rop ensemble as RESULTS 69 trained it, with patience 60.
  - Whether the schedule (with patience 20) and fresh draws become the training default for new runs is still open.
- **What differs from v2_b010,** §1's reference from 2026-11-05 to 2026-11-14:

  | | v2_b010 (§63) | v2_fresh_rop (§69) |
  |---|---|---|
  | window | 7 biennial waves, start 24–45 | 7 biennial waves, start 24–51 (w07, §64) |
  | noise on the training windows | one draw | a new draw every epoch (§68) |
  | learning rate | 1e-3 throughout | 1e-3, halved at the 5th pass without a gain, floor 1e-5 (§69) |
  | stop | 20 passes without a gain, cap 200 | 60 passes, cap 600 |

- **Everything else is the same:**
  - the model, v2's data and draws (main run, R_γ strip, β strip);
  - v2's noise model;
  - the box β 0.10–1 with its floor at 0.10;
  - the targets;
  - 5 members.

### 70.1 What was computed

No training and no simulation. Three committed scripts read the saved outputs:
- `compare_regen_v2.py` for the PSID tables;
- `household_resolution.py` for heterogeneity and resolution, with v2_fresh_rop added to its arms;
- `reference_summary.py` (new) for the low-β shares and the comparison with Laibson et al.

Two checks:
- `household_resolution.py` gives back v2_b010's json (§1, 2026-11-05) exactly.
- `reference_summary.py` gives back every number §1 and §63.5/63.10 quoted for v2_b010 (`tests/test_reference_summary.py`).

### 70.2 PSID couples and all 889

Uncorrected arm, the same households (`outputs/lr_plateau/v2_fresh_rop/comparison.json`):

| couples (409) | β | δ | ρ | R_γ |
|---|---|---|---|---|
| median of means, v2_b010 / v2_fresh_rop | 0.480 / 0.473 | 0.9867 / 0.9889 | 2.54 / 2.69 | 1.0571 / 1.0574 |
| sd across couples | 0.175 / 0.181 | 0.0210 / 0.0229 | 0.636 / 0.682 | 0.0118 / 0.0126 |
| median posterior sd | 0.183 / 0.178 | 0.0123 / 0.0105 | 0.93 / 0.94 | 0.0102 / 0.0095 |
| 90% intervals covering Laibson et al.'s value | 0.866 / 0.856 | 0.760 / 0.714 | 0.941 / 0.907 | 0.751 / 0.687 |
| couple by couple: correlation of means | 0.94 | 0.94 | 0.91 | 0.95 |
| median shift | −0.014 | +0.0006 | +0.040 | +0.0008 |
| median \|shift\| over v2_b010's posterior sd | 0.23 | 0.26 | 0.19 | 0.25 |
| median ratio of posterior sds | 1.00 | 0.92 | 1.00 | 0.94 |

| all 889 | β | δ | ρ | R_γ |
|---|---|---|---|---|
| median of means, v2_b010 / v2_fresh_rop | 0.601 / 0.599 | 0.9856 / 0.9878 | 2.43 / 2.44 | 1.0563 / 1.0543 |
| median posterior sd | 0.187 / 0.185 | 0.0144 / 0.0124 | 0.95 / 0.95 | 0.0111 / 0.0110 |
| 90% intervals covering Laibson et al.'s value | 0.857 / 0.862 | 0.793 / 0.756 | 0.955 / 0.921 | 0.827 / 0.774 |
| correlation of means | 0.93 | 0.93 | 0.91 | 0.91 |

- **The medians barely move.**
  - Couples' β is 0.007 lower and their ρ 0.15 higher, a sixth of a posterior sd. 64.7 found the same ρ shift for w07, whose window this is.
  - Couple by couple, the estimates move by a median of a fifth to a quarter of a posterior sd and correlate 0.91–0.95. That is a little lower than w07 against v2_b010 (0.93–0.96, 64.7), as expected for a network trained differently.
- **δ's and R_γ's posteriors are 6–8% narrower for couples.** So fewer intervals cover Laibson et al.'s δ (0.71) and R_γ = 1.05 (0.69).
- **The low-β shares hardly change** (`reference_summary.py`):
  - 15% of couples' means are below 0.3 (v2_b010 14%);
  - 78% of their 5th percentiles are below 0.3 (75%), and 8% below 0.11 (8%);
  - no 95th percentile is below 0.3, for couples or all 889.
- **The meta-analyses' β band [0.66, 0.94]** holds 20% of couples' means and 39% of all 889's (22% and 40%).

### 70.3 Calibration and one household

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| 90% coverage, held-out / SBC: v2_b010 (§63.3) | 0.908 / 0.908 | 0.907 / 0.895 | 0.913 / 0.903 | 0.903 / 0.889 |
| v2_fresh_rop (§69.3) | 0.904 / 0.898 | 0.898 / 0.890 | 0.905 / 0.901 | 0.901 / 0.882 |
| SBC rank test, KS p, one household per draw: v2_b010 / v2_fresh_rop | 0.62 / 0.99 | 0.73 / 0.89 | 1.00 / 0.77 | 0.14 / **0.004** |
| share of prior variance removed, held-out: v2_b010 / v2_fresh_rop | 0.522 / 0.531 | 0.464 / 0.492 | 0.526 / 0.548 | 0.463 / 0.483 |

- **Every coverage cell passes** (0.882–0.905).
- **R_γ's SBC rank test fails under the new reference** (KS p 0.004), where v2_b010's passed (0.14).
  - Both are scored on the same 82 values of R_γ, but all ten noisy networks on w07's window fail it (0.0003–0.015; 64.3, 67.3–69.3), while the noise-free one passes (0.49, 66.3). The failure comes with the window and its noise, and it is the open point of 66.3.
  - R_γ's SBC coverage, 0.882, is inside the gate. §1 now carries the open point.
- **Shares of prior variance removed** are 0.02–0.03 higher. Each network is scored on its own window, so the two rows are close but not identical sets.
- **Low β, on the SBC households:**
  - households whose posterior mean β is below 0.3 are covered 0.893 (898 households; v2_b010 0.900, 742);
  - households at true β 0.1–0.2 are covered 0.76, and their posterior means average 0.35 (v2_b010 0.78 and 0.35, §63.4).

### 70.4 Heterogeneity and resolution (figure 149)

§60's method (`household_resolution.py --arms v2_b010 v2_fresh_rop`):

| PSID couples | β | δ | ρ | R_γ |
|---|---|---|---|---|
| sd of posterior means | 0.181 | 0.0229 | 0.683 | 0.0126 |
| simulated households sharing θ | 0.095 | 0.0160 | 0.462 | 0.0064 |
| sharing only that parameter, the other three over the box | 0.146 | 0.0216 | 0.704 | 0.0087 |
| share of couples' spread that is real, between the two nulls | 0.35–0.73 | 0.11–0.51 | none–0.54 | 0.52–0.74 |
| 90% bootstrap of the lower end: couples / all 889 | 0.28–0.41 / 0.37–0.46 | −0.09–0.25 / **0.03–0.23** | −0.20–0.05 / **0.08–0.22** | 0.46–0.57 / 0.45–0.52 |
| one couple's 90% interval ÷ the 5–95% range of couples' means | 0.97 | 0.40 | 1.38 | 0.76 |
| couple pairs ordered at p ≥ 0.9 | 0.23 | 0.21 | 0.10 | 0.33 |
| v2_b010: share real / lower end's bootstrap, all 889 | 0.30–0.74 / 0.34–0.43 | none–0.47 / −0.02–0.20 | none–0.52 / −0.19–0.01 | 0.45–0.72 / 0.32–0.42 |
| v2_b010: interval ÷ range / pairs ordered | 1.07 / 0.21 | 0.53 / 0.18 | 1.44 / 0.08 | 0.84 / 0.27 |

- **Couples differ as before.**
  - Their means spread 1.4–2.0 times as much as households sharing θ.
  - β's and R_γ's spread exceeds both nulls, for couples and for all 889.
- **For all 889, δ's and ρ's spread now just exceeds the second null** (lower ends 0.03–0.23 and 0.08–0.22). Under v2_b010 both bootstraps reached 0.
  - Couples' does not, under either network.
  - Two networks of the same model and data disagree on it, so I read it as unsettled, not as a new finding.
- **One couple's β interval is now about as wide as couples' spread** (0.97 times, against 1.07), and its ρ interval still wider (1.38).
  - 23% and 10% of pairs can be ordered in β and ρ (21% and 8%).
  - The posteriors are a little sharper, and §1's wording changes from "wider than" to "about as wide as" for β.
- **On the SBC households, sharper posteriors cost a little at the pair level.**
  - Pairs that share θ are falsely ordered at p ≥ 0.9 1.5–5.4% of the time, against 0.9–4.1% (β 2.2% against 1.5%).
  - Pairs over the box are ordered more often (0.26–0.29 against 0.22–0.27), and as often rightly (0.95–0.97).
- **A β estimate correlates 0.73 with the true β and 0.39 with the true ρ** (0.73 and 0.41): still confounded.

### 70.5 The representative θ against Laibson et al.

Fit in §69.8 (`laibson_comparison.py`); `reference_summary.py` adds the comparison:

| | β | δ | ρ |
|---|---|---|---|
| v2_fresh_rop (bootstrap se) | 0.428 (0.027) | 0.9926 (0.0009) | 1.75 (0.093) |
| minus theirs | −0.102 | +0.0035 | −0.18 |
| over the combined se, their reported se / sampling-only | −0.87 / −1.79 | +0.67 / +1.55 | −0.41 / −0.82 |
| their sampling-only se ÷ ours; their reported ÷ ours | 1.87; 4.25 | 2.18; 5.46 | 2.20; 4.67 |
| v2_b010: minus theirs; z reported / sampling-only | −0.094; −0.80 / −1.65 | +0.0037; +0.71 / +1.66 | −0.35; −0.79 / −1.59 |

R_γ is 1.0456 (0.0015) against their calibrated 1.05.

- **Couples' representative β is 0.428,** 0.009 below v2_b010's 0.437, a third of a bootstrap se.
- **ρ is 1.75,** 0.17 above v2_b010's and closer to their 1.94.
- **Each estimate is within their reported error** (|z| ≤ 0.87). Against their sampling-only error, β is 1.8 combined se below, δ 1.6 above, and ρ 0.8 below.
- **Our standard errors are 1.9–2.2 times smaller than their sampling-only ones,** and 4.2–5.5 times smaller than their reported ones.
- The fit misses PSID by at most 0.15 PSID se (v2_b010 0.02). Both converged.
- **Simulated households at their θ come out at β 0.553, δ 0.978, ρ 2.86 and R_γ 1.058** (v2_b010: 0.558, 0.977, 2.85, 1.058).
- **Under the methodology file's noise with the same training** (file_fresh_rop, §69.8), couples' representative β is 0.191 (0.036). The noise model still moves β by about 0.24–0.30, 9–11 of v2_fresh_rop's standard errors.

### 70.6 What §1 now says, and what stays

- **Now v2_fresh_rop's:**
  - §1's tables, calibration, heterogeneity, resolution and representative θ;
  - its figures: 147 (a simulated household), 148 (the PSID couple nearest couples' median), 142 (SBC), 149 (resolution), 146 (representative θ), all 68/95%.
  - v2_b010's values are kept beside the new ones.
- **Statements §1 corrects with the new arms in its table:**
  - "ρ is not higher than theirs in any arm" predates the methodology file's arms. Their ρ is 1.94–2.53 (file_fresh_rop 2.34), so it now reads "lower under v2's noise and gross, theirs under typical, theirs or higher under the file's".
  - Likewise R_γ: below 1.05 under v2's and PSID-level noise, and at it under the file's (1.047–1.051).
- **Unchanged:**
  - the typical and gross rows (v2_b010's design, §63.10);
  - §64's waves experiment and its population se at θ₀, which takes v2_b010's PSID estimate as θ₀;
  - the β floor.
- **Caveats the reference brings (§1 carries them):**
  - **Robustness.** It is one of five v2-noise ensembles on the same window and draws, whose representative β spans 0.384–0.453 (sd 0.027). Choosing the best by held-out log q does not pick an end of that range: v2_k8_rop, second best, also gives 0.428.
  - **Robustness to the noise model.** Of all v2-noise networks it is the least robust to the file's noise: log q 1.192 there, against 1.45–1.51 for the constant-rate networks (69.7).
  - **R_γ's SBC rank test** (70.3).
  - **The window.** Start ages 24–51 rather than 24–45; PSID's seven waves sit where v2_b010 put them (64.7).
  - **Patience 60.** A stop after 20 passes would have kept the same weights, up to the GPU's nondeterminism (69.4).

**Figures:** 149, household resolution under v2_fresh_rop: one couple's posterior against the spread of couples' means and of households sharing θ, 68/95%, and the share of couples' spread that is real under both networks.

**Reproduce.**

    nohup setsid ./scripts/run_lr_plateau.sh >> logs/lr_plateau.log 2>&1 &   # §69: the members, PSID, held-out, SBC, 142, 146-148
    PYTHONPATH=.:src .venv/bin/python scripts/compare_regen_v2.py --labels v2_b010 v2_fresh_rop \
        --pair couples outputs/psid_optionA2v2_b010_couples outputs/lr_plateau/v2_fresh_rop/psid_w07_couples \
        --pair all outputs/psid_optionA2v2_b010_all outputs/lr_plateau/v2_fresh_rop/psid_w07_all \
        --out outputs/lr_plateau/v2_fresh_rop/comparison.json                     # 70.2
    PYTHONPATH=.:src .venv/bin/python scripts/household_resolution.py --arms v2_b010 v2_fresh_rop \
        --out outputs/household_resolution/household_resolution_v2_fresh_rop.json \
        --figure figures/149_household_resolution_v2_fresh_rop.png --figure_arm v2_fresh_rop \
        --couple figures/148_psid_household_lr_plateau_v2_fresh_rop.npz \
        --title "Household resolution under v2_fresh_rop (RESULTS 1 since 2026-11-14, RESULTS 70): one couple's posterior is about as wide
    as the spread of all couples' estimates in β and wider in ρ; couples still differ by more than households sharing one θ"   # 70.4 (the title has a line break)
    PYTHONPATH=.:src .venv/bin/python scripts/reference_summary.py               # 70.2, 70.5
    PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_reference_summary.py tests/test_household_resolution.py

## 71. The waves experiment under the default recipe: biennial and annual waves, from 7 to 20

*71.0–71.1 are the launch record, written before the run (2026-11-15).*

**Decisions (user, 2026-11-14).**
- **"yes make is as a default."** RESULTS 69's recipe is the training default for new runs:
  - a new noise draw every epoch (§68);
  - the learning rate halved at the 5th pass in a row without a gain, floor 1e-5 (§69);
  - a stop after 20 passes without a gain, and a cap of 600.
  - It is one flag, `optionA.py train --recipe plateau_fresh`, and it writes exactly the config those six flags write.
  - A bare `train` keeps the old settings, so the run scripts committed before (22 of them) and every reproduce command in this file keep their meaning.
  - Patience is 20, not 60: in all 20 of §69's members a stop after 20 passes keeps the weights that 60 kept (§69.4).
- **"fails on R_gamma is okay because we estimate it just for the tool. that's not the target."**
  - R_γ is a nuisance parameter. Its SBC rank-test failure under §1's reference (§70.3) is accepted, and §66.3's open point is closed.
  - From this section on, the calibration gate covers β, δ and ρ. R_γ's coverage and rank test are reported, not gated.
- **"if we apply this to the real household, they usually have the annual data. So, let's test the same model with annual & more wave versions as I mentioned on the conclusion_direction part."**
  - The user chose the full annual ladder (biennial 10, 14, 20; annual 7, 10, 14, 20) over §64/65's arms alone. The plan was approved as it stands here.

### 71.0 Design

**The arms.** Everything is §1's model:
- v2's noise (v2_fresh_rop's `obs_noise`);
- β on [0.10, 1], logit β and logit R_γ;
- the main run, R_γ strip and β strip;
- five members, seeds 0–4;
- §63's held-out and SBC sets.

Only the window changes, and each is trained with the default recipe. Every year a window reads lies inside ages 24–64 (§64/65's rule).

| arm | waves | start ages | years read | old-recipe counterpart (§64/65) |
|---|---|---|---|---|
| w07 | 7 biennial | 24–51 | 14 | w07 (§64) |
| w10 | 10 biennial | 24–45 | 20 | w10 |
| w14 | 14 biennial | 24–37 | 28 | w14 |
| w20 | 20 biennial | 24–25 | 40 | w20 |
| a07 | 7 annual | 25–58 | 8 | none |
| a10 | 10 annual | 25–55 | 11 | none |
| a14 | 14 annual | 25–51 | 15 | a14 (§65) |
| a20 | 20 annual | 25–45 | 21 | a20 (§65) |

- **w07 is v2_fresh_rop as trained (§69), not retrained.**
  - It was trained with patience 60. The cuts depend only on earlier validation losses, and in every member the longest run without a gain before the best was at most 11 passes. So a stop at 20 passes restores the same weights; the test file checks this from sbi's record of the validation losses (from the CSVs before 71.4).
  - `outputs/waves_default/w07` is a link to its members, and its 9 population scorings are linked as well.
- **a07 and a10 are new:** seven annual waves is the shortest annual panel and the counterpart of PSID's seven biennial ones. With them, annual and biennial meet at every count.
- **Comparisons:**
  - **the same number of waves:** a07–w07, a10–w10, a14–w14, a20–w20 (more frequent observations against more years);
  - **about the same years:** a14–w07 and a20–w10, as in §65;
  - **the recipe against §64/65's:** at the six lengths with a counterpart, on identical held-out windows.

**Measures, set now:**
- **Calibration (the gate).** Held-out and SBC 90% coverage of β, δ and ρ in 0.88–0.92. R_γ is reported.
- **Per arm,** §64/65's tables:
  - one household: share of prior variance removed, posterior sd, held-out log q, correlation with truth;
  - telling households apart: one interval against the spread, pairs ordered at p ≥ 0.9 and how many of them are right;
  - §64.12's low-β bands;
  - the population se at 409 households sharing θ₀ (§64's nine simulations at v2_b010's estimate, unchanged so they serve);
  - PSID couples' projection, cases (a) and (b) (§64.8), now from v2_fresh_rop's 7-wave covariance (§69.8).
- **Annual against biennial.** Information s/(1 − s), pairs ordered and population se as ratios. The population se ratios carry 90% intervals from paired resampling of the simulated households; the information ratios are point values from 2,048 held-out draws, as in §65.
- **The recipe against §64/65's, six tests** (w07, w10, w14, w20, a14, a20):
  - held-out log q paired on identical windows, with a 95% interval over resampled households; "helps" means the interval is above 0;
  - the six-test Bonferroni interval, and the member-level check (Welch over members, which carries the training randomness), beside it;
  - whether the growth from 7 to 20 waves (§64: 2.1–2.3 times the information) holds under the default.
- **Training, from the per-epoch CSVs:**
  - epochs and passes to the best and to the stop;
  - the cuts, and the rate at the best;
  - members reaching the cap;
  - each member's logged rate against the rule rebuilt from its validation losses (`lr_plateau.schedule_check`); a mismatch stops the measures.

**Figures** (68/95% contours on every estimate):
- 150: precision against waves and against years read, the default solid and §64/65's recipe dashed;
- 151: the recipe's paired log q gain, and its information, at each length;
- 152–158: SBC ranks for a07, w10, a10, w14, a14, w20 and a20;
- 159: figure 105's held-out household under the eight arms, biennial against annual at each count, 68/95%;
- 160: the population's 68/95% regions under the default, biennial and annual, against Laibson et al.'s and PSID couples' (7 waves, and projected, case b).

**Caveats the results will carry:**
- The noise model draws fresh error every wave, so an annual window gets twice the independent errors per year that a biennial one does. The annual gain is an upper bound (§65, §66.5).
- No PSID panel is annual with card debt on its own.
- θ₀ is v2_b010's estimate (ρ 1.58 against v2_fresh_rop's 1.75), kept so that §64's simulations serve.
- GPU training is not bit-reproducible (§68.1).
- Six tests on the recipe.

**Code.**
- **`optionA.py`:**
  - `RECIPES`, `apply_recipe` and `train --recipe`. The recipe refuses any of its six flags given with another value, noisy copies, and windows without noise to redraw. A flag left at its default counts as not given.
  - `parse(argv)` builds the command line (`main` calls it), so the tests can compare the two.
- **`waves_experiment.py`:** `psid_cov(reference, arm)` and `psid_cases(..., psid=None)` take the PSID arm. The defaults are v2_b010's, as before.
- **`lr_plateau.training_extra(..., plateau=None)`:** the plateau measures for arms outside §69's list.
- **New:**
  - `scripts/waves_default.py` (measures, figures);
  - `scripts/run_waves_default.sh` (the chain);
  - `tests/test_waves_default.py` (17 tests).
- **`tests/test_waves_experiment.py`:** the by-hand window test now reads a07's and a10's windows too.

### 71.1 Gates before launch

All pass. Commands are under *Reproduce*.

1. **Tests.** The whole suite passes with the GPU hidden: 722 passed, 37 skipped, with `tests/test_waves_default.py`'s 17 and the by-hand window test extended to a07 and a10. The new tests check:
   - the recipe is exactly its six flags, so it trains and writes the config they do;
   - a bare `train` is unchanged;
   - the recipe refuses flags that contradict it, noisy copies and windows without noise;
   - the ladder lies inside ages 24–64;
   - the PSID projection reads v2_fresh_rop's covariance, and the default still reads v2_b010's;
   - the paired rows come from one set of windows;
   - the gate covers β, δ and ρ only;
   - a stop after 20 passes keeps v2_fresh_rop's weights in all five members.
2. **Earlier results come back through the changed code:**
   - `waves_experiment.py measures` and `annual_waves.py measures`, run on a copy of `outputs/waves` made of links, write byte-identical `waves_experiment.json` and `annual_waves.json`, and nothing in `outputs/` was touched;
   - v2_fresh_rop's held-out check, rerun, is identical in every key.
3. **Smoke chain** (`SMOKE=<dir>`: one member per arm, 3 epochs on one shard per run, few draws).
   - Every stage ran to DONE in 58 minutes with no fix, and every table and figure 150–160 filled.
   - The old recipe's w10, w14, w20, a14 and a20 were trained afresh the same way, for cross-noise; w07 (both recipes), the simulations and w07's scorings were linked in read-only.
   - Nothing was written under `outputs/`, `figures/` or `training_metrics/`.
   - The CSVs fill one row per epoch, with `lr`. The recipe arms' configs record the fresh draws and the plateau rule, the old ones neither.
   - In it, w07's pair (real networks, from §69's per-household log q) gives v2_fresh_rop − §64's w07 +0.180 [+0.150, +0.228], consistent with §68/69's +0.129 and +0.051 in turn.
4. **Real data path:** w20 s0 and a20 s0 under the recipe, two at a time, 3 epochs each (`--max_epochs 3`, to the scratchpad).
   - **Epoch 1 trains on the old arm's data.** The fresh path's epoch-1 training windows (draw 0) are bit-identical to the old path's in θ, x and draw ids, for both windows (639k rows of 20 waves), and draw 1 differs.
   - **The losses differ by GPU nondeterminism only.** Epoch 1's losses differ from §64/65's same-seed members by +0.033 and +0.026 (training) and +0.105 and +0.070 (validation). That is more than the plan's "about 0.02", so w20 s0 was rerun for one epoch under both recipes:
     - the old recipe rerun moves from §64's stored value by −0.033 (training) and −0.158 (validation);
     - over four same-seed runs epoch 1 spans 4.114–4.188 (training) and 3.259–3.521 (validation). The recipes interleave in validation; in training the two recipe runs are the higher pair, by 0.03–0.07, two runs against two.
     - Before the first redraw the two recipes differ in nothing else: the redraw uses its own seeded generator and the global seed is set after the data are built. The spread is the GPU's (§68.1, where w07's validation spread was 4.405–4.558).
   - **Cost.** 69–84 s per epoch two at a time (§64/65's members 75–78 s), GPU memory 3.3 GB of 16 for the two, host memory up to 2.9 GB per member. The plan's estimate stands: about 98 member-hours, so about 49 h of training (40–70 h), then about 3 h of evaluation.

**The chain** (`scripts/run_waves_default.sh`):
1. training, 35 members, two at a time, arm by arm (a07, w10, a10, w14, a14, w20, a20);
2. per arm, the held-out check (no PSID) and SBC (figures 152–158);
3. the two recipes on identical windows (cross-noise with per-household log q) for w10, w14, w20, a14 and a20;
4. the population for the eight arms (§64's simulations; w07's scorings linked from §69, checked equal to its `population.json`);
5. `waves_default.py` measures, then figures 150, 151, 159 and 160.

**If the results look odd,** I report them; nothing more runs without the user.

**Reproduce.**

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_waves_default.py tests/test_waves_experiment.py
    SMOKE=<dir> ./scripts/run_waves_default.sh
    nohup setsid ./scripts/run_waves_default.sh >> logs/waves_default.log 2>&1 < /dev/null &

*71.2 onward were written after the run (2026-11-18).*

### 71.2 The run

- **The chain ran to DONE with no fix and no restart.**
  - Training ran from 2026-11-15 05:19 to 2026-11-17 13:12: 55.9 h, inside the 40–70 h planned, and 106 member-hours against about 98.
  - The held-out checks, SBC, the paired scorings, the population, the measures and the figures then took 49 minutes.
  - The logs hold no errors, only the library warnings every run prints.
- **The checks after the run pass:**
  - all 40 members (the 35 trained and w07's 5) follow the plateau rule epoch for epoch (`schedule_check`);
  - every CSV is sbi's record to its 6 digits;
  - no member reached the cap of 600;
  - w07's linked scorings give v2_fresh_rop's population se, and every arm's cached scorings give its stored se (both checked inside `measures`);
  - every member's window reads only years inside ages 24–64 (`check_window`, from its config).
- **Two fixes after the run.** Neither touches a network or a scoring.
  - **Figure 160** drew PSID couples' regions, which use v2_fresh_rop's covariance, around θ₀. But θ₀ is v2_b010's estimate (ρ 1.58). They are now drawn around v2_fresh_rop's own estimate (β 0.428, ρ 1.75) and marked with a diamond.
    - Figure 150's legend moved below the panels, where it no longer hides a point.
    - Figures 150, 151, 159 and 160 were redrawn. Figure 159's posterior draws are bit-identical to the chain's.
  - **One stop measure read the CSV where it should read sbi's record (71.4).**
    - `lr_plateau.training_extra` now takes the gains, and what a stop after 20 passes keeps, from the validation losses in `training_summary.json`.
    - `measures` was rerun. Only those fields changed, in two members (71.4); every other number in `waves_default.json` is identical.

### 71.3 Calibration (the gate): all eight arms pass

90% coverage, held-out / SBC (20,992 SBC households per arm):

| | w07 | a07 | w10 | a10 | w14 | a14 | w20 | a20 |
|---|---|---|---|---|---|---|---|---|
| β | 0.904 / 0.898 | 0.909 / 0.899 | 0.909 / 0.901 | 0.917 / 0.902 | 0.913 / 0.901 | 0.901 / 0.901 | 0.914 / 0.902 | 0.904 / 0.904 |
| δ | 0.898 / 0.890 | 0.897 / 0.893 | 0.911 / 0.897 | 0.895 / 0.894 | 0.893 / 0.896 | 0.906 / 0.897 | 0.906 / 0.894 | 0.913 / 0.898 |
| ρ | 0.905 / 0.901 | 0.899 / 0.898 | 0.910 / 0.896 | 0.918 / 0.898 | 0.896 / 0.896 | 0.912 / 0.902 | 0.902 / 0.898 | 0.907 / 0.901 |
| R_γ (reported, not gated) | 0.901 / 0.882 | 0.883 / 0.886 | 0.893 / 0.884 | 0.891 / 0.881 | 0.890 / 0.884 | 0.887 / 0.886 | 0.900 / 0.885 | 0.899 / 0.889 |
| SBC rank test, KS p: β, δ, ρ | 0.99, 0.89, 0.77 | 0.69, 0.77, 0.50 | 0.72, 0.74, 0.92 | 0.92, 0.93, 0.58 | 0.88, 0.73, 0.98 | 0.73, 0.66, 0.90 | 0.64, 0.51, 0.47 | 0.58, 0.81, 0.94 |
| KS p, R_γ | 0.004 | 0.038 | 0.091 | 0.40 | 0.007 | 0.44 | 0.077 | 0.082 |

- **β, δ and ρ:** coverage is 0.890–0.918 in every arm, and the rank test passes everywhere (p ≥ 0.47).
- **R_γ:** its SBC coverage is 0.881–0.889 in every arm, at the band's lower edge. Its rank test fails at 5% in three arms (w07, a07, w14). As decided (71.0), it is reported, not gated.
- **For reference,** §64/65's arms under the old recipe give 0.888–0.922 (w20's held-out β is 0.922).

### 71.4 Training

| | w07 (patience 60) | a07 | w10 | a10 | w14 | a14 | w20 | a20 |
|---|---|---|---|---|---|---|---|---|
| epochs | 126–137 | 103–131 | 101–116 | 135–142 | 107–135 | 147–269 | 124–147 | 142–302 |
| passes at the best | 66–77 | 83–111 | 81–96 | 115–122 | 87–115 | 127–249 | 104–127 | 122–282 |
| minutes per member (mean) | 159 | 143 | 132 | 172 | 156 | 227 | 178 | 264 |
| best at the floor rate (1e-5) | 0/5 | 2/5 | 0/5 | 5/5 | 3/5 | 5/5 | 3/5 | 5/5 |
| passes trained at the floor | 45–50 | 10–30 | 10–15 | 22–42 | 15–33 | 23–157 | 15–36 | 26–160 |
| longest run without a gain before the best | 5–11 | 5–12 | 5–6 | 5–17 | 5–17 | 5–18 | 5–15 | 6–18 |

- **Every member made all seven cuts and reached the floor.** None reached the cap. After the best, the validation loss rose by at most 0.008.
- **The floor binds for the long and the annual windows.**
  - In §69 (w07), no gain came below a rate of 3.1e-5.
  - Here 23 of 35 members reached their best at the floor, including all five members of a10, a14 and a20. Members trained at the floor for up to 157–160 passes (a14 s2, a20 s0), still gaining there until the last 20.
  - Whether a lower floor would add more was not tested here. *(Tested in §72 on four arms: a floor of 1e-7 adds nothing.)*
- **The stop came close to cutting gains off.** The longest run without a gain before the best reached 18 passes (a14, a20), against a patience of 20. A longer patience might have found later gains in those members. The stop rule was set before the run and was kept.
- **The CSVs' precision.**
  - The CSVs keep 6 significant digits, and at the floor a gain can be smaller than that.
  - a14 s2's CSV shows a run of 22 passes without a gain, which the stop could not have allowed. sbi's record shows 18: the gains in between were below 4e-6 of the loss.
  - The measure now reads sbi's record (71.2). Across all 55 plateau members of §69 and §71 that changes two values: a14 s2's (22 to 18) and v2_fresh_rop s1's (8 to 6). §69.4's "5–11 passes" stands.
  - The test that a stop after 20 passes keeps v2_fresh_rop's weights now reads sbi's record too. It still passes for all five members.

### 71.5 The recipe against §64/65's: it helps at every length, and more for longer windows

Held-out log q, paired on identical windows:

| | w07 | w10 | w14 | w20 | a14 | a20 |
|---|---|---|---|---|---|---|
| the default | 3.828 | 4.598 | 5.247 | 5.985 | 5.695 | 6.562 |
| §64/65's recipe | 3.648 | 4.410 | 4.985 | 5.690 | 5.346 | 6.165 |
| difference [95%] | +0.180 [+0.143, +0.216] | +0.188 [+0.143, +0.229] | +0.262 [+0.188, +0.320] | +0.296 [+0.247, +0.338] | +0.349 [+0.307, +0.393] | +0.397 [+0.351, +0.442] |
| six-test interval | [+0.130, +0.230] | [+0.130, +0.242] | [+0.167, +0.334] | [+0.236, +0.354] | [+0.292, +0.405] | [+0.336, +0.459] |
| members (Welch p) | +0.220 (< 0.001) | +0.251 (< 0.001) | +0.326 (< 0.001) | +0.372 (< 0.001) | +0.430 (< 0.001) | +0.539 (< 0.001) |
| information, default ÷ old: β, δ, ρ, R_γ | 1.11, 1.10, 1.10, 1.05 | 1.16, 1.10, 1.10, 1.08 | 1.16, 1.08, 1.13, 1.09 | 1.17, 1.13, 1.17, 1.08 | 1.15, 1.10, 1.14, 1.05 | 1.16, 1.10, 1.16, 1.03 |
| pairs ordered at p ≥ 0.9, default ÷ old | 1.11, 1.07, 1.08, 1.06 | 1.09, 1.06, 1.08, 1.07 | 1.10, 1.05, 1.09, 1.07 | 1.08, 1.06, 1.08, 1.05 | 1.07, 1.06, 1.08, 1.04 | 1.05, 1.06, 1.07, 1.03 |
| population se, default ÷ old | 0.99, 1.01, 0.93, 0.91 | 0.94, 0.96, 0.91, 0.96 | 0.93, 0.96, 0.94, 0.91 | 0.94, 0.96, 0.94, 0.92 | 1.00, 1.05, 0.95, 0.99 | 0.91, 0.98, 1.00, 0.98 |

- **The recipe helps at all six lengths,** by the rule set before the run. Every 95% interval and every six-test interval is above 0, and the member check agrees everywhere (p < 0.001).
- **The gain grows with the window:**
  - +0.18 at 7 and 10 biennial waves;
  - +0.26–0.30 at 14 and 20;
  - +0.35–0.40 for the annual windows.
  - A reading, not tested: longer windows hold more noisy values per household for one noise draw to be memorised by, and they trained longest at the floor (71.4).
- **w07's +0.180** is about the sum of §68's +0.129 (a new draw every epoch) and §69's +0.051 (the schedule), here measured in one pair.
- **For one household** the default gives 3–17% more information (β 11–17%) and 3–11% more pairs ordered.
- **The population se at θ₀** moves by −9% to +5%. As in §67–69, the recipe sharpens households, not the population.

### 71.6 Precision against waves under the default

One household (held-out; median sd, interval and pairs from the SBC households):

| | w07 | a07 | w10 | a10 | w14 | a14 | w20 | a20 |
|---|---|---|---|---|---|---|---|---|
| years read | 14 | 8 | 20 | 11 | 28 | 15 | 40 | 21 |
| held-out log q | 3.828 | 4.223 | 4.598 | 4.890 | 5.247 | 5.695 | 5.985 | 6.562 |
| share of prior variance removed: β | 0.531 | 0.545 | 0.613 | 0.619 | 0.662 | 0.693 | 0.727 | 0.755 |
| δ | 0.492 | 0.481 | 0.565 | 0.540 | 0.624 | 0.618 | 0.679 | 0.687 |
| ρ | 0.548 | 0.539 | 0.614 | 0.621 | 0.668 | 0.685 | 0.735 | 0.757 |
| R_γ | 0.483 | 0.452 | 0.572 | 0.503 | 0.627 | 0.569 | 0.692 | 0.634 |
| information ÷ w07's: β | 1.000 | 1.056 | 1.396 | 1.434 | 1.731 | 1.991 | 2.351 | 2.722 |
| δ | 1.000 | 0.958 | 1.345 | 1.212 | 1.715 | 1.675 | 2.185 | 2.270 |
| ρ | 1.000 | 0.964 | 1.315 | 1.353 | 1.662 | 1.791 | 2.295 | 2.575 |
| R_γ | 1.000 | 0.881 | 1.425 | 1.082 | 1.799 | 1.411 | 2.402 | 1.854 |
| β: corr(mean, truth) | 0.734 | 0.757 | 0.796 | 0.797 | 0.818 | 0.843 | 0.848 | 0.872 |
| β: median posterior sd | 0.175 | 0.175 | 0.161 | 0.160 | 0.145 | 0.139 | 0.128 | 0.114 |
| β: one 90% interval ÷ 5–95% range of means | 1.03 | 1.03 | 0.91 | 0.88 | 0.78 | 0.73 | 0.65 | 0.57 |
| pairs ordered at p ≥ 0.9: β | 0.286 | 0.293 | 0.348 | 0.361 | 0.410 | 0.433 | 0.472 | 0.509 |
| δ | 0.269 | 0.256 | 0.324 | 0.309 | 0.385 | 0.372 | 0.448 | 0.444 |
| ρ | 0.284 | 0.280 | 0.343 | 0.347 | 0.400 | 0.410 | 0.464 | 0.485 |
| β pairs ordered that are right | 0.946 | 0.947 | 0.955 | 0.958 | 0.961 | 0.966 | 0.969 | 0.972 |

Low β, by true β (§64.12's measures):

| | w07 | a07 | w10 | a10 | w14 | a14 | w20 | a20 |
|---|---|---|---|---|---|---|---|---|
| β 90% width, true β 0.1–0.3 | 0.578 | 0.580 | 0.544 | 0.551 | 0.513 | 0.516 | 0.483 | 0.482 |
| β 90% width, true β 0.8–1.0 | 0.490 | 0.479 | 0.429 | 0.403 | 0.372 | 0.334 | 0.314 | 0.263 |
| ranked right, 0.1–0.2 against 0.3–0.4 | 0.696 | 0.692 | 0.705 | 0.710 | 0.724 | 0.726 | 0.747 | 0.746 |
| ranked right, 0.7–0.8 against 0.9–1.0 | 0.735 | 0.734 | 0.770 | 0.790 | 0.811 | 0.833 | 0.863 | 0.890 |

- **Precision grows steadily with waves at both spacings and has not levelled off by 20.**
  - From 7 to 20 biennial waves, one household's information grows 2.18–2.40 times. On the same windows the old recipe gives 2.12–2.34 (§64: 2.1–2.3).
  - β's correlation with truth goes from 0.73 to 0.85.
  - Pairs ordered on β go from 29% to 47%, and 95–97% of them are right.
  - Each wave beyond the seventh adds 0.64–0.76 of an average first-seven wave (old recipe 0.60–0.72).
  - From 7 to 20 annual waves, information grows 2.10–2.67 times (β 2.58).
- **β below 0.3 still gains less.**
  - From 7 to 20 waves its 90% interval narrows 17% at both spacings, against 36% (biennial) and 45% (annual) at the top of the box.
  - Its ranking rises 0.05, against 0.13–0.16 at the top.
  - §64.12 found the same under the old recipe (16% and 32%).

### 71.7 Annual against biennial

The same number of waves (the old recipe in brackets, where it exists):

| | a07 ÷ w07 | a10 ÷ w10 | a14 ÷ w14 | a20 ÷ w20 |
|---|---|---|---|---|
| years read | 8 against 14 | 11 against 20 | 15 against 28 | 21 against 40 |
| information: β, δ, ρ, R_γ | 1.06, 0.96, 0.96, 0.88 | 1.03, 0.90, 1.03, 0.76 | 1.15, 0.98, 1.08, 0.78 (1.17, 0.95, 1.07, 0.81) | 1.16, 1.04, 1.12, 0.77 (1.17, 1.07, 1.13, 0.81) |
| pairs ordered | 1.02, 0.95, 0.99, 0.87 | 1.04, 0.95, 1.01, 0.85 | 1.06, 0.97, 1.02, 0.83 | 1.08, 0.99, 1.05, 0.85 |
| population se, β [90%] | 1.26 [1.07, 1.52] | 1.23 [1.08, 1.41] | 1.51 [1.37, 1.65] | 1.62 [1.50, 1.76] |
| δ | 1.30 [1.11, 1.54] | 1.31 [1.17, 1.48] | 1.60 [1.44, 1.76] | 1.68 [1.49, 1.91] |
| ρ | 0.91 [0.80, 1.07] | 0.93 [0.86, 1.00] | 0.92 [0.87, 0.98] | 1.01 [0.96, 1.07] |
| R_γ | 0.82 [0.77, 0.87] | 0.90 [0.86, 0.95] | 0.94 [0.89, 0.99] | 0.97 [0.93, 1.01] |

About the same years:

| | a14 ÷ w07 (15 against 14 years) | a20 ÷ w10 (21 against 20) |
|---|---|---|
| information: β, δ, ρ, R_γ | 1.99, 1.68, 1.79, 1.41 (old 1.93, 1.67, 1.74, 1.41) | 1.95, 1.69, 1.96, 1.30 (old 1.95, 1.69, 1.85, 1.36) |
| pairs ordered | 1.51, 1.38, 1.44, 1.29 | 1.46, 1.37, 1.42, 1.25 |
| population se [90%] | β 0.66 [0.58, 0.74], δ 0.86 [0.76, 0.96], ρ 0.50 [0.45, 0.55], R_γ 0.58 [0.54, 0.61] | β 0.60 [0.54, 0.66], δ 0.85 [0.75, 0.95], ρ 0.60 [0.55, 0.64], R_γ 0.62 [0.59, 0.66] |

- **At the same number of waves, spacing matters little for one household.**
  - Seven annual waves (8 years) give one household about the information of seven biennial ones (14 years): β 1.06, δ 0.96, ρ 0.96, R_γ 0.88.
  - At 14 and 20 waves, annual is ahead for β and ρ (1.08–1.16), even for δ and behind for R_γ (0.77–0.78), as in §65 under the old recipe.
  - Without noise, biennial wins every parameter at the same count (§66.5), so annual's edge on β and ρ comes from separating fresh noise.
- **In about the same years, annual waves carry about twice the information on β:** 1.95–1.99 (δ 1.68–1.69, ρ 1.79–1.96, R_γ 1.30–1.41). The population se falls to 0.50–0.86 of biennial's.
  - This is an upper bound, because the noise is fresh every wave. Without noise, a14 ÷ w07 is 1.53 for β (§66.5).
  - A wave in between (annual, the same years) adds 0.95–0.99 of an average biennial wave to β. A wave further on (biennial) adds 0.68–0.73. Under the old recipe, §65 found 0.93–0.95 and 0.66–0.67.
- **For the population at θ₀ and the same count, biennial's longer span wins for β and δ.**
  - Annual's se is 1.23–1.68 times biennial's, and every interval lies above 1.
  - Annual is even or better for ρ and R_γ.
  - As in §65, β's se runs through δ, which needs years.

### 71.8 The population and PSID couples' projection

The population se at 409 households sharing θ₀ (§64's simulations at v2_b010's estimate):

| | w07 | a07 | w10 | a10 | w14 | a14 | w20 | a20 |
|---|---|---|---|---|---|---|---|---|
| β | 0.0157 | 0.0198 | 0.0111 | 0.0137 | 0.0069 | 0.0104 | 0.0041 | 0.0067 |
| δ | 0.00050 | 0.00064 | 0.00038 | 0.00049 | 0.00027 | 0.00042 | 0.00019 | 0.00032 |
| ρ | 0.0559 | 0.0511 | 0.0386 | 0.0358 | 0.0306 | 0.0280 | 0.0227 | 0.0230 |
| R_γ | 0.00079 | 0.00065 | 0.00059 | 0.00053 | 0.00048 | 0.00045 | 0.00038 | 0.00037 |
| PSID couples, β se, case (a) / (b) | 0.0269 / 0.0269 | 0.0340 / 0.0295 | 0.0191 / 0.0245 | 0.0235 / 0.0258 | 0.0118 / 0.0229 | 0.0178 / 0.0242 | 0.0070 / 0.0222 | 0.0114 / 0.0228 |
| ÷ their sampling-only β se, (a) / (b) | 0.53 / 0.53 | 0.68 / 0.59 | 0.38 / 0.49 | 0.47 / 0.51 | 0.23 / 0.46 | 0.35 / 0.48 | 0.14 / 0.44 | 0.23 / 0.45 |

- **The simulated population.** At 20 biennial waves the se is 0.26–0.48 of 7 waves' (§64 under the old recipe: 0.28–0.47). At 20 annual waves it is 0.34–0.57 of a07's.
- **PSID couples** are projected from their 7-wave se under v2_fresh_rop (β 0.0269, §69.8), with §64.8's two cases:
  - **case (a):** couples' extra spread shrinks like noise;
  - **case (b):** that spread is couples differing, and more waves do not narrow it.
- Under v2_fresh_rop, 66% of couples' β variance at seven waves is that remainder (v2_b010: 63%).
- **At 20 waves,** couples' β se is 0.0070 (a) or 0.0222 (b) biennial, and 0.0114 or 0.0228 annual.
- **Under both cases** the projection stays more precise than Laibson et al.'s sampling-only se: 0.53 of it at seven waves, 0.14–0.44 at w20 and 0.23–0.45 at a20.
- **Seven annual waves would be less precise for the population β** than PSID's seven biennial ones (0.59–0.68 of their se against 0.53), for the reason given in 71.7.
- **Figure 160:** the simulated population's regions shrink around θ₀, while PSID couples' region, projected under case (b), barely shrinks.

### 71.9 One household (figure 159)

- The household is figure 105's held-out household, under the eight arms.
- Its regions narrow with waves at both spacings. At 7 and 10 waves, the two spacings almost coincide.
- The truth is inside every arm's 95% interval for β and δ. Under w14 and w20 its R_γ rank is 0.005, and under w14 its ρ rank is 0.022, so those fall outside the 95% interval.
- That is one household. Over 20,992 SBC households, coverage holds (71.3).

### 71.10 What it means

- **For CONCLUSION item 4 ("more waves"),** under §1's model and the default recipe:
  - one household's precision grows steadily with waves at both spacings and has not levelled off by 20 waves;
  - the default adds information at every length, and more for longer windows, so §64's curve was if anything conservative.
- **For the user's question, real households with annual data:**
  - the model is calibrated on annual windows of every length tried (7 to 20 waves);
  - for one household, the number of waves is what mainly counts: seven annual waves are about as informative as PSID's seven biennial ones;
  - a household observed every year for 14–15 years carries about twice the information on β that PSID's seven biennial waves give (an upper bound);
  - for a population estimate, years matter more than frequency for β and δ.
- **Caveats:**
  - the noise is fresh every wave, so the annual gain is an upper bound;
  - no PSID panel is annual with card debt on its own;
  - θ₀ is v2_b010's estimate;
  - GPU training is not bit-reproducible;
  - six tests on the recipe;
  - new here: the floor of 1e-5 binds for the long and the annual windows (71.4). *(§72: lowering it to 1e-7 adds nothing.)*
- **§1 and CONCLUSION_DIRECTION** now cite these numbers for more and annual waves. §64/65's stay beside them as the old recipe's.

**Reproduce** (after the chain):

    PYTHONPATH=.:src .venv/bin/python scripts/waves_default.py measures --root outputs/waves_default --old_root outputs/waves --metrics_dir training_metrics --sim_cache outputs/waves/population --n_boot 1000
    PYTHONPATH=.:src .venv/bin/python scripts/waves_default.py figures --root outputs/waves_default --old_root outputs/waves --fig_dir figures
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_waves_default.py tests/test_lr_plateau.py

---

## 72. A lower learning-rate floor on four models adds nothing (held-out log q −0.024 to −0.001, every interval spans 0); in about the same years annual waves still carry about twice biennial's information on β

*72.0–72.1 are the launch record, written before the run (2026-11-18); 72.2–72.8 are the results (2026-11-21).*

**The user's request (2026-11-18):** "ok let's train with lower floor. give the models chance to learn more. not all models. let's pick representative models and train only 4 models. also make sure compare Annual and Biennial with same years not same waves." The plan was approved as it stands here.

**Why.** RESULTS 71's floor of 1e-5 binds for the long and annual windows. 23 of 35 networks reached their best at the floor, all five members of a10, a14 and a20 among them, and some kept gaining there for up to 157–160 passes (71.4).

### 72.0 Design

**The four models** are the two same-years pairs of §65/71, the only ones the 24–64 age rule allows:

| arm | waves | years read | start ages | floor-1e-5 counterpart (§71) | best at the 1e-5 floor in §71 |
|---|---|---|---|---|---|
| w07 | 7 biennial | 14 | 24–51 | v2_fresh_rop (§1's reference) | 0/5 |
| a14 | 14 annual | 15 | 25–51 | `waves_default/a14` | 5/5 |
| w10 | 10 biennial | 20 | 24–45 | `waves_default/w10` | 0/5 |
| a20 | 20 annual | 21 | 25–45 | `waves_default/a20` | 5/5 |

- w07 is PSID's own configuration. The set holds two arms where the floor bound in every member and two where it never did, so it also shows whether any effect follows the floor.
- **One thing changes: the floor, 1e-7.** Everything else is §71's recipe on §1's model:
  - v2's noise and the β 0.10–1 box;
  - logit β and R_γ;
  - the three training runs;
  - five members (seeds 0–4);
  - a new noise draw every epoch;
  - the rate halved at 5 passes without a gain;
  - a stop after 20 passes without a gain, and a cap of 600.
- **Why 1e-7.** It is the lowest floor torch's scheduler applies cleanly: the scheduler skips a cut smaller than its `eps` of 1e-8, and the last halving down to 1e-7 is 2.2e-8.
  - A stall can cut the rate at most three times before the stop.
  - So in practice the stop ends training, not the floor.
- **Patience stays 20.** Raising it would also give the networks more room, but changing two things at once would confound the floor's effect.
- **The command.** The recipe's flags are written out with the floor changed:

      optionA.py train ... --fresh_noise --lr_plateau 5 --lr_factor 0.5 --lr_floor 1e-7 --patience 20 --cap 600

  This parses to `--recipe plateau_fresh`'s settings except `lr_floor` (tested).

**Measures, set now:**
- **Calibration (the gate).** Held-out and SBC 90% coverage of β, δ and ρ in 0.88–0.92. R_γ is reported.
- **Does the lower floor help? Four tests.** Per arm, held-out log q at 1e-7 minus §71's at 1e-5, paired on identical windows:
  - a 95% interval over resampled households; "helps" means the interval is above 0;
  - the four-test Bonferroni interval and the member-level Welch check, beside it;
  - information s/(1−s), pairs ordered at p ≥ 0.9 and the population se at θ₀, as ratios.
  - Expectation, not a rule: gains in a14 and a20, little in w07 and w10.
- **Annual against biennial, in about the same years only:** a14 ÷ w07 and a20 ÷ w10, under both floors (§71 at 1e-5: β information 1.99 and 1.95).
  - Measures: information (point values, as in §65/71), pairs ordered, and the population se with 90% intervals from paired resampling.
  - "Same years" means 15 against 14 and 21 against 20: an annual window reads one year more.
  - No same-count comparison is made here.
- **Training, from the CSVs and sbi's record:**
  - epochs and passes to the best;
  - the lowest rate reached and the rate at the best;
  - passes trained below 1e-5;
  - members whose best came below 1e-5;
  - the fall in the best validation loss after the rate first reached 1e-5 and after it first went below it;
  - members at the cap;
  - `schedule_check`.
- **Figures** (68/95% contours on every estimate):
  - 161: precision against years read under both floors, and the same-years ratios;
  - 162: the floor's paired log q gain and information ratio;
  - 163–166: SBC;
  - 167: figure 105's household, a row per same-years pair;
  - 168: the population's 68/95% regions under both floors;
  - 169: training curves under both floors.

**Caveats the results will carry:**
- the noise is fresh every wave, so the annual gain is an upper bound;
- θ₀ is v2_b010's estimate;
- GPU training is not bit-reproducible;
- four tests;
- w07's counterpart was trained with patience 60, though a stop at 20 keeps its weights (§71.4).

**Code.**
- **`src/hh_npe/npe/train.py`:** the per-epoch CSV keeps 9 significant digits from this run on, instead of 6, because below 1e-5 gains can be smaller than 6 digits show (71.4). Earlier CSVs are unchanged.
- **`scripts/run_low_floor.sh` (new):** the chain.
- **`scripts/low_floor.py` (new):** measures and figures. It reuses `waves_default`'s, `waves_experiment`'s, `lr_plateau`'s, `noise_copies`'s, `fresh_noise`'s and `noise_free_waves`'s helpers. New: `below`, what training below 1e-5 did, read from sbi's record.
- **`tests/test_low_floor.py` (new):**
  - the command is the recipe with only the floor changed;
  - all 14 cuts down to 1e-7 count;
  - the four arms are the two same-years pairs inside ages 24–64, never the same count;
  - the paired rows are one set of windows;
  - the gate;
  - `below`.
- **`tests/test_lr_plateau.py`:** a tiny CPU run cuts past 1e-5 down to a floor of 1e-7, and its logged rates follow the rule.

### 72.1 Gates before launch

All pass.

1. **Tests.** The whole suite passes with the GPU hidden: 731 passed, 37 skipped. That includes `tests/test_low_floor.py`'s 6 tests and the new sub-1e-5 schedule case.
2. **§71's measures come back unchanged.** `waves_default.py measures`, run on a link copy at `<scratch>/outputs/waves_default`, writes a byte-identical `waves_default.json`. Nothing in `outputs/` was touched.
3. **The smoke chain** (`SMOKE=<dir>`: one member per arm, 3 epochs on one shard, few draws; the 1e-5 arms trained afresh the same way with `--recipe plateau_fresh`) ran every stage to DONE in 40 minutes, with no fix to the chain.
   - Each low-floor member's config differs from its 1e-5 stand-in's only in `lr_plateau.min_lr` (1e-7 against 1e-5).
   - The CSVs carry 9 digits.
   - Nothing was written under `outputs/`, `figures/` or `training_metrics/`.
   - Every table and figures 161–169 filled.
   - After the smoke, two display fixes:
     - the "best-loss fall" row shows "–" for members never at 1e-5 (it showed 0);
     - figure 169's loss axis is symmetric-log, since a log axis cannot show the lower best at 0.
4. **No real-data gate.** The training path is §71's (its gate 4) with only `min_lr` changed, and the configs above confirm that.

**Cost.** §71's timings, at 73–80 s an epoch two at a time:
- w07 and w10 never gained at the floor, so they should stop much as before: about 1.9 h and 2.3 h per member.
- a14 and a20 gained at the floor, so perhaps +50%: about 5.7 h and 6.6 h.
- Training: about 80 member-hours, so about 40 h wall-clock (30–70 h). A member at the cap would take about 13 h.
- Evaluation: about 1 h.
- Disk: about 0.15 GB.

**The chain** (`scripts/run_low_floor.sh`):
1. training, 20 members, two at a time, in pair order (w07, a14, w10, a20);
2. per arm, the held-out check and SBC (figures 163–166);
3. 1e-7 against 1e-5 on identical windows (cross-noise with per-household log q), per arm;
4. the population for the four arms (§64's simulations);
5. `low_floor.py` measures, then figures 161, 162, 167, 168 and 169.

**Disk, and two deletions.** At the gates only 0.2–0.4 GB was free, below the chain's 0.5 GB start check. On the user's instruction (2026-11-18), caches and old tool versions were removed, and so were two gitignored output sets that no current result reads:
- `outputs/hier_optionA2n_couples` (935 MB): the dropped hierarchical branch, §45–47;
- `outputs/audit/fullgrid_*.pkl` (10 files, 740 MB): the simulation audit's intermediate grids, §54.

Their sections stand as written, and their committed scripts regenerate them. The SCF `.zip` archives were also removed; the extracted `.dta` files that `scf_first_stage.py` reads are kept. The superseded datasets in `data/processed/` were kept. 5.4 GB was free at launch.

**Launched** 2026-11-18 23:29 UTC, chain PID 202513.
- The first member's log records "a new noise draw every epoch; learning rate x0.5 at 5 passes without a gain (floor 1e-07), stop at 20, cap 600".
- It runs about 80 s an epoch, two members at a time.

**If the results look odd,** I report them; nothing more runs without the user.

**Reproduce.**

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_low_floor.py tests/test_lr_plateau.py
    SMOKE=<dir> ./scripts/run_low_floor.sh
    nohup setsid ./scripts/run_low_floor.sh >> logs/low_floor.log 2>&1 < /dev/null &

### 72.2 The run

- **The chain ran to DONE with no fix and no restart.**
  - Training ran from 2026-11-18 23:29 to 2026-11-20 06:37: 31.1 h, under the 40 h planned (30–70), and 59.5 member-hours against about 80.
  - The held-out checks, SBC, the paired scorings, the population, the measures and the figures then took 29 minutes.
  - The logs hold no errors.
- **The checks after the run pass:**
  - all 20 members follow the plateau rule epoch for epoch (`schedule_check`), and every CSV is sbi's record, now to 9 digits;
  - no member reached the cap of 600;
  - each member's config differs from its §71 counterpart's only in `lr_plateau.min_lr`; w07's also differs in the stop (20 against v2_fresh_rop's 60);
  - the 1e-5 columns below reproduce §71's numbers: held-out log q, coverage, population se and the same-years ratios;
  - `low_floor.py measures`, rerun after the chain, rewrites a byte-identical `low_floor.json`.

### 72.3 Calibration (the gate): all four arms pass

90% coverage at floor 1e-7, held-out / SBC (20,992 SBC households per arm):

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| β | 0.911 / 0.899 | 0.904 / 0.901 | 0.907 / 0.901 | 0.917 / 0.904 |
| δ | 0.901 / 0.892 | 0.903 / 0.895 | 0.911 / 0.894 | 0.914 / 0.899 |
| ρ | 0.905 / 0.900 | 0.912 / 0.900 | 0.915 / 0.897 | 0.912 / 0.900 |
| R_γ (reported, not gated) | 0.906 / 0.882 | 0.886 / 0.887 | 0.893 / 0.883 | 0.896 / 0.888 |
| SBC rank test, KS p: β, δ, ρ | 0.91, 0.90, 0.81 | 0.94, 0.20, 0.84 | 0.55, 0.95, 0.82 | 0.65, 0.71, 0.37 |
| KS p, R_γ | 0.011 | 0.083 | 0.14 | 0.24 |

- **β, δ and ρ:** coverage is 0.892–0.917 in every arm, and the rank test passes everywhere (p ≥ 0.20).
- **R_γ:** its SBC coverage is 0.882–0.888. Its rank test fails at 5% in w07 (p 0.011; v2_fresh_rop's is 0.004). It is reported, not gated.
- **Against §71's networks at 1e-5** (71.3), every coverage is within 0.013.

### 72.4 Training: where 1e-5 bound, the networks went on below it, and gained no more than §71's did at 1e-5

Floor 1e-7, with §71's floor-1e-5 networks in brackets:

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| epochs | 89–98 (126–137, patience 60) | 147–211 (147–269) | 106–127 (101–116) | 163–194 (142–302) |
| passes at the best | 69–78 (66–77) | 127–191 (127–249) | 86–107 (81–96) | 143–174 (122–282) |
| minutes per member (mean) | 115 (159) | 228 (227) | 145 (132) | 226 (264) |
| rate at the best | 6.3e-5–1.3e-4 (3.1e-5–6.3e-5) | 1e-7–2e-6 (1e-5) | 9.8e-7–3.1e-5 (1.6e-5–3.1e-5) | 2.4e-7–9.8e-7 (1e-5) |
| lowest rate reached | 7.8e-6–1.6e-5 | 1e-7–2.4e-7 | 1.2e-7–3.9e-6 | 1e-7–1.2e-7 |
| members that reached 1e-7 | 0/5 | 4/5 | 0/5 | 4/5 |
| passes trained below 1e-5 | 0–5 | 38–104 | 10–40 | 47–79 |
| best below 1e-5 | 0/5 | 5/5 | 2/5 | 5/5 |
| fall in the best validation loss after the rate reached 1e-5 | 0, in the two that reached it (0) | 0.0026–0.0058 (0.0013–0.0081) | 0–0.0008 (0) | 0.0042–0.0086 (0.0034–0.0076) |
| longest run without a gain before the best | 5–6 (5–11) | 6–17 (5–18) | 5–11 (5–6) | 6–17 (6–18) |
| best validation loss, mean of the five, 1e-7 minus 1e-5 | +0.018 | +0.005 | −0.001 | +0.005 |
| sd of the best validation loss across §71's five | 0.005 | 0.020 | 0.005 | 0.009 |

- **Where §71's floor bound (a14, a20), the networks went on below it.**
  - Every member's best came below 1e-5, at rates of 1e-7 to 2e-6. Eight of the ten reached 1e-7.
  - They trained 38–104 passes below 1e-5, and their best validation loss fell another 0.003–0.009 there.
- **§71's networks gained as much by staying at 1e-5:** their best fell 0.001–0.008 after they reached the floor. Halving further moved where the gains came, not how large they were.
- **Training did not take longer:** 59.5 member-hours against 65.1 for §71's same four arms (w07's at patience 60).
  - The members that trained longest at 1e-5 stopped sooner at 1e-7: a20 s0 ran 302 epochs at 1e-5 and 180 at 1e-7; a14 s2 ran 269 and 211.
  - A reading, not tested: at rates near 1e-7 the steps are too small to find a gain within 20 passes, so the stop comes sooner.
- **w07 and w10 hardly went below 1e-5,** as expected where §71's floor never bound.
  - w07 spent 0–5 passes there. It is in effect a second run of §71's recipe, and its five best validation losses came out 0.006–0.039 above v2_fresh_rop's.
  - w10 spent 10–40 passes there. Two members' best came below 1e-5, by at most 0.0008.
- **Networks with the same seed are not one trajectory.**
  - The two floors share the validation set: the grouped split and the validation rows' noise draw are fixed, the same for every member.
  - The validation losses of each seed's pair differ from the first epoch (GPU nondeterminism). So the 1e-7 and 1e-5 networks are independent replicates, not one network trained further.
  - The spread of the best validation loss across §71's five members (sd 0.005–0.020) is as large as what training below 1e-5 added, or larger.
- **The stop still came close:** a14 and a20 went up to 17 passes without a gain before their best, against a patience of 20.

### 72.5 The floor of 1e-7 against 1e-5: it does not help

Held-out log q, paired on identical windows (2,048):

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| floor 1e-7 | 3.815 | 5.671 | 4.596 | 6.547 |
| floor 1e-5 (§71) | 3.828 | 5.695 | 4.598 | 6.562 |
| difference [95%] | −0.013 [−0.038, +0.012] | −0.024 [−0.053, +0.004] | −0.001 [−0.031, +0.033] | −0.015 [−0.042, +0.014] |
| four-test interval | [−0.045, +0.018] | [−0.060, +0.012] | [−0.038, +0.044] | [−0.052, +0.020] |
| members (Welch p) | −0.026 (0.054) | +0.006 (0.80) | −0.012 (0.48) | −0.032 (0.10) |
| information, 1e-7 ÷ 1e-5: β, δ, ρ, R_γ | 1.005, 0.993, 1.009, 1.002 | 1.002, 0.998, 0.995, 1.001 | 0.995, 0.999, 0.991, 0.997 | 0.991, 0.998, 0.994, 1.005 |
| pairs ordered at p ≥ 0.9, 1e-7 ÷ 1e-5 | 1.00, 1.00, 1.00, 0.99 | 1.00, 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00, 1.00 |
| population se at θ₀, 1e-7 ÷ 1e-5 | 1.00, 1.00, 0.99, 1.00 | 1.00, 1.00, 1.01, 1.00 | 0.99, 0.99, 0.98, 0.99 | 0.99, 0.99, 0.99, 1.00 |

- **By the rule set before the run, the lower floor helps in no arm.**
  - Every 95% interval and every four-test interval includes 0.
  - All four differences are at or below 0 (−0.024 to −0.001).
  - The member check agrees (every p ≥ 0.054).
- **The expectation was gains in a14 and a20,** where §71's floor bound. They came out at −0.024 [−0.053, +0.004] and −0.015 [−0.042, +0.014].
- **Nothing downstream moves:**
  - information is 0.991–1.009 of 1e-5's;
  - pairs ordered, 0.993–1.003;
  - the population se, 0.977–1.006.
  - One of the 16 se ratios has its 90% interval off 1: w10's ρ, 0.977 [0.96, 0.99]. About 1.6 such ratios are expected by chance.
- **What the test can resolve.**
  - At w07 training at 1e-7 is §71's recipe run again, and it gives −0.013 [−0.038, +0.012]. So rerunning one recipe moves held-out log q by up to about 0.03.
  - Training below 1e-5 lowered the validation loss by no more than §71's networks gained at 1e-5 (72.4). No difference was expected from that, and none was found.

### 72.6 Annual against biennial in about the same years

| | a14 ÷ w07, floor 1e-7 | a14 ÷ w07, 1e-5 (§71) | a20 ÷ w10, floor 1e-7 | a20 ÷ w10, 1e-5 (§71) |
|---|---|---|---|---|
| years read | 15 against 14 | | 21 against 20 | |
| information: β, δ, ρ, R_γ | 1.98, 1.69, 1.77, 1.41 | 1.99, 1.68, 1.79, 1.41 | 1.94, 1.69, 1.96, 1.31 | 1.95, 1.69, 1.96, 1.30 |
| pairs ordered at p ≥ 0.9 | 1.50, 1.38, 1.44, 1.29 | 1.51, 1.38, 1.44, 1.29 | 1.45, 1.37, 1.41, 1.25 | 1.46, 1.37, 1.42, 1.25 |
| population se, β [90%] | 0.66 [0.58, 0.75] | 0.66 [0.58, 0.74] | 0.60 [0.54, 0.66] | 0.60 [0.54, 0.66] |
| δ | 0.85 [0.76, 0.96] | 0.86 [0.76, 0.96] | 0.85 [0.76, 0.95] | 0.85 [0.75, 0.95] |
| ρ | 0.51 [0.46, 0.56] | 0.50 [0.45, 0.55] | 0.60 [0.56, 0.65] | 0.60 [0.55, 0.64] |
| R_γ | 0.58 [0.54, 0.61] | 0.58 [0.54, 0.61] | 0.63 [0.59, 0.66] | 0.62 [0.59, 0.66] |

- **Under the lower floor, annual waves in about the same years still carry about twice the information on β:**
  - 1.98 times biennial's for a14 ÷ w07, and 1.94 for a20 ÷ w10 (§71 at 1e-5: 1.99 and 1.95);
  - δ 1.69, ρ 1.77–1.96, R_γ 1.31–1.41;
  - 45–50% more pairs ordered on β.
- **For the population at θ₀,** annual's se is 0.60–0.66 of biennial's for β, 0.85 for δ, 0.51–0.60 for ρ and 0.58–0.63 for R_γ. Every 90% interval lies below 1.
- **The floor moves no ratio by more than 0.02.** A wave in between (annual, the same years) adds 0.94–0.98 of an average biennial wave to β (§71: 0.95–0.99).
- **This is an upper bound,** as in §65 and §71:
  - the noise is fresh every wave; without noise, a14 ÷ w07 is 1.53 for β (§66.5);
  - an annual window reads one year more.

### 72.7 The population and one household (figures 168, 167)

- **The population (figure 168).**
  - For 409 households sharing θ₀, the 68/95% regions under the two floors cannot be told apart.
  - β's se at 1e-7 is 0.0157 (w07), 0.0104 (a14), 0.0110 (w10) and 0.0066 (a20), against 0.0157, 0.0104, 0.0111 and 0.0067 at 1e-5.
  - PSID couples' regions are v2_fresh_rop's, as in figure 160. Couples were not refit under the new w07, since it is no better.
- **One household (figure 167):** figure 105's held-out household under the four arms at 1e-7, a row per same-years pair.
  - The annual windows narrow ρ a little: posterior sd 0.95 against w07's 1.05, and 0.97 against w10's 1.03. β's is 0.20 under all four.
  - The truth lies inside every arm's 95% interval: marginal ranks 0.33–0.98, with δ's near the top (0.96–0.98).
  - That is one household. Over 20,992 SBC households coverage holds (72.3).

### 72.8 What it means

- **The floor of 1e-5 is not what limits the networks.**
  - §71 found it binding: networks had their best at the floor and were still gaining there.
  - At 1e-7 the networks train on below it. But held-out log q, the information per household, the pairs ordered and the population se are unchanged in all four arms.
  - The gains at the floor were small (at most 0.009 in validation loss), and §71's networks got as much at 1e-5.
- **The default recipe keeps its floor of 1e-5.** 1e-7 costs no more time but buys nothing. Changing the default is the user's call, and nothing here argues for it.
- **§71's results stand.** In particular, in about the same years annual waves carry about twice biennial's information on one household's β (1.94–1.98 at 1e-7, 1.95–1.99 at 1e-5, an upper bound), and the population se falls to 0.5–0.86 of biennial's.
- **New: what a rerun moves.** The same recipe trained again (w07) moves held-out log q by up to about 0.03. That is the resolution of a paired test between two ensembles of five.
- **Caveats:**
  - the noise is fresh every wave, so the annual gain is an upper bound;
  - θ₀ is v2_b010's estimate;
  - GPU training is not bit-reproducible, so each floor's networks are replicates, not one network trained further;
  - four tests;
  - w07's counterpart was trained with patience 60, but a stop at 20 keeps its weights in all five members (71.4);
  - only patience 20 was tried. A longer patience at a low floor was not tested; the longest run without a gain before a best was 17 passes. §73 tests it: a stop after 60 buys nothing.
- **§1 and CONCLUSION_DIRECTION:** no claim changes. v2_fresh_rop stays §1's reference.

**Reproduce** (after the chain):

    PYTHONPATH=.:src .venv/bin/python scripts/low_floor.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/low_floor.py figures
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_low_floor.py tests/test_lr_plateau.py

---

## 73. A stop after 60 passes instead of 20, at the low floor, buys nothing: in 16 of 20 members a stop after 20 would have kept the same weights, and the held-out differences (−0.030 to +0.024) are the spread between training runs; annual against biennial in about the same years is unchanged

*73.0–73.1 are the launch record, written before the run (2026-11-21).*

**The user's request (2026-11-21):** "try longer patience with the low floor". The user chose all four of §72's models. The plan was approved as it stands here.

**Why.** §72's floor of 1e-7 added nothing, but its stop came close: a14 and a20 went up to 17 passes without a gain before their best, against a stop after 20 (72.4). A longer patience might find later gains.

### 73.0 Design

- **The arms are §72's:** w07, a14, w10 and a20, seeds 0–4. They are the two same-years pairs, w07/a14 (14 against 15 years read) and w10/a20 (20 against 21).
- **One thing changes: a stop after 60 passes without a gain instead of 20.** Everything else is §72's command on §1's model:
  - floor 1e-7;
  - a new noise draw every epoch;
  - the rate halved at 5 passes without a gain;
  - a cap of 600;
  - v2's noise.

  The command:

      optionA.py train ... --fresh_noise --lr_plateau 5 --lr_factor 0.5 --lr_floor 1e-7 --patience 60 --cap 600

  - 60 is §69's patience; v2_fresh_rop (w07, floor 1e-5) was trained with it. It is three times the longest gap seen (17–18 passes).
  - During a stall of 60 passes the rate is halved about ten times, so most of the extra passes run near 1e-7.
- **Counterparts:**
  - **§72's networks** (patience 20, floor 1e-7): they differ only in patience, and are the test;
  - **§71's default** (patience 20, floor 1e-5; w07 there is v2_fresh_rop, patience 60): reported beside it.

**Measures, set now:**
- **Calibration (the gate).** Held-out and SBC 90% coverage of β, δ and ρ in 0.88–0.92. R_γ is reported.
- **Within each run: what a stop after 20 passes would have kept.**
  - The plateau's cuts depend only on the validation losses before them. So up to a stop after 20, a patience-60 trajectory is the patience-20 run (up to the GPU's nondeterminism).
  - Per member, from sbi's record:
    - whether the best came after a run of 20 or more passes without a gain;
    - how much lower the final best is than the best when a stop after 20 would have fired;
    - the same for a stop after 40.
  - This measure is not affected by the spread between replicates, which in §72 moved held-out log q by up to about 0.03.
- **Does the longer patience help? Four tests.** Per arm, held-out log q at patience 60 minus §72's at 20, paired on identical windows:
  - a 95% interval over resampled households; "helps" means the interval is above 0;
  - the four-test Bonferroni interval and the member-level Welch check, beside it;
  - beside that, patience 60 against §71's default (95% interval), and information, pairs ordered and the population se at θ₀ as ratios.
  - Expectation, not a rule: little gain, since training below 1e-5 lowered the validation loss by only 0.003–0.009 in §72.
- **Annual against biennial, in about the same years only:** a14 ÷ w07 and a20 ÷ w10 at patience 60, beside §72's and §71's. Measures: information, pairs ordered, and the population se with 90% intervals.
- **Training:** epochs, passes at the best, minutes, the rate at the best, passes at the floor, members at the cap, `schedule_check`, and the CSVs against sbi's record.
- **Figures** (68/95% contours on every estimate):
  - 170: the paired log q gain and information ratios, against patience 20 and the default;
  - 171: training curves, with where stops after 20 and 40 would have fired;
  - 172: precision against years read under the three settings, and the same-years ratios;
  - 173–176: SBC;
  - 177: figure 105's household, a row per same-years pair;
  - 178: the population's 68/95% regions under the three settings.

**Caveats the results will carry:**
- the noise is fresh every wave, so the annual gain is an upper bound;
- θ₀ is v2_b010's estimate;
- GPU training is not bit-reproducible, so networks of the two settings are replicates, and the within-run measure is the sharper one;
- four tests.

**Code.**
- **`scripts/run_low_floor_p60.sh` (new):** the chain. The cross-noise stage scores the three settings in one run per arm.
- **`scripts/low_floor_p60.py` (new):** measures and figures. It reuses `low_floor`'s, `lr_plateau`'s, `waves_default`'s, `waves_experiment`'s, `noise_copies`'s, `fresh_noise`'s and `noise_free_waves`'s helpers. New:
  - `stops`, the shorter stops read off a trajectory;
  - per-member checks of each setting's floor and stop;
  - a comparison of the paired rows with §72's own.
- **`tests/test_low_floor_p60.py` (new):**
  - the command is §72's with only the stop changed;
  - the arms are §72's;
  - the stop is read from the config;
  - the three settings' paired rows are one set of windows;
  - the gate;
  - `stops` on a trajectory whose best comes after a gap of 25 passes.
- No shared code changed. §71's and §72's scripts are untouched.

### 73.1 Gates before launch

All pass.

1. **Tests.** The whole suite passes with the GPU hidden: 738 passed, 37 skipped. That includes `tests/test_low_floor_p60.py`'s 6 tests.
2. **§72's measures come back unchanged.** `low_floor.py measures`, rerun with the new code in place, writes a byte-identical `low_floor.json`.
3. **The smoke chain** ran every stage to DONE in 59 minutes, with no fix to the chain.
   - Setup (`SMOKE=<dir>`): one member per arm and setting, 3 epochs on one shard, few draws. The patience-20 and default arms were trained afresh the same way.
   - Each patience-60 member's config differs from its patience-20 stand-in's only in `stop_after_epochs` (60 against the default 20). They also differ in `fresh_noise_restored_best_at_cap`, a member's outcome at the 3-epoch cap rather than a setting (`optionA.MEMBER_KEYS`).
   - Nothing was written under `outputs/`, `figures/` or `training_metrics/`.
   - Every table and figures 170–178 filled.
   - After the smoke, two display fixes: figure 170's second title was too long, and figure 178's title overlapped its top row.
4. **No real-data gate.** The training path is §72's with only the stop changed, and the configs above confirm that.

**Cost.** §72's timings, at 75–80 s an epoch two at a time; each member runs at least 40 epochs more than at patience 20:
- w07: about 2.9 h a member (v2_fresh_rop at patience 60 took 2.7 h);
- w10: about 3.5 h;
- a14: about 6.3 h;
- a20: about 6.5 h.
- Training: about 96 member-hours, so about 48 h wall-clock (40–80 h). A member at the cap of 600 epochs would take about 12.5 h.
- The first pair (w07, a14) is done after about 23 h.
- Evaluation: about 40 minutes.
- Disk: about 0.15 GB of 5.3 GB free.

**The chain** (`scripts/run_low_floor_p60.sh`):
1. training, 20 members, two at a time, in pair order (w07, a14, w10, a20);
2. per arm, the held-out check and SBC (figures 173–176);
3. per arm, one cross-noise scoring with per-household log q for the three settings;
4. the population for the four arms (§64's simulations; §72's and §71's scorings are reused);
5. `low_floor_p60.py` measures, then figures 170, 171, 172, 177 and 178.

**If the results look odd,** I report them; nothing more runs without the user.

**Reproduce.**

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_low_floor_p60.py tests/test_low_floor.py
    SMOKE=<dir> ./scripts/run_low_floor_p60.sh
    nohup setsid ./scripts/run_low_floor_p60.sh >> logs/low_floor_p60.log 2>&1 < /dev/null &

### 73.2 The run

- **The chain ran to DONE with no fix and no restart.**
  - Training ran from 2026-11-21 02:01 to 2026-11-22 20:23: 42.4 h, within the 40–80 h planned (about 48), and 81.1 member-hours against about 96.
  - The held-out checks, SBC, the paired scorings, the population, the measures and the figures then took 33 minutes.
  - The logs hold no errors.
- **The checks after the run pass:**
  - each of the 20 members' configs differs from its §72 counterpart's only in `stop_after_epochs` (60 against the default 20);
  - all 20 follow the plateau rule epoch for epoch (`schedule_check`), and every CSV is sbi's record;
  - no member reached the cap of 600;
  - the patience-20 and default rows of the paired scorings equal §72's own (largest difference 0), and those columns below reproduce §72's and §71's numbers;
  - `low_floor_p60.py measures`, rerun after the chain, rewrites a byte-identical `low_floor_p60.json`.

### 73.3 Calibration (the gate): all four arms pass

90% coverage at patience 60, floor 1e-7, held-out / SBC (20,992 SBC households per arm):

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| β | 0.903 / 0.899 | 0.900 / 0.900 | 0.911 / 0.901 | 0.911 / 0.904 |
| δ | 0.895 / 0.891 | 0.907 / 0.894 | 0.909 / 0.895 | 0.913 / 0.902 |
| ρ | 0.906 / 0.899 | 0.913 / 0.900 | 0.912 / 0.897 | 0.908 / 0.900 |
| R_γ (reported, not gated) | 0.900 / 0.882 | 0.887 / 0.886 | 0.894 / 0.882 | 0.901 / 0.888 |
| SBC rank test, KS p: β, δ, ρ | 0.90, 0.79, 0.61 | 0.93, 0.51, 0.99 | 0.59, 0.77, 0.69 | 0.49, 0.93, 0.91 |
| KS p, R_γ | 0.006 | 0.60 | 0.15 | 0.18 |

- **β, δ and ρ:** coverage is 0.891–0.913 in every arm, and the rank test passes everywhere (p ≥ 0.49).
- **R_γ:** its SBC coverage is 0.882–0.888. Its rank test fails in w07 (p 0.006; §72's 0.011, v2_fresh_rop's 0.004). It is reported, not gated.
- **Against §72's networks at patience 20** (72.3), every coverage of β, δ and ρ is within 0.009.

### 73.4 Training: the longer stop changed what 4 of 20 members kept, by at most 0.0003 in validation loss

Patience 60, with §72's patience-20 networks in brackets (both floor 1e-7):

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| epochs | 130–148 (89–98) | 187–213 (147–211) | 146–165 (106–127) | 230–304 (163–194) |
| passes at the best | 70–88 (69–78) | 127–153 (127–191) | 86–105 (86–107) | 170–244 (143–174) |
| minutes per member (mean) | 170 (115) | 261 (228) | 194 (145) | 348 (226) |
| rate at the best | 7.8e-6–6.3e-5 (6.3e-5–1.3e-4) | 4.9e-7–1.6e-5 (1e-7–2e-6) | 9.8e-7–3.1e-5 (9.8e-7–3.1e-5) | 1e-7–4.9e-7 (2.4e-7–9.8e-7) |
| members that reached 1e-7 | 5/5 (0/5) | 5/5 (4/5) | 5/5 (0/5) | 5/5 (4/5) |
| passes at 1e-7 | 10–25 | 20–45 | 15–40 | 45–132 |
| longest run without a gain before the best | 5–11 (5–6) | 6–12 (6–17) | 8–23 (5–11) | 6–47 (6–17) |
| **members whose best came after a run of 20 or more passes without a gain** | **0/5** | **0/5** | **1/5** | **3/5** |
| fall in the best validation loss after a stop at 20 would have fired | 0 | 0 | 0.0003 in that one | 0.00002–0.00013 in those three |
| the same after a stop at 40 | 0 | 0 | 0 | 0.00002 in one (a run of 47) |
| best validation loss, mean of the five, patience 60 minus 20 | −0.013 | −0.012 | −0.004 | +0.008 |
| sd of the best validation loss across five members, patience 60 (20) | 0.012 (0.008) | 0.016 (0.027) | 0.018 (0.020) | 0.015 (0.032) |

- **In 16 of the 20 members a stop after 20 passes would have kept the same weights.**
  - All five w07 and a14 members, four of w10's and two of a20's had their best before any run of 20 passes without a gain. Their extra 60 passes found nothing.
- **In the other four the later best was lower by 0.00002–0.0003:**
  - w10 s2, after a run of 23 passes: 0.0003;
  - a20 s2, s3 and s4: 0.00004, 0.00002 and 0.00013.
  - Only a20 s3's best came after a run longer than 40 passes (47), and it was lower by 0.00002.
- **That is one to two orders of magnitude below the spread between members:** the sd of the best validation loss across five members is 0.008–0.032.
- **The cost:** 81.1 member-hours against §72's 59.5 (+36%).
  - Every member ran 60 passes past its best, mostly at 1e-7: all 20 reached the floor.
- **The two settings' networks are replicates, as in §72.**
  - They share the validation set, but their losses differ from the first epoch (figure 171).
  - The mean best validation losses differ by −0.013 to +0.008 between the settings. Each difference is within one sd of the member spread, and none of it comes from the extra passes.
- **§69 found the same at floor 1e-5:** a stop after 20 would have kept the same weights in every member (69.4).

### 73.5 Patience 60 against 20: by the rule w07 gains and a20 loses, but neither difference comes from the patience

Held-out log q, paired on identical windows (2,048):

| | w07 | a14 | w10 | a20 |
|---|---|---|---|---|
| patience 60, floor 1e-7 | 3.839 | 5.694 | 4.611 | 6.517 |
| patience 20, floor 1e-7 (§72) | 3.815 | 5.671 | 4.596 | 6.547 |
| patience 20, floor 1e-5 (§71) | 3.828 | 5.695 | 4.598 | 6.562 |
| **patience 60 − 20 [95%]** | **+0.024 [+0.002, +0.043]** | +0.023 [−0.012, +0.054] | +0.015 [−0.011, +0.039] | **−0.030 [−0.059, −0.003]** |
| four-test interval | [−0.001, +0.051] | [−0.020, +0.062] | [−0.019, +0.047] | [−0.068, +0.006] |
| members (Welch p) | +0.031 (0.082) | +0.008 (0.73) | +0.019 (0.34) | −0.017 (0.37) |
| members where a stop at 20 keeps the same weights (73.4) | 5/5 | 5/5 | 4/5 | 2/5 |
| information, 60 ÷ 20: β, δ, ρ, R_γ | 1.009, 1.009, 1.010, 0.999 | 1.014, 1.012, 1.008, 1.007 | 1.005, 0.996, 1.006, 1.005 | 0.993, 1.001, 0.993, 0.993 |
| pairs ordered at p ≥ 0.9, 60 ÷ 20 | 1.01, 1.01, 1.01, 1.00 | 1.01, 1.00, 1.01, 1.01 | 1.00, 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00, 1.00 |
| population se at θ₀, 60 ÷ 20 | 1.01, 1.01, 1.02, 1.00 | 0.99, 0.99, 1.00, 0.99 | 1.02, 1.01, 1.01, 0.99 | 1.00, 1.01, 0.97, 0.99 |
| patience 60 − §71's default [95%] | +0.011 [−0.011, +0.032] | −0.001 [−0.029, +0.028] | +0.014 [−0.012, +0.042] | −0.046 [−0.075, −0.017] |
| members (Welch p) | +0.005 (0.72) | +0.014 (0.38) | +0.006 (0.60) | −0.050 (0.023) |

- **By the rule set before the run, the longer patience helps in w07:** +0.024 [+0.002, +0.043], an interval above 0.
  - a20 goes the other way: −0.030 [−0.059, −0.003], an interval below 0.
  - a14 (+0.023) and w10 (+0.015) include 0.
  - All four four-test intervals include 0, and the member check finds nothing (p 0.08–0.73).
- **The within-run measure shows that neither difference comes from the patience.**
  - In all five w07 members a stop after 20 would have kept the same weights (73.4). So w07's patience-60 networks are what patience 20 would have kept in the same runs, and +0.024 is the difference between two runs of one recipe. The same holds for a14's +0.023.
  - In a20 the patience changed what three members kept, by at most 0.00013 in validation loss. That cannot move held-out log q by 0.03, so −0.030 is also a difference between runs.
- **What this shows about the test.**
  - The paired interval resamples households with the networks held fixed. It leaves out the spread between training runs.
  - Here two runs of one recipe (w07) gave an interval above 0.
  - Between ensembles of five, rerunning alone has now moved held-out log q by −0.013 (w07, 72.5), +0.024 (w07) and +0.023 (a14). The member-level check includes that spread.
- **Nothing downstream moves:**
  - information is 0.993–1.014 of patience 20's;
  - pairs ordered, 1.00–1.01;
  - the population se, 0.97–1.02. Two of the 16 se ratios have their 90% interval off 1: a20's ρ, 0.968 [0.954, 0.982], and R_γ, 0.988 [0.977, 0.998]. About 1.6 are expected by chance.
- **Against §71's default** (beside the test, not one of the four):
  - w07, a14 and w10 are within ±0.014, and every interval includes 0.
  - a20 is below the default: −0.046 [−0.075, −0.017], members −0.050 (p 0.023). It is the only difference here beyond 0.03.
  - §72's a20 at patience 20 was below it too: −0.015 [−0.042, +0.014], members −0.032 (p 0.10).
  - So both floor-1e-7 ensembles of a20 sit below the default. A reading, not tested: either the low floor costs a20 a little, or these are two draws from the spread between runs. Either way nothing here favours 1e-7.
  - Their information is 0.98–1.00 of the default's, and their population se 0.96–1.00.

### 73.6 Annual against biennial in about the same years

| | patience 60, floor 1e-7 | patience 20, floor 1e-7 (§72) | patience 20, floor 1e-5 (§71) |
|---|---|---|---|
| **a14 ÷ w07** (15 against 14 years read) | | | |
| information: β, δ, ρ, R_γ | 1.99, 1.69, 1.76, 1.42 | 1.98, 1.69, 1.77, 1.41 | 1.99, 1.68, 1.79, 1.41 |
| pairs ordered at p ≥ 0.9 | 1.51, 1.38, 1.44, 1.30 | 1.50, 1.38, 1.44, 1.29 | 1.51, 1.38, 1.44, 1.29 |
| population se, β [90%] | 0.64 [0.56, 0.73] | 0.66 [0.58, 0.75] | 0.66 [0.58, 0.74] |
| δ | 0.83 [0.74, 0.93] | 0.85 [0.76, 0.96] | 0.86 [0.76, 0.96] |
| ρ | 0.50 [0.45, 0.55] | 0.51 [0.46, 0.56] | 0.50 [0.45, 0.55] |
| R_γ | 0.57 [0.53, 0.61] | 0.58 [0.54, 0.61] | 0.58 [0.54, 0.61] |
| **a20 ÷ w10** (21 against 20 years read) | | | |
| information: β, δ, ρ, R_γ | 1.92, 1.69, 1.94, 1.30 | 1.94, 1.69, 1.96, 1.31 | 1.95, 1.69, 1.96, 1.30 |
| pairs ordered at p ≥ 0.9 | 1.45, 1.37, 1.42, 1.25 | 1.45, 1.37, 1.41, 1.25 | 1.46, 1.37, 1.42, 1.25 |
| population se, β [90%] | 0.59 [0.53, 0.65] | 0.60 [0.54, 0.66] | 0.60 [0.54, 0.66] |
| δ | 0.85 [0.75, 0.95] | 0.85 [0.76, 0.95] | 0.85 [0.75, 0.95] |
| ρ | 0.58 [0.54, 0.62] | 0.60 [0.56, 0.65] | 0.60 [0.55, 0.64] |
| R_γ | 0.62 [0.59, 0.65] | 0.63 [0.59, 0.66] | 0.62 [0.59, 0.66] |

- **Under the longer patience, annual waves in about the same years still carry about twice the information on β:** 1.99 times biennial's for a14 ÷ w07 and 1.92 for a20 ÷ w10.
- **No ratio moves by more than 0.03** across the three settings (figure 172).
- **For the population at θ₀,** annual's se is 0.59–0.64 of biennial's for β, 0.83–0.85 for δ, 0.50–0.58 for ρ and 0.57–0.62 for R_γ. Every 90% interval lies below 1.
- **This is an upper bound,** as in §65, §71 and §72:
  - the noise is fresh every wave; without noise, a14 ÷ w07 is 1.53 for β (§66.5);
  - an annual window reads one year more.

### 73.7 The population and one household (figures 178, 177)

- **The population (figure 178).**
  - For 409 households sharing θ₀, the 68/95% regions under the three settings cannot be told apart.
  - β's se at patience 60 is 0.0159 (w07), 0.0102 (a14), 0.0112 (w10) and 0.0066 (a20), against §72's 0.0157, 0.0104, 0.0110 and 0.0066.
  - PSID couples' regions are v2_fresh_rop's, as in figures 160 and 168. Couples were not refit, since the new networks are no better.
- **One household (figure 177):** figure 105's held-out household under the four arms at patience 60, a row per same-years pair.
  - The annual windows narrow ρ a little: posterior sd 0.92 against w07's 1.08, and 0.95 against w10's 1.01. β's is 0.19–0.21 under all four.
  - The truth lies inside every arm's 95% interval: marginal ranks 0.33–0.98, with δ's near the top (0.96–0.98), as in §72.7.
  - That is one household. Over 20,992 SBC households coverage holds (73.3).

### 73.8 What it means

- **The stop after 20 passes is not what limits the networks.**
  - With a stop after 60, 16 of the 20 members kept the same weights, and the other four gained at most 0.0003 in validation loss.
  - Held-out log q, the information per household, the pairs ordered and the population se do not move beyond the spread between runs.
  - §69 found the same at floor 1e-5 (69.4).
- **With §72, both knobs are settled for these four windows:** neither a lower floor nor a longer patience helps.
  - The default recipe stays as it is (floor 1e-5, patience 20). Patience 60 costs 36% more training time and buys nothing. Changing the default is the user's call, and nothing here argues for it.
- **§71's results stand.** In particular, in about the same years annual waves carry about twice biennial's information on one household's β (1.92–1.99 under the three settings, an upper bound), and the population se falls to 0.50–0.86 of biennial's.
- **New: the paired household interval alone can call a rerun a gain.**
  - Two runs of one recipe gave +0.024 [+0.002, +0.043] in w07.
  - So between ensembles of five, differences under about 0.03 are not resolved by that interval alone. The member check, which includes the spread between runs, is needed beside it.
  - Earlier calls of that size: §68.5's +0.027 (members p 0.03) and §69.5's +0.026 to +0.051 (members p 0.002–0.11). Most have member support. v2_k8_rop's +0.039 has the weakest (p 0.11), and no current claim rests on it.
  - §71's recipe gain (+0.18 to +0.40) is far beyond this resolution.
  - **Decided by the user (2026-12-05):** "yes, require the member check from now on." From here on, a gain between ensembles counts only when the member check agrees with the paired interval.
  - Applied to the earlier calls:
    - §69.5's v2_k8_rop (+0.039, members p 0.11) no longer counts as a gain, so the schedule helps two arms of four there: v2_fresh_rop (+0.051, p 0.009) and file_k8_rop (+0.031, p 0.03).
    - v2_fresh_rop's gains over v2_fresh and v2_k8_rop pass (p 0.009 and 0.002), so it still beats every earlier 7-wave v2-noise ensemble.
    - On w07 it ties the two later runs of nearly its recipe: §72's (−0.013, members p 0.054) and §73's (+0.011, p 0.72).
    - §68.5's +0.027 (p 0.03) and §71.5's recipe gains (p < 0.001) pass.
- **Caveats:**
  - the noise is fresh every wave, so the annual gain is an upper bound;
  - θ₀ is v2_b010's estimate;
  - GPU training is not bit-reproducible, so each setting's networks are replicates. The within-run measure (73.4) is what the conclusion rests on;
  - four tests.
- **§1 and CONCLUSION_DIRECTION:** no claim changes. v2_fresh_rop stays §1's reference.

**Reproduce** (after the chain):

    PYTHONPATH=.:src .venv/bin/python scripts/low_floor_p60.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/low_floor_p60.py figures
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_low_floor_p60.py tests/test_low_floor.py

---

## 74. Counting the spread between training runs, our population se is still 1.4–1.7 times smaller than Laibson et al.'s sampling-only se (1.9–2.2 from households alone); three runs of the recipe give β 0.403–0.446

*74.0–74.1 are the launch record, written before the run (2026-12-05).*

**The user's decisions (2026-12-05):** "yes, require the member check from now on" (73.8). On my proposal to fit PSID couples' population θ under the two near-reruns of v2_fresh_rop's recipe and restate the comparison with Laibson et al.: "yes, set it up and show me the plan". The plan was approved as it stands here.

**Why.** "Our se is 1.9–2.2 times smaller than their sampling-only se" (§1, 70.5) uses v2_fresh_rop's bootstrap se (β 0.027, δ 0.0009, ρ 0.093).
- That bootstrap resamples households with the networks held fixed. This is the gap the member check closes for held-out log q (73.5).
- Five 7-wave v2-noise ensembles give β 0.384–0.453 (sd 0.027), about one se. They are different recipes, so they do not measure the current recipe's own spread.

### 74.0 Design

No training. Three ensembles share the window, data, noise model, box and seeds (0–4):

| arm | members | config differences from v2_fresh_rop |
|---|---|---|
| v2_fresh_rop (§1's reference) | `outputs/lr_plateau/v2_fresh_rop/w07` | none |
| low_floor_w07 (§72) | `outputs/low_floor/w07` | `lr_plateau.min_lr` (1e-7), `stop_after_epochs` (20) |
| low_floor_p60_w07 (§73) | `outputs/low_floor_p60/w07` | `lr_plateau.min_lr` (1e-7) |

They kept nearly the default recipe's weights:
- a stop after 20 keeps the same weights as one after 60 (71.4, 73.4);
- the bests came at rates of 6.3e-5 to 1.3e-4 (§72's w07) and 7.8e-6 to 6.3e-5 (§73's). Only §73's s0 trained below 1e-5 before its best.

**A. Ensemble level (the main measure).**
- Each rerun gets exactly v2_fresh_rop's procedure: PSID couples scored (`optionA.py psid`), then `laibson_comparison.py --refresh 4` with a bootstrap of 1,000.
- The fit lists §69's 13 arms first, in its order, then the two reruns. The bootstrap draws from one stream in list order (68.8), so every earlier arm reproduces from the cache.
- **sd_A:** the sd of the three representative θ (2 df).

**B. Member level (the member check applied to the population θ).**
- The statistic is a mean of posterior means, so it is linear in them. Each of the 15 members:
  - scores PSID couples alone (its target);
  - scores the households simulated at its ensemble's last simulated point and that point's 8-point stencil. These are cached simulations, found by their θ; nothing new is simulated;
  - takes one Newton step from there, as the ensemble's own last step does.
- **sd_B:** the within-ensemble sd of the members' θ, pooled over the three ensembles (12 df), divided by √5.
  - Members within an ensemble have different seeds, so sd_B is how far an ensemble of five moves from seed to seed.
  - sd_A, with seeds equal across ensembles, may understate it.
- **B's check:**
  - the mean of each ensemble's member statistics at the last point is within 0.25 PSID se of the ensemble's;
  - the mean of its members' θ is within 0.5 bootstrap se of its representative θ (β, δ, ρ).
  - If either fails, B is reported and not used.

**The rule for the docs, set now:**
- sd_net = max(sd_A, sd_B) per parameter, with sd_B only if its check passes.
- se_total = √(se_boot(v2_fresh_rop)² + sd_net²).
- The comparison with Laibson et al. is restated with se_total: their sampling-only and reported se ÷ se_total, z, and the 90% interval. The bootstrap-only ratios stay beside them, labelled as households' sampling alone.
- **Claim 3 holds** if se_total is below their sampling-only se for β, δ and ρ. Any parameter where it is not gets stated.
- **The estimate stays v2_fresh_rop's** (the user's decision). The three ensembles' mean is reported beside it.
- **The five recipes' sd** (β 0.027) is reported beside, not used.

**Beside, not a rule:**
- couples under the three ensembles: median posterior means and sd, the correlation of couples' posterior means, and the median absolute difference over each couple's posterior sd;
- R_γ (a nuisance);
- each rerun's misfit and convergence.

**Caveats the results will carry:**
- neither measure covers a new draw of the training simulations;
- members' θ are linearised steps;
- sd_A has 2 df;
- the noise model moves β by 0.24–0.30, far more than any network spread.

**Code.**
- **`scripts/run_network_spread.sh` (new):** the chain.
- **`scripts/network_spread.py` (new):** `check`, `members`, `measures`, `figures`. It reuses `laibson_comparison`'s `Arm`, `stat`, `jacobian`, `newton`, `to_u`/`from_u` and constants, `household_resolution.psid`, and `sbc_optionA2`'s `Members` and `posterior`.
- **`tests/test_network_spread.py` (new, 7 tests):**
  - members' θ are exact for linear statistics and average to the ensemble's;
  - stencils are found by θ, and a missing one stops the run;
  - the last accepted step's statistic;
  - the rule;
  - B's check;
  - reruns may differ only in the floor and stop;
  - the fit lists §69's arms first, in its order.
- No shared code changed.

### 74.1 Gates before launch

All pass.

1. **Tests.** The whole suite passes with the GPU hidden: 747 passed, 37 skipped, including the 7 new tests.
2. **§69's population fit reruns from the cache to an identical JSON.**
   - Setup: its 13 arms, `--refresh 4`, the cache linked read-only.
   - Nothing was rescored or simulated.
   - On the real cache, the stencil lookup also reproduces each fit's Jacobian and last-point statistic. The Newton step from there, given the ensemble's own target, reproduces its representative θ exactly (v2_fresh_rop, v2_k8_rop, w07 and file_fresh_rop).
3. **The smoke chain** ran every stage to DONE in 21 minutes, with no fix to the chain.
   - Setup (`SMOKE=<dir>`): the cache linked read-only, the fixed Jacobian, 500 PSID draws, two members per ensemble at 200 draws.
   - Nothing was written under `outputs/`, `figures/` or `training_metrics/`.
   - B's check failed there, as expected with two members of five at 200 draws; the rule then took sd_A alone.
   - One display fix after it: figure 185's bar legend covered the bars.
4. **The configs:** low_floor_w07 differs from v2_fresh_rop only in `lr_plateau.min_lr` and `stop_after_epochs`, and low_floor_p60_w07 only in `lr_plateau.min_lr`.

**Cost.** From §69's timings (21 s to score a point with five members, 36 s to simulate one; v2_fresh_rop's fit took 14 min):
- the population fit for the two reruns: 30–60 min;
- PSID scorings, 2 ensembles and 15 members: 5–15 min;
- member scorings, 135 points: under 50 min.
- Total: about 1.5–2 h of GPU. Disk: about 0.2 GB of 3.4 GB free.

**The chain** (`scripts/run_network_spread.sh`):
0. checks;
1. PSID couples under the two reruns;
2. the population fit;
3. PSID couples under each member;
4. the members' θ;
5. measures, then figure 185.

**After it:**
- RESULTS 74.2+ records whatever comes out.
- Then, by the rule, the comparison with Laibson et al. is restated in §1, ADVISOR_SUMMARY, CONCLUSION_DIRECTION and figure 179.
- If the results look odd, I report them; nothing more runs without the user.

**Reproduce.**

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_network_spread.py
    SMOKE=<dir> ./scripts/run_network_spread.sh
    nohup setsid ./scripts/run_network_spread.sh >> logs/network_spread.log 2>&1 < /dev/null &

### 74.2 The run

- **The chain ran to DONE with no fix and no restart,** from 2026-12-05 01:36 to 03:35 (1 h 58 min):
  - PSID couples under the two reruns: 2 min;
  - the population fit: 57 min (30–60 planned);
  - PSID couples under each member: 12 min;
  - member scorings: 47 min, 135 points at 21 s each, as planned.
  - The logs hold no errors.
- **The checks after the run pass:**
  - every one of §69's 13 arms came out of the fit identical to `outputs/lr_plateau/laibson_comparison.json`;
  - both reruns converged inside the box (misfit ≤ 0.10 PSID se), with no bootstrap draw beyond it;
  - B's check passed in all three ensembles (74.4);
  - `network_spread.py measures`, rerun after the chain, rewrites a byte-identical `network_spread.json`.

### 74.3 Three runs of the recipe

PSID couples' representative θ (bootstrap se):

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| v2_fresh_rop (§1's reference) | 0.428 (0.027) | 0.9926 (0.0009) | 1.75 (0.093) | 1.0456 (0.0015) |
| §72's w07 (floor 1e-7, stop after 20) | 0.403 (0.029) | 0.9934 (0.0010) | 1.87 (0.118) | 1.0465 (0.0016) |
| §73's w07 (floor 1e-7, stop after 60) | 0.446 (0.030) | 0.9919 (0.0010) | 1.65 (0.093) | 1.0452 (0.0015) |
| mean of the three | 0.426 | 0.9926 | 1.76 | 1.046 |
| **sd_A** (2 df) | **0.022** | **0.00075** | **0.11** | 0.00065 |

- **The three span β 0.403–0.446,** a range of 0.043, or 1.6 bootstrap se.
  - They move along the β–ρ ridge: the lowest β has the highest ρ (figure 185).
  - The reference sits in the middle, 0.003 from the mean of the three.
- **The reruns' bootstrap se are about the reference's:** 0.029–0.030 against 0.027 in β.

### 74.4 Fifteen networks one at a time

Each member's linearised representative θ, from its ensemble's last simulated point:

| members' β | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| v2_fresh_rop | 0.393 | 0.464 | 0.384 | 0.464 | 0.438 |
| §72's w07 | 0.420 | 0.386 | 0.414 | 0.380 | 0.421 |
| §73's w07 | 0.416 | 0.536 | 0.443 | 0.425 | 0.421 |

| | β | δ | ρ | R_γ |
|---|---|---|---|---|
| member sd, pooled within ensembles (12 df) | 0.038 | 0.0014 | 0.15 | 0.0019 |
| **sd_B** = member sd ÷ √5 | **0.017** | **0.00064** | **0.068** | 0.00083 |

- **B's check passes in all three ensembles:**
  - the members' mean statistic at the last point lies within 0.11 PSID se of the ensemble's (limit 0.25);
  - their mean θ lies within 0.15 bootstrap se of the ensemble's representative θ (limit 0.5).
- **One network alone moves the population β with an sd of 0.038,** more than the bootstrap se. One member, §73's s1, reads β 0.536.
- **sd_A came out a little above sd_B** for β, δ and ρ (0.022 against 0.017).
  - With 2 df, sd_A's 90% interval runs from about 0.6 to 4.4 times its value, so the two agree.
  - Equal seeds did not make the reruns agree more closely.

### 74.5 The rule's result: our se rises by 1.3–1.5 times, and still beats their sampling-only se for β, δ and ρ

| | β | δ | ρ |
|---|---|---|---|
| bootstrap se (households) | 0.027 | 0.0009 | 0.093 |
| sd_net (by the rule, from sd_A in all three) | 0.022 | 0.00075 | 0.11 |
| **se_total** | **0.035** | **0.0012** | **0.144** |
| se_total ÷ bootstrap se | 1.29 | 1.28 | 1.55 |
| 90% interval, v2_fresh_rop's estimate ± 1.645 se_total | 0.371–0.485 | 0.9906–0.9945 | 1.51–1.99 |
| **their sampling-only se ÷ ours:** households / total | 1.87 / **1.45** | 2.18 / **1.70** | 2.20 / **1.42** |
| their reported se ÷ ours: households / total | 4.25 / 3.30 | 5.46 / 4.26 | 4.67 / 3.02 |
| z against their estimate, sampling-only: households / total | −1.8 / −1.7 | 1.6 / 1.5 | −0.82 / −0.73 |
| z, reported: households / total | −0.87 / −0.86 | 0.67 / 0.67 | −0.41 / −0.40 |

- **By the rule set before the run, claim 3 holds.** se_total is below their sampling-only se for β, δ and ρ: 1.4–1.7 times smaller (1.9–2.2 from households alone), and 3.0–4.3 times smaller than their reported se.
- **The spread between training runs is as large as household sampling:** sd_net is 0.8 of the bootstrap se for β and δ, and 1.2 for ρ. Leaving it out understated our se by a factor of 1.3 (β, δ) to 1.55 (ρ).
- **The estimate stays v2_fresh_rop's** (0.428). The mean of the three, 0.426, is beside it.
- **Beside it, the five recipes of §69.8** spread β by 0.027, δ by 0.0008 and ρ by 0.092. That is about sd_A for β and δ, and less for ρ.
- **The noise model still dominates:** its 0.24–0.30 in β is 7–9 total standard errors.

### 74.6 PSID couples, one by one, under the three runs

| | v2_fresh_rop | §72's w07 | §73's w07 |
|---|---|---|---|
| median posterior mean: β, δ, ρ | 0.473, 0.9889, 2.69 | 0.466, 0.9896, 2.69 | 0.478, 0.9884, 2.56 |

- **Couples' posterior means correlate 0.97 between runs for β,** 0.97–0.98 for δ and 0.95–0.96 for ρ.
- **One couple moves by a median of 0.13–0.16 of its posterior sd between runs.** That is small beside what limits ranking couples, the posterior sd itself (§70.4).

### 74.7 What it means

- **The headline survives the member check.** With the spread between training runs counted, our population estimate is still more precise than Laibson et al.'s: se 1.4–1.7 times smaller than their sampling-only se, and 3.0–4.3 times smaller than their reported se. The claim's size shrinks from 1.9–2.2.
- **The network's own spread is as large as household sampling.** An ensemble of five is needed: a single network would carry an sd of about 0.038 in β, more than the bootstrap se.
- **Restated by the rule:**
  - §1 (the table's new row, the ratios, the z's, the noise model's 7–9 se);
  - ADVISOR_SUMMARY;
  - CONCLUSION_DIRECTION's population row;
  - figure 179, with the total-se region, a table row and the subtitle.
- **Caveats:**
  - neither measure covers a new draw of the training simulations; every network shares one dataset;
  - members' θ are linearised steps (B's check bounds the error);
  - sd_A has 2 df;
  - the noise model moves β by far more than any of this.
- **Not without the user:**
  - replacing v2_fresh_rop's estimate by the mean of the three (0.426 against 0.428; it would change nothing visible);
  - more runs to tighten sd_A, or a new draw of the training data.

### 74.8 Restated part for part (the user's decisions, 2026-12-12): counting all the chance in both estimates, our se is 1.5–1.8 times smaller than theirs; part for part, before our training runs, 2.0–2.4; the three runs shown as a range

- **The user's question (2026-12-12):** "I can't understand why the sd diff between each models with same settings should be considered as a model's noise. based on my current thought, I think it should just be considered as a spread of a model's noise. make the model's noise value has a range not considering it as a noise."
  - The spread between training runs is not measurement noise and never entered the noise model. It is the chance in our own computation: train the same recipe again and the estimate moves.
  - It is now shown as its own part and as the three runs' range.
- **Decided by the user:** "yes, rewrite the docs your way"; after the correction below, "yes, correct the docs that way".
- **What each side's se contains.** Both estimators compare real households with simulated ones, and both count the chance from simulating a finite number of households.
  - Laibson et al. simulate 10,000 households and add that chance by formula. `laibson_comparison.laibson()` computes it as V·max(n_i, n_j)/10,000 and reproduces their `optprefs_stderr.sim`. It adds 6–7% to their sampling-only se.
  - We simulate 4,096 households at each point of the fit. `laibson_comparison.boot_theta` resamples them together with PSID couples, so our bootstrap se already contains that chance.
  - `network_spread.py measures` splits it (`boot_split`: the same linearised step from the last simulated point, 1,000 resamples, seed 748). PSID couples alone give 0.0253 / 0.00087 / 0.088 (β / δ / ρ), simulated households alone 0.0067 / 0.00025 / 0.023, and both 0.026 / 0.0009 / 0.091, within 4% of the fit's se. The simulated part adds 3–4%.
  - Our training runs have no counterpart: their method trains no network, and with the same data and simulation draws it gives the same answer every time.
  - Neither side's compared se includes the first stage, which our errors hold fixed.
- **So the parts match as:**
  - PSID couples ↔ their sampling-only se;
  - our bootstrap (PSID couples + our simulated households) ↔ their sampling + simulation se;
  - our bootstrap + training runs (se_total) ↔ their sampling + simulation se: all of our chance against all of theirs.
- ***Corrected the same day.*** The first version of this subsection (commit 2a0f2a3) called their simulation part "the analogue of our training runs" and our bootstrap "households alone", and set the bootstrap against their sampling-only se (1.9–2.2). The bootstrap contains our simulated households too, so that pairing was crossed. The 1.5–1.8 for se_total stands, read as all against all.
- **Chosen after the results were seen.** Both pairings raise the ratios above the rule's (§74.5: se_total against their sampling-only se, 1.4–1.7). So the rule's number is kept beside the matched ones wherever they are quoted. The rule's verdict on claim 3 is unchanged.

From `network_spread.py measures` (`boot_split`, `matched`, `runs`):

| | β | δ | ρ |
|---|---|---|---|
| **PSID couples:** our se / their sampling-only se | 0.025 / 0.050 | 0.00087 / 0.0020 | 0.088 / 0.204 |
|   their se ÷ ours; z against their estimate | **1.99**; −1.8 | **2.35**; 1.6 | **2.32**; −0.82 |
| **+ simulated households (our bootstrap):** our se / their sampling + simulation se | 0.027 / 0.054 | 0.0009 / 0.0022 | 0.093 / 0.219 |
|   their se ÷ ours; z | **1.99**; −1.7 | **2.32**; 1.5 | **2.35**; −0.77 |
| **+ training runs (se_total), all against all:** our se / their sampling + simulation se | 0.035 / 0.054 | 0.0012 / 0.0022 | 0.144 / 0.219 |
|   their se ÷ ours; z | **1.55**; −1.6 | **1.81**; 1.4 | **1.52**; −0.70 |
| the rule (§74.5): their sampling-only se ÷ our se_total | 1.45 | 1.70 | 1.42 |
| **the three runs, as a range:** estimate | 0.403–0.446 | 0.9919–0.9934 | 1.65–1.87 |
|   bootstrap se | 0.027–0.030 | 0.0009–0.0010 | 0.093–0.117 |
|   their sampling + simulation se ÷ ours | 1.78–1.99 | 2.09–2.32 | 1.86–2.36 |
|   z (bootstrap se, their sampling + simulation se) | −2.1 to −1.4 | 1.2 to 1.8 | −1.2 to −0.26 |

- **Counting all the chance in both estimates, ours is 1.5–1.8 times smaller.** Part for part, before our training runs, it is 2.0–2.4 times smaller. Our training runs, which their method does not have, account for the difference.
- **The range shows what the combined se averages over.** Depending on which run is reported, β is 1.4 to 2.1 combined se from theirs. One run, §72's (β 0.403), is beyond 2.
  - A range of three runs is not a bound. A fourth run would fall outside it with probability 1/2, since each of four exchangeable runs is equally likely to be the lowest or the highest.
  - The sd (0.022, 2 df) is what carries the spread into the error bar.
- **No result changes.** The estimate stays v2_fresh_rop's 0.428; se_total, the 90% interval and §74.5's verdict are as they were.
- **Restated:**
  - §1: the table, the ratios and z's, and the range;
  - ADVISOR_SUMMARY;
  - CONCLUSION_DIRECTION's population row and caveats;
  - figure 179: subtitle, table rows for each part on both sides and the three runs, the two reruns as open circles, footnote;
  - figure 185's bar panel: their sampling + simulation se, our PSID-couples-only se, and the ratios.
- **The noise model stays a separate range** (β 0.24–0.30). It is a modelling choice, which chance does not average out.

**Reproduce** (after the chain):

    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/network_spread.py figures
    PYTHONPATH=.:src .venv/bin/python scripts/advisor_figures.py --only laibson
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_network_spread.py

---

## 75. β, δ and ρ trade off: holding the third fixed, every pair moves against the other (median partial correlations −0.83 to −0.95 at 20 annual waves), and more data narrow a household's posterior across that trade-off far more than along it (61% against 17%)

**Asked by the user (2026-12-12),** on figure 184's household:
- "the parameters from behavioral economics aren't completely independent, therefor it causes a limit on estimation. the linear relation appeared on 20 annual waves proves it and we can explain the reason of each relations easily based on economics";
- then "yes, add the script and RESULTS entry, then commit. I think it is meaningful discovery for studies trying to estimate these parameters. because with this relation, it is extremely hard to reach narrower result due to the fundmental relation."

The prior draws β, δ and ρ independently. So these relations are in what the data identify, not in the parameters themselves.

### 75.0 Design (no training)

`scripts/parameter_tradeoffs.py`; outputs in `outputs/parameter_tradeoffs/`. It ran in a few minutes on the CPU (the GPU is detached).
- **One household:** figure 181/183's, under 7 biennial waves (v2_fresh_rop) and 20 annual waves (§71's a20), from the cached draws. Beside it, the waves experiment's household under all eight designs (`outputs/waves_default/one_household.npz`).
- **A pool:** the same 300 held-out θ draws under 7 biennial (w07, v2_fresh_rop), 20 biennial (w20) and 20 annual (a20) waves, each sampled by its own five-network ensemble trained with the default recipe (§71).
  - One simulated household per draw, with the held-out noise seed, as in figure 147's pool.
  - The draws are restricted to those all three designs have, and sampled once (seed 75).
  - 4,000 raw draws per household, importance-weighted; median ESS 3,061–3,309.
- **The population:** our representative θ's bootstrap (v2_fresh_rop) and Laibson et al.'s covariance.
- **Measures per posterior, over (β, δ, ρ):**
  - pairwise correlations;
  - partial correlations (each pair with the third held fixed);
  - the share of the standardised spread on the first principal direction (1/3 means no trade-off, 1 a line);
  - the posterior sd along the widest and the narrowest direction, in prior-sd units, a scale common to all designs.
- **Descriptive.** The measures were chosen after the single household was seen. No rule was set before the run.

### 75.1 Results

Pool, 300 households, median [interquartile range]:

| | 7 biennial (w07) | 20 biennial (w20) | 20 annual (a20) |
|---|---|---|---|
| **partial correlation β–ρ** | −0.77 [−0.94, −0.52] | −0.92 [−0.97, −0.54] | **−0.95** [−0.98, −0.54] |
| **partial β–δ** | −0.77 [−0.85, −0.53] | −0.79 [−0.88, −0.66] | **−0.86** [−0.93, −0.71] |
| **partial δ–ρ** | −0.69 [−0.84, −0.19] | −0.75 [−0.85, −0.26] | **−0.83** [−0.93, −0.24] |
| correlation β–ρ | −0.52 [−0.84, −0.31] | −0.74 [−0.92, −0.48] | −0.72 [−0.92, −0.46] |
| correlation β–δ | −0.25 [−0.51, −0.17] | −0.21 [−0.55, −0.00] | −0.20 [−0.51, +0.04] |
| correlation δ–ρ | −0.14 [−0.40, −0.02] | −0.14 [−0.46, +0.09] | −0.20 [−0.54, −0.01] |
| share of the spread on one direction | 0.60 [0.53, 0.65] | 0.65 [0.58, 0.73] | 0.65 [0.57, 0.73] |
| households above 0.8 | 0% | 13% | 14% |
| sd along the widest direction (prior-sd units) | 0.90 | 0.74 | 0.72 |
| sd along the narrowest direction | 0.146 | 0.079 | 0.054 |
| per household ÷ w07: widest / narrowest | | 0.85 / 0.55 | **0.83 / 0.39** |
| marginal sd ÷ w07: β, δ, ρ | | 0.77, 0.72, 0.80 | 0.70, 0.72, 0.77 |

The 138 households whose θ lies at least 10% inside the box look the same: at 20 annual waves their partial correlations are −0.97 (β–ρ), −0.90 (β–δ) and −0.90 (δ–ρ), and the share on one direction is 0.66.

- **Holding the third fixed, every pair trades off, in nearly every household.** Every interquartile range lies at or below −0.19, and the trade-offs sharpen with more data.
  - Economic reading (following Laibson et al.'s §6.1; see 75.2):
    - β–δ: both discount the future, short-run and long-run, so either can produce a given level of patience.
    - β–ρ acts through borrowing. Present bias pushes card borrowing up, and risk aversion, through the precautionary motive, pushes it down. So a household's borrowing fits either a low β with a high ρ or a high β with a low ρ.
    - δ–ρ: Laibson et al. describe two opposing channels. A higher ρ raises the precautionary buffer, but discourages wealth beyond self-insurance. In these households, with β held fixed, the net is negative (−0.83 at 20 annual waves). That is a reading of the sign, not a test.
  - *Corrected the same day (2026-12-12):* the first version of this bullet said "present bias (β), long-run patience (δ) and risk aversion (ρ, through precautionary saving) all raise saving". Laibson et al.'s §6.1 shows that a higher ρ also discourages wealth accumulation beyond self-insurance, so that wording oversimplified.
- **Plain correlations are weaker and vary between households.**
  - β–ρ is the clearest (−0.72 at 20 annual waves).
  - β–δ and δ–ρ are about −0.2 in the median household, because each pair's trade-off with the third offsets part of their own.
- **Figure 181/183's household is an extreme case.**
  - At 20 annual waves 93% of its standardised spread lies on one line, against a median of 65%; only 2.3% of the pool reach that.
  - Its δ–ρ correlation of +0.84 is not typical (pool median −0.20). It arises because both move against β: holding β fixed, its δ–ρ is −0.23, and the median household's −0.83.
  - The waves experiment's household (θ 0.48, 0.989, 1.21) shows weaker trade-offs. The share on one direction is 0.50–0.53 at most designs, and 0.65–0.68 at 14 and 20 biennial waves.
- **The limit.**
  - From 7 biennial to 20 annual waves, the sd along the narrowest direction falls by 61% (median per household), and along the widest by 17%.
  - Along the widest direction, posteriors still span 0.72 of a prior sd at 20 annual waves.
  - Each parameter's own sd falls 23–30%: less than the best-identified combination's, more than the trade-off direction's.
- **The population estimates share it.**
  - Our bootstrap of the representative θ puts 90% of its standardised spread on one direction (β–δ −0.93, β–ρ −0.83, δ–ρ +0.77).
  - Laibson et al.'s covariance has β–δ −0.96 (share on one direction 0.68).
  - So the β–δ trade-off appears in both methods' population estimates.

### 75.2 What it means

- **The user's point holds in this form.** The data identify a combination of β, δ and ρ much better than each parameter. More waves of the same kind of data narrow a household's posterior mostly across that trade-off, and only by 17% along it from 7 biennial to 20 annual waves.
- **What Laibson et al. already show** (NBER w13314, revised August 2023; checked 2026-12-12):
  - **β–δ, explicitly.** "β and δ are partial substitutes: when δ is high then low values of β best match the empirical moments, and vice-versa. Nonetheless, β and δ are separately identified because they are not perfect substitutes" (§6.1, p. 29; their Boundary Analysis, Figure 3).
  - They also show it by dropping moments (§6.2, Table 4, p. 30). With only the wealth moments the estimate is β 0.328 with δ 0.997; with only the card moments, β 0.819 with δ 0.955. Separate identification comes from the tension between short-horizon card borrowing and long-horizon illiquid wealth.
  - **β–ρ, as a pattern but not as a trade-off.**
    - Appendix Table E1 (p. 57) fixes ρ at 0.5, 1, 2 and 3. β̂ falls from 0.755 to 0.572, 0.417 and 0.321, and δ̂ rises from 0.973 to 0.997. They present this as robustness to ρ's calibration.
    - §6.1 (pp. 27–28) gives the mechanism to explain how ρ is identified: a higher ρ discourages card borrowing, so the card moments need lower discount factors, and discourages wealth beyond self-insurance, so the wealth moments need higher ones.
    - They report standard errors only. Their covariance, rebuilt from the replication package, gives β–ρ −0.21 against β–δ −0.96: in their population estimate the card-versus-wealth tension pins down ρ.
  - Beyond their paper, it is known more generally that discounting and risk aversion are hard to separate in saving data, for example in Euler-equation estimates of the discount rate and the elasticity of intertemporal substitution.
- **What this adds,** from calibrated per-household posteriors:
  - every pair trades off with the third held fixed, β–ρ most strongly (−0.95), far more than in their population estimate (−0.21). Our population estimate also shows it (−0.83);
  - the trade-offs sharpen rather than fade with longer panels;
  - the trade-off direction barely narrows (17% from 7 biennial to 20 annual waves, against 61% across it).
- **"Extremely hard" needs a qualifier.**
  - More of the same data help little along the trade-off.
  - But each parameter's sd still falls 23–30% by 20 annual waves, and one household's information on β grows 2.2–2.4 times by 20 biennial waves (§71).
  - Separating the parameters needs data that move them differently. That is Laibson et al.'s own identification argument (card borrowing against illiquid wealth, §6.1–6.2). Further sources, untested here, could be variation in returns or interest rates, or income risk.
- **Caveats:**
  - simulated households from the model;
  - neural posteriors, calibrated (90% coverage 0.89–0.92) but shaped by the networks;
  - one ensemble per design;
  - the box truncates long trade-offs, though the interior subset agrees;
  - descriptive, with measures chosen after one household was seen.
- **Figures:**
  - `figures/186_parameter_tradeoffs.png`: the pool's correlations, partial correlations, share on one direction, and sds along and across the trade-off;
  - figure 184: the single household's 68/95% regions under both designs.
- **Nothing in §1 changes.** `PROFESSOR_SUMMARY.md` and its PDF (§4) quote the pool.

**Reproduce:**

    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py pool
    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py measures
    PYTHONPATH=.:src .venv/bin/python scripts/parameter_tradeoffs.py figures
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src .venv/bin/python -m pytest tests/test_parameter_tradeoffs.py
