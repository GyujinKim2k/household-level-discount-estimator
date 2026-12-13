# Household-level time preferences from PSID: summary (December 2026)

**Method.** I rebuilt Laibson, Lee, Maxted, Repetto & Tobacman's two-asset lifecycle model in Python, audited it against their code, and trained five neural posterior estimators on simulated households. Each household gets its own posterior for β (present bias), δ (discount factor) and ρ (risk aversion). The method is calibrated: held-out 90% intervals contain the truth 89.8–90.5% of the time.

**Data.** 409 PSID couples, 7 biennial waves, 2011–2023. That is PSID's limit, since card debt is recorded separately only from 2011.

## 1. Population: more precise than the benchmark, from 14× fewer households

| | β | δ | ρ |
|---|---|---|---|
| Ours: 409 PSID couples | 0.428 (0.035) | 0.9926 (0.0012) | 1.75 (0.144) |
| Laibson et al.: 5,710 SCF households | 0.531 (0.054) | 0.9891 (0.0022) | 1.94 (0.219) |
| Their se ÷ ours | **1.55** | **1.81** | **1.52** |
| Gap, ours − theirs, in combined se | −1.6 | +1.4 | −0.7 |

- **What the standard errors count.** Both sides count sampling and simulation error, and ours also counts the spread between training runs. Neither counts the first stage (income process, demographics, credit limits).
- **Against their reported se** (0.114 / 0.0051 / 0.435), which adds the first stage, our estimate is within their error (|z| ≤ 0.87).
- **Without our training spread,** which their method does not have, ours are 2.0–2.4× smaller. Three training runs give β 0.403–0.446.

## 2. Individual households: informative, but not decisive at 7 waves

One couple's 90% interval for β is about as wide as the spread across couples (0.97×), so only 23% of couple pairs can be ordered on β. Yet couples do differ: their estimates spread 1.4–2.0× more than those of simulated households that share one θ.

## 3. Longer panels would sharpen estimates (simulated households)

| | 7 biennial waves (PSID) | 20 biennial waves |
|---|---|---|
| Information per household | 1× | 2.2–2.4× |
| β: share of prior variance removed | 0.53 | 0.73 |
| Household pairs ordered on β | 29% | 47% |

Over the same span of years, annual waves carry about twice the information on β (an upper bound).

## 4. A limit: the parameters trade off

Different combinations of β, δ and ρ produce almost the same saving and borrowing, so the data pin down a combination of the three better than each one. Across 300 simulated households:
- **Holding the third fixed, every pair trades off** (median partial correlations at 20 annual waves: β–ρ −0.95, β–δ −0.86, δ–ρ −0.83). β and δ both discount the future; β and ρ push card borrowing in opposite directions (present bias up, the precautionary motive down).
- **More data narrow mostly across the trade-off:** from 7 biennial to 20 annual waves, 61% in the best-identified direction against 17% along the trade-off.
- **Laibson et al. call β and δ “partial substitutes”** (their §6.1), and their Table E1 shows β falling from 0.75 to 0.32 as ρ is fixed from 0.5 to 3. New here: the trade-offs measured household by household, β–ρ as the strongest (−0.95, against −0.21 in their estimate), and how little longer panels narrow them.

## 5. Main caveat

- **The measurement-error model decides where population β lies:** 0.43 under ours, against 0.13–0.19 under PSID-level or literature-based noise, a shift of 7–9 standard errors.
- Both estimates assume one θ for everyone, although couples differ. Laibson et al.'s model fails its overidentification test (p = 7×10⁻¹⁵).

**Bottom line.** The method is calibrated, and from 409 couples its population standard errors are 1.5–1.8× smaller than the benchmark's. Its household-level precision keeps growing with panel length, within the limit set by the parameter trade-offs. The main open question is PSID's measurement error.
