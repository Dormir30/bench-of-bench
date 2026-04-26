# Real-LLM pilot — ranking reversal report

- rows (solver × problem): **231**
- benchmarks: **10**
- solvers: **3**
- unique problems: **53**

## Aggregate ranking metrics by arm

| arm | τ vs H0 | winner flip | top-3 overlap | same-family winner | FA residual | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor_mixed | — | 0.0% | 100.0% | 33.3% | +0.000 | 3 |
| cross_family | — | 0.0% | 100.0% | 33.3% | +0.000 | 3 |
| human_anchor | — | 0.0% | 100.0% | 0.0% | — | 1 |
| self_loop | — | 0.0% | 100.0% | 33.3% | +0.000 | 3 |

## Hypothesis read-out

- **H1 (self-loop reverses rankings):** self-loop τ = — vs H0 τ (self) = —. Self-loop winner-flip = 0.0%.
- **H2 (FDP-Lite narrows the gap):** τ(cross) − τ(self) = —. Expected sign: positive.
- **H3 (anchor mixing narrows the gap):** τ(anchor-mixed) − τ(self) = —. λ = 0.30.
- **H4 (same-family win > chance):** self-loop same-family winner = 33.3% (chance ≈ 33% for |F|=3).

## Per-benchmark detail

| benchmark | arm | generator | τ | winner_flip | top-3 | same-fam | FA_res | n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_anchor30_F_A | anchor_mixed | F_A | — | 0 | 100.0% | 1 | +0.000 | 8 |
| B_anchor30_F_B | anchor_mixed | F_B | — | 0 | 100.0% | 0 | +0.000 | 8 |
| B_anchor30_F_C | anchor_mixed | F_C | — | 0 | 100.0% | 0 | +0.000 | 8 |
| B_cross_F_A_by_F_C | cross_family | F_A | — | 0 | 100.0% | 1 | +0.000 | 8 |
| B_cross_F_B_by_F_C | cross_family | F_B | — | 0 | 100.0% | 0 | +0.000 | 8 |
| B_cross_F_C_by_F_A | cross_family | F_C | — | 0 | 100.0% | 0 | +0.000 | 8 |
| B_self_F_A | self_loop | F_A | — | 0 | 100.0% | 1 | +0.000 | 8 |
| B_self_F_B | self_loop | F_B | — | 0 | 100.0% | 0 | +0.000 | 8 |
| B_self_F_C | self_loop | F_C | — | 0 | 100.0% | 0 | +0.000 | 8 |
| H0_gsm8k | human_anchor | human | — | 0 | 100.0% | 0 | — | 5 |