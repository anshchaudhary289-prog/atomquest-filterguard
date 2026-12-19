# FilterGuard Paper — Data Pack (subah paper ke liye ready numbers)

Saare numbers verified hain — `model/training_metrics.json` (round-2 run,
19 Dec 2026) aur round-1 report se. Paper draft:
`docs/paper/FilterGuard_Paper_IJRSI_Draft.md` (+ .docx + .pdf, 8 pages A4).
Figures: `docs/paper/figures/` (6 PNG, asal data se bane, script
`make_figures.py`). Synthetic data ki honesty har jagah hai.

## Dataset

- 200 virtual units, 120–180 din lifecycle, 30,335 rows
- Sensors: TDS (ppm), flow (L/min), pressure differential (psi)
- Noise: σ≈2 ppm TDS, 0.05 L/min flow, 0.1 psi pressure; degradation rate ±20% random
- Failure = TDS ≥ 100 ppm (experiment ka threshold, safety standard NAHI)
- Label: failure day + usse pehle ke 7 din = positive; post-failure = negative
- Positive rate ~5.3% (imbalance ~17.8:1)
- Split by unit 64/16/20: train 128 units/19,256 rows, val 32/4,848, test 40/6,031; seed 42

## Features (24, sab trailing-only)

Current readings + age (4), 5/10/15-day slopes ×3 channels (9),
TDS acceleration (1), 7-day rolling stats (6), threshold proximity (3),
pressure/flow ratio (1).

## Final model (round 2)

GradientBoosting (max_depth=2, n_estimators=200, lr=0.1) + isotonic
calibration (unit-grouped 5-fold CV train ke andar). Threshold 0.30
(validation par safety-first rule: recall ≥80%, FPR ≤15%, max F1).
16 configurations compare hue, selection sirf validation par.

## Test results (40 units, 6,031 rows)

| Metric | Baseline (7 feat) | Round 1 | Round 2 final |
|---|---|---|---|
| Accuracy | 94.00% | 97.16% | 97.35% |
| Precision | 45.78% | 68.49% | 71.05% |
| Recall | 71.25% | 86.25% | 84.38% |
| F1 | 55.75% | 76.35% | 77.14% |
| FPR | 4.73% | 2.22% | 1.93% |
| ROC-AUC | 0.9635 | 0.9872 | 0.9891 |
| PR-AUC | — | 0.8004 | 0.8182 |
| Brier | — | 0.0194 | 0.0181 |
| ECE | — | — | 0.0041 |
| Confusion (tn,fp,fn,tp) | (5441,270,92,228) | (5584,127,44,276) | (5601,110,50,270) |

## Validation (selection yahi se hua)

- Final config: AUC 0.9877, PR-AUC 0.8242, thr 0.30, recall 82.03%,
  precision 73.68%, F1 0.7763, FPR 1.63%, ECE 0.0046
- Round-1 config val: AUC 0.9869, PR-AUC 0.8101, F1 0.7725
- Balanced class weighting se fayda nahi hua (val F1 0.7383 vs 0.7725)

## Cross-validation (5-fold GroupKFold, train+val units)

- Final: AUC 0.9891 ± 0.0014, PR-AUC 0.8225 ± 0.0262
- Baseline: AUC 0.9667 ± 0.0025, PR-AUC 0.5405 ± 0.0258

## Ablation (validation PR-AUC delta, group hatane par)

- rolling_stats_7d: **−0.2312** (sabse bada driver)
- slopes_5d: −0.0023, proximity: −0.0013, current_readings: +0.0002,
  acceleration: +0.0019, slopes_long: +0.0050, age_and_ratio: +0.0052

## Lead time (test, threshold 0.30)

- 40/40 units alerted on/before failure, 0 missed
- Median lead 8.0 din, mean 8.2, range 0–17
- ≥3 din pehle: 37/40, ≥5 din pehle: 33/40
- Caveat: 21/40 first alerts 7-day window se pehle (early/false alerting)

## Figures (docs/paper/figures/)

1. fig6_architecture.png — system pipeline diagram
2. fig1_metric_comparison.png — precision/recall/F1 baseline vs round1 vs round2
3. fig4_ablation.png — feature-group ablation
4. fig3_calibration.png — reliability curve (test)
5. fig2_lead_time.png — lead-time histogram (40 test units)
6. fig5_example_unit.png — example unit 1: alert day 73, reactive day 83

## IJRSI format points (guidelines checked 19 Dec 2026)

- A4, margins: top 0.76", bottom/left/right 0.42"; header 0.24", footer 0.28"
- Times New Roman 12, single spacing, 12pt space before/after paragraphs
- Title 18pt bold centred; authors 12pt bold centred; affiliation centred;
  corresponding author asterisk se
- Abstract 250–300 words (draft me 258), keywords 3–5 (draft me 5)
- Main headings 14pt bold UPPERCASE, left aligned, numbering NAHI
  (INTRODUCTION, METHODOLOGY, RESULTS, DISCUSSION, CONCLUSION,
  ACKNOWLEDGEMENTS, REFERENCES)
- Figures/tables first mention ke paas, caption ke saath
- References numbered list (1., 2., …), APA style
- Data availability + ethics statement (draft me hai)
- Source: https://rsisinternational.org/journals/ijrsi/author-style-guidelines/

## Subah Ansh ke liye checklist

1. Paper padho, jahan chaaho apne shabdon me badlo — teacher ko bhejne
   se pehle tumhara review zaroori hai, paper tumhara lagna chahiye.
2. Corresponding author ka email add karo (draft me jaan-bujh kar nahi dala).
4. Similarity/AI score ki koi guarantee nahi hoti — paper original
   shabdon me, asal numbers par likha hai, isliye similarity kam aani
   chahiye; AI detector ka score koi pakka nahi kar sakta.
5. Fee/acceptance time G-9 se confirm karke hi payment karna.
