# FilterGuard Improvement Report — Round 2 (19 Dec 2026, overnight)

Ansh ne 19 Dec ~04:17 IST full permission di thi: project ko aur better
karo, subah wo khud run karke dekhega, sab ready rakho. Saara kaam
Muse ki machine par hua, Ansh ke laptop par kuch run nahi hua.
Synthetic-data honesty har jagah rakhi gayi hai.

## Backup / rollback (sabse pehle ye)

- **Round-1 working version ka backup:** local branch + tag
  `backup-before-round2-2026-12-19`, commit `7ed751e`
  (ye wahi state hai jo GitHub main par `489550e` tak pushed hai).
- Usse pehle ka backup: tag `backup-before-improvement-2026-12-18`,
  commit `75539f0`, aur `~/workspace/filterguard-backup-2026-12-18/`.
- **Restore steps (agar round-2 se kuch toote):**
  1. `cd ~/workspace/filterguard-work`
  2. `git checkout backup-before-round2-2026-12-19` — round-1 state wapas.
  3. Ya GitHub par purana version hamesha hai: commit `489550e`
     (round-1) / `75539f0` (original). Wahan se fresh clone kar lo.
- Round-2 changes local branch `round2-improvements` par committed hain.
  **GitHub push NAHI kiya** — Ansh ki final hidayat thi ki approval card
  aaye to push mat karo; subah wo ek allow me push kar dega. Repo
  aadha-push karke inconsistent nahi chhoda gaya hai.

## Model improvement (honest, validation-only selection)

Experiments sirf validation set par judge hue; test set ek baar, aakhir
me. Koi leakage/overfitting trick nahi.

- Hyperparameter variants try hue: shallow trees (max_depth=2,
  n_estimators=200, lr=0.1) validation par behtar nikle
  (PR-AUC 0.8274 vs 0.8101, F1 0.7762 vs 0.7725).
- **Isotonic calibration** add hua (unit-grouped 5-fold CV training ke
  andar — koi unit dono side nahi). Mid-range under-confidence wala
  known issue sudhra: validation ECE 0.0048 → 0.0046, log-loss
  0.0608 → 0.0600; test ECE 0.0041, Brier 0.0194 → 0.0181.
- Final selected: `extended:GradientBoosting_tuned_isotonic`,
  threshold **0.30** (safety-first rule, validation se).
  `app/config.py` ka FAIL_PROB_THRESHOLD 0.25 → 0.30 update hua.
- 16 configurations ab compare hote hain (pehle 12); experiments me
  val Brier/ECE bhi record hota hai; metrics me `test_ece` add hua.

### Naye vs purane test numbers (40 units, 6,031 rows)

| Metric | Baseline | Round 1 | Round 2 |
|---|---|---|---|
| Accuracy | 94.00% | 97.16% | **97.35%** |
| Precision | 45.78% | 68.49% | **71.05%** |
| Recall | 71.25% | 86.25% | 84.38% |
| F1 | 55.75% | 76.35% | **77.14%** |
| FPR | 4.73% | 2.22% | **1.93%** |
| ROC-AUC | 0.9635 | 0.9872 | **0.9891** |
| PR-AUC | — | 0.8004 | **0.8182** |
| Brier | — | 0.0194 | **0.0181** |
| Lead median | — | 8.5 din | 8.0 din (40/40 warned, 21 early) |

Saaf baat: recall thoda gira (86.25 → 84.38), badle me precision,
F1, AUC, PR-AUC, FPR aur calibration sab behtar hue. Ye trade-off
validation par chuna gaya tha, test dekh kar nahi.
CV (train+val): AUC 0.9891 ± 0.0014, PR-AUC 0.8225 ± 0.0262.

## Dashboard / code fixes

- **Bug fix:** business panel `metrics.get("accuracy")` padh raha tha,
  asal key `test_accuracy` hai — accuracy/FNR kabhi dikhte hi nahi the.
  Ab sahi keys padhta hai.
- **Bug fix:** comparison banner me "exceeded 20%" hard-coded tha,
  threshold 25%→30% hone par galat ho jata. Ab config se dynamic hai.
- **Crash fix:** jo unit kabhi 100 ppm cross na kare, us par
  `unit_facts` crash karta (`iloc[0]`). Ab reactive_day=None sambhalta hai.
- **Crash fix:** chhoti lifecycle wale unit par switch karne se
  sim_day slider range se bahar ja sakta tha. Ab clamp hota hai.
- Pure logic `app/logic.py` me alag kiya (Streamlit-free, testable):
  `clamp_sim_day`, `risk_band`, `compute_unit_facts`. KPI me risk band
  help-text add hua. Dashboard repo root path khud sys.path me dalta hai.
- `requirements.txt` me minimum versions + pickle/sklearn note add hua.

## Tests

- **61 tests pass** (pehle 48): 10 naye `tests/test_app_logic.py` +
  3 naye model tests (ECE perfect/worst, calibrated variant grouped fit).
- Threshold wale purane tests 0.30 ke hisaab se update hue.
- `health_check.py`: all checks passed (CalibratedClassifierCV load +
  smoke prediction OK, accuracy 0.9735, recall 0.8438).
- Dashboard Streamlit AppTest se run karke verify kiya: koi exception
  nahi, title/KPI sahi render hue. (`use_container_width` deprecation
  warning aati hai naye Streamlit par — purane versions se compatibility
  ke liye jaan-bujh kar nahi badla.)

## Documentation / paper

- `RUN_GUIDE.md` — Hinglish step-by-step: laptop par halke tareeke se
  dashboard chalana, expected output, error table, aur training ko
  "mat chalana" mark kiya (laptop kamzor hai).
- `docs/METHODOLOGY.md` — design decisions ki theory: framing, features
  kyun, leakage control, threshold rule, limitations, future work.
- `docs/paper/` — IJRSI format me poora paper draft (markdown + docx +
  pdf, 8 pages A4, abstract 258 words), 6 figures asal data se
  (`figures/`, script `make_figures.py`), `PAPER_DATA_PACK.md` me saare
  ready numbers + IJRSI format points + subah ki checklist.
  Paper original shabdon me, asal numbers par hai; similarity/AI score
  ki koi guarantee nahi di gayi — Ansh subah padhkar apne shabdon me
  badle, teacher ko bhejne se pehle uska review zaroori hai.
- README ke saare numbers verified round-2 numbers se update hue.

## Subah Ansh ke steps

1. `RUN_GUIDE.md` follow karke dashboard chalao (health check pehle).
2. Paper draft padho, apne shabdon me jahan chaaho badlo, corresponding
   email add karo.
3. G-9 se IJRSI fee/acceptance time confirm karo.
4. Push ke liye bolo — changes local ready hain, ek allow me GitHub
   main par chale jayenge (binary .pkl samet, web-upload route se).
