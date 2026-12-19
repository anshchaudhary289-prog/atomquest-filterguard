# Predicting Water-Purifier Filter Failure Seven Days Ahead from Existing Sensor Trends: A Simulated Prototype Study

**Ansh Chaudhary*, Ayush Gupta**

Department of Computer Science and Engineering, Meerut Institute of Engineering and Technology (MIET), Meerut, Uttar Pradesh, India

\*Corresponding author

---

## ABSTRACT

Household water purifiers usually warn the user only after the filter has already stopped doing its job, when the total dissolved solids (TDS) reading crosses a fixed limit. By then the family is drinking poorly filtered water or rushing to buy a cartridge. This paper asks a narrower question: can the readings a purifier already collects — TDS, flow rate and pressure differential — be turned into an early warning, without adding any new hardware? We built FilterGuard, a software prototype that estimates the probability that a filter will fail within the next seven days. Because labelled data from real purifiers was not available to us, the study uses a synthetic dataset of 200 simulated units with 120–180 day lifecycles (30,335 daily records). From each unit's past readings only, we compute 24 trailing features: multi-scale slopes, TDS acceleration, seven-day rolling statistics and threshold-proximity measures. Sixteen model configurations were compared on a validation set split strictly by unit, so no purifier appears in more than one partition. The selected model, a shallow gradient-boosting classifier with isotonic probability calibration, reached a recall of 84.38%, precision of 71.05%, F1-score of 77.14% and ROC-AUC of 0.9891 on a held-out test set of 40 units, with a median first-alert lead of eight days before failure. An ablation study shows the seven-day rolling statistics carry most of the signal. All results are simulated; the value of the work is a leakage-free evaluation design and a working end-to-end prototype, not a claim about real purifiers. Field validation on real telemetry is the necessary next step.

**Keywords:** filter failure prediction, prognostics, gradient boosting, probability calibration, water purifier

---

## INTRODUCTION

A water purifier filter does not fail suddenly in most homes. It clogs gradually. Flow drops a little every week, the pressure difference across the cartridge creeps up, and the TDS of the output water rises slowly until one day it crosses whatever limit the manufacturer has set. The purifier then beeps, a red light comes on, and the user learns about the problem at the exact moment it becomes a problem. There is no warning period in which a replacement could be ordered calmly.

This reactive design is odd because the signals needed for a warning are already present. Modern purifiers measure TDS, and many measure flow and pressure as well. The trend of these readings over the past few days says something about how close the filter is to the end of its life. The question is whether that "something" can be made precise enough to act on.

FilterGuard is our attempt to answer that question with a small, honest prototype. Instead of predicting an exact failure date, which would pretend to a precision the data cannot support, the system estimates the probability of failure within a seven-day window. Seven days is long enough to order a cartridge and short enough that the prediction stays meaningful. The output is shown on a dashboard with the sensor trends, and a simulated fail-safe panel demonstrates what an automatic response could look like.

Two constraints shaped the whole study. First, we had no access to labelled data from real purifiers, so every experiment runs on synthetic data that we generated ourselves. We state this wherever results appear, because numbers obtained on simulated units must not be read as field performance. Second, the evaluation had to be leakage-free: features use only past readings, data is split by purifier unit rather than by row, and the test set is touched once. A model that quietly peeks at the future would look excellent in a table and be useless in a kitchen.

The rest of the paper is organised as follows. The next section places the work against condition-based maintenance and prognostics literature. The methodology section describes data generation, features, models and the threshold rule. Results are then reported with cross-validation, ablation, calibration and lead-time analysis, followed by a discussion of limitations and a short conclusion.

## RELATED WORK

Condition-based maintenance has a long history in industry, where vibration, temperature and oil-debris sensors are used to schedule repairs before breakdowns [1]. The same thinking applied to household appliances is younger, partly because consumer devices rarely expose their telemetry. Prognostics research generally separates two questions: detecting that a system is degrading, and estimating its remaining useful life [2]. Our work sits closer to the first question, expressed as a probability over a fixed horizon.

Gradient-boosted decision trees remain a strong default for tabular prediction problems of this size [3]. They handle non-linear interactions between level and trend without feature scaling, and they train quickly on modest hardware, which mattered for a student project. A known weakness of boosted trees, and of many classifiers, is that their raw scores are not well-calibrated probabilities [4]. Since FilterGuard shows a probability to the user and thresholds it for alerts, calibration is not cosmetic. We therefore apply isotonic calibration, following the comparison of calibration methods by Niculescu-Mizil and Caruana [5].

Evaluation under class imbalance needs care. With roughly nineteen negative days for every positive day, accuracy rewards a model that almost never alerts. Precision–recall analysis is more informative in this regime than ROC analysis alone [6], so we report PR-AUC alongside ROC-AUC, and we judge the operating point by recall, precision and false-positive rate together rather than by accuracy.

Synthetic data is a compromise, and we treat it as one. It lets a team build and debug the full pipeline, but conclusions stay conditional on the generator. We have tried to make the generator's assumptions explicit so that a reader can judge how far the results might transfer.

## METHODOLOGY

### System overview

Figure 1 summarises the pipeline. A generator produces daily telemetry for 200 virtual units. A feature module converts each unit's history into trailing features. A gradient-boosting model with isotonic calibration outputs a failure probability, a validation-selected threshold converts probability into an alert, and a Streamlit dashboard presents trends, risk and a simulated fail-safe response.

![Figure 1](figures/fig6_architecture.png)

**Figure 1.** FilterGuard pipeline. The upper row is the proposed sensing hardware for a real deployment; it was not built or tested in this study. Every stage evaluated here is software running on simulated data.

### Proposed IoT hardware architecture

A fair question about this prototype is where the readings would come from in a real home. FilterGuard was built for a hackathon track that allowed either a hardware-plus-software entry or a software-only entry, and our team chose the software-only route. The model therefore assumes that daily TDS, flow and pressure readings exist, but it does not collect them. If the purifier itself does not expose these values, a small sensing layer has to be added, and this subsection describes the hardware we would use. It is a proposal, not part of the evaluated system: nothing in this subsection was built, fitted to a purifier, or tested, and no result in this paper depends on it.

Three measurements are needed, matching the three channels the model consumes. Output TDS can be read with a two-electrode conductivity probe of the kind sold as an analog TDS sensor module, placed in the purified-water line; such probes report a voltage that is converted to an approximate ppm value after a one-point calibration against a handheld meter. Flow rate can be measured with an inline hall-effect flow sensor, in which a small turbine spins with the water and produces pulses whose frequency is proportional to flow; counting pulses over a fixed interval gives litres per minute. Pressure differential across the cartridge needs either a differential pressure sensor plumbed across the filter housing or two gauge pressure sensors, one on each side, with the difference computed in software. None of these parts is exotic; all three are standard, low-cost components in water-treatment and aquarium monitoring, which is precisely why a retrofit kit is plausible.

The sensors would connect to an ESP32-class microcontroller, chosen because it combines enough analog and digital inputs for the three channels with built-in Wi-Fi. Once a day, at a fixed time, the controller would wake, take a short burst of readings from each sensor, average them to suppress noise, and send one small record — date, TDS, flow, pressure differential — to a server over the home Wi-Fi. If the network is unavailable, the record is stored in the controller's flash memory and sent with the next successful connection, so a router outage costs a delayed upload rather than lost days. On the server side nothing changes from the prototype: the daily record is appended to that unit's history, the same 24 trailing features are computed, the calibrated model returns a failure probability, and the dashboard shows the trend and raises an alert when the probability crosses the threshold.

Daily sampling is enough because the model was designed around daily records; filter degradation is a slow process, and more frequent readings would mostly add noise, power draw and storage. A once-a-day wake-up also keeps power trivial — the controller can sleep between readings and run from the purifier's own supply or a small adapter — and the parts cost of such a kit is modest compared with the price of the purifier and its cartridges, though we have not costed a bill of materials and do not quote a figure. Two practical problems would need care in a real build. TDS probes drift and foul over time, so periodic recalibration against a reference meter would be part of maintenance. And any sensor plumbed into a drinking-water line must be food-safe and leak-proof, which is a plumbing and certification question, not a software one. Until a kit of this kind is built and run on real purifiers, the honest description of FilterGuard remains what the rest of this paper evaluates: a software prototype studied on simulated telemetry.

### Synthetic data generation

Each simulated unit lives for 120 to 180 days. Output TDS rises along an exponential curve towards a ceiling near 150 ppm, flow rate declines as the cartridge clogs, and pressure differential rises as flow falls. Gaussian noise is added to every channel (standard deviation about 2 ppm for TDS, 0.05 L/min for flow and 0.1 psi for pressure), and each unit's degradation rate is randomised by ±20% so that no two curves are identical. The full dataset contains 30,335 daily records.

Failure is defined as TDS reaching 100 ppm. This value is a choice made for this experiment; it is not a drinking-water safety standard and should not be quoted as one. The label `failed_within_7d` equals 1 on the failure day and on the seven days before it, and 0 otherwise. Days after failure are labelled 0 on purpose: the model must learn to warn before failure, not to recognise failure that has already happened. About 5.3% of rows are positive.

### Feature engineering

All 24 features are trailing-only, computed from the current day and earlier days of the same unit. They fall into six groups: current readings and filter age; least-squares slopes of each channel over 5, 10 and 15 days; TDS acceleration, defined as the change in the 5-day TDS slope compared with five days earlier; seven-day rolling statistics (mean, standard deviation, maximum and minimum of TDS, mean flow, mean pressure); threshold-proximity features (distance to 100 ppm, amount above 90 ppm, cumulative days at or above 90 ppm); and a pressure-to-flow ratio. The reasoning is simple. Slopes capture speed, rolling statistics capture the recent level with daily noise averaged out, and proximity features capture how long the filter has been living near the limit. A unit test verifies the no-leakage property by truncating a unit's history and checking that earlier feature values do not change.

### Models compared

Sixteen configurations were trained: two feature sets (the original 7 features and the extended 24) crossed with eight model variants — gradient boosting in default, class-weighted and tuned shallow forms, the tuned form with isotonic calibration, histogram gradient boosting with and without class weights, a random forest, and logistic regression. Implementations come from scikit-learn [7]. Calibration folds are grouped by unit, so a purifier never appears on both sides of a calibration fold.

Data was split by unit into 128 training, 32 validation and 40 test units, stratified by each unit's positive-rate quartile, with a fixed random seed. Configuration selection and threshold selection used the validation set only. The threshold rule is safety-first: among thresholds achieving validation recall of at least 80% with a false-positive rate of at most 15%, we take the one with the best F1-score. Missing a failure is treated as costlier than a false alarm, but the false-positive cap keeps alerts credible.

### Evaluation

Beyond the operating-point metrics, we report ROC-AUC, PR-AUC, Brier score and expected calibration error (ECE) with a reliability curve, five-fold unit-grouped cross-validation on the training and validation units, a feature-group ablation on validation, and a lead-time analysis on test units measuring how many days before failure the first alert fires. Early alerts, fired more than seven days before failure, are counted separately rather than being folded into a flattering average.

## RESULTS

### Model selection

Table 1 shows the validation results for the most relevant configurations. Moving from 7 to 24 features is the single largest improvement. Class weighting, by contrast, did not help once the extended features were available. The tuned shallow gradient-boosting model with isotonic calibration gave the best validation F1 at a feasible operating point (0.7763) together with the best probability quality (ECE 0.0046), so it was selected. Its validation-selected threshold is 0.30.

**Table 1.** Validation results for selected configurations (32 units, 4,848 rows). Threshold chosen by the safety-first rule on validation only.

| Configuration | ROC-AUC | PR-AUC | Threshold | Recall | Precision | F1 | FPR |
|---|---|---|---|---|---|---|---|
| 7 features, gradient boosting (baseline) | 0.9673 | 0.5462 | 0.25 | 0.8047 | 0.4547 | 0.5811 | 0.0538 |
| 24 features, gradient boosting | 0.9869 | 0.8101 | 0.25 | 0.8555 | 0.7042 | 0.7725 | 0.0200 |
| 24 features, tuned gradient boosting | 0.9882 | 0.8274 | 0.30 | 0.8398 | 0.7215 | 0.7762 | 0.0181 |
| 24 features, tuned + isotonic calibration | 0.9877 | 0.8242 | 0.30 | 0.8203 | 0.7368 | 0.7763 | 0.0163 |

### Test-set performance

Table 2 reports the held-out test results. The final model catches about five of every six failure-window days (recall 84.38%) while roughly three in ten alerts are false alarms (precision 71.05%). Compared with the original 7-feature baseline, recall rises from 71.25% to 84.38% and precision from 45.78% to 71.05%, so the system both misses less and cries wolf less. Figure 2 shows the progression across the baseline and the two improvement rounds. Accuracy (97.35%) is reported for completeness but is flattered by the 94.7% negative class and should not be the headline number.

**Table 2.** Held-out test results (40 units, 6,031 rows). Baseline = 7 features, threshold 0.30. Round 1 = 24 features, threshold 0.25. Round 2 = selected calibrated model, threshold 0.30.

| Metric | Baseline | Round 1 | Round 2 (final) |
|---|---|---|---|
| Accuracy | 94.00% | 97.16% | 97.35% |
| Precision | 45.78% | 68.49% | 71.05% |
| Recall | 71.25% | 86.25% | 84.38% |
| F1-score | 55.75% | 76.35% | 77.14% |
| False-positive rate | 4.73% | 2.22% | 1.93% |
| ROC-AUC | 0.9635 | 0.9872 | 0.9891 |
| PR-AUC | — | 0.8004 | 0.8182 |
| Brier score | — | 0.0194 | 0.0181 |
| Confusion (tn, fp, fn, tp) | (5441, 270, 92, 228) | (5584, 127, 44, 276) | (5601, 110, 50, 270) |

![Figure 2](figures/fig1_metric_comparison.png)

**Figure 2.** Precision, recall and F1 on the test set across the baseline and two improvement rounds. Round 2 trades a small amount of recall for better precision and calibrated probabilities.

Five-fold unit-grouped cross-validation on the training and validation units gives AUC 0.9891 ± 0.0014 and PR-AUC 0.8225 ± 0.0262 for the selected configuration, against 0.9667 ± 0.0025 and 0.5405 ± 0.0258 for the baseline. The improvement is consistent across folds rather than an artefact of one lucky split.

### What drives the prediction

The ablation in Figure 3 removes one feature group at a time. Removing the seven-day rolling statistics drops validation PR-AUC by 0.231, far more than any other group. In plain terms, where the TDS level has been sitting over the past week matters more than how fast it moved on any single day, because daily readings are noisy and the rolling mean is not. Slope and proximity groups contribute smaller amounts, and a few groups are near-redundant given the rest, which suggests the feature set could be trimmed for a smaller deployment model.

![Figure 3](figures/fig4_ablation.png)

**Figure 3.** Feature-group ablation on validation. The seven-day rolling statistics dominate; other groups add comparatively little.

### Calibration and lead time

Figure 4 shows the reliability curve on the test set. Predicted probabilities track observed failure rates closely (ECE 0.0041), so a displayed risk of, say, 40% means roughly what a user would think it means, at least within the simulated world. Figure 5 shows first-alert lead times for the 40 test units. Every unit received an alert on or before its failure day, the median lead was eight days, and 37 of 40 units were warned at least three days ahead. The honest caveat is that 21 of 40 first alerts fired more than seven days before failure, earlier than the prediction window. Part of the apparent warning time is therefore early alerting, consistent with precision below 75%. Figure 6 shows one simulated unit end to end: the alert fires on day 73 while the reactive threshold is crossed on day 83.

![Figure 4](figures/fig3_calibration.png)

**Figure 4.** Reliability curve on the test set. Numbers beside points are row counts per bin.

![Figure 5](figures/fig2_lead_time.png)

**Figure 5.** First-alert lead time for 40 test units. Alerts left of the seven-day line are inside the intended window; those to the right fired early.

![Figure 6](figures/fig5_example_unit.png)

**Figure 6.** One simulated unit. Top: TDS trend with the 100 ppm experiment threshold. Bottom: predicted failure probability and the 0.30 alert threshold. The alert precedes the reactive crossing by ten days in this example.

## DISCUSSION

Three findings seem worth carrying forward. First, feature design mattered more than model choice or class weighting. Every model improved sharply with the extended trailing features, and no weighting scheme rescued the small feature set. For a small team, time spent understanding the signal beat time spent tuning algorithms. Second, calibration and a safety-first threshold turned a ranking score into something a user interface can present honestly. Third, lead time must be reported with its early-alert caveat; a median of eight days sounds like a promise, but half of that distribution sits outside the window the model was trained to predict.

The limitations are substantial and we do not want them buried. All data is synthetic, generated from assumptions we chose: exponential TDS rise, fixed noise levels, one failure definition. Real filters also fail by flow collapse, taste change and microbial growth, none of which are modelled. Inlet water quality varies by city and season, which would shift every reading. Daily granularity hides intra-day usage. The 100 ppm threshold and the 0.30 alert threshold are experiment settings, not validated product settings. The dashboard plays back generated data; it is not connected to any purifier, and the fail-safe panel actuates nothing.

What would make this work real is a modest amount of field data: even a few dozen purifiers logging daily TDS, flow and pressure through one cartridge life each, with replacement dates recorded. With that, the same pipeline could be re-validated, recalibrated, and only then discussed as a product feature. A survival-analysis formulation would also become possible once genuine replacement logs exist. Until then, FilterGuard should be read as a careful simulation study and a working prototype, which is what we set out to build.

## CONCLUSION

We showed that, within a clearly stated simulation, the trends already present in purifier telemetry can support a seven-day failure warning with recall of 84.38% and precision of 71.05% on held-out units, using only past readings and no additional hardware. The largest gain came from seven-day rolling statistics, calibration made the probabilities trustworthy enough to display, and a safety-first threshold kept the alert policy explicit. The next step is not a bigger model; it is real data.

## ACKNOWLEDGEMENTS

The authors thank the faculty of the Department of Computer Science and Engineering, MIET Meerut, for guidance during this project, which was developed by Team Code&Design for the Atomberg atomQUEST 2026 challenge (Track 2, Water Purifier).

## DATA AVAILABILITY

The synthetic dataset, generator code, training pipeline, trained model, evaluation metrics and dashboard are available in the project repository: https://github.com/anshchaudhary289-prog/atomquest-filterguard. The dataset is fully synthetic and contains no personal or field data. No human subjects were involved in this study, so ethical approval was not required.

## REFERENCES

1. Jardine, A. K. S., Lin, D., & Banjevic, D. (2006). A review on machinery diagnostics and prognostics implementing condition-based maintenance. *Mechanical Systems and Signal Processing*, 20(7), 1483–1510.
2. Heng, A., Zhang, S., Tan, A. C. C., & Mathew, J. (2009). Rotating machinery prognostics: State of the art, challenges and opportunities. *Mechanical Systems and Signal Processing*, 23(3), 724–739.
3. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694–699.
5. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.
6. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.
7. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
