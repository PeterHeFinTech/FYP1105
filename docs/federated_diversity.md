# Fidelity and diversity in the two-party Delaware experiment

The published two-party model is a custom conditional split GAN. One generator
produces seven shared fields, 72 Party A fields and 19 Party B fields, conditioned
on one of three HMDA actions. The official CTGAN package was used in the earlier
13-column baseline. The current evaluation uses commit 7b55d15 and the
federated_full sample.

## Reproduce the audit

Use the project Python environment with requirements/base.txt installed. Download
the [2024 Delaware HMDA CSV, actions 1–3](https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?years=2024&states=DE&actions_taken=1,2,3)
to data/raw/hmda_2024_delaware.csv, preserving its original bytes. From the
repository root, choose a new output directory:

```bash
python run.py diversity --raw data/raw/hmda_2024_delaware.csv --out outputs/federated_audit_repeat --refit
```

The command verifies the published raw SHA-256, reproduces the seed-42 stratified
80:20 split and checks every archived conditional TV, KS and missing-rate gap,
including undefined values. The schema, seed and holdout are specific to this run.
Omit --refit to skip the six classifier fits. The CLI never needs a checkpoint.
Only the public-data evaluator joins features across the simulated parties.

## Results

The checked-in `outputs/federated_audit` was reproduced without `--refit`.
Classifier figures discussed below refer to the separate 17 November report
refit; request `--refit` to produce new classifier result files locally.
The added loan-term and correlation figures are described in
[model improvements](model_improvements.md).

10,000 generated records were compared with 6,780 held-out real applications.
All 346 defined archived marginal distances were recovered. Fourteen numerical
KS cells lacked a valid comparison. In denied applications the real and synthetic
loan amount interquartile ranges were $202,500 and $160,000. Income IQR rose
from $70,000 to $102,000. The synthetic originated property-value IQR was 1.13
times the real value, while its sample variance was only 0.028 times as large.

![Real and synthetic numerical distributions by decision](../outputs/federated_audit/numeric_spread.png)

![Synthetic to real variance and IQR ratios](../outputs/federated_audit/variance_ratios.png)

For each action, 50 draws used equal-sized disjoint real halves and an equal-sized
sample from the synthetic rows. The reference was common to both comparisons on
each draw. For originated loans, the median reference mass represented by
lender–tract combinations was 30.0% for real/real and 21.0% for real/synthetic.
For denied loans the corresponding figures were 18.6% and 13.2%. Sparse real
combinations limit the appropriate baseline. The draw ranges measure sensitivity
to resampling these two files, not training-seed or population uncertainty.

![Sample-matched coverage of lenders and cross-party combinations](../outputs/federated_audit/joint_coverage.png)

In the classifier refit, synthetic-trained logistic regression detected 63.3% of
denials versus 57.3% for real training, with lower denial precision. The SVM
and forest reproduced their archived metrics to displayed precision. The logistic
refit differed slightly from its archived results; both sets of numbers remain
available. No exact training matches or within-sample duplicates were observed
after numeric representation was normalised. This only tests exact equality.

## Interpreting the outputs

* numeric_by_action.csv gives observation counts, missingness, percentiles, IQR,
  sample variance (n−1) and KS. A zero real IQR or variance leaves its ratio undefined.
* categorical_by_action.csv reports level counts, distinct-category coverage,
  frequency-weighted coverage, TV and the exponential of Shannon entropy (effective
  number of categories). Literal reporting tokens count as reported categories.
* correlations.csv reports pairwise-complete Spearman correlations and valid counts.
* coverage_repeats.csv and coverage_summary.csv contain each draw and its median and
  central 95% resampling range. If a category pair is common in both files,
  coverage can be high even when its frequency differs; check TV as well.
* classifier_refit.csv and classifier_protocol.json record the optional screened
  binary classification comparison. Sensitivity and precision treat denial as positive.
* protocol.json identifies both input files, class counts, run settings and exact-match checks.
