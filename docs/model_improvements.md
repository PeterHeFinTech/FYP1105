# Loan-term experiment and meeting visuals

The published model generates fractional loan terms. The opt-in
`--categorical-loan-term` flag instead learns the observed term categories,
including reporting tokens. This constrains sampled terms to training support;
it does not guarantee the correct frequency of 360-month or less common terms.
The default continuous baseline remains reproducible. `--seed` controls each new
training run and is recorded with the encoding choice in `report.json`.

With the original aligned training partitions available, run:

```bash
python federated_hmda.py --source outputs/two_party_full --out outputs/term_categorical_seed42 --epochs 100 --rows 10000 --seed 42 --categorical-loan-term
```

Compare with an otherwise identical continuous run, then repeat both across
several seeds. Hold the training/holdout split fixed. Report term validity,
the complete term distribution, 360-month mass, conditional fidelity, lender–tract
coverage and screened classifier utility. The current diversity command verifies
archived fidelity scores and is specifically an audit of the published sample;
do not use it as a general evaluator for new runs without their matching metrics.

## What has been tested

`python -m unittest discover -s tests -p test_discrete_terms.py` runs an actual
one-step two-worker training and decoding test using a small synthetic fixture.
It checks observed category support, reporting tokens, row count, schema and
run metadata. This smoke test is not a model-quality benchmark. No full retraining
or measured quality gain is claimed for the categorical-term option yet.

## Editable meeting materials

Open [the PowerPoint](presentations/CreditLens_Supervisor_Editable.pptx).
Text, bars, cards and arrows are native editable PowerPoint shapes. The bars are
manually editable shapes, not linked chart data. The deck reproduces the report's
17 November refitted results; repository archived utility numbers can differ
slightly. Rebuild it using `python tools/build_editable_briefing.py`.

The [audit results](../outputs/federated_audit/) include PNG and SVG figures:
numerical spread, variance ratios, cross-party category coverage, loan-term
validity and financial correlations. SVGs can be edited in a vector editor or
inserted into slides. The audit is based on one published generator run;
resampling ranges are not uncertainty across independently trained models.

## VS Code workflow

Open this repository folder (`FYP1105-analysis`) in VS Code. The changes are on
`improvements/visual-audit-discrete-terms`. Review Source Control before syncing.
The publish command is:

```bash
git push -u origin improvements/visual-audit-discrete-terms
```
