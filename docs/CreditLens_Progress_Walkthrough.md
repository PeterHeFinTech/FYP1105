# CreditLens: an easy walkthrough of our latest progress

**Updated: 21 November 2026**

> **The key message:** We have a working system that creates fictional mortgage applications. We have now checked its weaknesses more carefully, made those weaknesses visible in five graphs, and implemented one possible fix. The fix passes a small functional test; a full experiment is still needed to prove that it improves data quality.

## 1. What are we trying to do?

Imagine making practice material for a mortgage analyst. The people are fictional, but their incomes, loans and properties should fit together like real applications.

That is our goal: **useful, realistic synthetic mortgage data**. “Synthetic” simply means generated rather than taken directly from an actual application.

Eventually, several institutions could help train the system. One might hold loan details and another property details. Our current experiment simulates two parties holding different columns for the **same applications**. It uses public Delaware data, runs on one computer, and assumes the records are already matched. It does not yet establish privacy protection for real bank customers.

## 2. What is new, and what is still unfinished?

| Work | Current status | Why it matters |
| --- | --- | --- |
| Generate 10,000 applications with two simulated parties | Completed earlier | We have an output to evaluate. |
| Reproduce the published run's fidelity scores | Completed: 346 defined scores matched; 14 comparisons were undefined | We can trace the analysis back to the same data and split. This is reproducibility, not a quality improvement. |
| Explain the weaknesses visually | Completed: five graphs, in PNG and editable SVG | The supervisor can see what is wrong and why it matters. |
| Add a categorical loan-term option | Implemented | The model can learn observed term choices instead of generating arbitrary decimal months. |
| Test the new option through actual worker training and generation | Passed a small functional test | The implementation runs and preserves the allowed term categories. |
| Add a configurable training seed | Implemented and recorded in run metadata | We can repeat training with different random starts. |
| Show that the new option improves a fully trained model | Not yet completed | We still need a fair comparison with the original method. |

**All five graphs below evaluate the previously published model. They are new analysis and visualization, not results from a fully retrained improved model.**

## 3. First problem: the model invents fractional loan terms

A loan term is how long the loan lasts. For example, 360 months means 30 years.

The original decoder treats this as a continuous number. That allows decimal values such as **359.6 months**—an illustrative example of the problem, not a quoted generated record.

![Loan-term validity and the concentration at 360 months](../outputs/federated_audit/loan_term_validity.png)

### How to read this graph

- Each panel represents one application outcome.
- Blue means real applications; orange means synthetic applications.
- The first pair of bars asks: **what percentage of numerical terms have fractional months?** Lower is better for this dataset.
- The second pair asks: **what percentage are exactly 360 months?** The synthetic bar should resemble the real bar; higher is not automatically better.
- These percentages exclude missing or nonnumeric terms.

### What it tells us

Among originated loans, all **7,038 numerical synthetic terms** were fractional. The real numerical terms were whole months. About **75.2%** of real numerical terms were exactly 360 months, but none of the synthetic terms were exactly 360.

**Meeting takeaway:** “The model misses a basic contractual pattern. This gives us a specific, understandable problem to fix.”

### What we changed

We added `--categorical-loan-term`. With this option, the model learns from the term categories found in its training data, including missing/exempt reporting tokens. For example, if the observed choices are 180 months, 360 months and an exempt token, it learns to choose among those categories.

The original continuous option remains available for comparison.

| What the fix can do | What it still needs to learn |
| --- | --- |
| Restrict generated terms to observed training categories | How often each term should occur |
| Preserve reporting tokens | Which term belongs with which income, loan and property |
| Avoid inventing decimal terms when numerical training categories are whole months | Whether overall realism and classifier performance improve |

We ran one training step with two workers on a **36-row artificial fixture**, then generated **48 rows**. The test passed: output terms stayed within the observed categories, the row count and columns were correct, and the encoding choice and seed were recorded.

**This confirms functionality. It is not evidence that a fully trained model is now better.**

## 4. Second problem: realistic values do not always fit together

An income can look reasonable. A property price can also look reasonable. But their relationship may still be wrong.

![Real and synthetic cross-party financial correlations](../outputs/federated_audit/cross_party_correlations.png)

### How to read this graph

The vertical axis measures how strongly two quantities tend to rise together. It is called **Spearman correlation**:

- Near **1**: larger values of one generally accompany larger values of the other.
- Near **0**: little consistent upward or downward ranking relationship.
- Near **-1**: larger values of one generally accompany smaller values of the other.

The target is to match the blue bar, not to make every correlation larger. Only records with numerical values for both quantities contribute to each calculation.

For originated loans, income/property-value correlation falls from **0.611 in real data to 0.333 in synthetic data**. Loan amount/property value changes from **0.435 to 0.481**. The model preserves some relationships better than others.

**Meeting takeaway:** “The individual fields can look plausible while their relationships remain distorted. This matters because the fields come from different parties.”

## 5. Third problem: some lender–location combinations disappear

Here we ask whether generated data includes the kinds of combinations that appear in real data—for example, a particular lender serving a particular census tract, which is a small geographic area.

![Coverage of lenders and cross-party combinations](../outputs/federated_audit/joint_coverage.png)

### How to read this graph

The evaluator takes a real reference sample. It checks what share of its records have a category or combination that also occurs in another sample.

- **Real / real** compares it with another real sample: our practical baseline.
- **Real / synthetic** compares it with a generated sample of the same size.
- A point at **0.30** means 30% of reference records have their category or combination represented.
- The short vertical lines show the range across repeated sample draws. They do not show uncertainty across separately trained models.

| Lender–tract combinations | Real / real | Real / synthetic | Gap |
| --- | ---: | ---: | ---: |
| Originated loans | 30.0% | 21.0% | 9.0 percentage points |
| Denied applications | 18.6% | 13.2% | 5.4 percentage points |

Why is the real baseline also low? Many combinations are rare, so they can disappear even when we take another genuine sample. It would be unfair to expect the synthetic sample to reach 100% here.

**Meeting takeaway:** “Even after allowing for rare combinations, synthetic data covers less of the real pattern.”

## 6. Fourth problem: the range of financial situations changes

We want variety that resembles reality. A large number of different rows does not guarantee that.

![Financial distributions by application outcome](../outputs/federated_audit/numeric_spread.png)

### How to read this graph

- Each column is a financial variable; each row is an application outcome.
- “Fed.” means the published two-party synthetic sample.
- The circle marks the **median**, the middle value.
- The thick line covers the **middle half** of the values.
- The thin line spans the 5th to 95th percentiles, excluding the most extreme 5% at each end.
- Amounts are in **thousands of US dollars**. Compare real and synthetic within the same column.

For denied applications:

| Measure | Real | Synthetic | Plain-English meaning |
| --- | ---: | ---: | --- |
| Loan-amount middle-half width | $202,500 | $160,000 | The central loan amounts are less spread out. |
| Income middle-half width | $70,000 | $102,000 | The central incomes are more spread out. |

The width of the middle half is called the **interquartile range**, or IQR.

**Meeting takeaway:** “The model does not simply have too little variety everywhere. It narrows some quantities and widens others.”

## 7. Why we also check extreme values

![Synthetic-to-real ratios of IQR and variance](../outputs/federated_audit/variance_ratios.png)

### How to read this graph

The plotted ratio is **synthetic spread divided by real spread**:

- **1** means the two spreads match on that measure.
- **Below 1** means the synthetic values are less spread out.
- **Above 1** means they are more spread out.

IQR measures the middle half. **Variance** is another measure of spread that reacts much more strongly to extreme values. The axis is logarithmic: equal distances represent equal multiplication factors, not equal additions. Ratios are left undefined when real spread is zero.

For originated property values, the synthetic IQR is about **1.13 times** the real IQR, but its variance is only **0.028 times** the real variance.

This means the middle can look fairly similar while the extreme end differs greatly. The real holdout includes some exceptionally expensive properties, making variance especially sensitive to those few records.

**Meeting takeaway:** “We should inspect both ordinary cases and extremes before calling the data realistic.”

## 8. What should happen next?

1. **Train the original and categorical-term versions fairly.** Use the same training records, training budget and output size.
2. **Check both validity and frequency.** Are terms whole months? Does the proportion at 360 months match? Are uncommon terms preserved?
3. **Check for side effects.** Recheck financial distributions, cross-party relationships and classifier usefulness.
4. **Repeat with several training seeds.** A seed sets the random starting conditions. Several runs help reveal whether a result is reliable or lucky.
5. **Then consider another party and another dataset.** Privacy evaluation remains a separate requirement before private bank data is involved.

We have not yet implemented a targeted fix for lender–tract coverage. That remains an experiment to design with the supervisor.

## 9. A short script for the supervisor meeting

> “Our latest progress is a reproducible quality audit, clearer visual evidence, and one implemented model change. We reproduced 346 defined fidelity scores for the published two-party model. The graphs reveal fractional loan terms, weaker income–property relationships, and missing lender–location combinations. We added a categorical loan-term option and verified that it works in a small training test. Next, we need full comparisons across several training seeds to see whether it improves realism without damaging other relationships or usefulness.”

## 10. Where to find everything

| File | What it contains |
| --- | --- |
| [Audit protocol](../outputs/federated_audit/protocol.json) | Input fingerprints, sample sizes, metric checks and environment |
| [Numerical results](../outputs/federated_audit/numeric_by_action.csv) | Spread, percentiles, missingness and loan-term counts |
| [Correlation results](../outputs/federated_audit/correlations.csv) | Relationships between financial variables |
| [Coverage results](../outputs/federated_audit/coverage_summary.csv) | Real/real and real/synthetic comparisons |
| [Editable PowerPoint](presentations/CreditLens_Supervisor_Editable.pptx) | Four meeting slides with editable text and shapes |
| [Implementation and commands](model_improvements.md) | Model option, test command and reproduction notes |

The graphs also have `.svg` versions beside their `.png` versions for editing.

**Reading in VS Code:** Open this Markdown file and press **Ctrl+Shift+V** to preview it with its graphs. Keep the `docs` and `outputs` folders in their existing relative locations. If using the downloadable package, extract the whole ZIP first.

**Team working branch:** `main`. The repository copy containing this work is `C:\Users\28401\Documents\ChatGPT\FYP\FYP1105-analysis`. Publishing requires `git push origin main` from that copy; a different Desktop checkout will not automatically contain these commits.
