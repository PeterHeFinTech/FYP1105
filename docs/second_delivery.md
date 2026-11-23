# CreditLens Second Meeting

## Last week updates: 
### 1. Federated Learning (2 parties)
### 2. Diversity
### 3. Privacy and Fidelity 

## 1. What is new, and what is still unfinished?

| Work | Current status | Why it matters |
| --- | --- | --- |
| Generate 10,000 applications with two simulated parties | Completed earlier | We have an output to evaluate. |
| Reproduce the published run's fidelity scores | Completed: 346 defined scores matched; 14 comparisons were undefined | We can trace the analysis back to the same data and split. This is reproducibility, not a quality improvement. |
| Explain the weaknesses visually | Completed: five graphs, in PNG and editable SVG | The supervisor can see what is wrong and why it matters. |
| Add a categorical loan-term option | Implemented | The model can learn observed term choices instead of generating arbitrary decimal months. |
| Test the new option through actual worker training and generation | Passed a small functional test | The implementation runs and preserves the allowed term categories. |
| Add a configurable training seed | Implemented and recorded in run metadata | We can repeat training with different random starts. |
| Show that the new option improves a fully trained model | Not yet completed | We still need a fair comparison with the original method. |


## 2. Federated Learning 

A shared generator takes random noise and an application-outcome label. It produces shared fields and each party’s private fields. Each party encodes its real or generated records locally. The coordinator combines both embeddings with the outcome label and uses a joint discriminator to distinguish real from generated records. Gradients return to the workers and generator.

The original local, outcome-specific field-distribution loss also contributes to training. Loan terms use observed training categories, including reporting tokens.

```mermaid
flowchart TD
    Z[Noise and application outcome] --> G[Shared generator]
    G --> A[Shared and A-specific generated fields]
    G --> B[Shared and B-specific generated fields]
    RA[A real records] --> EA[A local encoder]
    A --> EA
    RB[B real records] --> EB[B local encoder]
    B --> EB
    EA --> D[Coordinator joint discriminator]
    EB --> D
    Y[Application outcome] --> D
    D --> GR[Gradients to workers and generator]
```

The Generator and the Discriminator:

```mermaid
flowchart TB
    subgraph G["GENERATOR"]
        direction TB
        IN["Random noise + Outcome label<br/>64 + 3 values"]
        IN --> G1["Fully connected · 67 → 256<br/>ReLU"]
        G1 --> G2["Fully connected · 256 → 256<br/>ReLU"]
        G2 --> G3["Fully connected · 256 → Encoded fields"]
        G3 --> SYN["Synthetic application"]
    end

    subgraph D["DISCRIMINATOR"]
        direction TB
        INPUT["Real or synthetic application"]
        INPUT --> ENC["Party A and B encoders<br/>Each produces 64 features"]
        ENC --> JOIN["Combine features + Outcome label<br/>131 values"]
        JOIN --> D1["Fully connected · 131 → 128<br/>LeakyReLU"]
        D1 --> D2["Fully connected · 128 → 1"]
        D2 --> OUT["Realness score"]
    end

    SYN --> INPUT
    REAL["Real application"] --> INPUT

    classDef layer fill:#EEF2FF,stroke:#6366F1,color:#1E1B4B;
    classDef data fill:#F0FDFA,stroke:#14B8A6,color:#134E4A;
    classDef result fill:#FFF7ED,stroke:#F97316,color:#7C2D12;

    class G1,G2,G3,ENC,JOIN,D1,D2 layer;
    class IN,SYN,INPUT,REAL data;
    class OUT result;
    style G fill:#FAFAFF,stroke:#6366F1
    style D fill:#F8FAFC,stroke:#64748B
```
### Delivered dataset

| Item | Value |
|---|---|
| Model | Original two-party federated conditional GAN |
| Training records | 27,116 |
| Held-out real records | 6,780 |
| Training budget | 2,000 steps, arranged as 20 rounds of 100 steps |
| Training seed | 42 |
| Generated records | 10,000 |
| Execution | Trained locally on CPU，2 layers, 2000 steps |




### Comment:

`the choice of spliting the datasets`, and `dimension of the encoder(64)` are hard-coded, may not be the best choice. 





# All four graphs below have visualize the fidelity and diversity of the generated data.



## 3. First problem: the model invents fractional loan terms

A loan term is how long the loan lasts. For example, 360 months means 30 years.

The original decoder treats this as a continuous number. That allows decimal values such as **359.6 months**
![Loan-term validity and the concentration at 360 months](../outputs/federated_audit/loan_term_validity.png)



## 4. Second problem: realistic values do not always fit together

An income can look reasonable. A property price can also look reasonable. But their relationship may still be wrong.

![Real and synthetic cross-party financial correlations](../outputs/federated_audit/cross_party_correlations.png)
![Some correlations of certain features](../resources/corre.png)

### How to read this graph

The vertical axis is the correlation of two features, it measures how strongly two quantities tend to rise together. 

- Near **1**: larger values of one generally accompany larger values of the other.
- Near **0**: little consistent upward or downward ranking relationship.
- Near **-1**: larger values of one generally accompany smaller values of the other.

The target is to match the blue bar.

For originated loans, income/property-value correlation falls from **0.611 in real data to 0.333 in synthetic data**. Loan amount/property value changes from **0.435 to 0.481**. The model preserves some relationships better than others.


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

## 6. Fourth Observation: the range of financial situations changes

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





