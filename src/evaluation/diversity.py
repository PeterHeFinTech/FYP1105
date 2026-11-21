"""Audit the published Delaware vertical split GAN against its original holdout."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = {"1": "Originated", "2": "Approved, not accepted", "3": "Denied"}
MONEY = {
    "income": "Income ($000)",
    "loan_amount": "Loan amount ($000)",
    "property_value": "Property value ($000)",
}
PAIRS = [
    ("loan_type", "occupancy_type"),
    ("loan_purpose", "county_code"),
    ("lei", "census_tract"),
]
COLORS = ["#284d70", "#c26030"]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution_gap(a, b):
    p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return p.subtract(q, fill_value=0).abs().sum() / 2


def coverage(a, b):
    """Fraction of reference categories and reference probability mass represented in b."""
    p = a.value_counts(normalize=True)
    found = p.index.isin(b.unique())
    return found.mean(), p[found].sum()


def effective_levels(s):
    p = s.value_counts(normalize=True)
    return np.exp(-np.dot(p, np.log(p)))


def number(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def numerical(rows, a, b, action, field):
    x, y = number(a).dropna(), number(b).dropna()
    item = dict(
        action=action,
        field=field,
        real_n=len(x),
        synthetic_n=len(y),
        real_missing=1 - len(x) / len(a),
        synthetic_missing=1 - len(y) / len(b),
    )
    item["ks"] = (
        ks_2samp(x, y, method="asymp").statistic if len(x) and len(y) else np.nan
    )
    for prefix, vals in [("real", x), ("synthetic", y)]:
        q = vals.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        item.update({f"{prefix}_p{int(100*k):02d}": v for k, v in q.items()})
        item[prefix + "_iqr"] = q[0.75] - q[0.25]
        item[prefix + "_variance"] = vals.var(ddof=1)
        item[prefix + "_max"] = vals.max()
        if field == "loan_term":
            item[prefix + "_fractional_terms"] = int((vals % 1 != 0).sum())
            item[prefix + "_360_month_terms"] = int((vals == 360).sum())
    for stat in ["iqr", "variance"]:
        denom = item["real_" + stat]
        item[stat + "_ratio"] = (
            item["synthetic_" + stat] / denom if denom > 0 else np.nan
        )
    rows.append(item)


def paired_keys(frame, fields):
    # Tuples preserve token boundaries, including empty and exempt codes.
    return pd.Series(list(frame[list(fields)].itertuples(index=False, name=None)))


def calibrated(real, synth, fields, action, rng, repeats):
    if len(fields) == 1:
        a, b = real[fields[0]].reset_index(drop=True), synth[fields[0]].reset_index(
            drop=True
        )
    else:
        a, b = paired_keys(real, fields), paired_keys(synth, fields)
    m = min(len(a) // 2, len(b))
    if m < 2:
        return []
    data = []
    for draw in range(repeats):
        ia = rng.choice(len(a), size=2 * m, replace=False)
        ref, rr = a.iloc[ia[:m]], a.iloc[ia[m:]]
        ss = b.iloc[rng.choice(len(b), size=m, replace=False)]
        for label, sample in [("real_vs_real", rr), ("real_vs_synthetic", ss)]:
            support, mass = coverage(ref, sample)
            data.append(
                dict(
                    action=action,
                    fields=" x ".join(fields),
                    comparison=label,
                    repeat=draw,
                    n=m,
                    category_coverage=support,
                    mass_coverage=mass,
                    tv=distribution_gap(ref, sample),
                )
            )
    return data


def canonical(frame, numeric):
    result = frame.copy()
    for field in numeric:
        v = number(result[field])
        result.loc[v.notna(), field] = v[v.notna()].map(
            lambda x: format(float(x), ".17g")
        )
    return pd.MultiIndex.from_frame(result)


def figures(out, real, syn, calibration, numeric):
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "svg.fonttype": "none"}
    )
    fig, axes = plt.subplots(3, 3, figsize=(8, 6.4), sharex="col")
    for col, (field, title) in enumerate(MONEY.items()):
        scale = 1 if field == "income" else 1000
        for row, (action, label) in enumerate(ACTIONS.items()):
            ax = axes[row, col]
            for offset, (frame, source) in enumerate(
                [(real, "Real holdout"), (syn, "Federated")]
            ):
                vals = (
                    number(frame.loc[frame.action_taken == action, field]).dropna()
                    / scale
                )
                if vals.empty:
                    continue
                lo, q1, med, q3, hi = vals.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
                y = 1 - offset
                ax.hlines(y, lo, hi, color=COLORS[offset], lw=1.4)
                ax.hlines(y, q1, q3, color=COLORS[offset], lw=6)
                ax.plot(
                    med, y, "o", color="white", markeredgecolor=COLORS[offset], ms=5
                )
            ax.set(
                ylim=(-0.65, 1.65),
                yticks=[0, 1],
                yticklabels=["Fed.", "Real"] if col == 0 else [],
            )
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(label.replace(", ", ",\n"))
            ax.grid(axis="x", alpha=0.17)
    fig.tight_layout()
    fig.savefig(out / "numeric_spread.png", dpi=190, bbox_inches="tight")
    fig.savefig(out / "numeric_spread.svg", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.1), sharex=True, sharey=True)
    for ax, (action, label) in zip(axes, ACTIONS.items()):
        vals = numeric[numeric.action == action].set_index("field").loc[list(MONEY)]
        for i, (key, marker) in enumerate(
            [("iqr_ratio", "o"), ("variance_ratio", "D")]
        ):
            ax.scatter(
                vals[key],
                np.arange(3) + (i - 0.5) * 0.16,
                marker=marker,
                color=COLORS[i],
                label=["IQR", "Variance"][i],
                zorder=3,
            )
        ax.axvline(1, color="#818181", linestyle="--", linewidth=1)
        ax.set(
            title=label,
            xscale="log",
            xlim=(0.02, 3),
            ylim=(2.5, -0.5),
            yticks=range(3),
            yticklabels=["Income", "Loan amount", "Property value"],
            xticks=[0.03, 0.1, 0.3, 1, 3],
            xticklabels=[".03", ".1", ".3", "1", "3"],
        )
        ax.grid(axis="x", alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.supxlabel(
        "Synthetic / real dispersion (log scale; 1 = equal spread)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(out / "variance_ratios.png", dpi=190, bbox_inches="tight")
    fig.savefig(out / "variance_ratios.svg", bbox_inches="tight")
    plt.close(fig)
    summary = (
        calibration.groupby(["action", "fields", "comparison"])
        .mass_coverage.agg(
            mid="median",
            low=lambda x: x.quantile(0.025),
            high=lambda x: x.quantile(0.975),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.1), sharey=True)
    keys = ["lei"] + [" x ".join(p) for p in PAIRS]
    for ax, (action, label) in zip(axes, ACTIONS.items()):
        for i, typ in enumerate(["real_vs_real", "real_vs_synthetic"]):
            d = (
                summary[(summary.action == action) & (summary.comparison == typ)]
                .set_index("fields")
                .loc[keys]
            )
            xpos = np.arange(len(keys)) + (i - 0.5) * 0.18
            ax.errorbar(
                xpos,
                d.mid,
                yerr=np.vstack([d.mid - d.low, d.high - d.mid]),
                fmt="o",
                color=COLORS[i],
                capsize=2,
                label=["Real / real", "Real / synthetic"][i],
            )
        ax.set(
            title=label,
            xticks=range(4),
            xticklabels=[
                "Lender",
                "Type ×\noccup.",
                "Purpose ×\ncounty",
                "Lender ×\ntract",
            ],
            ylim=(-0.03, 1.05),
        )
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Reference mass represented")
    axes[-1].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "joint_coverage.png", dpi=190, bbox_inches="tight")
    fig.savefig(out / "joint_coverage.svg", bbox_inches="tight")
    plt.close(fig)

    # Separate validity from distribution shape: rounding is not a fidelity fix.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (action, label) in zip(axes, ACTIONS.items()):
        groups = []
        for frame in (real, syn):
            values = number(frame.loc[frame.action_taken == action, 'loan_term']).dropna()
            groups.append([100 * values.mod(1).ne(0).mean(),
                           100 * values.eq(360).mean()])
        for i, (values, source) in enumerate(zip(groups, ['Real holdout', 'Synthetic'])):
            bars = ax.bar(np.arange(2)+(i-.5)*.34, values, .34,
                          color=COLORS[i], label=source)
            ax.bar_label(bars, fmt='%.1f%%', fontsize=8, padding=3)
        ax.set(title=label, xticks=[0, 1], xticklabels=['Fractional months', 'Exactly 360 months'],
               ylim=(0, 115), ylabel='Share of numerical terms (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Loan-term validity and the 360-month concentration')
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(out / ('loan_term_validity.'+ext), dpi=190, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (action, label) in zip(axes, ACTIONS.items()):
        for i, (frame, source) in enumerate([(real, 'Real holdout'), (syn, 'Synthetic')]):
            rhos=[]
            for field in ['income', 'loan_amount']:
                subset = frame.loc[frame.action_taken == action, [field, 'property_value']].apply(number).dropna()
                rhos.append(subset.corr(method='spearman').iloc[0, 1] if len(subset)>1 else np.nan)
            bars=ax.bar(np.arange(2)+(i-.5)*.34, rhos, .34, color=COLORS[i], label=source)
            ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
        ax.axhline(0, color='gray', lw=.6)
        ax.set(title=label, xticks=[0, 1], xticklabels=['Income / property', 'Loan / property'], ylim=(-1, 1))
    axes[0].set_ylabel('Spearman correlation (pairwise complete)')
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Cross-party financial relationships')
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(out / ('cross_party_correlations.'+ext), dpi=190, bbox_inches='tight')
    plt.close(fig)
    for path in out.glob('*.svg'):
        path.write_text('\n'.join(line.rstrip() for line in
                                  path.read_text(encoding='utf-8').splitlines())+'\n',
                        encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=ROOT / "data/raw/hmda_2024_delaware.csv"
    )
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/federated_full")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs/diversity_federated"
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Rerun the repository's screened real/synthetic classifier comparison",
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least two")
    if args.out.exists():
        parser.error("choose a new output directory")
    archived = json.loads(
        (ROOT / "outputs/benchmark_initial/02_ctgan_synthetic/summary.json").read_text()
    )
    if digest(args.raw) != archived["reference_sha256"]:
        raise ValueError("Raw bytes differ from the published Delaware reference.")
    raw, syn = read(args.raw), read(args.run / "synthetic.csv")
    if (
        set(raw) != set(syn)
        or set(raw.action_taken) != set(ACTIONS)
        or set(syn.action_taken) != set(ACTIONS)
    ):
        raise ValueError(
            "This benchmark requires the full Delaware schema and all three actions."
        )
    train, real = train_test_split(
        raw, test_size=0.2, random_state=42, stratify=raw.action_taken
    )
    syn = syn[real.columns]
    saved = pd.read_csv(args.run / "fidelity_comparison.csv", dtype={"action": str})
    nums = set(saved.loc[saved.metric == "KS", "field"])
    cats = set(saved.loc[saved.metric == "TV", "field"])
    if nums & cats or nums | cats != set(real) - {"action_taken"}:
        raise ValueError(
            "Metric schema must classify every generated feature exactly once."
        )
    num_rows, cat_rows, draws, corrs = [], [], [], []
    rng = np.random.default_rng(42)
    for action in ACTIONS:
        a, b = real[real.action_taken == action], syn[syn.action_taken == action]
        for field in sorted(nums):
            numerical(num_rows, a[field], b[field], action, field)
        for field in sorted(cats):
            x, y = a[field], b[field]
            support, mass = coverage(x, y)
            cat_rows.append(
                dict(
                    action=action,
                    field=field,
                    real_levels=x.nunique(),
                    synthetic_levels=y.nunique(),
                    category_coverage=support,
                    mass_coverage=mass,
                    real_effective=effective_levels(x),
                    synthetic_effective=effective_levels(y),
                    tv=distribution_gap(x, y),
                )
            )
        for fields in [("lei",), *PAIRS]:
            draws.extend(calibrated(a, b, fields, action, rng, args.repeats))
        for left, right in [
            ("loan_amount", "property_value"),
            ("income", "property_value"),
            ("loan_to_value_ratio", "property_value"),
            ("interest_rate", "tract_population"),
        ]:
            for source, frame in [("real", a), ("synthetic", b)]:
                v = frame[[left, right]].apply(number).dropna()
                rho = v.corr(method="spearman").iloc[0, 1] if len(v) > 1 else np.nan
                corrs.append(
                    dict(
                        action=action,
                        left=left,
                        right=right,
                        source=source,
                        n=len(v),
                        rho=rho,
                    )
                )
    num, cat, cal, corr = map(pd.DataFrame, [num_rows, cat_rows, draws, corrs])
    expected = saved.set_index(["action", "field", "metric"]).federated.sort_index()
    measured = pd.concat(
        [
            num.assign(metric="KS", value=num.ks),
            cat.assign(metric="TV", value=cat.tv),
            num.assign(
                metric="missing_rate_gap",
                value=(num.real_missing - num.synthetic_missing).abs(),
            ),
        ]
    )
    actual = measured.set_index(["action", "field", "metric"]).value.sort_index()
    if not actual.index.equals(expected.index) or not np.allclose(
        actual, expected, atol=1e-9, rtol=0, equal_nan=True
    ):
        raise ValueError(
            "Computed split or samples do not reproduce the archived fidelity scores."
        )
    ids = canonical(syn, nums)
    train_ids = canonical(train, nums)
    protocol = dict(
        raw_sha256=digest(args.raw),
        synthetic_sha256=digest(args.run / "synthetic.csv"),
        seed=42,
        repeats=args.repeats,
        train_rows=len(train),
        holdout_rows=len(real),
        synthetic_rows=len(syn),
        actions={
            name: f.action_taken.value_counts().to_dict()
            for name, f in [("real", real), ("synthetic", syn)]
        },
        matched_defined_metrics=int(expected.count()),
        undefined_metrics=int(expected.isna().sum()),
        duplicate_rows_after_first=int(ids.duplicated().sum()),
        exact_training_matches=int(ids.isin(train_ids).sum()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as stage:
        out = Path(stage) / "result"
        out.mkdir()
        for name, df in [
            ("numeric_by_action", num),
            ("categorical_by_action", cat),
            ("coverage_repeats", cal),
            ("correlations", corr),
        ]:
            df.to_csv(out / (name + ".csv"), index=False)
        summary = cal.groupby(["action", "fields", "comparison", "n"])[
            ["category_coverage", "mass_coverage", "tv"]
        ].agg(["median", lambda v: v.quantile(0.025), lambda v: v.quantile(0.975)])
        summary.columns = [
            f"{a}_{b.replace('<lambda_0>','p025').replace('<lambda_1>','p975')}"
            for a, b in summary.columns
        ]
        summary.to_csv(out / "coverage_summary.csv")
        if args.refit:
            work = Path(stage) / "classifier"
            work.mkdir()
            schema = json.loads((args.run / "report.json").read_text())
            shutil.copyfile(args.run / "report.json", work / "report.json")
            shutil.copyfile(args.run / "synthetic.csv", work / "synthetic.csv")
            for side in ["a", "b"]:
                fields = (
                    schema["shared"]
                    + schema["party_" + side + "_private"]
                    + ["action_taken"]
                )
                train[fields].to_csv(
                    work / ("party_" + side + "_train.csv"), index_label="alignment_id"
                )
            real.to_csv(work / "heldout.csv", index=False)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "evaluate_two_party.py"),
                    "--run",
                    str(work.resolve()),
                    "--screen-outcomes",
                ],
                check=True,
            )
            utility = pd.read_csv(work / "tstr_binary.csv")
            denied = real.action_taken.eq("3").sum()
            correct = (utility.Acc * len(real)).round().astype(int)
            utility["denials_detected"] = (
                (utility.Denied_Rec * denied).round().astype(int)
            )
            utility["approvals_called_denied"] = (
                len(real) - denied - (correct - utility.denials_detected)
            )
            utility["denial_precision"] = utility.denials_detected / (
                utility.denials_detected + utility.approvals_called_denied
            )
            utility.to_csv(out / "classifier_refit.csv", index=False)
            shutil.copyfile(
                work / "tstr_protocol.json", out / "classifier_protocol.json"
            )
        protocol["environment"] = {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        }
        protocol["refit"] = args.refit
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
        figures(out, real, syn, cal, num)
        out.rename(args.out)


if __name__ == "__main__":
    main()
