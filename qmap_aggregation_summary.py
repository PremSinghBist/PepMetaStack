import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/qmap_aggregation")

ENDPOINTS = [
    "ecoli",
    "saureus",
    "paeruginosa",
    "hc50"
]

BASE_MODELS = [
    "svr",
    "extra_trees",
    "hist_gb",
    "knn",
    "mlp"
]

MAIN_METHODS = [
    "Best individual (validation-selected)",
    "Uniform average",
    "Optimized weighted average",
    "PepMetaStack (Ridge)"
]

METRICS = [
    "Pearson_R",
    "Spearman_R",
    "Kendall_Tau",
    "RMSE",
    "MAE",
    "R2"
]

METHOD_LABELS = {
    "Best individual (validation-selected)": "Best individual",
    "Uniform average": "Uniform average",
    "Optimized weighted average": "Optimized weighted average",
    "PepMetaStack (Ridge)": "PepMetaStack (Ridge)",
    "svr": "SVR",
    "extra_trees": "ExtraTrees",
    "hist_gb": "HistGB",
    "knn": "KNN",
    "mlp": "MLP"
}

ENDPOINT_LABELS = {
    "ecoli": r"\textit{E. coli} MIC",
    "saureus": r"\textit{S. aureus} MIC",
    "paeruginosa": r"\textit{P. aeruginosa} MIC",
    "hc50": r"HC$_{50}$"
}

# --------------------------------------------------
# 1. Load officially audited results
# --------------------------------------------------

audit = pd.read_csv(
    ROOT / "official_aggregation_audit.csv"
)

assert len(audit) == 160
assert not audit[METRICS].isna().any().any()

for endpoint in ENDPOINTS:
    for fold in range(5):

        subset = audit[
            (audit["Endpoint"] == endpoint) &
            (audit["Fold"] == fold)
        ]

        assert len(subset) == 8
        assert set(subset["Method"]) == (
            set(BASE_MODELS) |
            {
                "Uniform average",
                "Optimized weighted average",
                "PepMetaStack (Ridge)"
            }
        )

# --------------------------------------------------
# 2. Identify best individual learner per fold
# --------------------------------------------------

best_rows = []
selection_rows = []

for endpoint in ENDPOINTS:
    for fold in range(5):

        folder = ROOT / endpoint / f"fold_{fold}"

        with open(folder / "comparison_metrics.json") as f:
            report = json.load(f)

        best_model = report[
            "best_single_model_selected_on_validation"
        ]

        assert best_model in BASE_MODELS

        selected = audit[
            (audit["Endpoint"] == endpoint) &
            (audit["Fold"] == fold) &
            (audit["Method"] == best_model)
        ]

        assert len(selected) == 1

        row = selected.iloc[0].copy()
        row["Method"] = (
            "Best individual (validation-selected)"
        )

        best_rows.append(row)

        selection_rows.append({
            "Endpoint": endpoint,
            "Fold": fold,
            "Selected_model": best_model
        })

best_df = pd.DataFrame(best_rows)

selection_df = pd.DataFrame(selection_rows)

selection_df.to_csv(
    ROOT / "best_individual_selection.csv",
    index=False
)

# --------------------------------------------------
# 3. Construct main and supplementary datasets
# --------------------------------------------------

main_methods_df = audit[
    audit["Method"].isin([
        "Uniform average",
        "Optimized weighted average",
        "PepMetaStack (Ridge)"
    ])
]

main_df = pd.concat(
    [best_df, main_methods_df],
    ignore_index=True
)

supplementary_df = audit[
    audit["Method"].isin(BASE_MODELS)
].copy()

# --------------------------------------------------
# 4. Calculate mean and sample SD
# --------------------------------------------------

def summarize(data, methods):

    rows = []

    for endpoint in ENDPOINTS:

        for method in methods:

            subset = data[
                (data["Endpoint"] == endpoint) &
                (data["Method"] == method)
            ]

            assert len(subset) == 5, (
                f"Expected five folds: {endpoint}, {method}"
            )

            row = {
                "Endpoint": endpoint,
                "Method": method
            }

            for metric in METRICS:

                row[f"{metric}_mean"] = subset[
                    metric
                ].mean()

                row[f"{metric}_sd"] = subset[
                    metric
                ].std(ddof=1)

            rows.append(row)

    return pd.DataFrame(rows)


main_summary = summarize(
    main_df,
    MAIN_METHODS
)

individual_summary = summarize(
    supplementary_df,
    BASE_MODELS
)

main_summary.to_csv(
    ROOT / "aggregation_main_summary.csv",
    index=False
)

individual_summary.to_csv(
    ROOT / "aggregation_individual_summary.csv",
    index=False
)

# --------------------------------------------------
# 5. Generate LaTeX tables
# --------------------------------------------------

def generate_latex(data, methods, filename, caption, label):

    headers = [
        r"\textbf{Endpoint}",
        r"\textbf{Method}",
        r"\textbf{Pearson $r \uparrow$}",
        r"\textbf{Spearman $\rho \uparrow$}",
        r"\textbf{Kendall $\tau \uparrow$}",
        r"\textbf{RMSE $\downarrow$}",
        r"\textbf{MAE $\downarrow$}",
        r"\textbf{$R^2 \uparrow$}"
    ]

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabularx}{\textwidth}{ll*{6}{>{\centering\arraybackslash}X}}",
        r"\hline",
        " & ".join(headers) + r" \\",
        r"\hline"
    ]

    for endpoint in ENDPOINTS:

        for method in methods:

            row = data[
                (data["Endpoint"] == endpoint) &
                (data["Method"] == method)
            ].iloc[0]

            values = []

            for metric in METRICS:

                mean = row[f"{metric}_mean"]
                sd = row[f"{metric}_sd"]

                values.append(
                    rf"${mean:.4f} \pm {sd:.4f}$"
                )

            lines.append(
                ENDPOINT_LABELS[endpoint]
                + " & "
                + METHOD_LABELS[method]
                + " & "
                + " & ".join(values)
                + r" \\"
            )

        lines.append(r"\hline")

    lines.extend([
        r"\end{tabularx}",
        r"\end{table*}"
    ])

    (ROOT / filename).write_text(
        "\n".join(lines) + "\n"
    )


generate_latex(
    main_summary,
    MAIN_METHODS,
    "aggregation_main_table.tex",
    "Comparison of PepMetaStack with individual-model selection "
    "and conventional prediction aggregation strategies under "
    "the five-fold homology-aware QMAP evaluation. Values represent "
    "mean $\\pm$ sample standard deviation across five test splits. "
    "The best individual learner was selected independently for "
    "each fold using validation RMSE.",
    "tab:qmap_aggregation_comparison"
)

generate_latex(
    individual_summary,
    BASE_MODELS,
    "aggregation_supplementary_table.tex",
    "Individual base-learner performance across the five "
    "homology-aware QMAP test splits. Values represent mean "
    "$\\pm$ sample standard deviation.",
    "tab:qmap_individual_learners"
)

# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\nMAIN COMPARISON")
print(main_summary.to_string(index=False))

print("\nINDIVIDUAL LEARNERS")
print(individual_summary.to_string(index=False))

print("\nBest individual learner selections:")
print(selection_df.to_string(index=False))

print("\nSaved files:")
for filename in [
    "aggregation_main_summary.csv",
    "aggregation_individual_summary.csv",
    "aggregation_main_table.tex",
    "aggregation_supplementary_table.tex",
    "best_individual_selection.csv"
]:
    print(ROOT / filename)

print("\nAggregation summary completed successfully.")
