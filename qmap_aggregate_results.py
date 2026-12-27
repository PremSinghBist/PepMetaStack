import pandas as pd
from pathlib import Path

ROOT = Path("results/qmap")
INPUT = ROOT / "official_metric_audit.csv"

df = pd.read_csv(INPUT)

endpoints = [
    "ecoli",
    "saureus",
    "paeruginosa",
    "hc50"
]

metrics = [
    "Pearson_R",
    "Spearman_R",
    "Kendall_Tau",
    "RMSE",
    "MAE",
    "R2"
]

assert len(df) == 20
assert df.groupby("Endpoint")["Fold"].nunique().eq(5).all()
assert not df[metrics].isna().any().any()

summary = []

for endpoint in endpoints:

    subset = df[df["Endpoint"] == endpoint]

    row = {"Endpoint": endpoint}

    for metric in metrics:
        row[f"{metric}_mean"] = subset[metric].mean()
        row[f"{metric}_sd"] = subset[metric].std(ddof=1)

    summary.append(row)

result = pd.DataFrame(summary)

result.to_csv(
    ROOT / "qmap_fivefold_summary.csv",
    index=False
)

labels = {
    "ecoli": r"\textit{E. coli} MIC",
    "saureus": r"\textit{S. aureus} MIC",
    "paeruginosa": r"\textit{P. aeruginosa} MIC",
    "hc50": r"HC$_{50}$"
}

headers = [
    r"\textbf{Endpoint}",
    r"\textbf{Pearson $r \uparrow$}",
    r"\textbf{Spearman $\rho \uparrow$}",
    r"\textbf{Kendall $\tau \uparrow$}",
    r"\textbf{RMSE $\downarrow$}",
    r"\textbf{MAE $\downarrow$}",
    r"\textbf{$R^2 \uparrow$}"
]

latex = [
    r"\begin{table*}[htbp]",
    r"\centering",
    r"\caption{Five-fold QMAP benchmark performance. "
    r"Values represent mean $\pm$ sample standard deviation "
    r"across the five official test splits.}",
    r"\label{tab:qmap_pepmetastack_results}",
    r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabularx}{\textwidth}{l*{6}{>{\centering\arraybackslash}X}}",
    r"\hline",
    " & ".join(headers) + r" \\",
    r"\hline"
]

for _, row in result.iterrows():

    endpoint = row["Endpoint"]

    values = []

    for metric in metrics:
        mean = row[f"{metric}_mean"]
        sd = row[f"{metric}_sd"]

        values.append(
            rf"${mean:.4f} \pm {sd:.4f}$"
        )

    latex.append(
        labels[endpoint] + " & " +
        " & ".join(values) + r" \\"
    )

latex.extend([
    r"\hline",
    r"\end{tabularx}",
    r"\end{table*}"
])

tex_path = ROOT / "qmap_fivefold_summary.tex"
tex_path.write_text("\n".join(latex) + "\n")

print("\nFive-fold summary:")
print(result.to_string(index=False))

print("\nSaved:")
print(ROOT / "qmap_fivefold_summary.csv")
print(tex_path)
