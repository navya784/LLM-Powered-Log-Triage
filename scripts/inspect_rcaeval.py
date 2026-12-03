
import pandas as pd
from pathlib import Path

index_path = Path("data/rcaeval_index/cases.parquet")

if not index_path.exists():
    raise FileNotFoundError(
        "Download the RCAEval index first."
    )

index = pd.read_parquet(index_path)

cases = index[
    (index["dataset"] == "RE2-OB")
    & index["has_logs"].fillna(False)
    & index["has_traces"].fillna(False)
].copy()

cases = cases.sort_values(
    ["n_logs", "n_traces"],
    ascending=True
)

columns = [
    "case",
    "root_cause_service",
    "fault",
    "n_logs",
    "n_traces",
    "has_root_cause_file"
]

print(f"Eligible incidents: {len(cases)}")
print("\nSmallest 15 incidents:\n")

print(cases[columns].head(15).to_string(index=False))

if not cases.empty:
    print("\nRecommended pilot case:")
    print(cases.iloc[0]["case"])
