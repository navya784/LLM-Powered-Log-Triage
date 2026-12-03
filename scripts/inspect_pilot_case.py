
from pathlib import Path
import pandas as pd

root = Path("data/rcaeval_pilot/incident_001")

for filename in ["logs.parquet", "traces.parquet"]:
    path = root / filename
    df = pd.read_parquet(path)

    print(f"\n--- {filename} ---")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string(index=False))

inject_time = int(
    (root / "inject_time.txt").read_text().strip()
)

print("\nFault injection timestamp:", inject_time)
