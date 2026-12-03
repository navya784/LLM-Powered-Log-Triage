
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import json
import shutil

import pandas as pd
from huggingface_hub import HfApi, snapshot_download

REPO_ID = "phamquiluan/RCAEval"
CASE_NAME = "re2ob_checkoutservice_cpu_2"

INDEX_PATH = Path("data/rcaeval_index/cases.parquet")
PILOT_DIR = Path("data/rcaeval_pilot/incident_001")
GROUND_TRUTH_PATH = Path("data/ground_truth/incident_001.json")

REQUIRED_FILES = {
    "logs.parquet",
    "traces.parquet",
    "inject_time.txt",
}


def main():
    # Validate the selected incident.
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"Index not found: {INDEX_PATH}")

    index = pd.read_parquet(INDEX_PATH)
    matches = index[index["case"] == CASE_NAME]

    if len(matches) != 1:
        raise ValueError("Case must appear exactly once in the index.")

    row = matches.iloc[0]

    if row["dataset"] != "RE2-OB":
        raise ValueError("Unexpected dataset suite.")

    if not bool(row["has_logs"]) or not bool(row["has_traces"]):
        raise ValueError("Case must contain logs and traces.")

    # Discover the actual paths in the remote repository.
    print("Inspecting remote RCAEval repository...")

    api = HfApi()
    repo_files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset",
    )

    case_paths = [
        path for path in repo_files
        if CASE_NAME in PurePosixPath(path).parts
    ]

    print("Remote files matching selected case:")
    for path in case_paths:
        print(" ", path)

    # Require exactly one copy of each required file.
    selected_paths = {}

    for filename in REQUIRED_FILES:
        matches = [
            path for path in case_paths
            if PurePosixPath(path).name == filename
        ]

        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one {filename}; found: {matches}"
            )

        selected_paths[filename] = matches[0]

    if PILOT_DIR.exists() and any(PILOT_DIR.iterdir()):
        raise FileExistsError(
            f"{PILOT_DIR} is not empty. Inspect it before replacing."
        )

    if GROUND_TRUTH_PATH.exists():
        raise FileExistsError(
            f"{GROUND_TRUTH_PATH} already exists. Inspect it first."
        )

    # Download only the discovered files into a temporary directory.
    with TemporaryDirectory(prefix="rcaeval_download_") as temp:
        temp_dir = Path(temp)

        print("\nDownloading selected telemetry files...")

        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            allow_patterns=list(selected_paths.values()),
            local_dir=str(temp_dir),
        )

        # Verify every download before declaring success.
        downloaded = {}

        for filename, remote_path in selected_paths.items():
            local_path = temp_dir.joinpath(
                *PurePosixPath(remote_path).parts
            )

            if not local_path.is_file():
                raise FileNotFoundError(
                    f"Download missing: {remote_path}"
                )

            if local_path.stat().st_size == 0:
                raise ValueError(
                    f"Downloaded file is empty: {remote_path}"
                )

            downloaded[filename] = local_path

            print(
                f"Verified {filename}: "
                f"{local_path.stat().st_size:,} bytes"
            )

        # Copy verified telemetry into the anonymized incident folder.
        PILOT_DIR.mkdir(parents=True, exist_ok=True)

        for filename, source in downloaded.items():
            shutil.copy2(source, PILOT_DIR / filename)

    # Keep ground truth outside the LLM input directory.
    ground_truth = {
        "incident_id": "incident_001",
        "dataset": "RCAEval",
        "suite": "RE2-OB",
        "source_case": CASE_NAME,
        "root_cause_service": str(row["root_cause_service"]),
        "fault": str(row["fault"]),
        "ground_truth_source": "RCAEval cases.parquet",
    }

    GROUND_TRUTH_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    GROUND_TRUTH_PATH.write_text(
        json.dumps(ground_truth, indent=2),
        encoding="utf-8",
    )

    print("\nDownload completed and verified.")
    print("Telemetry:", PILOT_DIR)
    print("Ground truth:", GROUND_TRUTH_PATH)


if __name__ == "__main__":
    main()
