"""Reproduce the two simulations or all six chapters from verified local inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src import erp, waves

HERE = Path(__file__).resolve().parent


def verify(data):
    files = json.loads((HERE / "docs/inputs.json").read_text())
    for name, item in files.items():
        with (data / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Unexpected file content for {name}")
    if {
        p.name for p in data.iterdir() if p.suffix in (".csv", ".mat", ".tsv", ".zip")
    } != set(files):
        raise ValueError("Use a dedicated directory containing only the listed inputs.")
    print("Verified", len(files), "source files.")


def compute(data=None):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    out = {}
    if data:
        verify(data)
        from src import dynamics, labels, neural, task, wearable

        out["labels"] = labels.analyze(data / "Deming_etal_data_osf.csv")
        out.update(neural.analyze(data))
        out["device"] = task.run(data)
        out["sensor_flow"], out["sensor_test"] = wearable.wearable(data / "Curated.zip")
        out.update(dynamics.run(data / "0062_neubauer_ts.tsv"))
    out["recovery"], out["erp"] = erp.simulation()
    out["waves"] = waves.experiment()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Directory with the 53 inputs for a full rebuild"
    )
    parser.add_argument(
        "--write", type=Path, help="Optional new directory for the recomputed tables"
    )
    args = parser.parse_args()
    tables = compute(args.data)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        if args.write:
            frame.to_csv(
                args.write / (name + ".tsv"),
                sep="\t",
                index=False,
                float_format="%.12g",
            )
        reference = pd.read_csv(HERE / "results" / (name + ".tsv"), sep="\t")
        pd.testing.assert_frame_equal(
            frame, reference, atol=1e-8, rtol=1e-6, check_dtype=False
        )
        print(name, len(frame), "rows verified")


if __name__ == "__main__":
    main()
