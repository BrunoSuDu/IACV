"""Verify the curated submission without dependencies, downloads, or experiments."""
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath

CODE = Path(__file__).resolve().parents[1]
PACKAGE = CODE.parent


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = json.loads((CODE / "configs/submission_manifest.json").read_text(encoding="utf-8"))
    errors = []
    for relative, expected in manifest["file_sha256"].items():
        path = PACKAGE / relative
        if not path.is_file():
            errors.append("Missing selected file: " + relative)
        elif digest(path) != expected:
            errors.append("File hash mismatch: " + relative)
    print(f"Checked {len(manifest['file_sha256'])} distributed files.")

    total = 0
    for path in sorted((CODE / "results/part1-17x40-v1").rglob("part1_raw_results.csv")):
        rows = read_csv(path)
        completion = json.loads((path.parent / "complete.json").read_text(encoding="utf-8"))
        if len(rows) != completion["records"]:
            errors.append("Part 1 record count mismatch: " + str(path.relative_to(CODE)))
        total += len(rows)
    if total != 17138:
        errors.append(f"Expected 17138 Part 1 primary/control rows, got {total}")
    print(f"Part 1: {total} primary/control rows; supplementary FAST/BRIEF stored separately.")
    supplementary = CODE / "results/part1-17x40-v1/supplementary"
    for name, expected in [("fast_parameters.csv", 84), ("brief_sampling.csv", 24)]:
        if len(read_csv(supplementary / name)) != expected:
            errors.append("Supplementary record count mismatch: " + name)

    for name, expected in [("part2-v1", 432), ("part2-my-photos-v2", 144),
                           ("part2-my-photos-v3", 144), ("part2-my-photos-v4", 144)]:
        root = CODE / "results" / name
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        completion = json.loads((root / "complete.json").read_text(encoding="utf-8"))
        runs = read_csv(root / "part2_runs.csv")
        if len(runs) != expected or completion["run_records"] != expected:
            errors.append("Part 2 record count mismatch: " + name)
        for filename, key in [("part2_edges.csv", "edge_records"),
                              ("part2_features.csv", "feature_records"),
                              ("part2_latency.csv", "latency_records")]:
            rows = read_csv(root / filename)
            if len(rows) != completion[key]:
                errors.append("Record count mismatch: " + name + "/" + filename)
            if any(row["run_id"] != completion["run_id"] for row in rows):
                errors.append("Run identity mismatch: " + name + "/" + filename)
        if any(row["run_id"] != completion["run_id"] for row in runs):
            errors.append("Panorama run identity mismatch: " + name)
        for old_path, expected_digest in metadata["inputs_sha256"].items():
            key = PureWindowsPath(old_path)
            if name == "part2-v1":
                index = key.parts.index("data")
                local = CODE.joinpath(*key.parts[index:])
            else:
                local = CODE / "phone_photo" / key.name
            if not local.is_file() or digest(local) != expected_digest:
                errors.append("Input identity mismatch: " + str(local))
        index = read_csv(root / "included_panoramas.csv")
        known = {row["panorama_file"] for row in runs}
        for row in index:
            if row["panorama_file"] not in known or not (root / row["panorama_file"]).is_file():
                errors.append("Invalid representative panorama: " + name + "/" + row["panorama_file"])
        print(f"{name}: {len(runs)} numerical records; {len(index)} full panoramas included.")

    if errors:
        raise SystemExit("FAILED:\n" + "\n".join(errors))
    print("PASS: selected files, report, record inventories, and all included inputs match.")
    print("HPatches and pretrained weights are intentionally obtained separately; see README.")


if __name__ == "__main__":
    main()
