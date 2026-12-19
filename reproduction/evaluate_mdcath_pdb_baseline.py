#!/usr/bin/env python3
"""Evaluate the Table 3 native-contact baseline using mdCATH domain PDBs."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import mdtraj as md
import numpy as np
import torch

from evaluate_mdcath_table1 import classification_metrics, load_sequence, read_ids


TEMPERATURES = (320, 348, 379, 413, 450)
METRICS = ("balanced_accuracy", "precision", "recall", "f1")


def load_native_contacts(path: Path, protein_id: str, sequence: str) -> np.ndarray:
    with h5py.File(path, "r") as archive:
        domain = archive[protein_id]
        temperatures = sorted(int(key) for key in domain if key.isdecimal())
        if tuple(temperatures) != TEMPERATURES:
            raise ValueError(f"Unexpected temperature groups: {temperatures}")
        pdb = domain["pdbProteinAtoms"][()]
    with NamedTemporaryFile(suffix=".pdb") as temp:
        temp.write(pdb)
        temp.flush()
        structure = md.load_pdb(temp.name, standard_names=True, no_boxchk=True)
    residues = list(structure.topology.residues)
    pdb_sequence = "".join(residue.code or "X" for residue in residues)
    if pdb_sequence != sequence or structure.n_frames != 1:
        raise ValueError(f"PDB sequence/frame mismatch ({len(pdb_sequence)} vs {len(sequence)} residues)")
    distances, pairs = md.compute_contacts(structure, contacts="all", scheme="ca", periodic=False)
    contacting_pairs = pairs[distances[0] < 0.8]
    native = np.zeros((len(sequence), len(sequence)), dtype=bool)
    native[contacting_pairs[:, 0], contacting_pairs[:, 1]] = True
    native[contacting_pairs[:, 1], contacting_pairs[:, 0]] = True
    return native


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ids = read_ids(args.test_csv)
    if len(ids) != 270 or len(set(ids)) != 270:
        raise ValueError("Expected the fixed manifest with 270 unique test IDs")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    skipped = {}
    torch.set_num_threads(1)
    for index, protein_id in enumerate(ids, start=1):
        sample_dir = args.data_dir / protein_id
        structure_path = args.structure_dir / f"mdcath_dataset_{protein_id}.h5"
        try:
            sequence = load_sequence(sample_dir / "consensus.fasta")
            native = load_native_contacts(structure_path, protein_id, sequence)
            labels = torch.load(sample_dir / "dynamic_contacts.pt", map_location="cpu", weights_only=True)
            if tuple(labels.shape) != (len(TEMPERATURES), len(sequence), len(sequence)):
                raise ValueError(f"Unexpected label shape: {tuple(labels.shape)}")
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            skipped[protein_id] = str(error)
            print(f"[{index}/{len(ids)}] Skip {protein_id}: {error}", flush=True)
            continue
        pairs = np.triu_indices(len(sequence), k=1)
        pred = native[pairs]
        for temperature, target in zip(TEMPERATURES, labels.numpy()):
            scores = classification_metrics(target[pairs] > 0.5, pred)
            rows.append(dict(protein_id=protein_id, length=len(sequence), temperature_kelvin=temperature, **scores))
        if index % 10 == 0 or index == len(ids):
            print(f"[{index}/{len(ids)}] {protein_id}", flush=True)

    with (args.output_dir / "per_protein_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("protein_id", "length", "temperature_kelvin", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for temperature in TEMPERATURES:
        cohort = [row for row in rows if row["temperature_kelvin"] == temperature]
        metrics = {}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in cohort])
            metrics[metric] = {
                "mean": float(values.mean()) if len(values) else None,
                "sem": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
            }
        summary[temperature] = {"n": len(cohort), **metrics}
    result = {
        "structure_dir": str(args.structure_dir.resolve()),
        "structure_field": "pdbProteinAtoms",
        "test_csv": str(args.test_csv.resolve()),
        "scope": "upper triangle without diagonal",
        "contact_definition": "MDTraj all C-alpha pairs, nonperiodic distance < 0.8 nm",
        "expected_samples": len(ids),
        "skipped": skipped,
        "results": summary,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Scored {len(ids) - len(skipped)}/{len(ids)} samples.")
    if not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
