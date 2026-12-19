"""Evaluate ATLAS or mdCATH extensions with the shared Table 1 metrics."""

import argparse
import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from evaluate_mdcath_table1 import (
    ESMDynamic, batch_encode_sequences, classification_metrics, gpu_snapshot,
    load_sequence, metrics, read_ids, summarize,
)


def atlas_samples(path):
    with zipfile.ZipFile(path) as archive:
        manifest = list(csv.DictReader(archive.read("atlas_test.csv").decode().splitlines()))
        if len({row["name"] for row in manifest}) != len(manifest) or len(manifest) != 82:
            raise ValueError("Expected 82 unique ATLAS samples")
        with tarfile.open(fileobj=io.BytesIO(archive.read("atlas_test.tar.xz"))) as labels:
            for row in sorted(manifest, key=lambda item: -int(item["seqlen"])):
                protein_id = row["name"]
                matrices = [
                    np.load(io.BytesIO(labels.extractfile(f"{protein_id}_{suffix}.npy").read()))
                    for suffix in ("dyn_cont", "freq")
                ]
                yield protein_id, row["seqres"], *(matrix[None] for matrix in matrices)


def mdcath_samples(data_dir, manifest, native):
    ids = read_ids(manifest)
    if len(ids) != 270 or len(set(ids)) != 270:
        raise ValueError("Expected 270 unique mdCATH test samples")
    for protein_id in ids:
        sample = data_dir / protein_id
        sequence = load_sequence(sample / "consensus.fasta")
        targets = torch.load(sample / "dynamic_contacts.pt", map_location="cpu", weights_only=True).numpy()
        occupancy = None if native else torch.load(
            sample / "frequency.pt", map_location="cpu", weights_only=True
        ).numpy()
        yield protein_id, sequence, targets, occupancy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("atlas", "temperatures", "esmfold"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--atlas-archive", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atlas-index", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    atlas = args.experiment == "atlas"
    native = args.experiment == "esmfold"
    gpu = gpu_snapshot(args.gpu)
    minimum = 16384 if atlas else 13000
    if gpu["memory_free_mib"] < minimum:
        raise SystemExit(f"GPU has less than {minimum} MiB free")
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    model = ESMDynamic(heads_to_load=[] if native else ["dynamic", "frequency"])
    if not native:
        state = torch.load(args.weights, map_location="cpu", weights_only=False)
        load = model.load_state_dict(state.get("model_state_dict", state), strict=False)
        if any(not key.startswith("esmfold.") and key != "dummy_buffer" for key in load.missing_keys):
            raise ValueError(f"Incomplete weights: {load.missing_keys}")
        if any(not key.startswith("heads.kinetic.") for key in load.unexpected_keys):
            raise ValueError(f"Unexpected weights: {load.unexpected_keys}")
    chunk = 64 if atlas else 128
    model.set_chunk_size(chunk)
    model.eval().cuda()
    samples = atlas_samples(args.atlas_archive) if atlas else mdcath_samples(args.data_dir, args.test_csv, native)
    temperatures = (args.atlas_index,) if atlas else (320, 348, 379, 413, 450)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode(), (args.output / "per_protein_metrics.csv").open("w", newline="") as stream:
        writer = None
        for protein_id, sequence, targets, occupancy in samples:
            expected = (len(temperatures), len(sequence), len(sequence))
            if targets.shape != expected or (occupancy is not None and occupancy.shape != expected):
                raise ValueError(f"{protein_id}: unexpected label shape")
            encoded, mask, indices, _, _ = batch_encode_sequences([sequence])
            base = model.esmfold(encoded.cuda(), mask.cuda(), indices.cuda(), None, 3)
            if native:
                pdb = model.esmfold.output_to_pdb(base)
                prediction = model.compute_native_contacts(pdb)[0].cpu().numpy()
                pairs = np.triu_indices(len(sequence), k=1)
            else:
                base["mask"] = mask.cuda()
                dynamic = dict(base)
                model.heads["dynamic"](dynamic, num_recycles=3)
                probability = dynamic["dynamic_prob"][0].float().cpu().numpy()
                del dynamic
                model.heads["frequency"](base, num_recycles=3)
                frequency = base["frequency_pred"][0].float().cpu().numpy()
            del base
            for index, temperature in enumerate(temperatures):
                output_index = args.atlas_index if atlas else index
                if native:
                    values = classification_metrics(targets[index][pairs] > 0.5, prediction[pairs] > 0)
                else:
                    values = metrics(targets[index], probability[output_index], occupancy[index], frequency[output_index], True)
                row = dict(protein_id=protein_id, condition=temperature, **{f"{key}_upper": value for key, value in values.items()})
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
            stream.flush()
            print(protein_id, len(sequence), torch.cuda.max_memory_allocated() / 1024**2, flush=True)
    summary = {}
    for temperature in temperatures:
        group = [row for row in rows if row["condition"] == temperature]
        if native:
            summary[temperature] = {
                key: {"mean": float(np.mean(values)), "sem": float(np.std(values, ddof=1) / np.sqrt(len(values)))}
                for key in ("balanced_accuracy_upper", "precision_upper", "recall_upper", "f1_upper")
                for values in [[row[key] for row in group]]
            }
        else:
            summary[temperature] = {
                key: {field: value[field] for field in ("n", "mean", "sem")}
                for key, value in summarize(group, "upper").items()
            }
    result = {"gpu": gpu, "chunk_size": chunk, "n_samples": len(rows) // len(temperatures), "results": summary}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
