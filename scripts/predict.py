#!/usr/bin/env python3
"""Predict normalized VB weights for one .xmo file with an E3VB_norumer checkpoint."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import math
import os
from pathlib import Path
import sys

import numpy as np
import yaml


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Return average ranks for Spearman without requiring scipy."""

    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.shape[0]:
        end = start + 1
        while end < values.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearmanr_no_scipy(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[0] < 2:
        return float("nan")
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(rx * ry) / denom)


def load_config(config_path: Path):
    from utils import ConfigFactory

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return ConfigFactory(payload).createExperimentConfig()


def chunked(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--xmo")
    source.add_argument("--xmi")
    parser.add_argument("--str", dest="str_path", help="VB structures for --xmi")
    parser.add_argument("--lone-pair-atoms", type=int, nargs="+", metavar="ATOM",
                        help="1-based active lone-pair atom IDs; repeat for multiple orbitals")
    parser.add_argument("--dlvb-reference-atoms", type=int, nargs="+", metavar="ATOM",
                        help="1-based active-electron atom sequence of a checked DLVB reference structure")
    parser.add_argument("--charge", type=int, help="total molecular charge for RDKit")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-chunks", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args()
    if bool(args.xmi) != bool(args.str_path):
        parser.error('--xmi requires --str, which cannot be used with --xmo')
    if args.lone_pair_atoms is not None and args.charge is None:
        parser.error('--lone-pair-atoms requires --charge')
    if args.lone_pair_atoms is not None and args.dlvb_reference_atoms is not None:
        parser.error('choose one active-electron reference method')

    if args.device == "cpu":
        os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    from data.grain_pipeline import GraphPackingAdapter
    from data.processor import UnifiedSampleProcessor
    from data.xmo_builder import XmoFeatureBuilder
    from data.xmo_parser import XmoParser
    from data.xmi_str_parser import XmiStrParser
    from model.end_to_end import EndToEndE3VBModel
    from utils import NNXCheckpointManager

    @nnx.jit
    def predict_step(model, batch):
        prediction, _ = model.forwardWithAux(batch)
        return prediction, batch.targets, batch.sample_mask

    config = load_config(Path(args.config))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"JAX_BACKEND {jax.default_backend()}", flush=True)
    if args.xmi:
        parsed = XmiStrParser(args.xmi, args.str_path).parse()
    else:
        parsed = XmoParser(args.xmo).parse()
    reference_weights = (
        {int(s.vb_index): float(s.lowdin_weight) for s in parsed.structures}
        if args.xmo else None
    )
    # Labels are never passed to preprocessing or the model, even for XMO input.
    parsed = replace(parsed, structures=[replace(s, lowdin_weight=0.0) for s in parsed.structures])
    print(
        "PARSED "
        f"molecule_id={parsed.molecule_id} atoms={len(parsed.atom_symbols)} "
        f"structures={len(parsed.structures)} nao={parsed.nao} nae={parsed.nae}",
        flush=True,
    )

    inactive_override = None
    if int(parsed.nae) > int(parsed.nao):
        if args.dlvb_reference_atoms is not None:
            atoms = args.dlvb_reference_atoms
            pair_count = int(parsed.nae) - int(parsed.nao)
            if len(atoms) != int(parsed.nae) or any(i < 1 or i > len(parsed.atom_numbers) for i in atoms):
                parser.error('invalid DLVB reference atom sequence')
            pairs = list(zip(atoms[::2], atoms[1::2]))
            if any(a != b for a, b in pairs[:pair_count]) or any(a == b for a, b in pairs[pair_count:]):
                parser.error('DLVB reference must be a strictly covalent structure')
            canonical = lambda ps: sorted(tuple(sorted(pair)) for pair in ps)
            reference_pairs = canonical(pairs)
            matching = [s for s in parsed.structures if canonical([
                (int(parsed.atom_from_orb[a, 2]), int(parsed.atom_from_orb[b, 2]))
                for a, b in s.orb_pairs]) == reference_pairs]
            if not matching:
                parser.error('DLVB reference is not among the input VB structures')
            counts = np.bincount(np.asarray(atoms), minlength=len(parsed.atom_numbers) + 1)[1:]
            inactive_override = np.asarray(parsed.atom_numbers, dtype=np.float32) - counts
            print('REFERENCE label_free=1 method=dlvb_covalent atom_sequence=' + str(atoms), flush=True)
        elif args.lone_pair_atoms is None:
            parser.error('NAE > NAO requires --lone-pair-atoms and --charge for label-free inference')
        else:
            from data.inference_reference import build_inactive_reference
            inactive_override, mol = build_inactive_reference(parsed, args.lone_pair_atoms, args.charge)
            print('REFERENCE label_free=1 atom_indices_1based=' + str(args.lone_pair_atoms), flush=True)
            for i, (atom, value) in enumerate(zip(mol.GetAtoms(), inactive_override), 1):
                print(f'REFERENCE_ATOM index={i} element={atom.GetSymbol()} '
                      f'formal_charge={atom.GetFormalCharge()} inactive_feature={value:g}', flush=True)
            for bond in mol.GetBonds():
                print(f'REFERENCE_BOND atoms={bond.GetBeginAtomIdx() + 1},{bond.GetEndAtomIdx() + 1} '
                      f'order={bond.GetBondTypeAsDouble():g}', flush=True)
            print('WARNING RDKit bond orders and active lone-pair assignments must be checked; '
                  'the existing model was trained using a different reference rule.', flush=True)
    elif args.lone_pair_atoms is not None or args.dlvb_reference_atoms is not None:
        parser.error('--lone-pair-atoms applies only to NAE > NAO')
    builder = XmoFeatureBuilder(
        lap_pe_k=int(config.model.atom.lap_pe_k),
        edge_feature_dim=int(config.model.atom.edge_feature_dim),
        inactive_e_override=inactive_override,
    )
    built = builder.build(parsed)
    processor = UnifiedSampleProcessor(config.data)
    processed = processor.buildProcessedMolecule(built, dataset_id="predict")
    chunks = processor.chunkProcessedMolecule(processed)
    adapter = GraphPackingAdapter(
        lap_pe_k=int(config.model.atom.lap_pe_k),
        edge_feature_dim=int(config.model.atom.edge_feature_dim),
    )
    packed_chunks = [adapter.packChunk(chunk) for chunk in chunks]
    print(
        f"PACKED chunks={len(packed_chunks)} max_structures_per_chunk={config.data.max_structures_per_chunk}",
        flush=True,
    )

    rngs = nnx.Rngs(int(config.training.seed))
    model = EndToEndE3VBModel(config=config.model, rngs=rngs)
    metadata = NNXCheckpointManager().load(model, str(Path(args.checkpoint)))
    print(f"CHECKPOINT_LOADED path={args.checkpoint} metadata={metadata}", flush=True)

    predictions: list[float] = []
    targets: list[float] = []
    for batch_id, packed_batch_chunks in enumerate(chunked(packed_chunks, max(1, args.batch_chunks))):
        fixed_bucket_spec = None
        if bool(config.training.fixed_bucket_batching):
            fixed_bucket_spec = adapter.buildFixedBucketSpec(
                chunks=packed_batch_chunks,
                graph_step=int(config.training.fixed_bucket_graph_step),
                static_atom_step=int(config.training.fixed_bucket_static_atom_step),
                atom_step=int(config.training.fixed_bucket_atom_step),
                atom_edge_step=int(config.training.fixed_bucket_atom_edge_step),
                orbital_step=int(config.training.fixed_bucket_orbital_step),
                rumer_edge_step=int(config.training.fixed_bucket_rumer_edge_step),
                active_orbital_step=int(config.training.fixed_bucket_active_orbital_step),
                active_edge_step=int(config.training.fixed_bucket_active_edge_step),
            )
        batch = adapter.packPackedChunkBatch(
            packed_batch_chunks,
            orbital_feature_dim=int(config.model.rumer.orbital_feature_dim),
            fixed_bucket_spec=fixed_bucket_spec,
            molecule_batch_size_target=(
                len(packed_batch_chunks) if fixed_bucket_spec is not None else None
            ),
            dataset_index_per_molecule=[0 for _ in packed_batch_chunks],
        )
        pred, target, mask = predict_step(model, batch)
        pred_np = np.asarray(jax.device_get(pred), dtype=np.float64)
        target_np = np.asarray(jax.device_get(target), dtype=np.float64)
        mask_np = np.asarray(jax.device_get(mask), dtype=np.float64) > 0.5
        predictions.extend(pred_np[mask_np].tolist())
        targets.extend(target_np[mask_np].tolist())
        print(
            f"PREDICT_BATCH batch={batch_id:04d} chunks={len(packed_batch_chunks)} "
            f"structures={int(mask_np.sum())}",
            flush=True,
        )

    if len(predictions) != len(processed.structures):
        raise RuntimeError(
            f"Prediction count mismatch: predictions={len(predictions)} "
            f"structures={len(processed.structures)}"
        )

    pred_arr = np.asarray(predictions, dtype=np.float64)
    if reference_weights is not None:
        true_raw = np.asarray([reference_weights[int(s.vb_index)] for s in processed.structures], dtype=np.float64)
        target_max = float(np.max(true_raw))
        target_arr = true_raw / max(target_max, 1e-12)
        pred_raw = pred_arr * target_max
    else:
        target_arr = np.full_like(pred_arr, np.nan)
        true_raw = np.full_like(pred_arr, np.nan)
        pred_raw = np.full_like(pred_arr, np.nan)
        target_max = float('nan')
    abs_error = np.abs(pred_arr - target_arr)

    parsed_by_index = {int(structure.vb_index): structure for structure in parsed.structures}
    rows = []
    pred_order = np.argsort(-pred_arr)
    rank_by_pos = np.empty(pred_arr.shape[0], dtype=np.int32)
    rank_by_pos[pred_order] = np.arange(1, pred_arr.shape[0] + 1, dtype=np.int32)
    for pos, structure in enumerate(processed.structures):
        parsed_structure = parsed_by_index.get(int(structure.vb_index))
        rows.append(
            {
                "molecule_id": processed.molecule_id,
                "vb_index": int(structure.vb_index),
                "xmo_structure_no": int(structure.vb_index) + 1,
                "rank_pred": int(rank_by_pos[pos]),
                "pred_normalized_weight": float(pred_arr[pos]),
                "pred_raw_weight_est": float(pred_raw[pos]),
                "true_normalized_weight": float(target_arr[pos]),
                "true_raw_weight": float(true_raw[pos]),
                "abs_error_normalized": float(abs_error[pos]),
                "target_max": target_max,
                "structure_string": "" if parsed_structure is None else parsed_structure.structure_string,
            }
        )
    rows.sort(key=lambda row: row["rank_pred"])

    fieldnames = [
        "molecule_id",
        "vb_index",
        "xmo_structure_no",
        "rank_pred",
        "pred_normalized_weight",
        "pred_raw_weight_est",
        "true_normalized_weight",
        "true_raw_weight",
        "abs_error_normalized",
        "target_max",
        "structure_string",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    mae = float(np.mean(abs_error)) if abs_error.size else float("nan")
    spearman = spearmanr_no_scipy(pred_arr, target_arr)
    print(
        "SUMMARY "
        f"output={output_path} structures={len(rows)} "
        f"target_max={target_max:.10g} mae_norm={mae:.10g} spearman={spearman:.10g}",
        flush=True,
    )
    print("TOP10", flush=True)
    for row in rows[:10]:
        print(
            "TOP "
            f"rank={row['rank_pred']} vb_index={row['vb_index']} "
            f"xmo_no={row['xmo_structure_no']} "
            f"pred_norm={row['pred_normalized_weight']:.10g} "
            f"pred_raw={row['pred_raw_weight_est']:.10g} "
            f"true_norm={row['true_normalized_weight']:.10g} "
            f"true_raw={row['true_raw_weight']:.10g} "
            f"abs_err={row['abs_error_normalized']:.10g}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
