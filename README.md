# E3VB

E3VB predicts relative valence-bond (VB) structure weights using a
structure-conditioned E(3)-equivariant graph neural network.

> Initial code release. Model weights, dataset, split files and example inputs
> are not included. The license and additional reproducibility materials are
> subject to further review.

## Layout

- `model/`: neural network modules.
- `data/`: VB input parsing, graph construction and batching.
- `utils/`: configuration, checkpoint and training utilities.
- `main.py`: training and evaluation entry point.
- `scripts/predict.py`: prediction from an XMO file or XMI/STR pair.
- `configs/main.yaml`: configuration for the paper's main E3VB model.
- `configs/acenes.yaml`: configuration for the linear-acene E3VB model.

The two configurations correspond to different molecule-level partitions and
model checkpoints. Their scientific parameters are retained from the original
experiments; local filesystem paths have been replaced with relative paths.
Split files and checkpoints are not currently included.

## Environment

The original environment used for a CPU inference check has Python 3.10,
JAX/JAXLIB 0.6.2, Flax 0.10.0, Optax 0.2.3, e3nn-jax 0.20.8,
Jraph 0.0.6.dev0, Grain 0.2.3, NumPy 2.2.6, PyYAML 6.0.3 and RDKit
2025.03.6. `requirements.txt` lists broad requirements, not a tested lockfile.
GPU installations require a JAX build compatible with the local CUDA driver.

## Prediction

Run from the repository root after obtaining a compatible checkpoint and XMO
input. The following is a command template, not a bundled example:

```bash
python scripts/predict.py --project-root . --config configs/main.yaml \
  --checkpoint checkpoints/main.pkl --xmo path/to/molecule.xmo \
  --output predictions/result.csv --device cpu
```

For an XMI input, provide `--xmi path/to/input.xmi --str path/to/structures.str`
instead of `--xmo`. Run `python scripts/predict.py --help` for the available
arguments. For active electron count greater than active orbital count, supply
a checked active lone-pair assignment and charge, or a checked covalent
reference atom sequence. See the command-line help for the required options.

For XMO input the parser reads reference weights, if present, for post-prediction
evaluation. They are set to zero before graph construction and model inference.
`pred_normalized_weight` is the direct model prediction on the training label
scale. When reference weights are available, `pred_raw_weight_est` is calculated
after inference using the largest reference weight. It is therefore not an
independent prediction of the raw-weight scale. Do not load untrusted pickle
checkpoints.

## Status and limitations

The candidate is not yet a complete reproducible distribution. The main model
was checked against the original code on one 42-structure input, and both
configurations loaded their corresponding original checkpoints in CPU inference.
Fresh environment installation, split provenance, input examples, evaluation
scripts, additional input types and GPU inference still require testing.
For label-free prediction when the number of active electrons exceeds the
number of active orbitals, the current entry point requires a checked active
lone-pair assignment and charge or an explicitly supplied covalent reference.
The reference is part of input construction, not a reference weight.

No license is currently specified. Please contact the authors regarding reuse.
