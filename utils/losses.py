"""Loss utilities for end-to-end E3VB training."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def moleculeIndexFromCounts(
    counts: jnp.ndarray,
    total_length: int,
) -> jnp.ndarray:
    """
    Expand per-molecule structure counts into one flat structure-to-molecule map.
    """

    counts = jnp.asarray(counts, dtype=jnp.int32)
    return jnp.repeat(
        jnp.arange(counts.shape[0], dtype=jnp.int32),
        counts,
        total_repeat_length=total_length,
    )


def segmentSumByMolecule(
    values: jnp.ndarray,
    molecule_index: jnp.ndarray,
    num_molecules: int,
) -> jnp.ndarray:
    """
    Sum one flat per-structure tensor into per-molecule totals.
    """

    return jnp.bincount(
        jnp.asarray(molecule_index, dtype=jnp.int32),
        weights=jnp.asarray(values, dtype=jnp.float32),
        length=int(num_molecules),
    )


def normalizedTargetWeights(
    target: jnp.ndarray,
    power: float,
    offset: float,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Build non-negative per-sample regression weights from normalized targets.

    The weights are normalized to mean 1.0 so changing the weighting scheme does
    not unexpectedly rescale the total regression loss magnitude.
    """

    target = jnp.asarray(target, dtype=jnp.float32)
    power = jnp.asarray(power, dtype=jnp.float32)
    offset = jnp.asarray(offset, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)
    raw_weight = jnp.power(jnp.maximum(target, 0.0) + offset, power)
    masked_weight = raw_weight * sample_mask
    mean_weight = jnp.maximum(
        jnp.sum(masked_weight) / jnp.maximum(jnp.sum(sample_mask), 1.0e-12),
        1.0e-12,
    )
    return masked_weight / mean_weight


def weightedMae(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    power: float = 0.0,
    offset: float = 0.0,
    sample_mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute weighted MAE and return both loss and normalized per-sample weights.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)
    weights = normalizedTargetWeights(
        target=target,
        power=power,
        offset=offset,
        sample_mask=sample_mask,
    )
    absolute_error = jnp.abs(prediction - target)
    total_weight = jnp.maximum(jnp.sum(weights), 1.0e-12)
    return jnp.sum(weights * absolute_error) / total_weight, weights


def moleculeLocalWeightedMae(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    power: float = 0.0,
    offset: float = 0.0,
    sample_mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute weighted MAE per molecule, then average over valid molecules.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    power = jnp.asarray(power, dtype=jnp.float32)
    offset = jnp.asarray(offset, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    raw_weight = jnp.power(jnp.maximum(target, 0.0) + offset, power) * sample_mask
    masked_count_per_molecule = segmentSumByMolecule(
        values=sample_mask,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    raw_weight_sum_per_molecule = segmentSumByMolecule(
        values=raw_weight,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    mean_weight_per_molecule = raw_weight_sum_per_molecule / jnp.maximum(
        masked_count_per_molecule,
        1.0e-12,
    )
    normalized_weight = raw_weight / jnp.maximum(mean_weight_per_molecule[molecule_index], 1.0e-12)
    absolute_error = jnp.abs(prediction - target)
    weighted_error_per_molecule = segmentSumByMolecule(
        values=normalized_weight * absolute_error,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    total_weight_per_molecule = segmentSumByMolecule(
        values=normalized_weight,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    per_molecule_loss = weighted_error_per_molecule / jnp.maximum(total_weight_per_molecule, 1.0e-12)
    valid_molecules = total_weight_per_molecule > 1.0e-12
    return (
        jnp.sum(jnp.where(valid_molecules, per_molecule_loss, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0),
        normalized_weight,
    )


def trueFocusMae(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    cumulative_mass: float = 0.30,
    sample_mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute MAE on the true top-mass prefix of each molecule.

    A structure is included when the total target mass of higher-ranked
    structures in the same molecule is still below ``cumulative_mass``. This
    selects the smallest true-target prefix whose cumulative mass reaches the
    requested threshold, including the crossing structure.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    cumulative_mass = jnp.clip(jnp.asarray(cumulative_mass, dtype=jnp.float32), 0.0, 1.0)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    valid_sample = sample_mask > 0.5
    sample_index = jnp.arange(prediction.shape[0], dtype=jnp.int32)

    target_i = target[:, None]
    target_j = target[None, :]
    same_molecule = molecule_index[:, None] == molecule_index[None, :]
    valid_pair = same_molecule & valid_sample[:, None] & valid_sample[None, :]
    higher_or_tie_before = (
        (target_j > target_i)
        | ((target_j == target_i) & (sample_index[None, :] < sample_index[:, None]))
    )
    mass_before = jnp.sum(
        jnp.where(valid_pair & higher_or_tie_before, jnp.maximum(target_j, 0.0), 0.0),
        axis=1,
    )
    total_mass_per_molecule = segmentSumByMolecule(
        values=jnp.maximum(target, 0.0) * sample_mask,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    selected = valid_sample & (
        mass_before < cumulative_mass * total_mass_per_molecule[molecule_index]
    )

    # If all target masses in one molecule are zero, keep the first valid sample
    # so the auxiliary loss remains finite and well-defined.
    selected = selected | (
        valid_sample
        & (total_mass_per_molecule[molecule_index] <= 1.0e-12)
        & (mass_before <= 1.0e-12)
    )
    focus_mask = selected.astype(jnp.float32)
    absolute_error = jnp.abs(prediction - target)
    focus_weight = focus_mask * sample_mask
    focus_loss = jnp.sum(focus_weight * absolute_error) / jnp.maximum(
        jnp.sum(focus_weight),
        1.0,
    )
    return focus_loss, focus_mask


def pairwiseRankLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    margin: float = 0.0,
    min_delta: float = 0.0,
    pair_power: float = 1.0,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Compute molecule-local pairwise hinge ranking loss.

    For each molecule, only ordered pairs with ``target_i > target_j + min_delta``
    contribute. Pair importance is proportional to ``(target_i - target_j)^pair_power``.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    margin = jnp.asarray(margin, dtype=jnp.float32)
    min_delta = jnp.asarray(min_delta, dtype=jnp.float32)
    pair_power = jnp.asarray(pair_power, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    pred_i = prediction[:, None]
    pred_j = prediction[None, :]
    target_i = target[:, None]
    target_j = target[None, :]

    same_molecule = molecule_index[:, None] == molecule_index[None, :]
    target_delta = target_i - target_j
    valid_sample = sample_mask > 0.5
    valid_pair = (
        same_molecule
        & (target_delta > min_delta)
        & valid_sample[:, None]
        & valid_sample[None, :]
    )

    pair_weight = jnp.power(jnp.maximum(target_delta, 0.0), pair_power)
    hinge = jnp.maximum(margin - (pred_i - pred_j), 0.0)
    weighted_hinge = pair_weight * hinge
    pair_molecule_index = jnp.broadcast_to(molecule_index[:, None], valid_pair.shape)
    valid_pair_weight = jnp.where(valid_pair, pair_weight, 0.0)
    valid_pair_loss = jnp.where(valid_pair, weighted_hinge, 0.0)
    total_weight_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_weight.reshape(-1),
        length=int(num_molecules),
    )
    total_loss_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_loss.reshape(-1),
        length=int(num_molecules),
    )
    per_molecule_loss = total_loss_per_molecule / jnp.maximum(total_weight_per_molecule, 1.0e-12)
    valid_molecules = total_weight_per_molecule > 1.0e-12
    return (
        jnp.sum(jnp.where(valid_molecules, per_molecule_loss, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
    )


def headBiasedLambdaRankLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    margin: float = 0.0,
    min_delta: float = 0.0,
    pair_power: float = 1.0,
    head_power: float = 2.0,
    head_offset: float = 1.0e-3,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Compute a molecule-local head-biased ranking loss.

    This is a lightweight LambdaRank-style objective: ordered pairs are still
    trained with a hinge margin, but their weights emphasize high-target
    winners and pairs whose target-order swap would affect the top ranks.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    margin = jnp.asarray(margin, dtype=jnp.float32)
    min_delta = jnp.asarray(min_delta, dtype=jnp.float32)
    pair_power = jnp.asarray(pair_power, dtype=jnp.float32)
    head_power = jnp.asarray(head_power, dtype=jnp.float32)
    head_offset = jnp.asarray(head_offset, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    pred_i = prediction[:, None]
    pred_j = prediction[None, :]
    target_i = target[:, None]
    target_j = target[None, :]

    same_molecule = molecule_index[:, None] == molecule_index[None, :]
    valid_sample = sample_mask > 0.5
    target_delta = target_i - target_j
    valid_pair = (
        same_molecule
        & (target_delta > min_delta)
        & valid_sample[:, None]
        & valid_sample[None, :]
    )

    higher_target_count = jnp.sum(
        jnp.where(
            same_molecule & valid_sample[None, :] & (target_j > target_i),
            1.0,
            0.0,
        ),
        axis=1,
    )
    target_rank = 1.0 + higher_target_count
    discount = 1.0 / jnp.log2(target_rank + 1.0)
    discount_delta = jnp.abs(discount[:, None] - discount[None, :])

    gap_weight = jnp.power(jnp.maximum(target_delta, 0.0), pair_power)
    head_weight = jnp.power(jnp.maximum(target_i, 0.0) + head_offset, head_power)
    pair_weight = gap_weight * head_weight * discount_delta
    hinge = jnp.maximum(margin - (pred_i - pred_j), 0.0)
    weighted_hinge = pair_weight * hinge

    pair_molecule_index = jnp.broadcast_to(molecule_index[:, None], valid_pair.shape)
    valid_pair_weight = jnp.where(valid_pair, pair_weight, 0.0)
    valid_pair_loss = jnp.where(valid_pair, weighted_hinge, 0.0)
    total_weight_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_weight.reshape(-1),
        length=int(num_molecules),
    )
    total_loss_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_loss.reshape(-1),
        length=int(num_molecules),
    )
    per_molecule_loss = total_loss_per_molecule / jnp.maximum(total_weight_per_molecule, 1.0e-12)
    valid_molecules = total_weight_per_molecule > 1.0e-12
    return (
        jnp.sum(jnp.where(valid_molecules, per_molecule_loss, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
    )


def headListwiseSoftmaxLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    tau: float = 0.05,
    focus_power: float = 1.0,
    focus_offset: float = 1.0e-3,
    max_samples_per_molecule: int = 0,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Match molecule-local target and prediction softmax distributions.

    Small ``tau`` values concentrate probability mass on high-target structures,
    turning the loss into a top-structure listwise ranking objective. The target
    distribution can be further head-biased with ``focus_power``.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    tau = jnp.maximum(jnp.asarray(tau, dtype=jnp.float32), 1.0e-6)
    focus_power = jnp.asarray(focus_power, dtype=jnp.float32)
    focus_offset = jnp.asarray(focus_offset, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    valid_sample = sample_mask > 0.5

    if int(max_samples_per_molecule) > 0:
        total_length = int(prediction.shape[0])
        num_molecules_static = int(counts.shape[0])
        sample_count = min(max(1, int(max_samples_per_molecule)), total_length)
        molecule_ids = jnp.arange(num_molecules_static, dtype=jnp.int32)[:, None]
        same_molecule = molecule_index[None, :] == molecule_ids
        invalid_score = jnp.asarray(-1.0e9, dtype=jnp.float32)
        top_score = jnp.where(
            same_molecule & valid_sample[None, :],
            target[None, :],
            invalid_score,
        )
        top_value, top_index = jax.lax.top_k(top_score, sample_count)
        top_valid = top_value > (invalid_score * 0.5)

        selected_target = target[top_index]
        selected_prediction = prediction[top_index]
        selected_target_focus_log = focus_power * jnp.log(
            jnp.maximum(selected_target, 0.0) + focus_offset
        )
        selected_target_logit = selected_target / tau + selected_target_focus_log
        selected_prediction_logit = selected_prediction / tau

        target_matrix = jnp.where(top_valid, selected_target_logit, invalid_score)
        pred_matrix = jnp.where(top_valid, selected_prediction_logit, invalid_score)
        row_has_valid_sample = jnp.any(top_valid, axis=1)
        target_max = jnp.max(target_matrix, axis=1)
        pred_max = jnp.max(pred_matrix, axis=1)
        target_logsum = target_max + jnp.log(
            jnp.maximum(
                jnp.sum(jnp.exp(target_matrix - target_max[:, None]), axis=1),
                1.0e-12,
            )
        )
        pred_logsum = pred_max + jnp.log(
            jnp.maximum(
                jnp.sum(jnp.exp(pred_matrix - pred_max[:, None]), axis=1),
                1.0e-12,
            )
        )
        safe_target_logsum = jnp.where(
            row_has_valid_sample,
            target_logsum,
            jnp.squeeze(selected_target_logit[:, :1], axis=1),
        )
        safe_pred_logsum = jnp.where(
            row_has_valid_sample,
            pred_logsum,
            jnp.squeeze(selected_prediction_logit[:, :1], axis=1),
        )
        target_prob = jnp.where(
            top_valid & row_has_valid_sample[:, None],
            jnp.exp(selected_target_logit - safe_target_logsum[:, None]),
            0.0,
        )
        prediction_log_prob = jnp.where(
            top_valid & row_has_valid_sample[:, None],
            selected_prediction_logit - safe_pred_logsum[:, None],
            0.0,
        )
        loss_per_molecule = jnp.sum(-target_prob * prediction_log_prob, axis=1)
        weight_per_molecule = jnp.sum(target_prob, axis=1)
        valid_molecules = weight_per_molecule > 1.0e-6
        return (
            jnp.sum(jnp.where(valid_molecules, loss_per_molecule, 0.0))
            / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
        )

    target_focus_log = focus_power * jnp.log(jnp.maximum(target, 0.0) + focus_offset)
    target_logit = target / tau + target_focus_log
    prediction_logit = prediction / tau

    neg_large = jnp.asarray(-1.0e9, dtype=jnp.float32)
    masked_target_logit = jnp.where(valid_sample, target_logit, neg_large)
    masked_prediction_logit = jnp.where(valid_sample, prediction_logit, neg_large)
    target_max_per_molecule = jax.ops.segment_max(
        masked_target_logit,
        molecule_index,
        num_segments=int(num_molecules),
    )
    pred_max_per_molecule = jax.ops.segment_max(
        masked_prediction_logit,
        molecule_index,
        num_segments=int(num_molecules),
    )
    target_max_for_sample = jnp.where(
        valid_sample,
        target_max_per_molecule[molecule_index],
        target_logit,
    )
    pred_max_for_sample = jnp.where(
        valid_sample,
        pred_max_per_molecule[molecule_index],
        prediction_logit,
    )
    target_exp = jnp.where(
        valid_sample,
        jnp.exp(target_logit - target_max_for_sample),
        0.0,
    )
    pred_exp = jnp.where(
        valid_sample,
        jnp.exp(prediction_logit - pred_max_for_sample),
        0.0,
    )
    target_denom_per_molecule = segmentSumByMolecule(
        values=target_exp,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    pred_denom_per_molecule = segmentSumByMolecule(
        values=pred_exp,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    target_prob = target_exp / jnp.maximum(
        target_denom_per_molecule[molecule_index],
        1.0e-12,
    )
    pred_denom_for_sample = jnp.where(
        valid_sample,
        pred_denom_per_molecule[molecule_index],
        1.0,
    )
    prediction_log_prob = (
        prediction_logit
        - pred_max_for_sample
        - jnp.log(jnp.maximum(pred_denom_for_sample, 1.0e-12))
    )
    structure_loss = jnp.where(valid_sample, -target_prob * prediction_log_prob, 0.0)
    loss_per_molecule = segmentSumByMolecule(
        values=structure_loss,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    weight_per_molecule = segmentSumByMolecule(
        values=target_prob,
        molecule_index=molecule_index,
        num_molecules=num_molecules,
    )
    valid_molecules = weight_per_molecule > 1.0e-6
    return (
        jnp.sum(jnp.where(valid_molecules, loss_per_molecule, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
    )


def crossSetMarginLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    left_mask: jnp.ndarray,
    right_mask: jnp.ndarray,
    margin: float = 0.0,
    min_delta: float = 0.0,
    pair_power: float = 1.0,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Compute a molecule-local hinge loss between two structure subsets.

    The loss only considers same-molecule pairs ``(i, j)`` where
    ``left_mask[i]`` and ``right_mask[j]`` are true and the true target gap is
    larger than ``min_delta``.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    left_mask = jnp.asarray(left_mask, dtype=jnp.float32) > 0.5
    right_mask = jnp.asarray(right_mask, dtype=jnp.float32) > 0.5
    margin = jnp.asarray(margin, dtype=jnp.float32)
    min_delta = jnp.asarray(min_delta, dtype=jnp.float32)
    pair_power = jnp.asarray(pair_power, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    num_molecules = counts.shape[0]
    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=prediction.shape[0])
    pred_i = prediction[:, None]
    pred_j = prediction[None, :]
    target_i = target[:, None]
    target_j = target[None, :]

    same_molecule = molecule_index[:, None] == molecule_index[None, :]
    valid_sample = sample_mask > 0.5
    target_delta = target_i - target_j
    valid_pair = (
        same_molecule
        & left_mask[:, None]
        & right_mask[None, :]
        & valid_sample[:, None]
        & valid_sample[None, :]
        & (target_delta > min_delta)
    )
    pair_weight = jnp.power(jnp.maximum(target_delta, 0.0), pair_power)
    hinge = jnp.maximum(margin - (pred_i - pred_j), 0.0)
    weighted_hinge = pair_weight * hinge
    pair_molecule_index = jnp.broadcast_to(molecule_index[:, None], valid_pair.shape)
    valid_pair_weight = jnp.where(valid_pair, pair_weight, 0.0)
    valid_pair_loss = jnp.where(valid_pair, weighted_hinge, 0.0)
    total_weight_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_weight.reshape(-1),
        length=int(num_molecules),
    )
    total_loss_per_molecule = jnp.bincount(
        pair_molecule_index.reshape(-1),
        weights=valid_pair_loss.reshape(-1),
        length=int(num_molecules),
    )
    per_molecule_loss = total_loss_per_molecule / jnp.maximum(total_weight_per_molecule, 1.0e-12)
    valid_molecules = total_weight_per_molecule > 1.0e-12
    return (
        jnp.sum(jnp.where(valid_molecules, per_molecule_loss, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
    )


def sampledTopKMarginLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    left_mask: jnp.ndarray,
    right_mask: jnp.ndarray,
    max_left_samples_per_molecule: int,
    max_right_samples_per_molecule: int,
    max_pairs_per_molecule: int,
    margin: float = 0.0,
    min_delta: float = 0.0,
    pair_power: float = 1.0,
    sample_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Compute a bounded molecule-local hinge ranking loss over top-target samples.

    This avoids materializing the full ``N x N`` pair matrix. For each molecule it
    selects the highest-target valid samples from the left and right sets, then
    evaluates a deterministic capped set of pair positions.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
    left_mask = jnp.asarray(left_mask, dtype=jnp.float32) > 0.5
    right_mask = jnp.asarray(right_mask, dtype=jnp.float32) > 0.5
    margin = jnp.asarray(margin, dtype=jnp.float32)
    min_delta = jnp.asarray(min_delta, dtype=jnp.float32)
    pair_power = jnp.asarray(pair_power, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    total_length = int(prediction.shape[0])
    num_molecules = int(counts.shape[0])
    left_k = min(max(1, int(max_left_samples_per_molecule)), total_length)
    right_k = min(max(1, int(max_right_samples_per_molecule)), total_length)
    pair_count = max(1, int(max_pairs_per_molecule))

    molecule_index = moleculeIndexFromCounts(counts=counts, total_length=total_length)
    molecule_ids = jnp.arange(num_molecules, dtype=jnp.int32)[:, None]
    same_molecule = molecule_index[None, :] == molecule_ids
    valid_sample = sample_mask[None, :] > 0.5
    invalid_score = jnp.asarray(-1.0e9, dtype=jnp.float32)

    left_score = jnp.where(
        same_molecule & left_mask[None, :] & valid_sample,
        target[None, :],
        invalid_score,
    )
    right_score = jnp.where(
        same_molecule & right_mask[None, :] & valid_sample,
        target[None, :],
        invalid_score,
    )
    left_value, left_index = jax.lax.top_k(left_score, left_k)
    right_value, right_index = jax.lax.top_k(right_score, right_k)
    left_valid = left_value > (invalid_score * 0.5)
    right_valid = right_value > (invalid_score * 0.5)

    pair_id = jnp.arange(pair_count, dtype=jnp.int32)
    left_position = pair_id % left_k
    gap = 1 + (pair_id // left_k)
    right_position = (left_position + gap) % right_k

    left_pair_index = left_index[:, left_position]
    right_pair_index = right_index[:, right_position]
    left_pair_valid = left_valid[:, left_position]
    right_pair_valid = right_valid[:, right_position]

    pred_delta = prediction[left_pair_index] - prediction[right_pair_index]
    target_delta = target[left_pair_index] - target[right_pair_index]
    valid_pair = (
        left_pair_valid
        & right_pair_valid
        & (left_pair_index != right_pair_index)
        & (target_delta > min_delta)
    )
    pair_weight = jnp.power(jnp.maximum(target_delta, 0.0), pair_power)
    hinge = jnp.maximum(margin - pred_delta, 0.0)
    valid_pair_weight = jnp.where(valid_pair, pair_weight, 0.0)
    valid_pair_loss = jnp.where(valid_pair, pair_weight * hinge, 0.0)

    total_weight_per_molecule = jnp.sum(valid_pair_weight, axis=1)
    total_loss_per_molecule = jnp.sum(valid_pair_loss, axis=1)
    per_molecule_loss = total_loss_per_molecule / jnp.maximum(total_weight_per_molecule, 1.0e-12)
    valid_molecules = total_weight_per_molecule > 1.0e-12
    return (
        jnp.sum(jnp.where(valid_molecules, per_molecule_loss, 0.0))
        / jnp.maximum(jnp.sum(valid_molecules.astype(jnp.float32)), 1.0)
    )


def topMassObjectiveLoss(
    prediction: jnp.ndarray,
    target: jnp.ndarray,
    top_mass_focus_mask: jnp.ndarray,
    num_structures_per_molecule: jnp.ndarray,
    target_weight_power: float,
    target_weight_offset: float,
    top_mass_regression_weight: float,
    top_mass_ranking_weight: float,
    tail_suppression_weight: float,
    rank_loss_margin: float,
    rank_loss_min_delta: float,
    rank_pair_power: float,
    max_focus_rank_samples_per_molecule: int = 0,
    max_tail_rank_samples_per_molecule: int = 0,
    max_rank_pairs_per_molecule: int = 0,
    sample_mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """
    Compute the top-mass objective for high near-degeneracy datasets.

    The focus-set structures receive the main regression objective. Ranking is
    enforced both within the focus set and across the focus-vs-tail boundary.
    Tail structures keep only a low-priority suppression loss so the model does
    not collapse important structures beneath the long near-zero tail.
    """

    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    top_mass_focus_mask = jnp.asarray(top_mass_focus_mask, dtype=jnp.float32)
    if sample_mask is None:
        sample_mask = jnp.ones_like(target, dtype=jnp.float32)
    else:
        sample_mask = jnp.asarray(sample_mask, dtype=jnp.float32)

    focus_sample_mask = sample_mask * top_mass_focus_mask
    tail_sample_mask = sample_mask * (1.0 - top_mass_focus_mask)

    focus_regression_loss, _ = moleculeLocalWeightedMae(
        prediction=prediction,
        target=target,
        num_structures_per_molecule=num_structures_per_molecule,
        power=target_weight_power,
        offset=target_weight_offset,
        sample_mask=focus_sample_mask,
    )
    tail_regression_loss, _ = moleculeLocalWeightedMae(
        prediction=prediction,
        target=target,
        num_structures_per_molecule=num_structures_per_molecule,
        power=0.0,
        offset=0.0,
        sample_mask=tail_sample_mask,
    )
    use_sampled_ranking = (
        int(max_focus_rank_samples_per_molecule) > 0
        and int(max_rank_pairs_per_molecule) > 0
    )
    if use_sampled_ranking:
        tail_rank_samples = (
            int(max_tail_rank_samples_per_molecule)
            if int(max_tail_rank_samples_per_molecule) > 0
            else int(max_focus_rank_samples_per_molecule)
        )
        focus_rank_loss = sampledTopKMarginLoss(
            prediction=prediction,
            target=target,
            num_structures_per_molecule=num_structures_per_molecule,
            left_mask=top_mass_focus_mask,
            right_mask=top_mass_focus_mask,
            max_left_samples_per_molecule=max_focus_rank_samples_per_molecule,
            max_right_samples_per_molecule=max_focus_rank_samples_per_molecule,
            max_pairs_per_molecule=max_rank_pairs_per_molecule,
            margin=rank_loss_margin,
            min_delta=rank_loss_min_delta,
            pair_power=rank_pair_power,
            sample_mask=sample_mask,
        )
        focus_tail_rank_loss = sampledTopKMarginLoss(
            prediction=prediction,
            target=target,
            num_structures_per_molecule=num_structures_per_molecule,
            left_mask=top_mass_focus_mask,
            right_mask=1.0 - top_mass_focus_mask,
            max_left_samples_per_molecule=max_focus_rank_samples_per_molecule,
            max_right_samples_per_molecule=tail_rank_samples,
            max_pairs_per_molecule=max_rank_pairs_per_molecule,
            margin=rank_loss_margin,
            min_delta=rank_loss_min_delta,
            pair_power=rank_pair_power,
            sample_mask=sample_mask,
        )
    else:
        focus_rank_loss = pairwiseRankLoss(
            prediction=prediction,
            target=target,
            num_structures_per_molecule=num_structures_per_molecule,
            margin=rank_loss_margin,
            min_delta=rank_loss_min_delta,
            pair_power=rank_pair_power,
            sample_mask=focus_sample_mask,
        )
        focus_tail_rank_loss = crossSetMarginLoss(
            prediction=prediction,
            target=target,
            num_structures_per_molecule=num_structures_per_molecule,
            left_mask=top_mass_focus_mask,
            right_mask=1.0 - top_mass_focus_mask,
            margin=rank_loss_margin,
            min_delta=rank_loss_min_delta,
            pair_power=rank_pair_power,
            sample_mask=sample_mask,
        )

    total_regression_loss = (
        top_mass_regression_weight * focus_regression_loss
        + tail_suppression_weight * tail_regression_loss
    )
    total_ranking_loss = top_mass_ranking_weight * (focus_rank_loss + focus_tail_rank_loss)
    total_loss = total_regression_loss + total_ranking_loss
    return total_loss, {
        "focus_regression_loss": focus_regression_loss,
        "tail_regression_loss": tail_regression_loss,
        "focus_rank_loss": focus_rank_loss,
        "focus_tail_rank_loss": focus_tail_rank_loss,
        "regression_loss": total_regression_loss,
        "rank_loss": total_ranking_loss,
    }
