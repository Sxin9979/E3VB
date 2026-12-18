"""No-Rumer JAX rewrite of the original E3nnVB/VB atom-graph model."""

from dataclasses import dataclass

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import jraph

from data.schema import UnifiedBatch
from model.atom_encoder import AtomE3Encoder, AtomEncoderConfig
from model.orbital_projection import OrbitalProjectionConfig
from model.rumer_encoder import RumerEncoderConfig


@dataclass
class EndToEndModelConfig:
    """
    Bundle configs while preserving the existing config parser contract.

    This no-Rumer model only uses ``atom`` directly. ``orbital`` and ``rumer``
    are kept as typed compatibility fields so the copied training pipeline and
    YAML schema remain stable during the first rewrite.
    """

    atom: AtomEncoderConfig
    orbital: OrbitalProjectionConfig
    rumer: RumerEncoderConfig
    global_transformer: "ScalarGlobalTransformerConfig | None" = None
    structure_attention: "StructureAttentionConfig | None" = None


@dataclass
class ScalarGlobalTransformerConfig:
    """
    Configure optional scalar-only global atom mixing.

    This block is safe for the no-Rumer invariant path because it only receives
    atom-level 0e scalar channels from AtomE3Encoder. It never consumes raw
    coordinates or 1o vector channels.
    """

    enabled: bool = False
    layers: int = 0
    heads: int = 4
    ff_hidden_dim: int = 256
    max_nodes_per_graph: int = 128
    residual_scale: float = 0.1


@dataclass
class StructureAttentionConfig:
    """
    Configure optional scalar-only mixing across VB structures in one molecule.

    This block receives graph-level 0e scalar embeddings after AtomE3Encoder and
    mean pooling. It never consumes raw coordinates or 1o vector channels, so it
    preserves the invariant output path while allowing molecule-local structure
    comparison.
    """

    enabled: bool = False
    layers: int = 0
    heads: int = 4
    ff_hidden_dim: int = 256
    max_structures_per_molecule: int = 16
    residual_scale: float = 0.1


class ScalarSelfAttentionBlock(nnx.Module):
    """One pre-norm scalar self-attention block over atoms inside each graph."""

    def __init__(
        self,
        scalar_dim: int,
        config: ScalarGlobalTransformerConfig | StructureAttentionConfig,
        rngs: nnx.Rngs,
    ):
        self.scalar_dim = int(scalar_dim)
        self.heads = int(config.heads)
        if self.scalar_dim % self.heads != 0:
            raise ValueError(
                "ScalarGlobalTransformerConfig.heads must divide atom scalar_dim."
            )
        self.head_dim = self.scalar_dim // self.heads
        self.residual_scale = float(config.residual_scale)
        self.norm_attention = nnx.LayerNorm(self.scalar_dim, rngs=rngs)
        self.query = nnx.Linear(self.scalar_dim, self.scalar_dim, rngs=rngs)
        self.key = nnx.Linear(self.scalar_dim, self.scalar_dim, rngs=rngs)
        self.value = nnx.Linear(self.scalar_dim, self.scalar_dim, rngs=rngs)
        self.output = nnx.Linear(self.scalar_dim, self.scalar_dim, rngs=rngs)
        self.norm_feedforward = nnx.LayerNorm(self.scalar_dim, rngs=rngs)
        self.feedforward1 = nnx.Linear(self.scalar_dim, int(config.ff_hidden_dim), rngs=rngs)
        self.feedforward2 = nnx.Linear(int(config.ff_hidden_dim), self.scalar_dim, rngs=rngs)

    def activate(self, value: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.silu(value)

    def splitHeads(self, value: jnp.ndarray) -> jnp.ndarray:
        return value.reshape(value.shape[0], value.shape[1], self.heads, self.head_dim)

    def __call__(self, token: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        attention_input = self.norm_attention(token)
        query = self.splitHeads(self.query(attention_input))
        key = self.splitHeads(self.key(attention_input))
        value = self.splitHeads(self.value(attention_input))
        scale = jnp.asarray(1.0 / jnp.sqrt(float(self.head_dim)), dtype=token.dtype)
        logits = jnp.einsum("glhd,gshd->ghls", query, key) * scale
        key_mask = mask[:, None, None, :]
        logits = jnp.where(key_mask, logits, jnp.asarray(-1.0e9, dtype=token.dtype))
        attention = jax.nn.softmax(logits, axis=-1)
        attention = jnp.where(mask[:, None, :, None], attention, 0.0)
        mixed = jnp.einsum("ghls,gshd->glhd", attention, value)
        mixed = mixed.reshape(token.shape[0], token.shape[1], self.scalar_dim)
        token = token + self.residual_scale * self.output(mixed)

        feedforward_input = self.norm_feedforward(token)
        feedforward = self.feedforward2(self.activate(self.feedforward1(feedforward_input)))
        token = token + self.residual_scale * feedforward
        return jnp.where(mask[:, :, None], token, 0.0)


class ScalarGlobalTransformer(nnx.Module):
    """
    Graph-local Transformer over AtomE3Encoder 0e scalar tokens.

    The block pads each graph to a fixed max_nodes_per_graph and applies
    self-attention only within that graph. This avoids cross-structure leakage
    while keeping the operation E(3)/O(3)-invariant.
    """

    def __init__(self, scalar_dim: int, config: ScalarGlobalTransformerConfig, rngs: nnx.Rngs):
        self.scalar_dim = int(scalar_dim)
        self.config = config
        self.max_nodes_per_graph = int(config.max_nodes_per_graph)
        if self.max_nodes_per_graph <= 0:
            raise ValueError("ScalarGlobalTransformerConfig.max_nodes_per_graph must be positive.")
        self.layers = [
            ScalarSelfAttentionBlock(scalar_dim=scalar_dim, config=config, rngs=rngs)
            for _ in range(int(config.layers))
        ]

    def graphIndexFromCounts(self, counts: jnp.ndarray, total_nodes: int) -> jnp.ndarray:
        graph_ids = jnp.arange(counts.shape[0], dtype=jnp.int32)
        return jnp.repeat(graph_ids, counts, total_repeat_length=total_nodes)

    def graphSlotFromCounts(self, counts: jnp.ndarray, total_nodes: int) -> jnp.ndarray:
        graph_start = jnp.cumsum(counts) - counts
        node_start = jnp.repeat(graph_start, counts, total_repeat_length=total_nodes)
        return jnp.arange(total_nodes, dtype=jnp.int32) - node_start

    def __call__(self, scalar_feature: jnp.ndarray, n_node: jnp.ndarray) -> jnp.ndarray:
        graph_count = int(n_node.shape[0])
        total_nodes = int(scalar_feature.shape[0])
        graph_index = self.graphIndexFromCounts(counts=n_node, total_nodes=total_nodes)
        graph_slot = self.graphSlotFromCounts(counts=n_node, total_nodes=total_nodes)
        clipped_slot = jnp.minimum(graph_slot, self.max_nodes_per_graph - 1)
        token = jnp.zeros(
            (graph_count, self.max_nodes_per_graph, self.scalar_dim),
            dtype=scalar_feature.dtype,
        )
        token = token.at[graph_index, clipped_slot].set(scalar_feature)
        slot_index = jnp.arange(self.max_nodes_per_graph, dtype=jnp.int32)
        mask = slot_index[None, :] < n_node[:, None]

        for layer in self.layers:
            token = layer(token=token, mask=mask)

        mixed = token[graph_index, clipped_slot]
        overflow = jnp.any(n_node > self.max_nodes_per_graph)
        return jnp.where(overflow, jnp.full_like(mixed, jnp.nan), mixed)


class E3nnVBReadout(nnx.Module):
    """
    E3nnVB/VB-style invariant graph readout.

    The PyTorch source maps hidden irreps to ``1x0e`` per atom, mean-pools this
    scalar over the graph, then applies a small scalar MLP. This JAX version
    follows the same invariant path.
    """

    def __init__(self, scalar_dim: int, hidden_dim: int, rngs: nnx.Rngs):
        self.node_scalar = nnx.Linear(scalar_dim, 1, rngs=rngs)
        self.head_linear1 = nnx.Linear(1, hidden_dim, rngs=rngs)
        self.head_linear2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        self.head_linear3 = nnx.Linear(hidden_dim, 1, rngs=rngs)

    def activate(self, value: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.silu(value)

    def graphIndexFromCounts(self, counts: jnp.ndarray, total_nodes: int) -> jnp.ndarray:
        graph_ids = jnp.arange(counts.shape[0], dtype=jnp.int32)
        return jnp.repeat(graph_ids, counts, total_repeat_length=total_nodes)

    def __call__(self, scalar_feature: jnp.ndarray, n_node: jnp.ndarray) -> jnp.ndarray:
        node_value = self.node_scalar(scalar_feature)
        graph_index = self.graphIndexFromCounts(
            counts=n_node,
            total_nodes=scalar_feature.shape[0],
        )
        graph_sum = jraph.segment_sum(
            node_value,
            graph_index,
            num_segments=int(n_node.shape[0]),
        )
        count = jnp.maximum(n_node.astype(node_value.dtype), 1.0)[:, None]
        graph_value = graph_sum / count
        hidden = self.activate(self.head_linear1(graph_value))
        hidden = self.activate(self.head_linear2(hidden))
        return self.head_linear3(hidden).squeeze(-1)


class StructureAttentionReadout(nnx.Module):
    """
    Molecule-local Transformer readout over graph-level 0e structure tokens.

    Each VB structure is first represented by mean-pooled AtomE3Encoder scalar
    channels. Self-attention is then restricted by ``num_structures_per_molecule``
    and ``sample_mask`` so structures only compare against real structures from
    the same molecule or chunk.
    """

    def __init__(self, scalar_dim: int, hidden_dim: int, config: StructureAttentionConfig, rngs: nnx.Rngs):
        self.scalar_dim = int(scalar_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_structures_per_molecule = int(config.max_structures_per_molecule)
        if self.max_structures_per_molecule <= 0:
            raise ValueError("StructureAttentionConfig.max_structures_per_molecule must be positive.")
        self.layers = [
            ScalarSelfAttentionBlock(scalar_dim=scalar_dim, config=config, rngs=rngs)
            for _ in range(int(config.layers))
        ]
        self.head_linear1 = nnx.Linear(scalar_dim, hidden_dim, rngs=rngs)
        self.head_linear2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        self.head_linear3 = nnx.Linear(hidden_dim, 1, rngs=rngs)

    def activate(self, value: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.silu(value)

    def graphIndexFromCounts(self, counts: jnp.ndarray, total_nodes: int) -> jnp.ndarray:
        graph_ids = jnp.arange(counts.shape[0], dtype=jnp.int32)
        return jnp.repeat(graph_ids, counts, total_repeat_length=total_nodes)

    def graphSlotFromCounts(self, counts: jnp.ndarray, total_graphs: int) -> jnp.ndarray:
        graph_start = jnp.cumsum(counts) - counts
        graph_start_per_graph = jnp.repeat(graph_start, counts, total_repeat_length=total_graphs)
        return jnp.arange(total_graphs, dtype=jnp.int32) - graph_start_per_graph

    def poolGraphEmbedding(self, scalar_feature: jnp.ndarray, n_node: jnp.ndarray) -> jnp.ndarray:
        graph_index = self.graphIndexFromCounts(
            counts=n_node,
            total_nodes=scalar_feature.shape[0],
        )
        graph_sum = jraph.segment_sum(
            scalar_feature,
            graph_index,
            num_segments=int(n_node.shape[0]),
        )
        count = jnp.maximum(n_node.astype(scalar_feature.dtype), 1.0)[:, None]
        return graph_sum / count

    def mixStructureEmbedding(
        self,
        graph_embedding: jnp.ndarray,
        num_structures_per_molecule: jnp.ndarray,
        sample_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        counts = jnp.asarray(num_structures_per_molecule, dtype=jnp.int32)
        molecule_count = int(counts.shape[0])
        total_graphs = int(graph_embedding.shape[0])
        molecule_index = self.graphIndexFromCounts(
            counts=counts,
            total_nodes=total_graphs,
        )
        structure_slot = self.graphSlotFromCounts(
            counts=counts,
            total_graphs=total_graphs,
        )
        clipped_slot = jnp.minimum(structure_slot, self.max_structures_per_molecule - 1)
        token = jnp.zeros(
            (molecule_count, self.max_structures_per_molecule, self.scalar_dim),
            dtype=graph_embedding.dtype,
        )
        token = token.at[molecule_index, clipped_slot].set(graph_embedding)

        real_flat_mask = (jnp.asarray(sample_mask) > 0.5) & (
            structure_slot < self.max_structures_per_molecule
        )
        mask = jnp.zeros(
            (molecule_count, self.max_structures_per_molecule),
            dtype=bool,
        )
        mask = mask.at[molecule_index, clipped_slot].set(real_flat_mask)

        for layer in self.layers:
            token = layer(token=token, mask=mask)

        mixed = token[molecule_index, clipped_slot]
        overflow = jnp.any(counts > self.max_structures_per_molecule)
        return jnp.where(overflow, jnp.full_like(mixed, jnp.nan), mixed)

    def __call__(
        self,
        scalar_feature: jnp.ndarray,
        n_node: jnp.ndarray,
        num_structures_per_molecule: jnp.ndarray,
        sample_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        graph_embedding = self.poolGraphEmbedding(
            scalar_feature=scalar_feature,
            n_node=n_node,
        )
        graph_embedding = self.mixStructureEmbedding(
            graph_embedding=graph_embedding,
            num_structures_per_molecule=num_structures_per_molecule,
            sample_mask=sample_mask,
        )
        hidden = self.activate(self.head_linear1(graph_embedding))
        hidden = self.activate(self.head_linear2(hidden))
        return self.head_linear3(hidden).squeeze(-1)


class EndToEndE3VBModel(nnx.Module):
    """
    No-Rumer model matching the current E3nnVB/VB conceptual pipeline.

    Forward path:
    structure-conditioned atom graph -> AtomE3Encoder -> 0e scalar readout ->
    graph mean pooling -> scalar head.

    No orbital projection, slot matching, or Rumer graph message passing is used.
    The output is structurally E(3)/O(3)-invariant because it is read only from
    atom-level ``0e`` scalar channels.
    """

    def __init__(self, config: EndToEndModelConfig, rngs: nnx.Rngs):
        self.config = config
        self.atom_encoder = AtomE3Encoder(config=config.atom, rngs=rngs)
        transformer_config = config.global_transformer
        self.global_transformer = (
            ScalarGlobalTransformer(
                scalar_dim=config.atom.scalar_dim,
                config=transformer_config,
                rngs=rngs,
            )
            if (
                transformer_config is not None
                and bool(transformer_config.enabled)
                and int(transformer_config.layers) > 0
            )
            else None
        )
        self.readout = E3nnVBReadout(
            scalar_dim=config.atom.scalar_dim,
            hidden_dim=config.rumer.hidden_dim,
            rngs=rngs,
        )
        structure_attention_config = config.structure_attention
        self.structure_attention_readout = (
            StructureAttentionReadout(
                scalar_dim=config.atom.scalar_dim,
                hidden_dim=config.rumer.hidden_dim,
                config=structure_attention_config,
                rngs=rngs,
            )
            if (
                structure_attention_config is not None
                and bool(structure_attention_config.enabled)
                and int(structure_attention_config.layers) > 0
            )
            else None
        )

    def forwardWithAux(self, batch: UnifiedBatch) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        expanded_atom_numbers = batch.static_atom_numbers[batch.expanded_atom_to_static_atom_index]
        expanded_atom_positions = batch.static_atom_positions[batch.expanded_atom_to_static_atom_index]
        atom_output = self.atom_encoder(
            batch.atom_graph,
            atom_number=expanded_atom_numbers,
            positions=expanded_atom_positions,
            lap_evecs=batch.lap_evecs,
            lap_evals=batch.lap_evals,
        )
        scalar_feature = atom_output["scalar"]
        if self.global_transformer is not None:
            scalar_feature = self.global_transformer(
                scalar_feature=scalar_feature,
                n_node=batch.atom_graph.n_node,
            )
        if self.structure_attention_readout is None:
            prediction = self.readout(
                scalar_feature=scalar_feature,
                n_node=batch.atom_graph.n_node,
            )
        else:
            prediction = self.structure_attention_readout(
                scalar_feature=scalar_feature,
                n_node=batch.atom_graph.n_node,
                num_structures_per_molecule=batch.num_structures_per_molecule,
                sample_mask=batch.sample_mask,
            )
        zero = jnp.asarray(0.0, dtype=prediction.dtype)
        return prediction, {
            "slot_diversity_penalty": zero,
            "slot_alpha_diversity_penalty": zero,
            "active_direction_orthogonality_penalty": zero,
            "dir_loss": zero,
            "dir_mean_abs_dot": zero,
            "dir_mean_angle_deg": zero,
            "dir_label_count": zero,
        }

    def __call__(self, batch: UnifiedBatch) -> jnp.ndarray:
        prediction, _ = self.forwardWithAux(batch)
        return prediction
