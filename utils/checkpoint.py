"""Checkpoint utilities for Flax NNX model state."""

import os
import pickle
from typing import Dict

from flax import nnx, serialization


class NNXCheckpointManager:
    """
    Save and load Flax NNX model state with lightweight metadata.
    """

    def save(self, model: nnx.Module, path: str, metadata: Dict) -> None:
        """
        Save model state and metadata to checkpoint file.

        Arguments:
        - model: Flax NNX model.
        - path: Checkpoint file path.
        - metadata: Metadata dictionary to persist.

        Returns:
        - None.
        """

        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = nnx.state(model)
        state_dict = serialization.to_state_dict(state)
        payload = {"state_dict": state_dict, "metadata": metadata}
        with open(path, "wb") as handle:
            pickle.dump(payload, handle)

    def load(self, model: nnx.Module, path: str) -> Dict:
        """
        Load checkpoint into model and return metadata.

        Arguments:
        - model: Flax NNX model to be updated in-place.
        - path: Checkpoint file path.

        Returns:
        - Metadata dictionary from checkpoint.
        """

        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        current_state = nnx.state(model)
        restored_state = serialization.from_state_dict(current_state, payload["state_dict"])
        nnx.update(model, restored_state)
        return payload["metadata"]
