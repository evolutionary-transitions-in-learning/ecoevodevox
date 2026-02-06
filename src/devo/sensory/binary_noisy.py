"""Binary noisy sensory interface for habituation experiments.

Encodes a binary stimulus (food/poison) as a scalar neural input.
The noise is applied in the world (SequentialWorld), so this interface
just passes through the perceived value.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Float16

from .core import SensoryInterface


class BinaryNoisySensoryInterface(SensoryInterface):
    """Sensory interface for binary (food/poison) stimuli.

    Expects observations with a `perceived_stimulus` field containing
    a scalar value: +1 for sweet (food-like), -1 for sour (poison-like).

    This is a minimal interface since noise is applied at the world level.
    """

    # -------------------------------------------------------------------

    def encode(self, obs, neural_state, sensory_state):
        """Encode the binary observation as neural input.

        Args:
            obs: Observation with `perceived_stimulus` field (scalar +1 or -1)
            neural_state: Current neural state (used for sizing if needed)
            sensory_state: Current sensory state (unused)

        Returns:
            neural_input: Scalar input value for the neural network
            energy_loss: Zero (no energy cost for sensing)
            sensory_state: Unchanged
            info: Empty dict
        """
        # For simple recurrent network, just pass the scalar
        # For networks expecting vector input, we'd need to handle sizing
        if hasattr(obs, 'perceived_stimulus'):
            neural_input = obs.perceived_stimulus
        elif hasattr(obs, 'env'):
            # Fallback for standard Observation format
            neural_input = obs.env
        else:
            neural_input = obs

        # Ensure it's a proper array
        neural_input = jnp.atleast_1d(jnp.asarray(neural_input, dtype=jnp.float32))

        return neural_input, jnp.zeros((), jnp.float16), sensory_state, {}

    # -------------------------------------------------------------------

    def init(self, neural_state, key: jax.Array):
        """Initialize sensory state (none needed for this interface)."""
        return None
