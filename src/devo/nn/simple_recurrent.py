"""Simple 2-unit recurrent network for habituation experiments.

Based on Todd & Miller (1990) "Exploring Adaptive Agency III:
Simulating the Evolution of Habituation and Sensitization"

Network architecture:
- Sensory unit: Linear activation, receives external input
- Motor unit: Logistic activation (tanh), output in [-1, +1]
- Time-delay recurrent connections enable memory/accumulation

Connections:
- w_forward: sensory -> motor
- w_sensory_self: sensory -> sensory (1-step delay)
- w_motor_self: motor -> motor (1-step delay)
- w_motor_to_sensory: motor -> sensory (1-step delay)
- b_sensory: sensory bias
- b_motor: motor bias
"""

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float

from .core import NeuralModel


class SimpleRecurrentState(PyTreeNode):
    """State for the simple recurrent network.

    Stores previous activations for time-delay connections.

    Attributes:
        sensory_activation: Previous sensory unit activation
        motor_activation: Previous motor unit activation (also the output)
    """
    sensory_activation: Float[jax.Array, ""]
    motor_activation: Float[jax.Array, ""]


class SimpleRecurrentNetwork(NeuralModel):
    """Two-unit recurrent network from Todd & Miller (1990).

    This minimal network can evolve cluster-tracking (habituation/sensitization)
    through its time-delay recurrent connections.

    The paper uses 16 discrete weight magnitudes from 0.0 to 4.1.
    We use continuous weights but can discretize for analysis.
    """

    # Connection weights
    w_forward: Float[jax.Array, ""]           # sensory -> motor
    w_sensory_self: Float[jax.Array, ""]      # sensory self-recurrence
    w_motor_self: Float[jax.Array, ""]        # motor self-recurrence
    w_motor_to_sensory: Float[jax.Array, ""]  # motor -> sensory feedback

    # Biases
    b_sensory: Float[jax.Array, ""]
    b_motor: Float[jax.Array, ""]

    # Configuration
    max_weight: float = 4.1  # Maximum weight magnitude (from paper)

    # -------------------------------------------------------------------

    def __init__(
        self,
        max_weight: float = 4.1,
        init_scale: float = 0.1,
        *,
        key: jax.Array
    ):
        """Initialize network with random weights.

        Args:
            max_weight: Maximum absolute weight value
            init_scale: Scale for initial random weights (fraction of max_weight)
            key: JAX random key
        """
        keys = jr.split(key, 6)

        # Initialize weights with small random values
        scale = max_weight * init_scale
        self.w_forward = jr.uniform(keys[0], (), minval=-scale, maxval=scale)
        self.w_sensory_self = jr.uniform(keys[1], (), minval=-scale, maxval=scale)
        self.w_motor_self = jr.uniform(keys[2], (), minval=-scale, maxval=scale)
        self.w_motor_to_sensory = jr.uniform(keys[3], (), minval=-scale, maxval=scale)
        self.b_sensory = jr.uniform(keys[4], (), minval=-scale, maxval=scale)
        self.b_motor = jr.uniform(keys[5], (), minval=-scale, maxval=scale)

        self.max_weight = max_weight

    # -------------------------------------------------------------------

    def __call__(
        self,
        x: jax.Array,
        state: SimpleRecurrentState,
        key: jax.Array
    ) -> tuple[SimpleRecurrentState, Float]:
        """Forward pass with recurrent dynamics.

        Args:
            x: External input (scalar, typically from sensory interface)
            state: Previous network state
            key: Random key (unused, for interface compatibility)

        Returns:
            new_state: Updated network state
            energy_loss: Zero (no energy cost)
        """
        # Extract scalar input
        x_scalar = jnp.atleast_1d(x)[0]

        # Sensory unit (LINEAR activation)
        # Input: external + motor feedback + self feedback + bias
        sensory_input = (
            x_scalar +
            state.motor_activation * self.w_motor_to_sensory +
            state.sensory_activation * self.w_sensory_self +
            self.b_sensory
        )
        sensory_activation = sensory_input  # Linear

        # Motor unit (LOGISTIC activation, output in [-1, +1])
        # Input: sensory forward + self feedback + bias
        motor_input = (
            sensory_activation * self.w_forward +
            state.motor_activation * self.w_motor_self +
            self.b_motor
        )
        motor_activation = jnp.tanh(motor_input)  # Maps to [-1, +1]

        new_state = SimpleRecurrentState(
            sensory_activation=sensory_activation,
            motor_activation=motor_activation
        )

        return new_state, jnp.zeros((), dtype=jnp.float32)

    # -------------------------------------------------------------------

    def init(self, key: jax.Array) -> SimpleRecurrentState:
        """Initialize network state to zeros."""
        return SimpleRecurrentState(
            sensory_activation=jnp.zeros(()),
            motor_activation=jnp.zeros(())
        )

    # -------------------------------------------------------------------

    def discretize_weights(self, n_levels: int = 16) -> 'SimpleRecurrentNetwork':
        """Return a copy with weights discretized to n_levels magnitudes.

        This matches the paper's 16 discrete weight levels from 0.0 to 4.1.
        """
        def discretize(w):
            # Map continuous weight to discrete level
            sign = jnp.sign(w)
            magnitude = jnp.abs(w)
            # Discretize magnitude to n_levels from 0 to max_weight
            level = jnp.round(magnitude / self.max_weight * (n_levels - 1))
            discrete_magnitude = level / (n_levels - 1) * self.max_weight
            return sign * discrete_magnitude

        return SimpleRecurrentNetwork(
            max_weight=self.max_weight,
            init_scale=0.0,  # Will be overwritten
            key=jr.key(0)
        ).replace(
            w_forward=discretize(self.w_forward),
            w_sensory_self=discretize(self.w_sensory_self),
            w_motor_self=discretize(self.w_motor_self),
            w_motor_to_sensory=discretize(self.w_motor_to_sensory),
            b_sensory=discretize(self.b_sensory),
            b_motor=discretize(self.b_motor)
        )

    # -------------------------------------------------------------------

    def get_weights_dict(self) -> dict:
        """Return all weights as a dictionary for analysis."""
        return {
            "w_forward": float(self.w_forward),
            "w_sensory_self": float(self.w_sensory_self),
            "w_motor_self": float(self.w_motor_self),
            "w_motor_to_sensory": float(self.w_motor_to_sensory),
            "b_sensory": float(self.b_sensory),
            "b_motor": float(self.b_motor),
        }
