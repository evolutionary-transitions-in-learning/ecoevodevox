"""Eat decision motor interface for habituation experiments.

In this interface, the "action" is a binary eat/don't-eat decision
derived from the neural network output. Movement is passive (handled
externally by the sequential world).
"""

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
from jaxtyping import Float, Bool

from .core import MotorInterface, Action, Body, NeuralState, MotorState, Info


class EatDecisionMotorInterface(MotorInterface):
    """Motor interface where action is binary eat decision.

    The neural network output is thresholded to produce an eat/don't-eat
    decision. There is no movement control - agents are moved passively
    through the environment.

    Attributes:
        threshold: Neural output above this value triggers eating
        output_index: Which element of neural output to use (default: last/motor unit)
    """

    threshold: float = 0.0
    output_index: int = -1  # -1 means last element (motor unit in paper's network)

    # -------------------------------------------------------------------

    def decode(
        self,
        neural_state: NeuralState,
        motor_state: MotorState
    ) -> tuple[Action, Float, MotorState, Info]:
        """Decode neural state into eat decision.

        Args:
            neural_state: Current neural network state
            motor_state: Current motor state (unused)

        Returns:
            action: Boolean eat decision
            energy_loss: Zero (no motor energy cost in this paradigm)
            motor_state: Unchanged
            info: Dict containing the raw output value
        """
        # Extract the relevant output from neural state
        if hasattr(neural_state, 'motor_activation'):
            # For SimpleRecurrentNetwork
            output_value = neural_state.motor_activation
        elif hasattr(neural_state, 'v'):
            # For standard RNN/CTRNN with activation vector
            output_value = neural_state.v[self.output_index]
        elif hasattr(neural_state, 'output'):
            # Generic output attribute
            output_value = neural_state.output
        else:
            # Assume neural_state itself is the output
            output_value = jnp.atleast_1d(neural_state)[self.output_index]

        # Threshold to get binary decision
        eat_decision = output_value > self.threshold

        return (
            eat_decision,
            jnp.zeros((), dtype=jnp.float16),  # No energy cost
            motor_state,
            {"output_value": output_value, "eat_decision": eat_decision}
        )

    # -------------------------------------------------------------------

    def move(self, action: Action, body: Body) -> Body:
        """No-op movement - agents don't control their position.

        In the sequential world paradigm, agents are passively moved
        through the stimulus sequence. This method returns the body
        unchanged.
        """
        return body

    # -------------------------------------------------------------------

    def init(self, neural_state: NeuralState, *, key: jax.Array) -> MotorState:
        """Initialize motor state (none needed)."""
        return None
