from .core import SensoryInterface
from .spatially_embedded import SpatiallyEmbeddedSensoryInterface
from .flatten import FlattenSensoryInterface
from .binary_noisy import BinaryNoisySensoryInterface

sensory_interfaces = {
	"spatially_embedded": SpatiallyEmbeddedSensoryInterface,
	"flatten": FlattenSensoryInterface,
	"binary_noisy": BinaryNoisySensoryInterface,
}