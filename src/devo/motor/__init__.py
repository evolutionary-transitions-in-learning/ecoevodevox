from .braitenberg import BraitenbergMotorInterface
#from .ciliated import CiliatedMotorInterface
from .eat_decision import EatDecisionMotorInterface
from .core import MotorInterface

motor_interfaces = {
	"braitenberg": BraitenbergMotorInterface,
	#"cilia": CiliatedMotorInterface
	"eat_decision": EatDecisionMotorInterface,
}