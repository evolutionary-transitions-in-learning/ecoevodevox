from .mutation import GeneralizedMutation
from .fitness_proportionate import FitnessProportionateEvolution, FitnessProportionateConfig
from .core import MutationModel, Genotype

mutation_models = {
	"generalized": GeneralizedMutation,
	"fitness_proportionate": FitnessProportionateEvolution,
}