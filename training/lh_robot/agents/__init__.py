"""Register this package's history actor and constrained optimizer."""
import importlib
from .policy import ActorCriticHY1021
from .np3o import NP3OHY1021

_runner = importlib.import_module("rsl_rl.runners.on_policy_runner")
_runner.ActorCriticHY1021 = ActorCriticHY1021
_runner.NP3OHY1021 = NP3OHY1021
