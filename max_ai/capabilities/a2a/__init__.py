"""Remote agents over the A2A protocol, as tools of a MaxAI agent.

Reaching an agent needs the A2A SDK: ``pip install "maxai[a2a]"``.
"""

from ._model import A2AAgentConfig, A2AAnswer, A2AState, A2ATask
from .client_manager import A2AClientManager
from .tool import A2ATool

__all__ = [
    "A2AAgentConfig",
    "A2AAnswer",
    "A2AClientManager",
    "A2AState",
    "A2ATask",
    "A2ATool",
]
