"""An agent of ours reached by other agents over the A2A protocol.

Needs the A2A SDK: ``pip install "maxai[a2a]"``.
"""

from .server import A2AServer

__all__ = ["A2AServer"]
