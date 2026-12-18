"""The shared turn loop and the supervision protocol, as reusable parts.

The package imports only lower layers of ``pythia.interaction`` (never
``auto``, ``cli`` or ``demo``), writes no files and prints nothing; hosts do.
"""

from .supervision import Fault
from .supervision import SupervisedHandle
from .supervision import YIELD_KINDS
from .supervision import Yield
from .supervision import YieldChannel
from .supervision import YieldTool
from .supervision import run_supervised_task
from .supervision import supervise
from .supervision import supervised_turn
from .supervision import turn_yield
from .icron import Icron
from .icron import IcronError
from .icron import IcronLimits
from .icron import IcronStatus
from .kernel import Interrupt
from .kernel import AutoRetryPolicy
from .kernel import auto_retry_policy
from .kernel import MissingFinalText
from .kernel import SampleLimitExceeded
from .kernel import Steer
from .kernel import TurnHost
from .kernel import TurnResult
from .kernel import run_turn
from .pair import NestedPair
from .pair import PairPeer
from .pair import PairParticipant
from .pair import PairResult
from .pair import run_pair
from .pair import run_pair_sync
from .preemption import Preemption
from .preemption import Urgency
from .preemption import command_urgency
from .preemption import escalated_stop
from .preemption import urgency_marker
from .tail import TurnTail
from .tail import turn_tail
from .tail import unfinished_turn

__all__ = [
    "Fault",
    "Icron",
    "IcronError",
    "IcronLimits",
    "IcronStatus",
    "Interrupt",
    "AutoRetryPolicy",
    "MissingFinalText",
    "NestedPair",
    "PairParticipant",
    "PairPeer",
    "PairResult",
    "Preemption",
    "SampleLimitExceeded",
    "Steer",
    "SupervisedHandle",
    "TurnHost",
    "TurnResult",
    "TurnTail",
    "Urgency",
    "YIELD_KINDS",
    "Yield",
    "YieldChannel",
    "YieldTool",
    "auto_retry_policy",
    "command_urgency",
    "escalated_stop",
    "run_supervised_task",
    "run_pair",
    "run_pair_sync",
    "run_turn",
    "supervise",
    "supervised_turn",
    "turn_tail",
    "turn_yield",
    "unfinished_turn",
    "urgency_marker",
]
