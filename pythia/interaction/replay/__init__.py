"""Partial Observation Replay for Pythia interaction traces (`pythia.interaction.replay`).

Reconstructs historical partial filesystem & git state across trace compaction boundaries,
and executes branched model re-samples using lazy Copy-on-Write overlays layered over
reverse-engineered git commits, time-travel VFS observations, and optional read-only host fallback.
"""
from __future__ import annotations

from .coldstart import BranchColdstartManager, parse_icron_compact_focus
from .environment import ReplayEnvironment, canonical_replay_tool_specs, make_pythia_environment
from .git_backing import GitBacking, GitRepoPin, discover_local_git_repos, reverse_engineer_git_pins
from .interceptor import (
    ExecPolicy,
    ExecutionStatus,
    PartialObservationInterceptor,
    PartialObservationReplay,
    ReplayBranchHandle,
    ToolExecResult,
)
from .repro import ReproConfig, ReproLevel, ResolvedRepro, probe_bwrap_capabilities, resolve_repro_config
from .rollout import (
    AdaptiveFixSampler,
    BranchOutcome,
    BranchRollout,
    ModelAction,
    ModelSampler,
    ProposedToolCall,
    ReplayPolicy,
    ScriptedSampler,
    TraceEchoSampler,
    format_git_pin_summary,
    parse_trace_spec,
    run_branch_rollout,
    run_model_rollout,
    run_pass_at_k,
)
from .trace import (
    DEFAULT_REPLAY_INSTRUCTIONS,
    ParsedToolOutput,
    ParsedTrace,
    ToolTurn,
    build_replay_context,
    format_exec_envelope,
    parse_interaction_trace,
    parse_tool_output_envelope,
)
from .vfs import BaseVFS, CoWBranch, FileState, MissingFileFault, build_base_vfs, normalize_vfs_path

__all__ = [
    "AdaptiveFixSampler",
    "BaseVFS",
    "BranchColdstartManager",
    "BranchOutcome",
    "BranchRollout",
    "CoWBranch",
    "DEFAULT_REPLAY_INSTRUCTIONS",
    "ExecPolicy",
    "ExecutionStatus",
    "FileState",
    "GitBacking",
    "GitRepoPin",
    "MissingFileFault",
    "ModelAction",
    "ModelSampler",
    "ParsedToolOutput",
    "ParsedTrace",
    "PartialObservationInterceptor",
    "PartialObservationReplay",
    "ProposedToolCall",
    "ReplayBranchHandle",
    "ReplayEnvironment",
    "ReplayPolicy",
    "ReproConfig",
    "ReproLevel",
    "ResolvedRepro",
    "ScriptedSampler",
    "ToolExecResult",
    "ToolTurn",
    "TraceEchoSampler",
    "build_base_vfs",
    "build_replay_context",
    "canonical_replay_tool_specs",
    "discover_local_git_repos",
    "format_exec_envelope",
    "format_git_pin_summary",
    "make_pythia_environment",
    "normalize_vfs_path",
    "parse_icron_compact_focus",
    "parse_interaction_trace",
    "parse_tool_output_envelope",
    "parse_trace_spec",
    "probe_bwrap_capabilities",
    "resolve_repro_config",
    "reverse_engineer_git_pins",
    "run_branch_rollout",
    "run_model_rollout",
    "run_pass_at_k",
]
