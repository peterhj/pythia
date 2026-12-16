"""Branch Rollout, Model-Agnostic Live Replay Runner, and Simulated Samplers.

Provides two layers:
1. `run_branch_rollout` / `run_pass_at_k`: lightweight sampler-protocol harness with built-in
   `ScriptedSampler`, `AdaptiveFixSampler`, and `TraceEchoSampler` for pass@K & fidelity testing.
2. `run_model_rollout`: model-agnostic live multi-turn replay runner working with **any**
   `pythia.interaction.Model` (`ChatCompletionsModel`, `ResponsesModel`, `ClaudeRelayModel`,
   `GeminiInteractionsModel`, or test doubles), driving `ReplayEnvironment` and
   `BranchColdstartManager` with zero artificial replay-layer limits.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, Union
import uuid

from .._cli_save import CliSave, CliSaveWriter, prepare_cli_save, save_prefix
from ..compaction import should_auto_compact
from ..items import summarize_turn_usage
from ..model import Model, ModelContextWindowError, SampleParams
from .coldstart import BranchColdstartManager
from .environment import ReplayEnvironment
from .interceptor import (
    ExecPolicy,
    ExecutionStatus,
    PartialObservationReplay,
    ReplayBranchHandle,
    ToolExecResult,
)
from .repro import ReproConfig, ReproLevel
from .trace import (
    DEFAULT_REPLAY_INSTRUCTIONS,
    ParsedTrace,
    build_replay_context,
    format_exec_envelope,
    parse_interaction_trace,
)

ReplayPolicy = Literal["optimistic", "pessimistic", "prefix"]
BranchOutcome = Literal[
    "verified_pass",
    "verified_fail",
    "completed_unverified",
    "prefix_stopped",
    "unverifiable",
    "max_steps_reached",
]


@dataclass
class ProposedToolCall:
    name: str
    arguments: Dict[str, Any]
    call_id: str = ""


@dataclass
class ModelAction:
    assistant_text: str = ""
    tool_calls: List[ProposedToolCall] = field(default_factory=list)
    done: bool = False


class ModelSampler(Protocol):
    def __call__(self, context_items: List[Dict[str, Any]], step_idx: int) -> ModelAction:
        ...


@dataclass
class BranchRollout:
    branch_id: str
    branch_at_turn: int
    exec_policy: ExecPolicy
    policy: ReplayPolicy
    repro: Dict[str, Any]
    outcome: BranchOutcome
    stop_reason: str
    generated_items: List[Dict[str, Any]]
    tool_results: List[ToolExecResult]
    dirty_overlay_paths: List[str]
    synthetic_oracle_used: bool = False
    verifier_passed: Optional[bool] = None
    branch_handle: Optional[ReplayBranchHandle] = None

    def summary_dict(self) -> Dict[str, Any]:
        status_counts: Counter = Counter(r.status.value for r in self.tool_results)
        opt_counts: Counter = Counter()
        for r in self.tool_results:
            for src in r.optimistic_sources:
                opt_counts[src] += 1
        strict_grounded = (
            not opt_counts
            and not self.synthetic_oracle_used
            and status_counts.get(ExecutionStatus.MISSING_FILE_FAULT.value, 0) == 0
            and status_counts.get(ExecutionStatus.UNVERIFIABLE_EXTERNAL.value, 0) == 0
            and status_counts.get(ExecutionStatus.UNSUPPORTED_COMMAND.value, 0) == 0
        )
        return {
            "branch_id": self.branch_id,
            "branch_at_turn": self.branch_at_turn,
            "exec_policy": self.exec_policy,
            "policy": self.policy,
            "repro": self.repro,
            "outcome": self.outcome,
            "stop_reason": self.stop_reason,
            "num_tool_calls": len(self.tool_results),
            "status_counts": dict(status_counts),
            "optimistic_source_counts": dict(opt_counts),
            "strict_grounded": strict_grounded,
            "dirty_overlay_paths": self.dirty_overlay_paths,
            "synthetic_oracle_used": self.synthetic_oracle_used,
            "verifier_passed": self.verifier_passed,
        }

    def to_jsonl_items(self, *, include_prefix: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = [{"type": "replay_meta", **self.summary_dict()}]
        if include_prefix:
            items.extend(include_prefix)
        items.extend(self.generated_items)
        return items


def run_branch_rollout(
    replay: PartialObservationReplay,
    sampler: ModelSampler,
    *,
    branch_id: Optional[str] = None,
    policy: Optional[ReplayPolicy] = None,
    max_steps: int = 16,
    verifier: Optional[Callable[[ReplayBranchHandle], bool]] = None,
) -> BranchRollout:
    """Run one re-sampled branch starting from `replay.branch_at_turn` in an isolated CoW overlay."""
    eff_policy: ReplayPolicy = policy if policy is not None else replay.exec_policy
    is_pessimistic_policy = eff_policy == "pessimistic"
    if is_pessimistic_policy and replay.fault_synthesizer is not None:
        raise ValueError(f"{eff_policy} policy forbids fault_synthesizer (must fail closed on unobserved files)")

    handle = replay.fork_branch(branch_id=branch_id)
    context = list(replay.prompt_context())
    generated: List[Dict[str, Any]] = []
    call_seq = 0
    stop_reason = ""
    outcome: BranchOutcome = "max_steps_reached"
    verifier_passed: Optional[bool] = None

    boundary_statuses = {
        ExecutionStatus.MISSING_FILE_FAULT,
        ExecutionStatus.UNVERIFIABLE_EXTERNAL,
        ExecutionStatus.UNSUPPORTED_COMMAND,
    }

    for step_idx in range(max_steps):
        action = sampler(context, step_idx)
        if action.assistant_text:
            msg_item = {"type": "message", "role": "assistant", "content": action.assistant_text}
            context.append(msg_item)
            generated.append(msg_item)

        if action.done or not action.tool_calls:
            if verifier is not None:
                verifier_passed = bool(verifier(handle))
                outcome = "verified_pass" if verifier_passed else "verified_fail"
                stop_reason = "verifier_passed" if verifier_passed else "verifier_failed"
            else:
                outcome = "completed_unverified"
                stop_reason = "model_done"
            break

        aborted = False
        for tc in action.tool_calls:
            call_seq += 1
            cid = tc.call_id or f"replay_{handle.branch_id}_{call_seq}"
            tc_item = {
                "type": "tool_call",
                "name": tc.name,
                "call_id": cid,
                "arguments_json": json.dumps(tc.arguments, ensure_ascii=False),
            }
            res = handle.step(tc.name, tc.arguments)

            if res.status in boundary_statuses:
                if is_pessimistic_policy:
                    outcome = "unverifiable"
                    stop_reason = f"{res.status.value}: {res.output[:140]}"
                    aborted = True
                    break
                if eff_policy == "prefix":
                    outcome = "prefix_stopped"
                    stop_reason = f"{res.status.value}: {res.output[:140]}"
                    aborted = True
                    break
                if res.status == ExecutionStatus.MISSING_FILE_FAULT and res.fault is not None:
                    if tc.name == "exec_command":
                        model_out = format_exec_envelope(
                            f"{res.fault.path}: No such file or directory\n",
                            exit_code=1,
                            chunk_id=call_seq,
                            wall_sec=res.wall_sec,
                        )
                    else:
                        model_out = (
                            f"Tool '{tc.name}' failed: FileNotFoundError: "
                            f"No such file or directory: {res.fault.path}"
                        )
                elif res.status == ExecutionStatus.UNVERIFIABLE_EXTERNAL and tc.name == "exec_command":
                    model_out = format_exec_envelope(
                        "Network/remote command unavailable in offline replay (exit 126)\n",
                        exit_code=126,
                        chunk_id=call_seq,
                        wall_sec=res.wall_sec,
                    )
                else:
                    model_out = res.output
                tr_item = {"type": "tool_result", "call_id": cid, "output": model_out, "success": False}
                context.append(tc_item)
                context.append(tr_item)
                generated.append(tc_item)
                generated.append(tr_item)
                continue

            tr_item = {"type": "tool_result", "call_id": cid, "output": res.output, "success": res.success}
            context.append(tc_item)
            context.append(tr_item)
            generated.append(tc_item)
            generated.append(tr_item)

        if aborted:
            break
    else:
        stop_reason = f"reached max_steps={max_steps}"

    synthetic_used = any(st.provenance == "synthetic_oracle" for st in handle.branch.overlay.values())
    return BranchRollout(
        branch_id=handle.branch_id,
        branch_at_turn=replay.branch_at_turn,
        exec_policy=replay.exec_policy,
        policy=eff_policy,
        repro=replay.repro.to_meta_dict(),
        outcome=outcome,
        stop_reason=stop_reason,
        generated_items=generated,
        tool_results=list(handle.history),
        dirty_overlay_paths=sorted(handle.branch.overlay.keys()),
        synthetic_oracle_used=synthetic_used,
        verifier_passed=verifier_passed,
        branch_handle=handle,
    )


def run_pass_at_k(
    replay: PartialObservationReplay,
    samplers: Sequence[ModelSampler],
    *,
    policy: Optional[ReplayPolicy] = None,
    max_steps: int = 16,
    verifier: Optional[Callable[[ReplayBranchHandle], bool]] = None,
) -> List[BranchRollout]:
    """Run K independent pass@K branches from the same `PartialObservationReplay` point."""
    return [
        run_branch_rollout(
            replay,
            sampler,
            branch_id=f"k{idx}",
            policy=policy,
            max_steps=max_steps,
            verifier=verifier,
        )
        for idx, sampler in enumerate(samplers)
    ]


# ---------------------------------------------------------------------------
# Model-Agnostic Live Pythia `Model` Rollout Runner
# ---------------------------------------------------------------------------
def format_git_pin_summary(replay: PartialObservationReplay) -> str:
    pin0 = replay.git_pins.get(".")
    if pin0 is not None:
        return f"{pin0.provenance}:{(pin0.commit_sha or 'None')[:8]}"
    prio = {
        "explicit_commit": 0,
        "explicit_log": 1,
        "snippet_match": 2,
        "parent_of_future_commit": 3,
        "timestamp_bound": 4,
    }
    non_lazy = [
        (k, v) for k, v in replay.git_pins.items()
        if v.provenance != "head_fallback_lazy" and v.commit_sha
    ]
    non_lazy.sort(key=lambda kv: (prio.get(kv[1].provenance, 9), kv[0]))
    return ",".join(f"{k}={v.commit_sha[:8]}" for k, v in non_lazy[:3]) if non_lazy else "none"


def parse_trace_spec(spec: str) -> Tuple[str, Optional[int]]:
    """Parse `path/to/trace.jsonl` or `path/to/trace.jsonl@turn`."""
    if "@" in spec:
        head, tail = spec.rsplit("@", 1)
        if tail.isdigit() and head:
            return head, int(tail)
    return spec, None


def run_model_rollout(
    model: Model,
    trace_or_replay: Union[str, Path, ParsedTrace, PartialObservationReplay],
    *,
    model_name: Optional[str] = None,
    workspace_root: Optional[Union[str, Path]] = None,
    branch_at_turn: Optional[int] = None,
    sample_params: Optional[SampleParams] = None,
    exec_policy: ExecPolicy = "optimistic",
    repro: Union[ReproLevel, ReproConfig] = "ambient",
    instructions: str = DEFAULT_REPLAY_INSTRUCTIONS,
    redact: Optional[Callable[[str], str]] = None,
    enable_coldstart: bool = True,
    toolset: Optional[str] = None,
    auto_compaction_context_tokens: Optional[int] = None,
    max_steps: Optional[int] = None,
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    save_path: Optional[Union[str, Path]] = None,
    save_log_reasoning: str = "nil",
) -> Dict[str, Any]:
    """Run one live multi-turn rollout against any `pythia.interaction.Model` inside partial-observation replay.

    Leaves context/output caps to Pythia and the model itself (`max_steps=None` runs until natural end_turn).
    Automatically handles `ModelContextWindowError` and `icron compact()` via `BranchColdstartManager`.

    When `save_path` is given, writes the branched interaction incrementally using Pythia's canonical CLI save
    layout (`prepare_cli_save` + `CliSaveWriter`: `PREFIX.jsonl` public log, `PREFIX._private/context.jsonl`
    full log, and `PREFIX.summary.md` if coldstart compaction fires), identical to a regular Pythia session.
    """
    if isinstance(trace_or_replay, PartialObservationReplay):
        eng = trace_or_replay
        trace = eng.trace
        turn = eng.branch_at_turn
    else:
        ws = str(Path(workspace_root).resolve()) if workspace_root is not None else ""
        if isinstance(trace_or_replay, ParsedTrace):
            trace = trace_or_replay
        else:
            trace = parse_interaction_trace(trace_or_replay, default_cwd=ws)
        n_turns = len(trace.tool_turns)
        turn = branch_at_turn if branch_at_turn is not None else max(1, min(n_turns - 1, n_turns // 2))
        eng = PartialObservationReplay(
            trace,
            turn,
            workspace_root=ws or trace.workspace_cwd,
            exec_policy=exec_policy,
            repro=repro,
        )

    params = sample_params if sample_params is not None else SampleParams()
    resolved_model_name = (
        model_name
        or getattr(getattr(model, "binding", None), "model", None)
        or getattr(model, "model", None)
        or getattr(model, "name", None)
        or "replay-model"
    )
    branch_id = f"live_{trace.path.stem}_t{turn}_{uuid.uuid4().hex[:6]}"
    handle = eng.fork_branch(branch_id)
    compact_requests: List[Optional[str]] = []

    with ReplayEnvironment(
        handle,
        enable_icron=True,
        toolset=toolset,
        on_compact_request=(compact_requests.append if enable_coldstart else None),
        redact_output=redact,
    ) as env:
        effective_instructions = instructions
        if instructions == DEFAULT_REPLAY_INSTRUCTIONS and toolset is not None:
            tool_names = [s.name for s in env.tool_specs]
            if tool_names == ["icron"]:
                effective_instructions = (
                    "You are a software engineering assistant working in a local repository. "
                    "Use the provided `icron` tool to run Python (including file I/O, `os`, and "
                    "`subprocess`) to inspect files, make edits, and verify with tests."
                )
            elif tool_names:
                listed = ", ".join(f"`{name}`" for name in tool_names)
                effective_instructions = (
                    "You are a software engineering assistant working in a local repository. "
                    f"Use the provided tools ({listed}) to inspect files, make edits, and verify with tests."
                )
            else:
                effective_instructions = (
                    "You are a software engineering assistant. Answer using the provided conversation context."
                )
        ctx = build_replay_context(
            eng.prompt_context(),
            model_name=str(resolved_model_name),
            tool_specs=env.tool_specs,
            instructions=effective_instructions,
            redact=redact,
        )
        if ctx is None:
            return {
                "trace": trace.path.name,
                "branch_at_turn": turn,
                "skipped": "empty_prompt_context",
                "exec_policy": eng.exec_policy,
                "repro": eng.repro.to_meta_dict(),
                "samples": [],
            }

        samples_out: List[Dict[str, Any]] = []
        status_counts: Counter = Counter()
        t_start = time.monotonic()
        n_compactions = 0
        final_assistant_text = ""

        cli_save: Optional[CliSave] = None
        save_writer: Optional[CliSaveWriter] = None
        save_summary_path: Optional[Path] = None
        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            cli_save = prepare_cli_save(sp, resume=False, reasoning=save_log_reasoning)
            save_writer = CliSaveWriter(cli_save, reasoning=save_log_reasoning)
            cl = cli_save.compaction_log()
            save_summary_path = cl.summary_path if cl is not None else None

        def _flush_save(cs_mgr_obj: Optional[BranchColdstartManager]) -> None:
            if save_writer is not None:
                save_writer.save(ctx)
            if save_summary_path is not None and cs_mgr_obj is not None and cs_mgr_obj.summary_path.is_file():
                save_summary_path.write_text(
                    cs_mgr_obj.summary_path.read_text(encoding="utf-8", errors="replace"),
                    encoding="utf-8",
                )

        with tempfile.TemporaryDirectory(prefix="por_coldstart_") as cs_td:
            cs_mgr = BranchColdstartManager(branch_id, Path(cs_td)) if enable_coldstart else None
            if cs_mgr is not None:
                cs_mgr.sync_to_branch(ctx, handle)
            _flush_save(cs_mgr)

            step_idx = 0
            while max_steps is None or step_idx < max_steps:
                if (
                    auto_compaction_context_tokens is not None
                    and cs_mgr is not None
                    and should_auto_compact(ctx, auto_compaction_context_tokens)
                    and cs_mgr.compact(ctx, env.tool_specs, handle)
                ):
                    _flush_save(cs_mgr)
                step_params = (
                    replace(params, seed=params.seed + step_idx)
                    if params.seed is not None
                    else params
                )
                try:
                    sample = model.sample(ctx, tools=env.tool_specs, sample_params=step_params)
                except ModelContextWindowError:
                    if cs_mgr is not None and cs_mgr.compact(ctx, env.tool_specs, handle):
                        _flush_save(cs_mgr)
                        sample = model.sample(ctx, tools=env.tool_specs, sample_params=step_params)
                    else:
                        raise

                if (
                    str(sample.stop_reason or "") == "model_context_window_exceeded"
                    and cs_mgr is not None
                    and cs_mgr.compact(ctx, env.tool_specs, handle)
                ):
                    _flush_save(cs_mgr)
                    sample = model.sample(ctx, tools=env.tool_specs, sample_params=step_params)

                ctx.extend(sample.context_items())
                if cs_mgr is not None:
                    cs_mgr.sync_to_branch(ctx, handle)
                _flush_save(cs_mgr)

                if sample.last_assistant_text:
                    final_assistant_text = str(sample.last_assistant_text)

                tok_ids: List[int] = []
                prompt_toks = 0
                cached_toks = 0
                if sample.tokens is not None:
                    if sample.tokens.sample_token_ids is not None:
                        tok_ids = [int(x) for x in sample.tokens.sample_token_ids]
                    if sample.tokens.prefix_token_ids is not None:
                        prompt_toks = int(sample.tokens.prefix_offset or 0) + len(sample.tokens.prefix_token_ids)
                    cached_toks = int(sample.tokens.prefix_offset or 0)
                out_toks = len(tok_ids)
                if getattr(sample, "usage", None) is not None:
                    if getattr(sample.usage, "input_tokens", None) and prompt_toks == 0:
                        prompt_toks = int(sample.usage.input_tokens)
                    if getattr(sample.usage, "cached_input_tokens", None):
                        cached_toks = int(sample.usage.cached_input_tokens)
                    if getattr(sample.usage, "output_tokens", None):
                        out_toks = int(sample.usage.output_tokens)

                step_rec: Dict[str, Any] = {
                    "step_idx": step_idx,
                    "elapsed_sec": round(float(sample.elapsed_seconds or 0.0), 3),
                    "stop_reason": str(sample.stop_reason or ""),
                    "prompt_tokens": prompt_toks,
                    "cached_tokens": cached_toks,
                    "output_tokens": out_toks,
                    "num_sample_tokens": len(tok_ids),
                    "sample_token_ids": tok_ids,
                    "has_assistant_text": bool(sample.last_assistant_text),
                    "tool_calls": [tc.name for tc in sample.tool_calls],
                    "tool_statuses": [],
                }

                if not sample.tool_calls:
                    samples_out.append(step_rec)
                    if on_step is not None:
                        on_step(step_rec)
                    break

                before_n = len(env.exec_log)
                env_res = env.execute_tool_calls(sample.tool_calls)
                ctx.extend(env_res.context_items())
                if cs_mgr is not None:
                    cs_mgr.sync_to_branch(ctx, handle)
                _flush_save(cs_mgr)

                if compact_requests and cs_mgr is not None:
                    compact_requests.clear()
                    cs_mgr.compact(ctx, env.tool_specs, handle)
                    _flush_save(cs_mgr)

                for r in env.exec_log[before_n:]:
                    status_counts[r.status.value] += 1
                    step_rec["tool_statuses"].append(
                        {
                            "tool": r.tool_name,
                            "status": r.status.value,
                            "prov": r.provenance,
                            "wall_sec": round(r.wall_sec, 3),
                        }
                    )
                samples_out.append(step_rec)
                if on_step is not None:
                    on_step(step_rec)
                step_idx += 1

            n_compactions = cs_mgr.compactions if cs_mgr is not None else 0
            if samples_out and not ctx.pending_tool_calls():
                summary_item = summarize_turn_usage(
                    ctx.items,
                    elapsed_seconds=max(0.0, time.monotonic() - t_start),
                )
                ctx.append(summary_item)
                _flush_save(cs_mgr)

        latest_plan = env.latest_plan
        final_plan: Optional[Dict[str, Any]] = (
            {
                "explanation": latest_plan.explanation,
                "plan": [{"step": st.step, "status": st.status} for st in latest_plan.plan],
            }
            if latest_plan is not None
            else None
        )
        modified_files = sorted(
            p for p in handle.branch.overlay if not p.startswith(".interaction/replay_")
        )

    out: Dict[str, Any] = {
        "trace": trace.path.name,
        "branch_at_turn": turn,
        "git_pin": format_git_pin_summary(eng),
        "exec_policy": eng.exec_policy,
        "repro": eng.repro.to_meta_dict(),
        "total_wall_sec": round(time.monotonic() - t_start, 2),
        "num_steps": len(samples_out),
        "coldstart_compactions": n_compactions,
        "total_output_tokens": sum(s["output_tokens"] for s in samples_out),
        "total_sampled_tokens": sum(s["num_sample_tokens"] for s in samples_out),
        "final_stop_reason": samples_out[-1]["stop_reason"] if samples_out else "",
        "final_assistant_text": final_assistant_text,
        "final_plan": final_plan,
        "modified_files": modified_files,
        "tool_status_counts": dict(status_counts),
        "samples": samples_out,
    }
    if cli_save is not None:
        assert save_path is not None
        out["save_prefix"] = str(save_prefix(save_path))
        out["save_public_log"] = str(cli_save.public) if cli_save.public is not None else None
        out["save_full_log"] = str(cli_save.log)
    return out


# ---------------------------------------------------------------------------
# Built-in Simulated Samplers for Dev/Testing & Trace Self-Consistency Eval
# ---------------------------------------------------------------------------
class ScriptedSampler:
    """Deterministic scripted model sampler for testing novel re-sampled trajectories."""

    def __init__(self, actions: Sequence[ModelAction]) -> None:
        self._actions = list(actions)

    def __call__(self, context_items: List[Dict[str, Any]], step_idx: int) -> ModelAction:
        if step_idx < len(self._actions):
            return self._actions[step_idx]
        return ModelAction(assistant_text="Done.", done=True)


class AdaptiveFixSampler:
    """Simulated two-attempt sampler that inspects tool failure output and self-corrects on retry."""

    def __init__(
        self,
        first_action: ModelAction,
        on_error_action: ModelAction,
        verify_action: ModelAction,
        final_text: str = "Verified fix.",
    ) -> None:
        self.first_action = first_action
        self.on_error_action = on_error_action
        self.verify_action = verify_action
        self.final_text = final_text

    def __call__(self, context_items: List[Dict[str, Any]], step_idx: int) -> ModelAction:
        if step_idx == 0:
            return self.first_action
        if step_idx == 1:
            return self.verify_action
        if step_idx == 2:
            last_res = next((it for it in reversed(context_items) if it.get("type") == "tool_result"), None)
            if last_res is not None and not last_res.get("success", True):
                return self.on_error_action
            return ModelAction(assistant_text=self.final_text, done=True)
        if step_idx == 3:
            return self.verify_action
        return ModelAction(assistant_text=self.final_text, done=True)


class TraceEchoSampler:
    """Replays the original trace's tool turns starting at `start_turn` to measure replay fidelity."""

    def __init__(self, trace: ParsedTrace, start_turn: int, *, max_turns: int = 20) -> None:
        self._turns = trace.tool_turns[start_turn : start_turn + max_turns]

    def __call__(self, context_items: List[Dict[str, Any]], step_idx: int) -> ModelAction:
        if step_idx >= len(self._turns):
            return ModelAction(assistant_text="Trace echo complete.", done=True)
        t = self._turns[step_idx]
        return ModelAction(
            tool_calls=[ProposedToolCall(name=t.name, arguments=dict(t.arguments), call_id=t.call_id)]
        )
