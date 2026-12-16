"""CLI for Partial Observation Replay (`python3 -m pythia.interaction.replay`).

Subcommands:
    inspect  Inspect reconstructed BaseVFS and reverse-engineered git pins at a turn.
    echo     Echo recorded trace turns from --turn through the tool interceptor.
    run      Run live multi-turn rollouts against an OpenAI-compatible ChatCompletions endpoint.
    timestamps  Infer item timestamps (causal or retrospective) or evaluate against recorded timestamps.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import signal
import sys
from typing import List, Optional, Set

from ..chat_completions import ChatCompletionsModel
from ..model import SampleParams
from ..model_catalog import BUILTIN_MODEL_CATALOG
from ..model_config import model_from_binding
from ..toolsets import TOOLSET_NAMES, toolset_argument
from .git_backing import discover_local_git_repos
from .interceptor import PartialObservationReplay
from .rollout import TraceEchoSampler, parse_trace_spec, run_branch_rollout, run_model_rollout
from .timestamps import evaluate_timestamp_inference, format_epoch_utc, infer_trace_timestamps
from .trace import parse_interaction_trace


def cmd_inspect(args: argparse.Namespace) -> int:
    trace = parse_interaction_trace(args.trace, default_cwd=args.workspace)
    turn = args.turn if args.turn is not None else len(trace.tool_turns) // 2
    replay = PartialObservationReplay(
        trace,
        turn,
        workspace_root=args.workspace,
        exec_policy=args.exec_policy,
        repro=args.repro,
        allow_network=args.allow_network,
        enable_git_backing=not args.no_git,
        enable_time_travel_bwd=not args.no_time_travel,
    )
    ctx = replay.prompt_context()
    print(
        f"Trace: {trace.path} ({trace.total_lines} lines, {len(trace.tool_turns)} tool turns, "
        f"{len(trace.compaction_lines)} compactions)"
    )
    print(
        f"Branch turn: {replay.branch_at_turn} | ExecPolicy: {replay.exec_policy} | "
        f"Repro: {replay.repro.requested_level} (bwrap={replay.repro.use_bwrap}) | Active prompt items: {len(ctx)}"
    )
    repo_roots = [pin.abs_root for pin in replay.git_pins.values()] if replay.git_pins else None
    timeline = infer_trace_timestamps(trace, mode="retrospective", git_repo_roots=repo_roots)
    inferred_at = timeline.at_tool_turn(trace, replay.branch_at_turn)
    if inferred_at is not None and inferred_at.t_est is not None:
        lo_s = format_epoch_utc(inferred_at.t_lo) if inferred_at.t_lo is not None else "?"
        hi_s = format_epoch_utc(inferred_at.t_hi) if inferred_at.t_hi is not None else "?"
        print(
            f"Inferred time @ turn {replay.branch_at_turn}: {inferred_at.iso_est} "
            f"(prov={inferred_at.provenance}, bounds=[{lo_s}, {hi_s}], anchors={len(timeline.anchors)})"
        )
    print("BaseVFS stats:", json.dumps(replay.base_vfs.stats, indent=2))
    non_fallback = [
        (r, p) for r, p in replay.git_pins.items()
        if p.provenance not in ("head_fallback", "head_fallback_lazy") or args.all_repos
    ]
    print(f"Git repo pins ({len(replay.git_pins)} discovered, showing {len(non_fallback)} active/matched):")
    for r, p in sorted(non_fallback):
        sha = p.commit_sha[:10] if p.commit_sha else "None"
        print(f"  {r:36s} sha={sha:10s} prov={p.provenance:24s} commit_turn={p.commit_turn} events={len(p.commit_events)}")
    if args.show_files:
        print(f"BaseVFS explicit files ({len(replay.base_vfs.files)}):")
        for fp, st in sorted(replay.base_vfs.files.items())[: args.show_files]:
            info = f"lines={len(st.lines)}" if st.kind == "complete" else f"sparse={len(st.line_map)}"
            print(f"  [{st.kind:8s}] ({st.provenance:15s}) {fp} ({info})")
    return 0


def cmd_echo(args: argparse.Namespace) -> int:
    trace = parse_interaction_trace(args.trace, default_cwd=args.workspace)
    turn = args.turn
    replay = PartialObservationReplay(
        trace,
        turn,
        workspace_root=args.workspace,
        exec_policy=args.exec_policy,
        repro=args.repro,
        allow_network=args.allow_network,
        enable_git_backing=not args.no_git,
        enable_time_travel_bwd=not args.no_time_travel,
        allow_sandbox_exec=not args.no_sandbox,
    )
    if args.non_stop:
        handle = replay.fork_branch("echo_audit")
        counts: Counter = Counter()
        prov_counts: Counter = Counter()
        opt_counts: Counter = Counter()
        turns_slice = trace.tool_turns[turn : turn + args.steps]
        for t in turns_slice:
            res = handle.step(t.name, t.arguments)
            counts[res.status.value] += 1
            prov_counts[res.provenance.split("(")[0]] += 1
            for src in res.optimistic_sources:
                opt_counts[src] += 1
            if args.verbose:
                cmd_preview = str(t.arguments.get("cmd") or t.arguments.get("patch") or "")[:72].replace("\n", " ")
                print(f"  turn {t.turn_idx:4d} {t.name:12s} -> {res.status.value:21s} ({res.provenance:18s}) | {cmd_preview}")
        print(
            f"Trace-echo audit ({len(turns_slice)} turns from turn {turn} in {trace.path.name}, "
            f"exec_policy={replay.exec_policy}, repro={replay.repro.requested_level}, bwrap={replay.repro.use_bwrap}):"
        )
        print("  status counts    :", dict(counts))
        print("  provenance counts:", dict(prov_counts))
        if opt_counts:
            print("  optimistic uses  :", dict(opt_counts))
        print("  dirty CoW overlay:", len(handle.branch.overlay), "files")
    else:
        sampler = TraceEchoSampler(trace, turn, max_turns=args.steps)
        rollout = run_branch_rollout(replay, sampler, policy=args.policy, max_steps=args.steps + 1)
        print(json.dumps(rollout.summary_dict(), indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    def _on_sigterm(_signum, _frame) -> None:
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)

    if args.endpoint_url:
        auth_mode = "none" if not args.api_key else "bearer"
        binding = BUILTIN_MODEL_CATALOG.bind(
            "chat-completions",
            args.model,
            endpoint_url=args.endpoint_url,
            endpoint_auth=auth_mode,
        )
        model = ChatCompletionsModel(
            binding=binding,
            api_key=(args.api_key or None),
            request_timeout_seconds=args.request_timeout,
        )
    else:
        binding = BUILTIN_MODEL_CATALOG.bind(
            None,
            args.model,
            endpoint_auth=("supplied" if args.api_key else None),
        )
        model = model_from_binding(
            binding,
            api_key=(args.api_key or None),
            request_timeout_seconds=args.request_timeout,
        )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tot_tokens = 0
    tot_out_tokens = 0
    unique_ids: Set[int] = set()
    tot_statuses: Counter = Counter()

    with open(out_p, "w", encoding="utf-8") as f:
        for i, raw_spec in enumerate(args.traces):
            if args.max_total_tokens > 0 and tot_tokens >= args.max_total_tokens:
                print(f"Reached --max-total-tokens {args.max_total_tokens} (tot={tot_tokens}); stopping.", flush=True)
                break
            tp, explicit_turn = parse_trace_spec(raw_spec)
            raw_tok_trace = args.token_trace
            if raw_tok_trace is None:
                tok_trace = "token_ids" if args.endpoint_url else None
            else:
                tok_trace = None if (not raw_tok_trace or raw_tok_trace.lower() == "none") else raw_tok_trace
            extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
            params = SampleParams(
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=(args.seed + i * 100) if args.seed is not None else None,
                token_trace=tok_trace,
                extra=extra,
            )
            save_target: Optional[Path] = None
            if args.save:
                sp = Path(args.save)
                save_target = sp if len(args.traces) == 1 else sp.with_name(f"{sp.name}_{i:02d}_{Path(tp).stem}")
            elif args.save_dir:
                sd = Path(args.save_dir)
                turn_tag = f"t{explicit_turn}" if explicit_turn is not None else "mid"
                save_target = sd / f"{i:02d}_{Path(tp).stem}_{turn_tag}"
            try:
                rec = run_model_rollout(
                    model,
                    tp,
                    model_name=args.model,
                    workspace_root=args.workspace,
                    branch_at_turn=explicit_turn,
                    sample_params=params,
                    exec_policy=args.exec_policy,
                    repro=args.repro,
                    allow_network=args.allow_network,
                    instructions=args.instructions,
                    toolset=args.toolset,
                    auto_compaction_context_tokens=args.auto_compaction_context_tokens,
                    max_steps=args.max_steps,
                    save_path=save_target,
                    save_log_reasoning=args.save_log_reasoning,
                )
            except Exception as exc:
                print(f"[{i+1:2d}/{len(args.traces)}] {Path(tp).name:24s} ERROR {type(exc).__name__}: {exc}", flush=True)
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()
            tot_tokens += rec.get("total_sampled_tokens", 0)
            tot_out_tokens += rec.get("total_output_tokens", 0)
            for s in rec.get("samples", []):
                unique_ids.update(s.get("sample_token_ids", []))
            tot_statuses.update(rec.get("tool_status_counts", {}))
            disp_tok = rec.get("total_sampled_tokens") or rec.get("total_output_tokens", 0)
            print(
                f"[{i+1:2d}/{len(args.traces)}] {rec.get('trace','?'):24s} "
                f"pin={rec.get('git_pin','?'):24s} steps={rec.get('num_steps',0)} "
                f"out={disp_tok:5d} stop={rec.get('final_stop_reason','?')} "
                f"wall={rec.get('total_wall_sec',0):5.1f}s tools={rec.get('tool_status_counts',{})}",
                flush=True,
            )

    print(
        f"\nRollout summary: {len(args.traces)} traces, {tot_out_tokens} output tokens "
        f"({tot_tokens} traced token IDs, {len(unique_ids)} unique IDs), "
        f"tool statuses={dict(tot_statuses)}"
    )
    return 0


def cmd_timestamps(args: argparse.Namespace) -> int:
    trace = parse_interaction_trace(args.trace, default_cwd=args.workspace)
    repo_roots = None if args.no_git else [abs_r for _, abs_r in discover_local_git_repos(args.workspace)]
    if args.eval:
        seed_lines = [int(x) for x in args.seed_lines.split(",") if x.strip()] if args.seed_lines else None
        report = evaluate_timestamp_inference(
            trace,
            mode=args.mode,
            git_repo_roots=repo_roots,
            use_file_mtime=args.use_mtime,
            seed_anchor_lines=seed_lines,
        )
        print(json.dumps(report.summary_dict(), indent=2))
        return 0

    cutoff = None
    if args.turn is not None and 0 <= args.turn < len(trace.tool_turns):
        cutoff = trace.tool_turns[args.turn].line_no if args.mode == "causal" else None
    timeline = infer_trace_timestamps(
        trace,
        mode=args.mode,
        cutoff_line=cutoff,
        git_repo_roots=repo_roots,
        use_recorded=not args.mask_recorded,
        use_file_mtime=args.use_mtime,
    )
    print(f"Trace: {trace.path} ({trace.total_lines} lines, mode={timeline.mode})")
    print("Stats:", json.dumps(timeline.stats, indent=2))
    if timeline.anomalies:
        print("Anomalies:")
        for a in timeline.anomalies:
            print(" ", a)
    if args.turn is not None:
        rec = timeline.at_tool_turn(trace, args.turn)
        if rec is not None:
            print(f"Turn {args.turn} (line {rec.line_no}): est={rec.iso_est} prov={rec.provenance} width={rec.interval_width}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Pythia Partial Observation Replay CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect reconstructed BaseVFS and reverse-engineered git pins")
    p_ins.add_argument("trace", help="Path to interaction JSONL trace")
    p_ins.add_argument("--turn", type=int, default=None, help="Branch turn index (default: midpoint)")
    p_ins.add_argument("--workspace", default=str(Path.cwd()), help="Workspace root directory")
    p_ins.add_argument("--exec-policy", choices=("optimistic", "pessimistic"), default="optimistic")
    p_ins.add_argument("--repro", choices=("ambient", "ambient_sandbox", "deterministic_env", "isolated_ns"), default="ambient")
    p_ins.add_argument("--allow-network", action="store_true", help="Allow network/DNS access in bwrap sandboxes (disables --unshare-net)")
    p_ins.add_argument("--no-git", action="store_true")
    p_ins.add_argument("--no-time-travel", action="store_true")
    p_ins.add_argument("--all-repos", action="store_true")
    p_ins.add_argument("--show-files", type=int, default=0)
    p_ins.set_defaults(func=cmd_inspect)

    p_echo = sub.add_parser("echo", help="Echo recorded trace turns from --turn through the tool interceptor")
    p_echo.add_argument("trace", help="Path to interaction JSONL trace")
    p_echo.add_argument("--turn", type=int, required=True)
    p_echo.add_argument("--steps", type=int, default=20)
    p_echo.add_argument("--workspace", default=str(Path.cwd()))
    p_echo.add_argument("--exec-policy", choices=("optimistic", "pessimistic"), default="optimistic")
    p_echo.add_argument("--repro", choices=("ambient", "ambient_sandbox", "deterministic_env", "isolated_ns"), default="ambient")
    p_echo.add_argument("--allow-network", action="store_true", help="Allow network/DNS access in bwrap sandboxes (disables --unshare-net)")
    p_echo.add_argument("--policy", choices=("optimistic", "pessimistic", "prefix"), default=None)
    p_echo.add_argument("--non-stop", action="store_true")
    p_echo.add_argument("--no-git", action="store_true")
    p_echo.add_argument("--no-time-travel", action="store_true")
    p_echo.add_argument("--no-sandbox", action="store_true")
    p_echo.add_argument("--verbose", action="store_true")
    p_echo.set_defaults(func=cmd_echo)

    p_run = sub.add_parser("run", help="Run live model rollouts inside partial-observation replay")
    p_run.add_argument("--endpoint-url", default="", help="Optional Chat Completions URL; omit to use --model from the built-in catalog")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--api-key", default="", help="Optional bearer API key (empty => endpoint_auth='none')")
    p_run.add_argument("--workspace", required=True)
    p_run.add_argument("--traces", nargs="+", required=True, help="Trace paths, optionally with `@turn` suffix")
    p_run.add_argument("--out", required=True, help="Output JSONL path")
    p_run.add_argument("--max-total-tokens", type=int, default=0)
    p_run.add_argument("--max-output-tokens", type=int, default=None)
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--reasoning-effort", default=None, help="Optional SampleParams.extra['reasoning_effort']")
    p_run.add_argument("--token-trace", default=None, help="SampleParams.token_trace (defaults to token_ids with --endpoint-url, else none)")
    p_run.add_argument("--request-timeout", type=float, default=1800.0)
    p_run.add_argument("--exec-policy", choices=("optimistic", "pessimistic"), default="optimistic")
    p_run.add_argument("--repro", choices=("ambient", "ambient_sandbox", "deterministic_env", "isolated_ns"), default="ambient")
    p_run.add_argument("--allow-network", action="store_true", help="Allow network/DNS access in bwrap sandboxes (disables --unshare-net)")
    p_run.add_argument("--instructions", default=None, help="Optional system instructions (omitted by default, matching CLI)")
    p_run.add_argument("--toolset", default=None, type=toolset_argument, metavar="{" + ",".join(TOOLSET_NAMES) + "}")
    p_run.add_argument("--auto-compaction-context-tokens", type=int, default=None)
    p_run.add_argument("--max-steps", type=int, default=None)
    p_run.add_argument("--save", default="", help="Pythia CLI save prefix (PREFIX.jsonl + PREFIX._private/context.jsonl)")
    p_run.add_argument("--save-dir", default="", help="Directory for per-trace Pythia CLI saves")
    p_run.add_argument("--save-log-reasoning", choices=("nil", "assistant"), default="nil")
    p_run.set_defaults(func=cmd_run)

    p_ts = sub.add_parser("timestamps", help="Infer timestamps for a trace or evaluate against recorded timestamps")
    p_ts.add_argument("trace", help="Path to interaction JSONL trace")
    p_ts.add_argument("--workspace", default=str(Path.cwd()))
    p_ts.add_argument("--mode", choices=("retrospective", "causal"), default="retrospective")
    p_ts.add_argument("--turn", type=int, default=None)
    p_ts.add_argument("--eval", action="store_true", help="Mask recorded timestamps and print bias report JSON")
    p_ts.add_argument("--mask-recorded", action="store_true", help="Ignore recorded item timestamps during inference")
    p_ts.add_argument("--use-mtime", action="store_true", help="Allow trace file mtime as retrospective upper bound")
    p_ts.add_argument("--seed-lines", default="", help="Comma-separated 1-based line numbers to seed as reference anchors in --eval")
    p_ts.add_argument("--no-git", action="store_true")
    p_ts.set_defaults(func=cmd_timestamps)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
