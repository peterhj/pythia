"""Minimal example: direct interaction between two models via :func:`run_pair`
(steering, default) or :func:`run_pair_sync` (``--sync``, strictly sequential).

Setup & wiring
--------------
- **User participant** (``--user-model``): runs with its own
  :class:`DefaultEnvironment` (``exec_command``, ``write_stdin``,
  ``update_plan``, ``apply_patch``) plus ``Icron(external_supervisor=True)``,
  initialized with :data:`DEFAULT_USER_INSTRUCTIONS` (overridable via
  ``--user-instructions``), and seeded with the positional ``prompt``.
- **Assistant participant** (``--assistant-model``): runs with a separate
  4-tool ``codex-classic`` :class:`DefaultEnvironment` (no ``icron``) and no
  system instructions unless ``--assistant-instructions`` is passed.
- **Shared workspace & saves**: both environments point at ``--cwd`` (with
  ``--enable-workspace True`` by default restricting ``apply_patch`` and
  ``exec_command`` ``workdir`` to ``--cwd``). Passing ``--save-dir`` writes
  ``user.jsonl`` / ``user._private/`` and ``assistant.jsonl`` /
  ``assistant._private/`` via :class:`CliSaveWriter` and enables ``coldstart``
  compaction on both contexts.
- **Bridge, steering & exit**: each plain ``end_turn`` reply from the user model is
  persisted to the assistant context and forwarded, and each assistant reply is
  persisted and bridged back to the user model. Under default :func:`run_pair`,
  ``user``-scheduled ``icron`` jobs can wake ``user.context`` even while
  ``assistant`` is mid-turn: ``user`` may run tools and emit a plain reply to
  steer the active ``assistant`` turn (controlled by ``--steer-urgency``), call
  ``icron.yield_(note)`` with a pending local job to let ``assistant`` keep
  working, or call ``icron.yield_(note)`` with no pending jobs to stop
  ``assistant`` and hand off upward. Pass ``--sync`` for strictly sequential
  non-steering execution via :func:`run_pair_sync`. ``--max-turns`` optionally
  caps ``user -> assistant`` exchanges (unbounded by default). Use
  ``python3 -u`` when piping/redirecting stdout so turn-boundary output flushes
  immediately.

Examples
--------
Quick single-repo check (OpenAI Responses catalog models; uses ``OPENAI_API_KEY``)::

    python3 -m pythia.interaction.example_pair \\
        --user-model gpt-6.3-astra-medium \\
        --assistant-model gpt-6.3-astra-high \\
        --save-dir /tmp/pair-demo \\
        "Have the assistant inspect README.md and summarize it, then verify."

Isolated-workspace author/review loop (uses ``OPENAI_API_KEY``)::

    mkdir -p /tmp/pair-work /tmp/pair-saves
    python3 -u -m pythia.interaction.example_pair \\
        --user-model gpt-6.1-sol \\
        --assistant-model gpt-6-luna \\
        --cwd /tmp/pair-work \\
        --save-dir /tmp/pair-saves \\
        --max-turns 8 \\
        "Ask the assistant to write a technical note in this workspace \\
(posix-crash-consistency.md) explaining crash-consistent POSIX file updates \\
on Linux (atomic temp-file write, fsync/fdatasync, rename, parent-directory \\
fsync, writeback error semantics, and common failure modes). Inspect the \\
file, critique any technical inaccuracies, and iterate with the assistant \\
until it passes review. Once it passes, call icron.yield_(note) with a \\
concise summary of what was verified."
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
from typing import Optional, Sequence

from ._cli_save import CliSaveWriter, prepare_cli_save
from .compaction import coldstart_unavailable
from .context import InteractionContext
from .default_environment import DefaultEnvironment
from .items import Init, Instructions, Tools
from .loop import Icron, PairParticipant, TurnHost, Urgency, run_pair, run_pair_sync
from .model_catalog import BUILTIN_MODEL_CATALOG
from .model import close_model
from .model_config import _boolean_argument, model_from_binding
from .runtime_config import InteractionConfig


DEFAULT_USER_INSTRUCTIONS = (
    "You are acting as the user interacting with a software engineering assistant "
    "working in this repository. Each plain message you send is delivered directly "
    "to the assistant, and its reply comes back to you as a user message. You can "
    "use your local tools to verify the assistant's work and schedule icron "
    "check-ins while it runs (a plain reply during an active assistant turn "
    "steers it, while icron.yield_(note) with a pending job lets it continue). "
    "When the task is complete or you need to hand control back to the outer "
    "supervisor, cancel any repeating icron jobs and call icron.yield_(note) "
    "with a concise summary note."
)

_STEER_URGENCIES = {
    "queued": Urgency.QUEUED,
    "immediate": Urgency.IMMEDIATE,
    "preempt": Urgency.PREEMPT,
}


class _PairHost(TurnHost):
    """Minimal TurnHost with optional CliSaveWriter persistence."""

    def __init__(self, save_prefix: Optional[Path], stop_event: threading.Event) -> None:
        self._stop_event = stop_event
        self._save = None
        self._writer = None
        if save_prefix is not None:
            save_prefix.parent.mkdir(parents=True, exist_ok=True)
            self._save = prepare_cli_save(save_prefix, resume=False)
            self._writer = CliSaveWriter(self._save)

    def append(self, context, items) -> None:
        context.extend(items)
        if self._writer is not None:
            self._writer.save(context)

    def compaction_log(self, environment):
        if self._save is None:
            return None
        return self._save.compaction_log(environment)

    def log_path(self):
        return None if self._save is None else self._save.shown

    def should_stop(self) -> bool:
        return self._stop_event.is_set()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a direct two-model (user <-> assistant) interaction using loop.run_pair.",
    )
    parser.add_argument("--user-model", required=True, help="Catalog selector for the user-role model")
    parser.add_argument("--assistant-model", required=True, help="Catalog selector for the assistant-role model")
    parser.add_argument("--cwd", default=".", help="Workspace root for both models' local tools")
    parser.add_argument(
        "--enable-workspace",
        nargs="?",
        const=True,
        default=True,
        type=_boolean_argument,
        metavar="{False,True}",
        help="Restrict local tools to --cwd (default: True)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory for CLI saves (user.jsonl and assistant.jsonl; enables coldstart)",
    )
    parser.add_argument(
        "--user-instructions",
        default=DEFAULT_USER_INSTRUCTIONS,
        help="System instructions for the user-role model",
    )
    parser.add_argument(
        "--assistant-instructions",
        default=None,
        help="Optional system instructions for the assistant-role model (omitted by default)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional maximum number of user -> assistant exchanges (default: unbounded)",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Use synchronous non-steering loop.run_pair_sync instead of steering loop.run_pair",
    )
    parser.add_argument(
        "--steer-urgency",
        choices=tuple(_STEER_URGENCIES),
        default="immediate",
        help="Urgency for mid-turn user steers into an active assistant turn (default: immediate)",
    )
    parser.add_argument("prompt", help="Initial task/scenario delivered to the user-role model")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.max_turns is not None and args.max_turns <= 0:
        print("error: --max-turns must be a positive integer", file=sys.stderr)
        return 2
    if not args.prompt.strip():
        print("error: prompt must not be empty", file=sys.stderr)
        return 2

    cwd = Path(args.cwd).expanduser().resolve()
    m_user = None
    m_asst = None
    icron = None
    stop_event = threading.Event()
    wake_ready = threading.Event()

    try:
        m_user = model_from_binding(BUILTIN_MODEL_CATALOG.bind(None, args.user_model))
        m_asst = model_from_binding(BUILTIN_MODEL_CATALOG.bind(None, args.assistant_model))

        user_save = None if args.save_dir is None else args.save_dir / "user"
        asst_save = None if args.save_dir is None else args.save_dir / "assistant"
        host_u = _PairHost(user_save, stop_event)
        host_a = _PairHost(asst_save, stop_event)

        icron = Icron(external_supervisor=True)
        icron.start(deliver=wake_ready.set)

        with (
            DefaultEnvironment(
                cwd=cwd,
                enable_workspace=args.enable_workspace,
                extra_tools=(icron.tool(),),
            ) as env_u,
            DefaultEnvironment(
                cwd=cwd,
                enable_workspace=args.enable_workspace,
            ) as env_a,
        ):
            ctx_u = InteractionContext()
            ctx_a = InteractionContext()

            u_init = [Init(model=args.user_model)]
            if args.user_instructions is not None:
                u_init.append(Instructions(args.user_instructions))
            u_init.append(Tools(env_u.tool_specs))
            host_u.append(ctx_u, u_init)

            a_init = [Init(model=args.assistant_model)]
            if args.assistant_instructions is not None:
                a_init.append(Instructions(args.assistant_instructions))
            a_init.append(Tools(env_a.tool_specs))
            host_a.append(ctx_a, a_init)

            cfg_u = InteractionConfig.from_model(
                m_user,
                coldstart_unavailable=coldstart_unavailable(env_u.tool_specs, host_u.log_path()),
            ).snapshot()
            cfg_a = InteractionConfig.from_model(
                m_asst,
                coldstart_unavailable=coldstart_unavailable(env_a.tool_specs, host_a.log_path()),
            ).snapshot()

            user_part = PairParticipant(ctx_u, m_user, env_u, cfg_u, host_u)
            asst_part = PairParticipant(ctx_a, m_asst, env_a, cfg_a, host_a)

            def _wait_wake():
                while True:
                    wake = icron.take_wakes()
                    if wake is not None:
                        return wake
                    if stop_event.is_set() or (
                        icron.main.state != "suspended" and icron.undelivered() == 0
                    ):
                        return None
                    wake_ready.wait(timeout=0.2)
                    wake_ready.clear()

            def _print_exchange(role: str, text: str) -> None:
                print(f"[{role}]\n{text}\n", flush=True)

            if args.sync:
                result = run_pair_sync(
                    user_part,
                    asst_part,
                    icron,
                    incoming_text=args.prompt,
                    max_turns=args.max_turns,
                    wait_for_wake=_wait_wake,
                    on_exchange=_print_exchange,
                )
            else:
                result = run_pair(
                    user_part,
                    asst_part,
                    icron,
                    incoming_text=args.prompt,
                    max_turns=args.max_turns,
                    steer_urgency=_STEER_URGENCIES[args.steer_urgency],
                    wait_for_wake=_wait_wake,
                    on_exchange=_print_exchange,
                )
            note = result.handoff.yield_text or result.handoff.final_text or ""
            print(
                f"[pair] source={result.source} kind={result.handoff.kind} "
                f"turns={result.turns}" + (f": {note}" if note else ""),
                flush=True,
            )
            return 0
    except KeyboardInterrupt:
        stop_event.set()
        return 130
    finally:
        if icron is not None:
            icron.close()
        close_model(m_user)
        close_model(m_asst)


if __name__ == "__main__":
    raise SystemExit(main())
