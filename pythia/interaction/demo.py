from __future__ import annotations

import argparse
import functools
import inspect
import sys
from pathlib import Path
from time import perf_counter
from typing import Optional
from typing import Sequence
from typing import Union
import warnings

from ._cli_editor import safe_text
from .compaction import coldstart_unavailable
from .context import InteractionContext
from .default_environment import DefaultEnvironment
from .display import DisplayItem
from .display import safe_display_item
from .display import InteractionItemRenderer, ToolCallDisplayIds, render_interaction_items
from .environment import Environment
from .experimental_tools import create_inject_user_message_tool
from .items import CompactionMetadata
from .items import Init
from .items import Instructions
from .items import Message
from .items import ModelFailure
from .items import ModelSampleBoundary
from .items import SampleMetadata
from .items import Tools
from .items import TurnSummary
from .items import UserInteractionBoundary
from .loop import TurnHost
from .loop import run_turn
from .media import parse_user_prompt
from .model import Model
from .model import SampleParams
from .model_config import DEFAULT_SAVE_PATH as DEFAULT_SAVE_PATH
from .model_config import build_model
from .model_config import build_parser
from .model_config import google_search_warning
from .model_config import initial_model_name
from .model_config import resolve_save_path
from .model_config import frontend_catalog, prepare_namespace, render_model_catalog
from .model_catalog import DEFAULT_DISPLAY_ASSISTANT
from .model_catalog import DISPLAY_ASSISTANT_VALUES
from .model_catalog import ModelBinding
from ._model_binding_debug import debug_model_binding_path
from ._model_binding_debug import save_debug_model_bindings
from .runtime_config import InteractionConfig
from .runtime_config import InteractionConfigSnapshot
from .runtime_config import RENAMED_CONFIG_KEYS
from .save import InteractionSaveWriter
from .save import resume_interaction_save
from .user import UserInteraction


_SYSTEM_MESSAGE = (
    "You are a repository analyst. Inspect the repository with tools as "
    "needed. Do not modify files when the user only asks for analysis."
)

DEFAULT_PROMPT = "Summarize the repository in the current working directory."
# DEFAULT_PROMPT = "Here is the log for a recent run of the pythia/interaction demo. Let's investigate why there appears to be no interleaved assistant reasoning/response text, but only tool calls."
# DEFAULT_PROMPT = "Here is the log (demo.log.1) for a recent run of the pythia/interaction demo. Let's review the investigation of why there appears to be no interleaved assistant reasoning/response text but only tool calls, and implement a narrow fix for reasoning (no system message change). (Note that we should support both \"reasoning_content\" and \"reasoning\", as the former is still returned by some inference engines (although we might prioritize the latter if it exists and is non-null/non-empty)."
# DEFAULT_PROMPT = "Here is the log (demo.log.1) for a recent run of the pythia/interaction demo. Notice that the blocks (`[user] ...`, `[assistant] ...`, etc.) are not left-indented/delimited like in the existing autopythia/contradex implementation. Let's investigate and plan to re-add the same left-indentation/decoration to pythia.interaction as part of the display item impl."
# DEFAULT_PROMPT = "In pythia.interaction is the model context (list of interaction items) sufficient state for saving/resuming sessions? (Pending/interrupted tool calls/results might pose an issue, but we can ignore those for now so long as those interrupted calls can be swept over on resume.) Assuming sufficiency, let's implement initial support for saving the current session (in interaction.jsonl), and optionally resuming from it by passing --resume to the demo (let's also keep the working tree changes to the demo)."

EXPERIMENTAL_USER_MESSAGE_PROMPT = (
    "Run the synthetic-user-message integration test. Call "
    "`experimental_inject_user_message` exactly once with `{}` before answering. "
    "Do not use other tools. After the host appends the synthetic user message, "
    "reply with exactly `received: ` followed by that message's text, then stop. "
    "Do not call the tool again."
)


def _show(item: DisplayItem, *, markdown: bool = True) -> None:
    """Print a display item, its content's controls made visible first, as the
    CLI and auto print theirs (safe_display_item): model and provider text
    must not drive the terminal. Without ``markdown`` (display.assistant
    plain), an assistant message shows as written. The item itself is
    printed, so its markdown tables keep their natural widths."""
    if item.is_markdown and not markdown:
        item = DisplayItem(item.text, is_diff=item.is_diff, label=item.label)
    print(safe_display_item(item))


class _DemoHost(TurnHost):
    """The demo's side of the shared loop: save after each change, print items."""

    def __init__(self, persist, log_path=None, show=_show, renderer=None):
        self._persist = persist
        self._log_path = log_path
        self._show = show
        self.renderer = (
            InteractionItemRenderer(display_ids=ToolCallDisplayIds())
            if renderer is None
            else renderer
        )

    def log_path(self):
        return self._log_path

    def append(self, context, items):
        context.extend(items)
        self._persist()

    def show(self, items):
        for item in items:
            self._show(item)


def _accept_old_keywords(run):
    """Let ``run`` take the old names of its renamed keywords, with a warning.

    They are the old names of the config keys in RENAMED_CONFIG_KEYS that are
    ``run`` keywords (its request timeout comes with ``sample_params``).
    """
    keywords = inspect.signature(run).parameters
    renamed = {old: new for old, new in RENAMED_CONFIG_KEYS.items() if new in keywords}

    @functools.wraps(run)
    def call(*args, **kwargs):
        for old, new in renamed.items():
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"run() got both {old!r} and its new name {new!r}")
                # FutureWarning, not DeprecationWarning: Python shows it by default.
                warnings.warn(f"demo.run's {old} keyword is deprecated; use {new}.",
                              FutureWarning, stacklevel=2)
                kwargs[new] = kwargs.pop(old)
        return run(*args, **kwargs)

    return call


@_accept_old_keywords
def run(
    model: Model,
    environment: Environment,
    *,
    prompt: Optional[str] = DEFAULT_PROMPT,
    instructions: Optional[Union[str, Instructions]] = None,
    max_samples: Optional[int] = None,
    sample_params: Optional[SampleParams] = None,
    save_path: Optional[Union[str, Path]] = None,
    resume: bool = False,
    enable_auto_compaction: bool = True,
    enable_media: bool = False,
    enable_workspace: bool = True,
    cwd: Path = Path("."),
    auto_compaction_context_tokens: Optional[int] = None,
    max_context_tokens: Optional[int] = None,
    debug_save_model_binding: bool = False,
    debug_raw_tool_call_ids: bool = False,
    compaction_mode: Optional[str] = None,
    compaction_pi_keep_recent_tokens: Optional[int] = None,
    compaction_pi_max_output_tokens: Optional[int] = None,
    display_assistant: str = DEFAULT_DISPLAY_ASSISTANT,
) -> str:
    if not hasattr(model, "sample") or not callable(model.sample):
        raise TypeError("model must provide sample(...)")
    if display_assistant not in DISPLAY_ASSISTANT_VALUES:
        raise ValueError(f"display_assistant must be {' or '.join(DISPLAY_ASSISTANT_VALUES)}")
    show = functools.partial(_show, markdown=display_assistant == "markdown")
    if not isinstance(environment, Environment):
        raise TypeError("environment must be Environment")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a bool")
    if not isinstance(enable_auto_compaction, bool):
        raise TypeError("enable_auto_compaction must be a bool")
    if not isinstance(enable_media, bool):
        raise TypeError("enable_media must be a bool")
    if not isinstance(enable_workspace, bool):
        raise TypeError("enable_workspace must be a bool")
    if not isinstance(debug_save_model_binding, bool):
        raise TypeError("debug_save_model_binding must be a bool")
    if not isinstance(debug_raw_tool_call_ids, bool):
        raise TypeError("debug_raw_tool_call_ids must be a bool")
    if debug_save_model_binding and save_path is None:
        raise ValueError("debug_save_model_binding requires save_path")
    for field_name, value in (
        ("auto_compaction_context_tokens", auto_compaction_context_tokens),
        ("max_context_tokens", max_context_tokens),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"{field_name} must be a positive integer or None")
    if prompt is not None and (
        not isinstance(prompt, str) or not prompt.strip()
    ):
        raise ValueError("prompt must be a non-empty string or None")
    if instructions is not None and not isinstance(
        instructions, (str, Instructions)
    ):
        raise TypeError("instructions must be a string, Instructions, or None")
    # Empty/whitespace-only strings are supported; only absence (None)
    # means "no instructions". Later items override earlier ones.
    instructions_item: Optional[Instructions] = None
    if isinstance(instructions, str):
        instructions_item = Instructions(text=instructions)
    elif isinstance(instructions, Instructions):
        instructions_item = instructions
    if resume and save_path is None:
        raise ValueError("resume requires save_path")
    if max_samples is not None and (
        isinstance(max_samples, bool)
        or not isinstance(max_samples, int)
        or max_samples <= 0
    ):
        raise ValueError("max_samples must be a positive integer or None")
    if sample_params is not None and not isinstance(sample_params, SampleParams):
        raise TypeError("sample_params must be SampleParams or None")
    base_params = sample_params or SampleParams()
    if (
        auto_compaction_context_tokens is not None
        and base_params.auto_compaction_context_tokens is not None
        and auto_compaction_context_tokens != base_params.auto_compaction_context_tokens
    ):
        raise ValueError("Conflicting auto_compaction_context_tokens keyword and sample param")
    # Bind config-owned fields once; the projection keeps the caller's other
    # per-call preferences, including a per-call ``extra`` override.
    inputs = InteractionConfigSnapshot(
        enable_workspace=enable_workspace,
        max_samples=max_samples,
        max_output_tokens=base_params.max_output_tokens,
        timeouts_request_seconds=base_params.request_timeout_seconds,
        enable_auto_compaction=(
            enable_auto_compaction and base_params.enable_auto_compaction is not False
        ),
        auto_compaction_context_tokens=(
            auto_compaction_context_tokens if auto_compaction_context_tokens is not None
            else base_params.auto_compaction_context_tokens
        ),
        max_context_tokens=max_context_tokens,
        compaction_mode=compaction_mode,
        compaction_pi_keep_recent_tokens=compaction_pi_keep_recent_tokens,
        compaction_pi_max_output_tokens=compaction_pi_max_output_tokens,
    )
    reason = coldstart_unavailable(environment.tool_specs, save_path)
    if reason is not None and save_path is None:
        reason += ", and save_path is None"
    config = InteractionConfig.from_model(model, inputs, coldstart_unavailable=reason)
    if config.coldstart_dropped is not None:
        before, after = config.coldstart_dropped
        print(f"Note: compacting with {after}, not compaction_mode "
              f"{compaction_mode or before}: {reason}.", file=sys.stderr)
    turn_config = config.snapshot()
    sample_params = turn_config.sample_params(base_params)
    binding = getattr(model, "binding", None) if debug_save_model_binding else None
    if not isinstance(binding, ModelBinding):
        binding = None

    renderer = InteractionItemRenderer(
        show_raw_tool_call_ids=debug_raw_tool_call_ids,
        display_ids=ToolCallDisplayIds(),
    )
    tools_snapshot = Tools(environment.tool_specs)
    resumed_existing_save = False
    writer = None
    if resume and Path(save_path).exists():
        context, writer, incomplete_line = resume_interaction_save(save_path)
        resumed_existing_save = True

        # Restore the human-visible transcript as well as the model state.
        for display_item in renderer.render_items(context.items):
            show(display_item)
        if incomplete_line is not None:
            # The startup save below truncates the line.
            print(incomplete_line.warning(Path(save_path).name), file=sys.stderr)
    else:
        if resume:
            print(
                f"Warning: no existing {Path(save_path).name} was found; "
                "a fresh one was created.",
                file=sys.stderr,
            )
            if prompt is None:
                prompt = DEFAULT_PROMPT
        if prompt is None:
            raise ValueError("prompt must not be None without resume")
        initial: list = [Init(model=initial_model_name(model))]
        if instructions_item is not None:
            initial.append(instructions_item)
        initial.append(tools_snapshot)
        context = InteractionContext()
        context.extend(tuple(initial))
        if save_path is not None:
            writer = InteractionSaveWriter(save_path)

    if writer is not None:
        writer.save(context)
        if binding is not None:
            warning = save_debug_model_bindings(
                debug_model_binding_path(save_path), {"main": binding},
            )
            if warning is not None:
                print(warning, file=sys.stderr)
        elif debug_save_model_binding:
            print(
                "Warning: model does not expose a resolved model binding; "
                "debug snapshot was not written.",
                file=sys.stderr,
            )

    def _persist() -> None:
        if writer is not None:
            writer.save(context)

    pending_calls = context.pending_tool_calls()
    if pending_calls:
        # A process interruption may leave the durable context after model
        # output but before its tool results.  Complete that batch before
        # asking the model for a new sample.
        result = environment.execute_tool_calls(pending_calls)
        context.extend(result.context_items())
        _persist()
        for display_item in result.display_items(source_calls=pending_calls, renderer=renderer):
            show(display_item)
    if tools_snapshot != context.latest_tools():
        context.append(tools_snapshot)
        _persist()
        for display_item in render_interaction_items((tools_snapshot,)):
            show(display_item)
    elif not resumed_existing_save:
        for display_item in render_interaction_items((tools_snapshot,)):
            show(display_item)

    if (
        not pending_calls and resumed_existing_save
        and prompt is None and instructions_item is None
    ):
        final_text = _final_assistant_text(context)
        if final_text is None or not final_text.strip():
            raise RuntimeError("resumed save has no final assistant text")
        return final_text

    if instructions_item is not None and resumed_existing_save:
        # Append override after pending batch is valid again. Strict
        # tool-sequence validation requires no pending calls here.
        context.extend((instructions_item,))
        _persist()
        for display_item in render_interaction_items((instructions_item,)):
            show(display_item)

    if prompt is not None:
        # For a resumed save, add the follow-up only after any pending
        # tool batch has been made valid again.
        message = parse_user_prompt(
            prompt,
            cwd=Path(cwd).expanduser().resolve(),
            enabled=enable_media,
            enable_workspace=enable_workspace,
        )
        user_interaction = UserInteraction(
            items=(message,),
        )
        context.extend(user_interaction.context_items())
        _persist()
        for display_item in user_interaction.display_items():
            show(display_item)

    result = run_turn(context, model, environment, turn_config,
                      _DemoHost(_persist, None if save_path is None else Path(save_path),
                                show=show, renderer=renderer),
                      sample_params=sample_params)
    return result.final_text


# Preserve the original public demo helper name for existing callers.
run_repository_summary = run


def _final_assistant_text(context: InteractionContext) -> Optional[str]:
    """Return final assistant text if the effective context ends with it."""
    for item in reversed(context.model_items()):
        if isinstance(
            item,
            (
                ModelSampleBoundary,
                SampleMetadata,
                CompactionMetadata,
                TurnSummary,
                UserInteractionBoundary,
            ),
        ):
            continue
        if isinstance(item, ModelFailure):
            return None
        if isinstance(item, Message) and item.role == "assistant":
            return item.content_text
        return None
    return None


def _build_model(args: argparse.Namespace) -> Model:
    return build_model(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = build_parser(
        "Ask a Chat Completions, Messages, Responses, or Codex model to "
        "summarize a repository using Pythia's default local tools."
    )
    parser.add_argument(
        "--experimental-user-message-injection",
        action="store_true",
        help=(
            "include the experimental synthetic-user-message tool and use its "
            "test prompt for fresh sessions unless --prompt is supplied"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        catalog = frontend_catalog(args)
        if args.list_models:
            print(render_model_catalog(catalog))
            return 0
        args = prepare_namespace(args, catalog, use_default_model=True)
        cwd = Path(args.cwd).expanduser().resolve()
        prompt = args.prompt
        print(
            "Warning: exec_command runs without a sandbox; use only with a "
            "trusted model and workspace.",
            file=sys.stderr,
        )
        if not args.enable_workspace:
            print(
                "Warning: workspace path restrictions are disabled; "
                "exec_command workdir and apply_patch paths may resolve "
                "outside --cwd.",
                file=sys.stderr,
            )
        if args.model_binding.endpoint.google_search:
            print(
                google_search_warning(local_tools=True),
                file=sys.stderr,
            )
        config = InteractionConfig.from_namespace(args).snapshot()
        save_path = resolve_save_path(args.save_path)
        if prompt is None and (not args.resume or not save_path.exists()):
            # A missing resume file is also a fresh session. Existing saves
            # must not receive the seed prompt again just to enable the tool.
            prompt = (
                EXPERIMENTAL_USER_MESSAGE_PROMPT
                if args.experimental_user_message_injection
                else DEFAULT_PROMPT
            )
        model = _build_model(args)
        extra_tools = (
            (create_inject_user_message_tool(),)
            if args.experimental_user_message_injection
            else ()
        )
        with DefaultEnvironment(
            cwd=cwd,
            enable_workspace=args.enable_workspace,
            extra_tools=extra_tools,
        ) as environment:
            run(
                model,
                environment,
                prompt=prompt,
                instructions=args.instructions,
                max_samples=config.max_samples,
                sample_params=config.sample_params(),
                save_path=save_path,
                resume=args.resume,
                enable_auto_compaction=config.enable_auto_compaction,
                enable_media=args.enable_experimental_media,
                enable_workspace=config.enable_workspace,
                cwd=cwd,
                auto_compaction_context_tokens=config.auto_compaction_context_tokens,
                max_context_tokens=config.max_context_tokens,
                debug_save_model_binding=args.debug_save_model_binding,
                debug_raw_tool_call_ids=args.debug_raw_tool_call_ids,
                compaction_mode=config.compaction_mode,
                compaction_pi_keep_recent_tokens=config.compaction_pi_keep_recent_tokens,
                compaction_pi_max_output_tokens=config.compaction_pi_max_output_tokens,
                display_assistant=config.display_assistant,
            )
    except Exception as exc:
        print(safe_text(f"demo failed: {exc}"), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
