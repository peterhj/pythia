# Pythia Interaction Format

Post-hoc specification of the durable JSONL interaction item format implemented in
`pythia/interaction/` (`items.py`, `context.py`, `save.py`, `_cli_save.py`, `usage.py`,
and `tokens/__init__.py`).

---

## 1. Container & Line Encoding

An interaction log is an **append-only UTF-8 JSON Lines (JSONL)** file:

- One JSON object per line, terminated by `\n` (`0x0A`).
- Line numbers are 1-based and immutable once appended (coldstart compaction pointers reference
  lines `1–N`).
- Serialized via `json.dumps(record, ensure_ascii=False)` passed through
  `_provider_text.json_text_escaped`: DEL (`U+007F`), C1 controls, invisible format characters,
  and Unicode line/paragraph separators (`U+2028`, `U+2029`) are written as `\uXXXX` escapes so
  terminal viewers (`cat`, `tail -f`) cannot be driven or garbled. Lone surrogates are rejected
  by UTF-8 encoding.
- Floating-point numbers must be finite (no `NaN` or `Infinity` in JSON; `LogProbs` NaN values
  inside `sample_metadata.tokens` are stored as packed IEEE-754 float32 bytes in base64).
- Readers (`resume_interaction_save`) tolerate a trailing incomplete line left by an interrupted
  append (`IncompleteSaveLine`) and report it separately rather than failing the whole log.

---

## 2. Common Envelope & Timestamps

Every line decodes to a JSON object with a required `"type"` discriminator string:

- **19 context item types** that appear in full (private) context logs (`_ITEM_TYPES` in
  `save.py`).
- **2 public-log item types** (`"nil"` and `"error"`, `_PUBLIC_LOG_TYPES` in `save.py`) that
  normally appear only in the public save log (`PREFIX.jsonl`) to preserve 1-to-1 line numbering
  and are rejected with `PublicLogError` if loaded as a full context log.

### `"timestamp"` (optional, trailing)

- Every top-level item accepts an optional `"timestamp"` string in UTC ISO 8601 format with
  microseconds and trailing `Z`: `YYYY-MM-DDTHH:MM:SS.ffffffZ`
  (regex `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$`).
- Serialized **last** in the JSON object so prefix scanners remain unaffected.
- Omitted when `None`, and always omitted on nested items inside `user_tool_call.call`,
  `user_tool_result.result`, and `context_prefix.prefix_items`.
- `InteractionContext.append()` / `extend()` automatically stamps items whose `timestamp` is
  `None` using a single UTC timestamp per call; `timestamp` is excluded from dataclass equality
  and `repr`.

---

## 3. Canonical Item Types

Unless noted otherwise, optional fields whose value is `None` (or empty list/tuple where noted)
are **omitted** from the JSON object.

### Summary Table

| # | `"type"` | Python class | Status | Model-visible? | Public log (`PREFIX.jsonl`) |
|---|---|---|---|---|---|
| 1 | `init` | `Init` | Active | No (routing/identity) | Kept |
| 2 | `instructions` | `Instructions` | Active | Yes (last-wins, hoisted) | Kept |
| 3 | `tools` | `Tools` | Active | No (audit snapshot) | Kept |
| 4 | `message` | `Message` | Active | Yes | Kept |
| 5 | `reasoning` | `Reasoning` | Active | Yes (provider-dependent) | `{"type": "nil"}` or assistant text (see §5) |
| 6 | `tool_call` | `ToolCall` | Active | Yes | Kept |
| 7 | `tool_result` | `ToolResult` | Active | Yes | Kept |
| 8 | `context_prefix` | `ContextPrefix` | Active | Replaces active prefix | `prefix_items` projected (see §5) |
| 9 | `model_tool_call` | `ModelToolCall` | Active | Yes (originating adapter) | `payload` stripped |
| 10 | `model_tool_result` | `ModelToolResult` | Active | Yes (originating adapter) | `payload` stripped |
| 11 | `opaque_compaction` | `OpaqueCompaction` | Deprecated | Yes (originating adapter) | Kept |
| 12 | `user_tool_call` | `UserToolCall` | Active | No (log-only) | Kept |
| 13 | `user_tool_result` | `UserToolResult` | Active | No (log-only) | Kept |
| 14 | `user_interaction_boundary` | `UserInteractionBoundary` | Active | No (delimiter) | Kept |
| 15 | `model_sample_boundary` | `ModelSampleBoundary` | Active | No (delimiter) | Kept |
| 16 | `compaction_metadata` | `CompactionMetadata` | Active | No (accounting) | Kept |
| 17 | `sample_metadata` | `SampleMetadata` | Active | No (accounting/continuity) | `tokens` stripped |
| 18 | `turn_summary` | `TurnSummary` | Active | No (cumulative summary) | Kept |
| 19 | `model_failure` | `ModelFailure` | Active | No (diagnostics) | `{"type": "error"}` |
| 20 | `error` | *(public log only)* | Active | No (failure placeholder) | Emitted for `model_failure` |
| 21 | `nil` | *(public log only)* | Active | No (nil placeholder) | Emitted for omitted items (e.g., `reasoning`) |

---

### 3.1 Standard Items

#### 1. `init` (`Init`)
Durable identity established before an interaction begins. Must appear at index `0` if present.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"init"` | Yes | |
| `prefix_id` | `string` | Yes | Non-empty, no newlines. Default: `context_<32 hex chars>`. Used for registry key and prefix-cache routing (`prompt_cache_key`). |
| `model` | `string` | No | Non-empty if present; omitted when `None`. |
| `timestamp` | `string` | No | UTC ISO 8601 (`...ffffffZ`). |

#### 2. `instructions` (`Instructions`)
Persistent system instructions (mapped to `system`, `developer` on Codex, or
`system_instruction` on Gemini).

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"instructions"` | Yes | |
| `text` | `string` | Yes | Empty and whitespace-only strings are preserved; absence of an `instructions` item means no instructions. |
| `timestamp` | `string` | No | |

#### 3. `tools` (`Tools`)
Audit-only snapshot of tool schemas advertised at a point in the session. Not restored as model
input; runtime `tools=` remains authoritative.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"tools"` | Yes | |
| `specs` | `array<object>` | Yes | Each element: `{"name": string, "description": string, "parameters": object}`. Names must be unique and match `^[A-Za-z0-9_-]+$`; `parameters` must be finite JSON (`depth <= 64`). Empty `[]` records no tools. |
| `timestamp` | `string` | No | |

#### 4. `message` (`Message`)
Input or output message (there is no separate output message type).

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"message"` | Yes | |
| `role` | `string` | Yes | Non-empty (typically `"user"`, `"assistant"`, or legacy `"system"`). |
| `content` | `string \| array<ContentPart>` | Yes | Plain `string` when text-only (a list containing only `text` parts is canonicalized to `"\n".join(...)` on decode). Non-text parts require `role == "user"`. |
| `experimental_citations` | `array<ExperimentalCitation>` | No | Omitted when empty. Only permitted when `role == "assistant"` and `content` is a plain `string`. |
| `timestamp` | `string` | No | |

**`ContentPart` union** (inside `message.content` array):
- `{"type": "text", "text": string}` (`TextPart`)
- `{"type": "media", "source_uri": string}` (`MediaPart`; non-empty, no newlines; `http(s):` or `data:` URI)

**`ExperimentalCitation` object** (inside `message.experimental_citations`):
- `start`: nonnegative integer (0-based Unicode codepoint offset into `content`)
- `end`: nonnegative integer (`start <= end <= len(content)`, half-open `[start, end)`)
- At least one of optional `url` (single-line non-empty string), `title` (single-line non-empty
  string), or `cited_text` (non-empty string).

#### 5. `reasoning` (`Reasoning`)
Model reasoning / thinking block.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"reasoning"` | Yes | |
| `content` | `string` | Yes | Plain reasoning text (may be `""`). |
| `summary` | `array<string>` | Yes | Summary paragraphs (may be `[]`; defaults to `[]` on read). |
| `encrypted_content` | `string` | No | Non-empty opaque encrypted reasoning blob (e.g., OpenAI Responses). Omitted when `None`. |
| `content_signature` | `string` | No | Non-empty provider signature (e.g., Anthropic thinking / Gemini thought signature). Omitted when `None`. |
| `timestamp` | `string` | No | |

#### 6. `tool_call` (`ToolCall`)
Local tool invocation dispatched to `Environment`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"tool_call"` | Yes | |
| `name` | `string` | Yes | Non-empty. |
| `call_id` | `string` | Yes | Non-empty; unique within an active context prefix. |
| `arguments_json` | `string` | Yes | JSON-encoded argument string (may be empty/malformed if emitted by model). |
| `timestamp` | `string` | No | |

#### 7. `tool_result` (`ToolResult`)
Local tool execution result paired with a preceding `tool_call`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"tool_result"` | Yes | |
| `call_id` | `string` | Yes | Non-empty; must match an unresolved `tool_call.call_id`. |
| `output` | `string` | Yes | Tool output text. |
| `success` | `boolean` | Yes | Defaults to `true` on read. |
| `timestamp` | `string` | No | |

#### 8. `context_prefix` (`ContextPrefix`)
Installs a new model-visible prefix at this point in the append-only log, replacing all earlier
effective items while leaving earlier lines untouched.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"context_prefix"` | Yes | |
| `prefix_items` | `array<Item>` | Yes | Nested canonical item objects (serialized without nested `timestamp`). Must not contain `init`, `context_prefix`, `user_tool_call`, `user_tool_result`, `compaction_metadata`, or `model_failure`, and must have no unresolved `tool_call`s. |
| `timestamp` | `string` | No | |

---

### 3.2 Other / Nonstandard Items (Provider-Specific & User Tools)

#### 9. `model_tool_call` (`ModelToolCall`)
Provider-executed tool call (e.g., Gemini server-side `google_search`). Never dispatched to a
local `Environment`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"model_tool_call"` | Yes | |
| `name` | `string` | Yes | Single-line non-empty string. |
| `call_id` | `string` | Yes | Single-line non-empty string; unique within active prefix. |
| `arguments_json` | `string` | No | Omitted when `None`. |
| `api` | `string` | No | Currently only `"gemini-interactions"` (`MODEL_TOOL_APIS`). |
| `payload` | `object` | No | Raw provider JSON object (finite JSON; in-memory `payload_json`). Requires `api`. |
| `timestamp` | `string` | No | |

#### 10. `model_tool_result` (`ModelToolResult`)
Provider-side outcome paired with an earlier `model_tool_call`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"model_tool_result"` | Yes | |
| `call_id` | `string` | Yes | Single-line non-empty string; must match an unresolved `model_tool_call.call_id`. |
| `output` | `string` | No | Omitted when `None`. |
| `success` | `boolean` | Yes | Defaults to `true` on read. |
| `name` | `string` | No | Single-line non-empty string; omitted when `None`. |
| `api` | `string` | No | Must match paired `model_tool_call.api` when both are set. |
| `payload` | `object` | No | Raw provider JSON object (finite JSON; in-memory `payload_json`). Requires `api`. |
| `timestamp` | `string` | No | |

#### 11. `opaque_compaction` (`OpaqueCompaction`) *(deprecated)*
Provider-native opaque compaction checkpoint replayed by its originating adapter. Originally
implemented for Codex Responses and Anthropic Messages provider-side compaction; **deprecated**
now that `coldstart` compaction (represented via `context_prefix`) is the default.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"opaque_compaction"` | Yes | |
| `payload` | `string` | Yes | Non-empty opaque provider string. |
| `protocol` | `"responses" \| "messages"` | Yes | Wire protocol family. |
| `timestamp` | `string` | No | |

#### 12. `user_tool_call` (`UserToolCall`)
User-only slash-command invocation. Log-only: never encoded into model requests and disallowed
inside `context_prefix`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"user_tool_call"` | Yes | |
| `call` | `object` | Yes | Embedded `tool_call` record (without nested `timestamp`). |
| `timestamp` | `string` | No | |

#### 13. `user_tool_result` (`UserToolResult`)
Log-only outcome paired with an earlier `user_tool_call`.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"user_tool_result"` | Yes | |
| `result` | `object` | Yes | Embedded `tool_result` record (without nested `timestamp`). |
| `timestamp` | `string` | No | |

---

### 3.3 Delimiter Items (Boundaries)

#### 14. `user_interaction_boundary` (`UserInteractionBoundary`)
Marks the end of one user interaction (`{"type": "user_interaction_boundary"}` plus optional
`"timestamp"`).

#### 15. `model_sample_boundary` (`ModelSampleBoundary`)
Marks the end of one model sample (`{"type": "model_sample_boundary"}` plus optional
`"timestamp"`).

---

### 3.4 Metadata & Accounting Items

**`TokenUsage` object** (shared by `sample_metadata` and `compaction_metadata`):
```json
{
  "input_tokens": 0,
  "output_tokens": 0,
  "total_tokens": 0,
  "cached_input_tokens": 0
}
```
All four fields are required nonnegative integers.

#### 16. `compaction_metadata` (`CompactionMetadata`)
Metadata for one successful compaction operation.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"compaction_metadata"` | Yes | |
| `usage` | `TokenUsage` | Yes | |
| `protocol` | `string` | Yes | Lowercase snake-case identifier matching `^[a-z][a-z0-9_]{0,127}$` (e.g., `"coldstart"`, `"warmpi"`, `"pi"`, `"responses_compaction_v2"`). |
| `provider_session_id` | `string` | No | Non-empty, single-line. |
| `provider_turn_id` | `string` | No | Non-empty, single-line. |
| `provider_turn_state` | `string` | No | Non-empty, single-line. |
| `provider_response_id` | `string` | No | Non-empty, single-line. |
| `elapsed_seconds` | `number` | No | Nonnegative finite float. |
| `request_attempts` | `integer` | No | Nonnegative integer (`0` for request-free compaction such as `coldstart`); **omitted when `1`**. |
| `recovery` | `array<string>` | No | Non-empty single-line recovery tags (e.g., `"summary_moved_aside"`); omitted when empty. |
| `timestamp` | `string` | No | |

#### 17. `sample_metadata` (`SampleMetadata`)
Per-sample usage, host-measured latency, provider continuity tokens, and optional token trace.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"sample_metadata"` | Yes | |
| `usage` | `TokenUsage` | Yes | |
| `provider_session_id` | `string` | No | Non-empty, single-line. |
| `provider_turn_id` | `string` | No | Non-empty, single-line. |
| `provider_turn_state` | `string` | No | Non-empty, single-line (e.g., Codex `x-codex-turn-state`). |
| `elapsed_seconds` | `number` | No | Nonnegative finite float. |
| `request_attempts` | `integer` | No | Positive integer (`>= 1`); **omitted when `1`**. |
| `recovery` | `array<string>` | No | Non-empty single-line recovery tags; omitted when empty. |
| `tokens` | `TokenRecord` | No | Optional Chat Completions / vLLM token trace (serialized last before `timestamp`; stripped from public log). |
| `timestamp` | `string` | No | |

**`TokenRecord` object** (`sample_metadata.tokens`, all fields optional; omitted when `None`):
- `model` (`string`, single-line), `log_probs_mode` (`string`, single-line), `preemptions` (`int >= 0`)
- `prefix_offset` (`int >= 0`), `prefix_sha256` (`16` lowercase hex chars of SHA-256 of packed full prompt IDs)
- `prefix_gap_token_ids`, `prefix_token_ids`, `sample_token_ids`: base64 of packed little-endian `int32` (`4` bytes/token, `0 <= id <= 2^31 - 1`)
- `prefix_log_probs`, `sample_log_probs`: base64 of packed little-endian IEEE-754 `float32` (`4` bytes/value; first prefix entry may be `NaN`)
- `prefix_generation_prompt` (`int >= 0`), `sample_stop` (`int >= 0`)
- Structural rules: `prefix_*` auxiliary fields require `prefix_token_ids` and `prefix_offset`; `sample_*` auxiliary fields require `sample_token_ids`; log-prob lengths must match their corresponding token-ID lengths.

#### 18. `turn_summary` (`TurnSummary`)
Cumulative usage summary folded by `summarize_turn_usage()` across `sample_metadata`,
`compaction_metadata`, and compaction markers (`opaque_compaction` / `context_prefix`), skipping
prior `turn_summary` items.

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"turn_summary"` | Yes | |
| `input_tokens_sum` | `integer` | Yes | Sum of `usage.input_tokens` across folded samples + compactions. |
| `output_tokens_sum` | `integer` | Yes | Sum of `usage.output_tokens`. |
| `cached_input_tokens_sum` | `integer` | Yes | Sum of `min(cached_input_tokens, input_tokens)`. |
| `cached_input_tokens_max` | `integer` | Yes | Max per-request warm cached input tokens. |
| `non_cached_input_tokens_sum` | `integer` | Yes | Sum of `max(0, input_tokens - warm)`. |
| `context_tokens` | `integer` | Yes | Last ordinary `sample_metadata.usage.total_tokens` (window size, not a sum). |
| `sample_count` | `integer` | Yes | Count of `sample_metadata` items (excludes `compaction_metadata`). |
| `compaction_count` | `integer` | Yes | Count of `opaque_compaction` and `context_prefix` items. |
| `elapsed_seconds` | `number` | No | Independently measured active-turn wall time; omitted when `None`. |
| `timestamp` | `string` | No | |

---

### 3.5 Failure / Error Items

#### 19. `model_failure` (`ModelFailure`)
Safe, bounded failure diagnostics (never stores credentials, request/response bodies, or
continuity tokens).

| Field | Type | Required | Rules / Notes |
|---|---|---|---|
| `type` | `"model_failure"` | Yes | |
| `category` | `string` | Yes | Non-empty, single-line, `<= 128` chars. |
| `message` | `string` | Yes | Non-empty, single-line, `<= 1024` chars. |
| `provider`, `model`, `auth_source`, `request_id`, `response_id`, `cf_ray`, `authorization_error`, `auth_error_code`, `error_code`, `last_event_type` | `string` | No | Non-empty, single-line, `<= 256` chars each. |
| `http_status` | `integer` | No | `100..599`. |
| `attempt_count` | `integer` | Yes | Always written; positive integer (`>= 1`; defaults to `1` on read). |
| `event_count` | `integer` | Yes | Always written; nonnegative integer (`>= 0`; defaults to `0` on read). |
| `event_types` | `array<string>` | No | Non-empty single-line strings (`<= 320` chars each); omitted when empty. |
| `completed_item_count` | `integer` | Yes | Always written; nonnegative integer (`>= 0`; defaults to `0` on read). |
| `last_sequence_number` | `integer` | No | Nonnegative integer (`>= 0`). |
| `recovery` | `array<string>` | No | Non-empty single-line strings (`<= 256` chars each); omitted when empty. |
| `elapsed_seconds` | `number` | No | Nonnegative finite float. |
| `timestamp` | `string` | No | |

#### 20. `error` *(public log only)*
Line-number-preserving failure placeholder (`{"type": "error"}`) standing in for a
`model_failure` item in the public save log (`PREFIX.jsonl`), keeping full diagnostics in the
private context log. Carries no additional fields and no `"timestamp"`; rejected with
`PublicLogError` by full-log loaders.

---

### 3.6 Nil Item

#### 21. `nil` *(public log only)*
Line-number-preserving placeholder (`{"type": "nil"}`) standing in for an item omitted from the
public save log (`PREFIX.jsonl`) — primarily `reasoning` items under `save_log_reasoning="nil"`
or without a displayable summary. Carries no additional fields and no `"timestamp"`; rejected
with `PublicLogError` by full-log loaders.

---

## 4. Log Validation & Context Projection (`InteractionContext`)

`InteractionContext` enforces structural invariants on the raw log and derives the active
provider-visible sequence via `model_items()`:

1. **`init` placement**: `init` may only appear at index `0` of the raw log and is excluded from
   `model_items()`.
2. **Prefix projection**: Each `context_prefix` validates that no local `tool_call` is unresolved
   before it, then replaces the active item list with `prefix_items`. Subsequent items append
   after that prefix.
3. **Tool sequencing**:
   - Local `tool_call` IDs must be unique within an active prefix. Once a batch closes (via a
     boundary/metadata item or the first `tool_result`), no new `tool_call` or other model item
     may appear until every pending `tool_call` has a matching `tool_result`.
   - `model_tool_call` / `model_tool_result` may interleave with `tool_call` inside the same
     sample before the batch closes, must have unique IDs, and matching `api` values.
   - `user_tool_call` must be immediately resolved by its matching `user_tool_result` before any
     other item appears.
   - `assert_model_ready()` rejects sampling if any local or user tool call is unresolved.
4. **Model-view filtering & instruction hoisting**:
   - `model_items()` drops `init`, `tools`, `compaction_metadata`, `user_tool_call`, and
     `user_tool_result` (and adapters ignore encoder-transparent items such as `sample_metadata`,
     `turn_summary`, `model_failure`, and boundary markers).
   - Multiple `instructions` items collapse **last-wins** and the surviving `instructions` item
     is hoisted to the front of `model_items()`.

---

## 5. Public Log Projection (`PREFIX.jsonl`)

CLI saves maintain a **public log** (`PREFIX.jsonl`) with a strict **1-to-1 line correspondence**
to the full log (`PREFIX._private/context.jsonl`), produced by `public_log_line()` /
`PublicLogWriter`:

| Full-log item | Public-log line |
|---|---|
| `reasoning` (`save_log_reasoning="nil"`, default) | `{"type": "nil"}` |
| `reasoning` (`save_log_reasoning="assistant"`) | `{"type": "message", "role": "assistant", "content": "<trimmed non-empty summary parts joined by \n\n>"}` (without `"timestamp"`), or `{"type": "nil"}` if summary is empty. With `thinking=True` and no summary/`encrypted_content`/`content_signature`, shows `content.strip()`. Encrypted content and signatures are **never** written. |
| `model_failure` | `{"type": "error"}` (diagnostics remain in the full log) |
| `sample_metadata` with `tokens` | Same object with `"tokens"` removed |
| `model_tool_call` / `model_tool_result` with `payload` | Same object with `"payload"` removed |
| `context_prefix` | Recursively projects `prefix_items`: applies the `reasoning` rule (omitting `nil` entries from `prefix_items`), strips `tokens` from nested `sample_metadata`, and strips `payload` from nested model-tool items. |
| All other items | Preserved unchanged |

Because `"nil"` and `"error"` are lossy placeholders, attempting to decode a public log as a
full log via `interaction_item_from_dict` / `load_interaction_save` raises `PublicLogError`.
Coldstart compaction pointers name `PREFIX.jsonl` (so the model never reads private encrypted
reasoning or raw failure diagnostics) while validating context integrity against the full log.

---

## 6. CLI Save Layout & Legacy Read Compatibility

### CLI Save Layout (`--save PREFIX`)
A trailing `.jsonl` is stripped from `PREFIX`:

- `PREFIX.jsonl` — public save log (informational; coldstart pointer target).
- `PREFIX.summary.md` — coldstart compaction summary file (optional; created on coldstart).
- `PREFIX._private/` (mode `0700`) — private directory holding:
  - `context.jsonl` — authoritative full log (read by `--resume`).
  - `trace.req.jsonl`, `trace.res.jsonl`, `trace.events.jsonl` — `--debug-trace` sidecars.
  - `context.jsonl.model-binding.json` — `--debug-save-model-binding` snapshot.
  - `hydrogen_google_search.history.jsonl` — `--enable-experimental-hydrogen-google-search` log.
  - `1.lock` — active CLI process lifetime lock.

Legacy single-file saves (`PREFIX.jsonl` without `PREFIX._private/`) are migrated atomically on
resume via `PREFIX._migration.json` unless `--auto-migrate-save=False` is passed.

### Legacy Aliases Accepted on Read
New writes always emit canonical names; `interaction_item_from_dict` still decodes these legacy
forms:

- **Item types**: `"session_init"` → `Init`, `"turn_metadata"` → `SampleMetadata`,
  `"context_compaction"` → `ContextPrefix`.
- **Fields**:
  - `init.session_id` → `prefix_id` (and `session_*` ID prefixes).
  - `message.text` / `reasoning.text` → `content` (rejected if both present and unequal).
  - `context_prefix.replacement_items` → `prefix_items` (rejected if both present and unequal).
  - `opaque_compaction.encrypted_content` (without `protocol`/`payload`) → `OpaqueCompaction(payload=..., protocol="responses")`.

---

## 7. Minimal Example

Full log (`PREFIX._private/context.jsonl`):
```jsonl
{"type": "init", "prefix_id": "context_0123456789abcdef0123456789abcdef", "model": "gpt-6.3-astra", "timestamp": "2026-12-18T04:00:00.000000Z"}
{"type": "tools", "specs": [{"name": "exec_command", "description": "Run a shell command.", "parameters": {"type": "object"}}], "timestamp": "2026-12-18T04:00:00.000000Z"}
{"type": "message", "role": "user", "content": "Check git status.", "timestamp": "2026-12-18T04:00:01.000000Z"}
{"type": "user_interaction_boundary", "timestamp": "2026-12-18T04:00:01.000000Z"}
{"type": "reasoning", "content": "", "summary": ["Run git status."], "encrypted_content": "gAAAA...", "timestamp": "2026-12-18T04:00:02.000000Z"}
{"type": "tool_call", "name": "exec_command", "call_id": "call_1", "arguments_json": "{\"cmd\":\"git status\"}", "timestamp": "2026-12-18T04:00:02.000000Z"}
{"type": "sample_metadata", "usage": {"input_tokens": 120, "output_tokens": 25, "total_tokens": 145, "cached_input_tokens": 0}, "elapsed_seconds": 1.1, "timestamp": "2026-12-18T04:00:02.000000Z"}
{"type": "model_sample_boundary", "timestamp": "2026-12-18T04:00:02.000000Z"}
{"type": "tool_result", "call_id": "call_1", "output": "On branch master\nnothing to commit\n", "success": true, "timestamp": "2026-12-18T04:00:02.100000Z"}
{"type": "message", "role": "assistant", "content": "Working tree is clean on `master`.", "timestamp": "2026-12-18T04:00:03.000000Z"}
{"type": "sample_metadata", "usage": {"input_tokens": 160, "output_tokens": 12, "total_tokens": 172, "cached_input_tokens": 120}, "elapsed_seconds": 0.9, "timestamp": "2026-12-18T04:00:03.000000Z"}
{"type": "model_sample_boundary", "timestamp": "2026-12-18T04:00:03.000000Z"}
{"type": "turn_summary", "input_tokens_sum": 280, "output_tokens_sum": 37, "cached_input_tokens_sum": 120, "cached_input_tokens_max": 120, "non_cached_input_tokens_sum": 160, "context_tokens": 172, "sample_count": 2, "compaction_count": 0, "elapsed_seconds": 2.0, "timestamp": "2026-12-18T04:00:03.000000Z"}
```

Corresponding public log (`PREFIX.jsonl`, with default `save_log_reasoning="nil"`): identical
line-for-line except line 5 becomes `{"type": "nil"}`.
