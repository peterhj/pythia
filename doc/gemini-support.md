# Gemini

Pythia speaks Google's Gemini API in two ways:

| `--endpoint-api` | API | Endpoint |
| --- | --- | --- |
| `gemini-interactions`, or `gemini` | The Interactions API, which Google recommends | `https://generativelanguage.googleapis.com/v1/interactions` |
| `gemini-legacy` | `generateContent`, which Google now calls legacy | `https://generativelanguage.googleapis.com/v1beta/models/<model>:generateContent` |

Both read the key from `GEMINI_API_KEY` and send it in the `x-goog-api-key`
header, never in the URL.

## Presets

For these built-in presets, `--model` alone selects the Interactions API and
its credential:

| `--model` selector | Wire model | Thinking level |
| --- | --- | --- |
| `gemini-4-hydrogen` | `gemini-4-hydrogen` | The model's default, `high` |
| `gemini-4-hydrogen-xhigh` | `gemini-4-hydrogen` | `xhigh` |
| `gemini-4-neon` | `gemini-4-neon` | The model's default, `high` |
| `gemini-4-neon-xhigh` | `gemini-4-neon` | `xhigh` |
| `gemini-4-carbon` | `gemini-4-carbon` | The model's default, `medium` |
| `gemini-4-carbon-high` | `gemini-4-carbon` | `high` |
| `gemini-4-helium` (alias `gemini-helium`) | `gemini-helium` | The model's default, `high` |
| `gemini-4-helium-minimal` (alias `gemini-helium-minimal`) | `gemini-helium` | `minimal` |
| `gemini-4-helium-low` (alias `gemini-helium-low`) | `gemini-helium` | `low` |
| `gemini-4-helium-medium` (alias `gemini-helium-medium`) | `gemini-helium` | `medium` |
| `gemini-4-helium-high` (alias `gemini-helium-high`) | `gemini-helium` | `high` |
| `gemini-4-helium-xhigh` (alias `gemini-helium-xhigh`) | `gemini-helium` | `xhigh` |

```sh
python3 -m pythia.interaction.cli --model gemini-4-helium
python3 -m pythia.interaction.cli --model gemini-4-helium-xhigh
python3 -m pythia.interaction.cli --model gemini-4-hydrogen
python3 -m pythia.interaction.cli --model gemini-4-neon-xhigh
python3 -m pythia.interaction.cli --model gemini-4-carbon-high
```

Helium has presets for all five of its levels (`minimal`, `low`, `medium`,
`high`, and `xhigh`), and each `gemini-4-helium*` selector also accepts its
`gemini-helium*` alias. Hydrogen and Neon take `low`, `medium`, `high`, and
`xhigh` (no `minimal`), and Carbon takes `low`, `medium`, and `high` (no
`minimal` or `xhigh`), each with a preset at its highest level. None takes
`max`. The suffix sets `generation_config.thinking_level`; without one, Pythia
leaves the level to the model. Every preset asks for thought summaries
(`thinking_summaries: "auto"`), which Gemini otherwise doesn't send; it offers
no level of detail for them. Helium and Hydrogen are available on both free
and paid tiers; Neon and Carbon are paid-tier only.

Another level replaces the preset's `generation_config` whole, so repeat the
summaries:

```sh
python3 -m pythia.interaction.cli --model gemini-4-hydrogen \
  --extra-sample-params '{"generation_config": {"thinking_level": "low", "thinking_summaries": "auto"}}'
```

Other Gemini models need `--endpoint-api`, for example
`--endpoint-api gemini --model gemini-3.8-flash`, and send no
`generation_config` unless asked.

## Requests

- **Stateless and unstored.** Each request carries the whole context and
  sets `store: false`. Otherwise Google keeps Interactions requests for 1 day
  on the free tier and 55 days on paid, and new paid-tier projects keep
  `generateContent` requests too.
- **Safety settings.** Every adjustable category (`harassment`,
  `hate_speech`, `sexually_explicit`, `dangerous_content`, and on the
  Interactions API `jailbreak`) is sent at its least restrictive threshold,
  which has also been Gemini's default since 2.5. An extension's
  `safety_settings` (`safetySettings` on `gemini-legacy`) replaces the list.
  Google's protections against core harms can't be adjusted.
- **Caching** is implicit: nothing is sent for it, and cached tokens are
  reported. A turn that adds fewer than 2,050 tokens pays for about 2,050
  again.
- **Reasoning** from other providers is never sent to Gemini, and Gemini's
  stays in the context for later requests, as the API requires.
- **Images** aren't enabled for Gemini in the frontends yet.

## Google Search

The `gemini-interactions` adapter supports Google's API-side `google_search`
grounding tool, opt-in and off by default:

```sh
python3 -m pythia.interaction.cli --model gemini-4-hydrogen --endpoint-google-search
```

It can also be configured per entry in `model-catalog.ini` with
`endpoint.google_search = true` (or `false` / `null`); `--endpoint-google-search`
is launch-only and overrides the catalog.

- **Tool combinations & stateless replay.** `google_search` can run alongside
  Pythia's local function tools on `/v1/interactions`. Returned
  `google_search_call` and `google_search_result` steps are recorded as
  `ModelToolCall` / `ModelToolResult` items with their verbatim wire payload
  kept in the private log (`PREFIX._private/context.jsonl`) for stateless
  replay and stripped from the public save log (`PREFIX.jsonl`).
- **Citations.** Grounded `url_citation` annotations on `model_output` text
  are converted from UTF-8 byte offsets to Unicode character spans and stored
  on `Message.experimental_citations`, displayed as a `Sources:` list.
- **Security & cost.** Search results are untrusted web content, search queries
  leave the host, and Gemini 3+ bills per unique non-empty search query (retries
  re-run searches). Frontends print a startup warning whenever enabled.
- **Caching caveat & experimental stateless helper.** When `{"type": "google_search"}`
  is in a stateless request's `tools`, Google prepends a hidden UTC minute-granularity
  timestamp before the prompt, invalidating implicit prefix caching every UTC minute
  boundary; replayed `google_search_result` signatures also add ~20–25k input tokens
  per search. As an experimental mitigation, launch the CLI with
  `--enable-experimental-hydrogen-google-search` (without `--endpoint-google-search`)
  to expose `hydrogen_google_search` inside `icron`: a stateless `gemini-4-hydrogen`
  web-search helper (`await hydrogen_google_search(query)`) that isolates search
  grounding from the main session's prefix cache and context. Each attempted search
  interaction is appended as one JSON line (including its full canonical `items` list)
  to `PREFIX._private/hydrogen_google_search.history.jsonl`.

## Metadata and policy

Google's model pages (checked on 2026-11-27 for Hydrogen, Neon, and Carbon,
and on 2026-12-21 for Helium) give all four one 1,048,576-token window, shared
by input, thinking, and output, and at most 65,536 output tokens per request;
Carbon produces at most 32,768 in a request that doesn't stream, as Pythia's
don't. The presets compact at 983,040, which leaves the larger ceiling as
headroom. These are informational and policy values, and none is sent as a
request parameter.

Where Google's documentation and the API disagree, the code says so in
comments that start `NB 20261127` or `NB 20261129`.
