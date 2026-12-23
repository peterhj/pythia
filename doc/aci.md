# Agent Context Interface (ACI)

`ACI_VERSION` (`pythia/interaction/aci.py`) is a monotonic integer tracking the
framework-controlled context observed by model samples:

- Tool list, **order**, descriptions, and JSON parameter schemas (`Tools.specs`).
- Built-in `icron` tool text, `help()` contract, and message/wake-up framing.
- Any default harness instructions.

Session- and runtime-varying inputs stay **outside** the ACI contract and must
not require bumping `ACI_VERSION`: user `--instructions`, prompts, `--model`,
`--cwd`, `enable_workspace`, active entries inside `services`, `MOTD.md`
contents, mail messages, and wiki pages.

`Tools.aci_version` is recorded in save logs as optional audit metadata
(omitted when `None`; missing or `0` means pre-tracking legacy history). It is
never sent to model providers.

## Versions

### `0` / unset (pre-tracking)

Historical baseline prior to ACI versioning: `icron` appeared 5th (after the
four local tools), its description varied with optional `wiki` and
`hydrogen_google_search` sentences, and no version was recorded on `Tools`.

### `1` (first versioned ACI)

- Placed `icron` first in `Tools` ahead of `exec_command`, `write_stdin`,
  `update_plan`, and `apply_patch` (with optional `media` and `ui` trailing).
- Revised `icron`'s tool description to surface `help('motd')` and `help(name)`
  first, tighten `schedule`, separate `In code:` entries, and drop top-level
  `wiki` and `hydrogen_google_search` sentences.
- Replaced per-feature tool-description sentences with a single stable
  `services` namespace (`services.list()`, `help('services')`,
  `services.wiki`, `services.mail`, optional `services.hydrogen_google_search`).
- Added dynamic host orientation via `help('motd')`, introducing the shared
  `~/.pythia/interaction/` layout (`mail/`, peer root registry, and optional
  `MOTD.md` / active services).
