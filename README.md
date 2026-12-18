# Pythia Interaction

Zero-dependency Python (3.9+) agent interaction CLI (`ipythia`), WIP UI I/O layer (`_pythia_ui/`), and view-only node web UI (`pythia.interaction.node`).

## 1. Interaction CLI (`ipythia`)

Interactive terminal shell and headless runner (`pythia.interaction.cli`) with multi-provider routing (extensible via `~/.pythia/model-catalog.ini` or `--model-catalog`), append-only saves, and context compaction.

```sh
python3 install.py -e                              # install ipythia into ~/.local/bin

ipythia --list-models                              # list built-in and user-configured models
ipythia -S test --model gpt-6.1-sol                # start/resume a named session
```

## 2. UI Input/Output Layer (`_pythia_ui/`, WIP)

Standalone Rust crate (`_pythia_ui/`) with an experimental Apple Silicon macOS plugin (`libpythia_ui.dylib`, input actions WIP).

```sh
# macos: enable the `ui` tool in ipythia
python3 install.py -e --enable-experimental-ui-plugin
ipythia -S test --model gpt-6.1-sol --enable-experimental-ui-plugin
```

## 3. Node Server & Web UI (`pythia.interaction.node`, currently view-only)

Read-only loopback web UI (`http://127.0.0.1:8765`, token-gated) for browsing model sessions (`~/.pythia/root`) and wiki pages (`~/.pythia/wiki`), with optional SSH federation (`~/.pythia/node.ini`).

```sh
python3 -m pythia.interaction.node                 # serve local contexts & wiki
python3 -m pythia.interaction.node --list          # list registered model contexts/sessions
python3 -m pythia.interaction.node --remote my-box # also show a remote node over SSH
```
