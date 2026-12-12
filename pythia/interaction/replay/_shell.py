"""Shell command parsing, host-mutation safety guard, and regex helpers for Partial Observation Replay."""
from __future__ import annotations

from pathlib import Path
import re
from typing import List, Optional, Tuple

HEREDOC_CMD_RE_1 = re.compile(
    r"^\s*(?:(?:#[^\n]*|set\s+-[^\n]+)\n\s*)*cat\s+<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*(>>?)\s*([^\s|;&><'\"]+)\s*\n(.*?)\n\1\s*$",
    re.DOTALL,
)
HEREDOC_CMD_RE_2 = re.compile(
    r"^\s*(?:(?:#[^\n]*|set\s+-[^\n]+)\n\s*)*cat\s+(>>?)\s*([^\s|;&><'\"]+)\s*<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*\n(.*?)\n\3\s*$",
    re.DOTALL,
)
EXTERNAL_NET_RE = re.compile(
    r"(?:^|[;&\n]\s*)(?:(?:nice\s+-n\s+\S+|timeout\s+\S+|[A-Za-z_][A-Za-z0-9_]*=\S+)\s+)*(?:ssh|scp|rsync|curl|wget)\b",
    re.MULTILINE,
)
SANDBOX_EXEC_BINS = frozenset({"python", "python3", "pytest", "bash", "sh"})
VFS_BUILTINS = frozenset(
    {
        "true",
        "false",
        "set",
        "pwd",
        "cd",
        "echo",
        "sleep",
        "cat",
        "nl",
        "head",
        "tail",
        "sed",
        "wc",
        "ls",
        "find",
        "grep",
        "rg",
        "mkdir",
        "touch",
        "rm",
        "mv",
        "cp",
        "test",
        "[",
        "git",
    }
)
PIPE_FILTERS = frozenset({"cat", "nl", "head", "tail", "sed", "wc", "grep", "rg"})

_DANGEROUS_HOST_BIN_RE = re.compile(
    r"(?:^|[;&|\n(]\s*)(?:sudo|su|pkill|killall|reboot|shutdown|dd|mkfs|mount|umount)\b"
)
_HEREDOC_START_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")


def strip_heredocs_and_quotes(cmd: str) -> str:
    """Strip heredoc bodies and quoted literals so Python/data strings are not misparsed as shell ops."""
    out_lines: List[str] = []
    lines = cmd.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        out_lines.append(ln)
        m = _HEREDOC_START_RE.search(ln)
        i += 1
        if m:
            delim = m.group(1)
            while i < len(lines) and lines[i].strip() != delim:
                i += 1
            if i < len(lines):
                i += 1
    skeleton = "\n".join(out_lines)
    res: List[str] = []
    j = 0
    n = len(skeleton)
    while j < n:
        ch = skeleton[j]
        if ch == "$" and j + 1 < n and skeleton[j + 1] == "'":
            j += 2
            while j < n:
                if skeleton[j] == "\\" and j + 1 < n:
                    j += 2
                elif skeleton[j] == "'":
                    j += 1
                    break
                else:
                    j += 1
            res.append("''")
        elif ch == "'":
            j += 1
            while j < n and skeleton[j] != "'":
                j += 1
            j += 1
            res.append("''")
        elif ch == '"':
            j += 1
            while j < n:
                if skeleton[j] == "\\" and j + 1 < n:
                    j += 2
                elif skeleton[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            res.append('""')
        else:
            res.append(ch)
            j += 1
    return "".join(res)


def has_unsafe_host_mutation(cmd: str, *, workspace_root: str = "") -> bool:
    """True if `cmd` invokes a host-admin command or writes/deletes an absolute path outside safe sandbox roots."""
    skel = strip_heredocs_and_quotes(cmd)
    if _DANGEROUS_HOST_BIN_RE.search(skel):
        return True
    for m_k in re.finditer(r"(?:^|[;&|\n(]\s*)kill\s+([^;&|\n)]+)", skel):
        for tok in m_k.group(1).split():
            if tok.startswith("-") or tok.startswith("%") or tok.startswith("$"):
                continue
            if tok.isdigit():
                return True

    ws_abs = str(Path(workspace_root).resolve()).rstrip("/") if workspace_root else ""

    def _is_safe_abs(path_s: str) -> bool:
        p = path_s.rstrip("/") or "/"
        if p in ("/tmp", "/dev/null", "/dev/stdout", "/dev/stderr") or p.startswith("/tmp/"):
            return True
        if ws_abs and (p == ws_abs or p.startswith(ws_abs + "/")):
            return True
        return False

    for m_r in re.finditer(r"(?:^|[^0-9&])>>?\s*(/[^\s;&|)'\"]+)", skel):
        if not _is_safe_abs(m_r.group(1)):
            return True
    for m_f in re.finditer(r"(?:^|[;&|\n(]\s*)(rm|mv|cp|chmod|chown|tee)\s+([^;&|\n|)]+)", skel):
        verb = m_f.group(1)
        args = [a for a in m_f.group(2).split() if not a.startswith("-")]
        targets = args[-1:] if verb in ("cp", "mv") and len(args) >= 2 else args
        for t in targets:
            if t.startswith("/") and not _is_safe_abs(t):
                return True
    return False


def bre_to_python_regex(pat: str) -> str:
    """Translate basic GNU grep BRE (`\\|`, `\\(`, `\\)`, `\\+`, `\\?`) into Python regex syntax."""
    out: List[str] = []
    i = 0
    n = len(pat)
    in_bracket = False
    while i < n:
        ch = pat[i]
        if ch == "\\" and i + 1 < n:
            nxt = pat[i + 1]
            if not in_bracket and nxt in ("|", "(", ")", "+", "?", "{", "}"):
                out.append(nxt)
            else:
                out.append(ch)
                out.append(nxt)
            i += 2
            continue
        if ch == "[" and not in_bracket:
            in_bracket = True
            out.append(ch)
        elif ch == "]" and in_bracket:
            in_bracket = False
            out.append(ch)
        elif not in_bracket and ch in ("(", ")", "+", "?", "{", "}", "|"):
            out.append("\\" + ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def split_top_level_chains(cmd: str) -> List[Tuple[str, str]]:
    """Split shell command into `(segment, op_before)` on top-level `&&`, `||`, `;`, or newline."""
    stripped = cmd.strip()
    if "<<" in stripped or re.search(r"(?:^|[;\n]\s*)(?:for|while|if|case)\b", stripped):
        return [(stripped, "")]
    cleaned_lines = [ln for ln in stripped.splitlines() if not ln.lstrip().startswith("#")]
    stripped = "\n".join(cleaned_lines).strip()
    if not stripped:
        return []
    segs: List[Tuple[str, str]] = []
    buf: List[str] = []
    op_before = ""
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if stripped[i : i + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segs.append((seg, op_before))
                op_before = stripped[i : i + 2]
                buf = []
                i += 2
                continue
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segs.append((seg, op_before))
                op_before = ";"
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segs.append((tail, op_before))
    return segs


def split_top_level_pipes(seg: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq and ch == "|" and seg[i : i + 2] != "||":
            parts.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def strip_stderr_devnull(seg: str) -> str:
    return re.sub(r"\s*2>\s*/dev/null\b", "", seg).strip()


def extract_stdout_redirect(seg: str) -> Tuple[str, Optional[Tuple[str, str]]]:
    """Detect a trailing `> path` or `>> path` redirection outside quotes."""
    in_sq = False
    in_dq = False
    for i in range(len(seg)):
        ch = seg[i]
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq and ch == ">":
            if i > 0 and seg[i - 1] in ("2", "&"):
                continue
            op = ">>" if seg[i : i + 2] == ">>" else ">"
            lhs = seg[:i].strip()
            rhs = seg[i + len(op) :].strip()
            if rhs and " " not in rhs.strip("'\""):
                return lhs, (op, rhs.strip("'\""))
    return seg, None
