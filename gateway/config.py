"""Gateway config — all knobs via env, nothing hardcoded.

Deliberately standalone: app/config.py requires PG_DSN at import time and the
sidecar has no business holding a database DSN.
"""
import os
import re

UPSTREAM = os.environ.get("GATEWAY_UPSTREAM", "http://127.0.0.1:8000").rstrip("/")
VAULT_ROOT = os.environ.get("VAULT_ROOT", "/vault")
CAPTURE_DIR = os.environ.get("CAPTURE_DIR", ".staging/Chats/Live Capture")
PORT = int(os.environ.get("GATEWAY_PORT", "8010"))

# A conversation is buffered in the index (invisible to scanner and filing
# agent alike) and materialised as markdown only once it has been quiet this
# long. This is the whole point of the buffer: an agent mid-run must not be
# able to retrieve its own in-flight reasoning back out of RAG and mistake it
# for archived knowledge.
IDLE_S = int(os.environ.get("CAPTURE_IDLE_S", "1800"))            # 30 min
# Safety valve: a conversation that never goes quiet still gets written.
MAX_OPEN_S = int(os.environ.get("CAPTURE_MAX_OPEN_S", "43200"))   # 12 h
SWEEP_S = int(os.environ.get("CAPTURE_SWEEP_S", "60"))
# How long a flushed conversation stays reopenable by a late continuation.
REOPEN_S = int(os.environ.get("CAPTURE_REOPEN_S", "604800"))      # 7 d

# Vault writes are best-effort and must never touch the proxied request. A
# NAS outage drops the oldest records and increments a counter; that is its
# own class of problem and not one this process tries to solve.
QUEUE_MAX = int(os.environ.get("CAPTURE_QUEUE_MAX", "256"))
# Hard ceiling on conversations held in memory. Reached only when the vault
# has been unwritable long enough for unflushed work to pile up.
MAX_CONVERSATIONS = int(os.environ.get("CAPTURE_MAX_CONVERSATIONS", "500"))

# Ceiling on the copy of a non-streamed response body kept for parsing.
MAX_BODY = int(os.environ.get("CAPTURE_MAX_BODY", str(64 << 20)))

TITLE_MAX = int(os.environ.get("CAPTURE_TITLE_MAX", "60"))
# Client hints. Neither of these can affect whether a conversation is
# captured — they only name one the client already knows the identity of
# (cluster-agent's run id, say).
HDR_CONV_ID = "x-capture-conversation-id"
HDR_TITLE = "x-capture-title"

# Self-identification, and the ONLY thing that suppresses a transcript.
#
# Machine traffic whose transcript would carry no information: the filing
# agent's classification calls are a system prompt built from CLAUDE.md plus
# every Scope.md, a user prompt quoting a file already in the vault, and a
# verdict that is already persisted in filing_proposals. Archiving them would
# duplicate the vault into itself, repeatedly.
#
# An allowlist rather than a boolean opt-out, deliberately: a client cannot
# suppress itself by inventing a name. Only these exact values do, they are
# set here rather than by the caller, and an unrecognised value is captured
# and indexed like anything else. That also bounds the metric's label
# cardinality. It is not a security boundary — anything that can reach the
# endpoint can send a known name — but it is a far narrower hole than
# honouring any value, and the traffic still shows up in
# capture_suppressed_total even when no transcript is written.
HDR_CLIENT = "x-capture-client"
NOLOG_CLIENTS = {c.strip() for c in os.environ.get(
    "CAPTURE_NOLOG_CLIENTS", "agentmemory-filing").split(",") if c.strip()}

CONNECT_TIMEOUT_S = float(os.environ.get("CAPTURE_CONNECT_TIMEOUT_S", "5"))

# ----------------------------------------------------------------- compaction
# Keep a conversation inside the model's window regardless of which client sent
# it. Off means oversized requests go upstream untouched and fail there, which
# is what happened before this existed.
COMPACT_ENABLED = os.environ.get("COMPACT_ENABLED", "1") not in ("0", "false", "no")
# Fraction of n_ctx (read from the server's /props) a prompt may occupy before
# the middle of it is summarised.
COMPACT_AT = float(os.environ.get("COMPACT_AT", "0.75"))
# Messages at the end kept verbatim. Nudged earlier when the cut would split an
# assistant tool_call from its tool result.
COMPACT_KEEP_TAIL = int(os.environ.get("COMPACT_KEEP_TAIL", "8"))
# Generation headroom assumed when a request sets no max_tokens.
COMPACT_RESERVE = int(os.environ.get("COMPACT_RESERVE", "8192"))
COMPACT_SUMMARY_TOKENS = int(os.environ.get("COMPACT_SUMMARY_TOKENS", "2000"))
# What a summarising call reads of any one message when the span to summarise
# does not fit the window in one call. A 300k-character tool listing adds
# nothing to a 2000-token state note that its first and last 12k don't.
COMPACT_SUMMARY_MSG_CHARS = int(os.environ.get("COMPACT_SUMMARY_MSG_CHARS", "12000"))
# Summaries are cached by the exact span they cover, so a client that resends
# its whole history every turn pays for one summary, not one per turn.
COMPACT_CACHE_MAX = int(os.environ.get("COMPACT_CACHE_MAX", "256"))

# Override when the probe is wrong. /props reports n_ctx, but with more than
# one slot the number that matters is the PER-SLOT context (n_ctx / n_parallel)
# — build a 200k prompt for a 131k slot and the server rejects it. Set this if
# the server's reporting and the slot size ever disagree.
COMPACT_N_CTX = int(os.environ.get("COMPACT_N_CTX", "0"))

# ------------------------------------------------------------------ sampling
# The model's sampling settings belong to the model, not to whichever chat
# client happened to send the request. llama-server's --temp/--top-p/... are
# only defaults, and Jan and Home Assistant both send their own values on every
# request, so a tier tuned to its author's recommendations answered each client
# differently. On, client sampling fields are dropped before forwarding and the
# server's flags decide. The archive still records what the client sent.
STRIP_SAMPLING = os.environ.get("GATEWAY_STRIP_SAMPLING", "0") not in ("0", "false", "no", "")
STRIP_SAMPLING_FIELDS = tuple(f.strip() for f in os.environ.get(
    "GATEWAY_STRIP_SAMPLING_FIELDS",
    "temperature,top_p,top_k,min_p,typical_p,presence_penalty,"
    "frequency_penalty,repeat_penalty,repetition_penalty,repeat_last_n,"
    "dynatemp_range,dynatemp_exponent,mirostat,mirostat_tau,mirostat_eta,"
    "xtc_probability,xtc_threshold").split(",") if f.strip())
# Machine clients whose sampling is deliberate and kept: agentmemory's filing
# classifier asks for temperature 0.1 and should get it. Same exact-match
# allowlist rule as NOLOG_CLIENTS — an unrecognised name keeps nothing.
SAMPLING_KEEP_CLIENTS = {c.strip() for c in os.environ.get(
    "GATEWAY_SAMPLING_KEEP_CLIENTS", "agentmemory-filing").split(",") if c.strip()}

# --------------------------------------------------------------------- tools
# Always on where enabled, because the chat clients in play expose a fixed
# api-key field and no way to send an extra header — per-request opt-in was
# never reachable from them. Off for the fast/voice tier: an 8B model answering
# "turn off the kitchen light" should not be paying for tool definitions, and
# should not be holding cluster tools.
TOOLS_ENABLED = os.environ.get("GATEWAY_TOOLS", "0") not in ("0", "false", "no", "")
# Runs are unbounded by default: no step count, no wall clock, no per-step
# token cap (the caller decides max_tokens; cluster-agent sends none). Budgets
# were the failure, not the protection: on 2026-09-26 an agent with 80 steps
# and 40 minutes stopped after 5 calls and 12 minutes, because a budget it was
# told was tight made it spend a whole step deliberating, and a step cap cut
# that step off. The context window is bounded by compaction instead, a hang by
# STEP_IDLE_TIMEOUT_S, and a loop by NO_PROGRESS_STEPS. 0 = unlimited for the
# four below; set them only for a caller that cannot wait.
TOOL_MAX_STEPS = int(os.environ.get("TOOL_MAX_STEPS", "0"))
# Past this many seconds the tools are withdrawn and the model must answer.
TOOL_MAX_SECONDS = int(os.environ.get("TOOL_MAX_SECONDS", "0"))
# Hard ceiling on the whole request, loop included. Every upstream call gets the
# time remaining against it (never less than UPSTREAM_MIN_TIMEOUT_S).
REQUEST_MAX_SECONDS = int(os.environ.get("REQUEST_MAX_SECONDS", "0"))
UPSTREAM_MIN_TIMEOUT_S = int(os.environ.get("UPSTREAM_MIN_TIMEOUT_S", "30"))
# A forced final answer's own time limit, on top of REQUEST_MAX_SECONDS.
ANSWER_TIMEOUT_S = int(os.environ.get("ANSWER_TIMEOUT_S", "0"))
# Hang detection, not a budget: the longest silence tolerated from the model
# server within one step. Every step is streamed from upstream, so a working
# model is never silent this long; a dead one (a wedged llama.cpp slot, a
# half-open connection) is, and the run then fails and is REPORTED rather than
# sending keepalives to its caller forever. Covers prompt processing too,
# which streams nothing: a full re-read of a 200k-token window is minutes.
STEP_IDLE_TIMEOUT_S = float(os.environ.get("STEP_IDLE_TIMEOUT_S", "900"))
# Loop detection, not a budget: a step makes progress when at least one of its
# tool calls returns something the run has not already seen from that same
# call. This many steps in a row with no progress (the same calls, the same
# answers) and the tools are withdrawn so the model has to report. Polling a
# rollout that is actually changing is progress; re-reading a file is not.
NO_PROGRESS_STEPS = int(os.environ.get("NO_PROGRESS_STEPS", "4"))
# One tool result's cap, in characters. 0 = derived from the model's window:
# TOOL_OUTPUT_CTX_SHARE of it, at ~3 chars per token (compaction's own
# under-estimate). A single result can never be compacted — it is the newest
# message — so an uncapped `get -A -o yaml` would overflow the window and end
# the run with no report. At 262k tokens a result may be ~190 KB, which is
# every file and any narrowed listing whole.
TOOL_OUTPUT_MAX = int(os.environ.get("TOOL_OUTPUT_MAX", "0"))
TOOL_OUTPUT_CTX_SHARE = float(os.environ.get("TOOL_OUTPUT_CTX_SHARE", "0.25"))
# Until the window is known (no /props yet), this is the cap.
TOOL_OUTPUT_FALLBACK = int(os.environ.get("TOOL_OUTPUT_FALLBACK", "100000"))
# How many times a step cut off by max_tokens before it called anything is
# nudged to act, tools still offered, before it is treated as the answer.
LENGTH_CUT_RETRIES = int(os.environ.get("LENGTH_CUT_RETRIES", "3"))
# Guidance injected with the tools. The client never asked for the tools and
# cannot know how to budget them, so the policy travels with them. Empty
# disables. Default lives in policy.py.
TOOL_SYSTEM_PROMPT = os.environ.get("TOOL_SYSTEM_PROMPT", "__default__")

# ----------------------------------------------------------------------- mcp
# The ONE tool endpoint: an MCP server, normally an MCP gateway multiplexing
# many. Empty means the loop has nothing to offer but finish(). What the tools
# may do is enforced behind it, never here.
MCP_URL = os.environ.get("MCP_URL", "").strip()
# Bearer token for that endpoint. Prefer the file: mounted from an optional
# Secret it can appear or rotate without a restart. Read on use, cached by mtime.
MCP_TOKEN = os.environ.get("MCP_TOKEN", "").strip()
MCP_TOKEN_FILE = os.environ.get("MCP_TOKEN_FILE", "/var/run/secrets/mcp/token")
_mcp_token_cache = {"mtime": None, "value": ""}


def mcp_token() -> str:
    if MCP_TOKEN:
        return MCP_TOKEN
    try:
        mtime = os.stat(MCP_TOKEN_FILE).st_mtime
    except OSError:
        return ""
    if mtime != _mcp_token_cache["mtime"]:
        with open(MCP_TOKEN_FILE) as f:
            _mcp_token_cache.update(mtime=mtime, value=f.read().strip())
    return _mcp_token_cache["value"]


# One tool call's limit: hang detection for a tool server that never answers.
# Exec'd commands and log queries can be slow, so keep it generous.
MCP_CALL_TIMEOUT_S = float(os.environ.get("MCP_CALL_TIMEOUT_S", "120"))
# How long a tools/list is reused. New or removed tools appear within this.
MCP_TOOLS_TTL_S = float(os.environ.get("MCP_TOOLS_TTL_S", "60"))
# Tools with no readOnlyHint annotation are reported as actions. This regex
# names the unannotated ones that only read (e.g. "^flux_(get|search)_"); a
# tool's own annotation always wins.
TOOL_READ_ONLY_PATTERN = os.environ.get("TOOL_READ_ONLY_PATTERN", "")
TOOL_READ_ONLY_RE = re.compile(TOOL_READ_ONLY_PATTERN) if TOOL_READ_ONLY_PATTERN else None
# The endpoint's own instructions are appended to the tool policy, capped.
MCP_INSTRUCTIONS_MAX = int(os.environ.get("MCP_INSTRUCTIONS_MAX", "4000"))

# --------------------------------------------------------------------- packs
# Capability packs: on-demand tool + runbook loading (gateway/packs.py). Off
# unless a pack config is supplied. When on, the model is offered finish() +
# load_capability() plus a manifest of packs, and loads the tools a task needs
# instead of carrying the whole surface on every call. MCP_PACKS is inline JSON
# {name: {match: [glob...], when: "load me when…", runbook|runbook_file: ...}};
# MCP_PACKS_FILE points at the same JSON on disk; runbook_file names are read
# from MCP_RUNBOOKS_DIR. Empty = every tool offered on every call (legacy).
MCP_PACKS = os.environ.get("MCP_PACKS", "").strip()
MCP_PACKS_FILE = os.environ.get("MCP_PACKS_FILE", "").strip()
MCP_RUNBOOKS_DIR = os.environ.get("MCP_RUNBOOKS_DIR", "").strip()
