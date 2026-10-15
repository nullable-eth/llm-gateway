"""Messages for a run that is already working: steering.

A tool run can work for a long time, and the person who started it may change
their mind while it does — "stop that and open the PR instead". Without this,
such a message could only start ANOTHER run after the current one finished,
so the run kept doing what it was told to stop doing (2026-10-15: an operator
told the cluster-agent twice to stop and propose a PR; it carried on to the
end of its investigation both times).

A caller that wants to be steerable names its run with `X-Run-Id: <id>`.
While that run is live, `POST /__runs/<id>/messages {"content": "..."}` puts a
message in its inbox, and the loop takes it in as a user turn before its next
model call — between steps, never in the middle of a tool call, so nothing is
left half-applied. The POST must carry the same Authorization header as the
run itself, so only whoever started a run can steer it.

A message accepted here is never lost: the loop checks the inbox at the very
moment it would return its answer, and if anything is waiting it keeps going
instead. The check and the close happen with no await between them, so a
POST either lands before the close (and is read) or after it (and gets 404,
which tells the caller to start a new run instead).
"""
import hmac
import logging

log = logging.getLogger("gateway")

STEER = ("[A new message from the operator arrived while you were working. It takes "
         "priority over your current plan: if it says to stop, stop what you were doing; "
         "if it asks for something else, do that now. Acknowledge it in your next "
         "message.]\n\n")


class Inbox:
    def __init__(self, run_id: str, auth: str):
        self.run_id, self.auth = run_id, auth
        self.items: list[str] = []
        self.closed = False

    def take(self) -> list[str]:
        out, self.items = self.items, []
        return out

    def close_if_empty(self) -> bool:
        """True (and closed) when nothing is waiting; False means read on.
        Must be called with no await before the caller returns."""
        if self.items:
            return False
        self.closed = True
        return True


_LIVE: dict[str, Inbox] = {}


def open_for(run_id: str | None, auth: str) -> Inbox | None:
    run_id = (run_id or "").strip()
    if not run_id or len(run_id) > 128:
        return None
    if run_id in _LIVE and not _LIVE[run_id].closed:
        log.warning("run id %s is already live; this run is not steerable", run_id)
        return None
    box = Inbox(run_id, auth)
    _LIVE[run_id] = box
    return box


def close(box: Inbox | None) -> None:
    if box is None:
        return
    box.closed = True
    if _LIVE.get(box.run_id) is box:
        _LIVE.pop(box.run_id, None)


def post(run_id: str, auth: str, text: str) -> int:
    """HTTP status: 202 queued for the run, 404 no live run, 403 wrong caller."""
    box = _LIVE.get(run_id)
    if box is None or box.closed:
        return 404
    if not hmac.compare_digest((box.auth or "").encode(), (auth or "").encode()):
        return 403
    box.items.append(text)
    log.info("run %s: operator message queued (%d chars)", run_id, len(text))
    return 202


def live() -> int:
    return sum(1 for b in _LIVE.values() if not b.closed)
