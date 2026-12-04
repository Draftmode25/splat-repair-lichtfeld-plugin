"""One background worker for heavy repairs, with progress the panel can poll.

The UI thread prepares (snapshot), the worker computes, and the result is
handed back to the UI thread with ``lf.ui.schedule_on_ui_thread`` to be
applied. Only one job runs at a time: two concurrent edits computed on the
same snapshot could not both be applied consistently anyway.

splatcore has no cancellation points, so "Cancel" detaches: the worker runs
to completion and its result is discarded instead of applied.
"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class JobState:
    name: str = ""
    stage: str = ""
    fraction: float = 0.0
    started: float = 0.0
    running: bool = False
    cancelled: bool = False
    message: str = ""            # last outcome, shown in the panel
    error: str = ""
    detail: str = ""             # traceback of the last failure
    log: list = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        return time.time() - self.started if self.running else 0.0


class JobRunner:
    def __init__(self, schedule_ui: Callable[[Callable[[], None]], None]):
        self._schedule_ui = schedule_ui
        self._lock = threading.Lock()
        self.state = JobState()
        self._thread: Optional[threading.Thread] = None
        self._token = 0

    @property
    def busy(self) -> bool:
        return self.state.running

    def progress(self, stage: str, fraction: float) -> None:
        """Thread-safe progress callback (splatcore's ``on_progress(stage, frac)``)."""
        with self._lock:
            self.state.stage = str(stage)
            self.state.fraction = float(max(0.0, min(1.0, fraction)))

    def log(self, line: str) -> None:
        with self._lock:
            self.state.log.append(str(line))
            del self.state.log[:-200]

    def cancel(self) -> None:
        with self._lock:
            if self.state.running:
                self.state.cancelled = True
                self.state.running = False
                self.state.message = "%s cancelled (the worker finishes in the background; its result is dropped)." % self.state.name
                self._token += 1

    def start(self, name: str, compute: Callable[[Callable[[str, float], None]], Any],
              apply: Callable[[Any], str]) -> bool:
        """Run ``compute(progress)`` on the worker, then ``apply(result)`` on the UI thread.

        ``apply`` returns the status message. Exceptions from either side are
        caught and shown in the panel (with the traceback in the details).
        """
        with self._lock:
            if self.state.running:
                return False
            self._token += 1
            token = self._token
            self.state = JobState(name=name, stage="starting", started=time.time(),
                                  running=True, log=self.state.log)

        def finish(message: str = "", error: str = "", detail: str = ""):
            with self._lock:
                if token != self._token:
                    return
                self.state.running = False
                self.state.fraction = 1.0 if not error else self.state.fraction
                self.state.message = message
                self.state.error = error
                self.state.detail = detail
            if message:
                self.log(message)
            if error:
                self.log("ERROR: " + error)

        def on_ui(result):
            with self._lock:
                stale = token != self._token
            if stale:
                return
            try:
                finish(apply(result))
            except Exception as e:                       # noqa: BLE001
                _log_error("%s apply failed: %s\n%s" % (name, e, traceback.format_exc()))
                finish(error=_user_text(e), detail=traceback.format_exc())

        def run():
            try:
                result = compute(self.progress)
            except BaseException as e:                   # noqa: BLE001
                # Bind the text now: Python unbinds ``e`` when the except
                # block ends, and the UI callback runs later.
                msg, tb = _user_text(e), traceback.format_exc()
                _log_error("%s failed: %s\n%s" % (name, msg, tb))
                self._schedule_ui(lambda: finish(error=msg, detail=tb))
                return
            self._schedule_ui(lambda: on_ui(result))

        self._thread = threading.Thread(target=run, name="splat-repair-" + name, daemon=True)
        self._thread.start()
        return True

    def run_inline(self, name: str, fn: Callable[[], str]) -> None:
        """Run a quick action on the calling (UI) thread with the same error reporting."""
        try:
            msg = fn()
            with self._lock:
                self.state.message, self.state.error, self.state.detail = msg or "", "", ""
            if msg:
                self.log(msg)
        except Exception as e:                           # noqa: BLE001
            with self._lock:
                self.state.message = ""
                self.state.error = _user_text(e)
                self.state.detail = traceback.format_exc()
            self.log("ERROR: " + self.state.error)


def _log_error(text: str) -> None:
    """Also write failures to LichtFeld's log (~/.lichtfeld/logs/lichtfeld.log)."""
    try:
        import lichtfeld as lf
        lf.log.error("splat_repair: " + text)
    except Exception:                                    # noqa: BLE001
        pass


def _user_text(e: BaseException) -> str:
    text = str(e).strip() or type(e).__name__
    # splatcore's own refusals are written for users; keep them as they are.
    return text if len(text) < 600 else text[:600] + " ..."
