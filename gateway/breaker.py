"""Circuit breaker per provider.

CLOSED     requests go through; consecutive failures are counted.
OPEN       after `failure_threshold` failures in a row: the provider is skipped
           at once, without waiting for its timeout, for `open_seconds`.
HALF_OPEN  after that: one probe request goes through. Success closes the
           breaker, failure opens it again.

State lives in the process. With several gunicorn workers each has its own
breaker: they open independently, which is fine for a few workers (see README).
"""

import time
from collections.abc import Callable
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        open_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_started_at: float | None = None

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at < self.open_seconds:
            return BreakerState.OPEN
        return BreakerState.HALF_OPEN

    def allow(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.OPEN:
            return False
        # HALF_OPEN: one probe at a time. A probe that never reported back
        # (cancelled request) must not block the provider forever.
        now = self._clock()
        if self._probe_started_at is None or now - self._probe_started_at > self.open_seconds:
            self._probe_started_at = now
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._probe_started_at = None

    def record_failure(self) -> None:
        if self.state is BreakerState.HALF_OPEN:
            self._open()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open()

    def _open(self) -> None:
        self._opened_at = self._clock()
        self._probe_started_at = None
        self._failures = 0
