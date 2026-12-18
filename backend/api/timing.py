import logging
import sys
import time
from contextlib import contextmanager

# Own handler: uvicorn only configures its own loggers, so app INFO lines would be dropped.
timing_logger = logging.getLogger("ani.timing")
if not timing_logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    timing_logger.addHandler(_handler)
    timing_logger.setLevel(logging.INFO)
    timing_logger.propagate = False


def elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


@contextmanager
def timed(timings: dict, key: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[key] = elapsed_ms(start)
