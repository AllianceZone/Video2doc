"""Logging helper. Every module gets its own ``v2d.<module>`` logger and uses
it for anything a user running the CLI or worker would want to see -- never
``print()``.
"""

import logging


def get_logger(module: str) -> logging.Logger:
    """`get_logger("sections")` -> logger named `v2d.sections`."""
    return logging.getLogger(f"v2d.{module}")


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Front-end convenience: set up a readable root handler once. Libraries
    should only ever call :func:`get_logger`; a CLI / server / worker calls this
    at startup."""
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("v2d")
