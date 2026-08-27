"""Logging helper. Every module gets its own ``v2d.<module>`` logger and uses
it for anything a user running the CLI or worker would want to see -- never
``print()``.
"""

import logging


def get_logger(module: str) -> logging.Logger:
    """`get_logger("sections")` -> logger named `v2d.sections`."""
    return logging.getLogger(f"v2d.{module}")
