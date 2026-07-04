"""Process-wide data-flow configuration.

The data interface functions read their settings (data directory, online mode,
cache location) from a module-level config so the LLM tools don't have to
thread the config object through every call.
"""

from __future__ import annotations

import os
from copy import deepcopy

from tradingagents.default_config import DEFAULT_CONFIG

_config: dict | None = None
DATA_DIR: str | None = None


def initialize_config():
    global _config, DATA_DIR
    if _config is None:
        _config = deepcopy(DEFAULT_CONFIG)
        DATA_DIR = _config["data_dir"]
        os.makedirs(_config["data_cache_dir"], exist_ok=True)


def set_config(config: dict):
    global _config, DATA_DIR
    initialize_config()
    _config.update(config)
    DATA_DIR = _config["data_dir"]
    os.makedirs(_config["data_cache_dir"], exist_ok=True)


def get_config() -> dict:
    if _config is None:
        initialize_config()
    return _config
