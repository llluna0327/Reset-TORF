"""Minimal M1 entrypoint: validate configuration without starting integrations."""

from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import ValidationError

from reset_bot import __version__
from reset_bot.config import ConfigLoadError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset-TORF configuration validation")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--base-dir", type=Path)
    args = parser.parse_args()
    try:
        load_config(args.config, args.env, base_dir=args.base_dir)
    except (ConfigLoadError, ValidationError):
        # Validation locations/values may be user-controlled; don't echo them.
        parser.exit(1, "Configuration is invalid; check settings and environment values.\n")
    print("Configuration valid. M1 scaffold is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
