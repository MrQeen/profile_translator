#!/usr/bin/env python3
"""Compatibility entry point forwarding to `generate_profiles.py` (strictly ONE clean `.json` file per patient)."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_profiles import (  # noqa: E402,F401
    GENERATOR_SCRIPT,
    TRANSLATOR_DIR,
    WORKSPACE,
    build_generator_command,
    build_parser,
    generate_profiles,
    generate_profiles as generate_bundle,
    has_full_evidence_generator,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())
