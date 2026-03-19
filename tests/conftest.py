from __future__ import annotations

import os

# Keep the test harness device-agnostic and deterministic.
# METAL is useful for local experiments, but the test suite is checking correctness,
# not Apple-specific kernel behavior.
os.environ.setdefault("DEVICE", "CPU")
