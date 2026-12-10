#!/usr/bin/env python3
"""Entry point for the GSB feature-routing gateway.

Runs the stdlib-only HTTP service.  Configuration via environment:
  HOST (default 0.0.0.0), PORTS (default "8080,8000,5000"; PORT also honored),
  DIM (default 2), LAMBDA (default 1.0), SIGMA (default 1.0),
  LOG_REQUESTS=1 for per-request stderr lines.

The hyperparameters can also be changed at runtime via POST /api/config,
which atomically resets all state.
"""

from gateway_http import main

if __name__ == "__main__":
    raise SystemExit(main())
