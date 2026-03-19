# Chimera

Research testbed for the hybrid architecture in [docs/SPEC.md](docs/SPEC.md).

## Current Status

The repository currently contains:

- `uv`-managed Python project scaffolding
- spec-backed model config objects
- a tinygrad smoke entrypoint
- notes and agent instructions for incremental development

## Quick Start

```bash
uv sync
uv run chimera-smoke --config proxy
uv run pytest
```

