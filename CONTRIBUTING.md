# Contributing to `episodag`

Thank you for your interest in contributing to `episodag`.

## Core Design Principles

1. **Zero-dependency standard-library core**: Core runtime modules in `src/episodag/` must stay 100% pure Python stdlib (`sqlite3`, `json`, `math`, `hashlib`, `dataclasses`, `argparse`, etc.) so `episodag` installs and runs anywhere with zero external database or API key friction.
2. **Strict determinism**: Given the same SQLite database state, query, branch, `as_of` timestamp, and `max_tokens`, `compile()` must produce byte-identical output and identical `determinism_hash` values across runs and platforms.
3. **Hard invariants**:
   - Causal DAG edges (`caused_by`, `derived_from`, `supersedes`) must never form cycles.
   - `ContextBundle.used_tokens` must never exceed `max_tokens`.
   - Bi-temporal updates preserve audit history (`valid_to` / `superseded_by`) instead of silently overwriting prior beliefs.

## Local Development Setup

```bash
git clone https://github.com/luoyeETH/episodag.git
cd episodag
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests & Benchmarks

```bash
# Run the full unittest suite (zero third-party dependencies required)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run the 10,000-node latency and determinism benchmark
PYTHONPATH=src python3 benchmarks/bench_compile.py

# Run all end-to-end examples
for script in examples/*.py; do python3 "$script"; done
```

## Pull Request Checklist

- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat(compiler): ...`, `fix(graph): ...`, `test: ...`, `docs: ...`).
- Add focused tests in `tests/` covering both happy paths and invariant failure modes.
- Keep `src/episodag/` strictly typed (PEP 561 `py.typed` compliant) and compatible with Python 3.11+.
- Confirm `git status` contains no untracked `.db`, `.sqlite*`, or cache files before opening a PR.
