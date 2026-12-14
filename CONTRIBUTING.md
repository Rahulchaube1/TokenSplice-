# Contributing to TokenSplice

Good first contributions include a small regression test for a boundary case, an example using real editor offsets, or a benchmark that measures an existing trade-off. Search existing issues before opening a new one.

## Local development

Fork the repository, clone your fork, and create a topic branch. Use a clean Python 3.10+ environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,dev]"
python -m pytest -q --cov=tokensplice --cov-report=term-missing
ruff check
ruff format --check
mypy
python examples/demo.py
```

In PowerShell, activate with `.venv\Scripts\Activate.ps1`. The tests prime a temporary cache for the upstream reference encoder. They do not need account credentials or a model API.

## Correctness changes

- Provide a minimal case with the exact character offsets, encoding, and sequence of updates.
- When changing boundary selection, explain why a match cannot cross the new boundary in either supported pattern. Compare the entire ID list with the upstream ordinary encoding. Equal counts alone can miss differences.
- Run `python benchmarks/fuzz.py` for the longer randomized differential check. Keep synthetic test inputs small and reproducible.

## Performance changes

Compare the same inputs, hardware and Python version. Include initial indexing time and at least one case where reuse may fail. Follow [the benchmark guide](docs/benchmarks.md). Keep downloaded data, private prompts, keys and user identifiers out of commits.

## Before submitting

Run `python -m build` and `python -m twine check --strict dist/*` for packaging changes. Include a brief description, test commands and meaningful before/after results in the pull request. Update the relevant example or reference when changing public behavior. Contributions to the library use the [MIT license](LICENSE).
