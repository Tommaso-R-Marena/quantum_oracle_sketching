# Contributing to Quantum Oracle Sketching

Thank you for your interest in contributing. This document covers the development workflow, test conventions, and pull request process.

## Development Setup

```bash
git clone https://github.com/Tommaso-R-Marena/quantum_oracle_sketching.git
cd quantum_oracle_sketching
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,noise,kernel]"
```

## Running Tests

```bash
# Full suite
PYTHONPATH=src pytest tests/ -v

# Single file
PYTHONPATH=src pytest tests/test_channel.py -v --tb=short

# With coverage
PYTHONPATH=src pytest tests/ --cov=qos --cov-report=term-missing
```

## Test Conventions

### Test the claim, not the code
- Compare with something independent: a closed form, brute-force enumeration, or a
  Monte Carlo run with a stated standard error.
- Set tolerances from the expected statistical error. Do not widen them until the
  test passes, and do not choose settings because the claim happens to hold there.
- If a method learns from samples, test that it uses nothing else. For example, two
  functions that agree on the sampled inputs must give the same result.
- If a method takes a sample count, test that the error depends on it.

### Naming
- `test_<module>_<what_is_being_tested>` for unit tests.
- `test_<module>_<property>_<condition>` for parameterized properties.

## Adding a New Theory Module

1. Add `src/qos/theory/my_module.py`.
2. Export the public class/function from `src/qos/theory/__init__.py`.
3. Add tests in `tests/test_my_module.py`.
4. State the result in `docs/theory.md` with a proof.
5. Add a short check to `notebooks/02_results_walkthrough.ipynb`.
6. If you change a statement in `lean/`, update the table in `lean/README.md`.

## Pull Request Process

1. Fork the repository and create a feature branch: `git checkout -b feat/my-contribution`.
2. Ensure all existing tests pass: `PYTHONPATH=src pytest tests/ -v`.
3. Add tests for your new code (coverage should not decrease).
4. Update `CHANGELOG.md` under `[Unreleased]`.
5. Open a PR with a clear description of the theoretical contribution and empirical evidence.

## Code Style

- Python 3.10+ type hints throughout.
- `jnp` for the sketches themselves; NumPy is fine for analysis code.
- Docstrings: Google style with Args/Returns sections.
- Line length: 100 characters.

## Claims about sample counts

- State the theorem, the data source and the error measure.
- Give a full proof in `docs/theory.md`.
- Check it against the lower bounds there (section 3) and in Zhao et al. (Theorem
  D.14). If it seems to beat one, say which assumption is different.
- Compare with the simplest alternative, such as remembering the samples.

## Licence

Contributions are accepted under the Apache License 2.0. If a file comes from
another project, keep its notices and add it to `NOTICE`.
