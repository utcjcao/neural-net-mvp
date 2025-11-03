# yourpkg

Template Python package/app scaffold generated for kickstarting incubator projects.

## Getting Started

```bash
python -m pip install --upgrade pip
pip install -e .[dev]
```

Run quality checks locally:

```bash
ruff check .
black --check .
mypy yourpkg
pytest
```

The project targets Python 3.10+ and ships with GitHub Actions CI configured for
linting, formatting, type checking, and tests across multiple Python versions.
