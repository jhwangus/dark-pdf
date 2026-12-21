#!/usr/bin/env sh
# Strictly POSIX-compliant verification script for Linux and macOS.
# Usage: sh scripts/check_posix.sh
set -eu

if [ -x ".venv/bin/ruff" ]; then
    RUFF=".venv/bin/ruff"
    MYPY=".venv/bin/mypy"
    PYTEST=".venv/bin/pytest"
elif command -v uv >/dev/null 2>&1; then
    RUFF="uv run ruff"
    MYPY="uv run mypy"
    PYTEST="uv run pytest"
else
    RUFF="ruff"
    MYPY="mypy"
    PYTEST="pytest"
fi

echo "==> Running ruff lint..."
$RUFF check src tests

echo "==> Running ruff format check..."
$RUFF format --check src tests

echo "==> Running mypy strict type check..."
$MYPY src tests

echo "==> Running pytest (headless Qt offscreen)..."
QT_QPA_PLATFORM=offscreen $PYTEST -q

echo "==> All checks passed!"
