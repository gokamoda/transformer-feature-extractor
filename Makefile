HAS_GPU := $(shell command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && echo 1 || echo 0)

.PHONY: install install-cu118 ruff envvar ty

install:
	@if [ "$(HAS_GPU)" -eq 1 ]; then \
		echo "=== Install with GPU support ==="; \
		uv sync --all-groups --extra=gpu; \
	else \
		echo "=== Install with CPU support ==="; \
		uv sync --all-groups --extra=cpu; \
	fi

install-cu118:
	uv sync --all-groups --extra=gpu-cu118


ruff:
	uv run --no-sync ruff check --fix --unsafe-fixes --extend-select I
	uv run --no-sync ruff format


envvar:
	source scripts/env.sh

ty:
	uv run --no-sync ty check
