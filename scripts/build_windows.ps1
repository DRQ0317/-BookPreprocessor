$ErrorActionPreference = "Stop"
python -m pip install -e ".[gui,dev]"
python -m pytest
python -m ruff check .
python -m mypy
python -m PyInstaller packaging/BookPreprocessor.spec --noconfirm

