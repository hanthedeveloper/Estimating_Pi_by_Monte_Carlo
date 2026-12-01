PYTHON ?= python3
VENV   := venv
BIN    := $(VENV)/bin

.PHONY: help venv install run clean freeze

help:
	@echo "Kullanilabilir komutlar:"
	@echo "  make venv     - sanal ortam olustur"
	@echo "  make install  - requirements.txt kur"
	@echo "  make run      - main.py calistir"
	@echo "  make freeze   - bagimliliklari requirements.txt'ye yaz"
	@echo "  make clean    - cache dosyalarini sil"

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

run:
	$(BIN)/python main.py

freeze:
	$(BIN)/pip freeze > requirements.txt

clean:
	find . -type d -name "__pycache__" -not -path "./$(VENV)/*" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +