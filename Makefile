PYTHON ?= python
OUT ?= runs/replay

.PHONY: test verify reproduce compare
test:
	$(PYTHON) -m unittest discover -s tests -v

verify: test
	$(PYTHON) replication/verify.py

reproduce:
	$(PYTHON) replication/reproduce.py "$(OUT)"
	$(PYTHON) replication/compare.py "$(OUT)"

compare:
	$(PYTHON) replication/compare.py "$(OUT)"
