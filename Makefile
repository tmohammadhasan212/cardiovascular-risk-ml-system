PYTHON ?= python

.PHONY: reproduce-headline check-headline
reproduce-headline:
	$(PYTHON) scripts/reproduce_headline.py

check-headline:
	$(PYTHON) scripts/reproduce_headline.py --check
