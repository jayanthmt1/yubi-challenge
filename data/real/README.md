# Real US corporate bond trades
Six 365-day windows of 2,000 bonds, one row per bond per day traded. Bonds are drawn at random from those that traded on at least two
days in the 120 days before the window, with a median spread between 0 and 10%.

**Source:** Open Source Bond Asset Pricing (OSBAP), daily panel, release 2026, built from FINRA TRACE.
Dickerson, Robotti and Rossetti (2026), *The Corporate Bond Factor Replication Crisis*,
[SSRN 6088966](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6088966).
[Dataset](https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors do not endorse this project.

**Changes made:** columns and dates selected, bonds sampled, spreads rounded to 0.01 bp, CUSIPs replaced by numbers, bonds
grouped by their spread level in the 120 days before each window. `volume` is the source's `qvolume`, the par amount traded that day. Rebuild with `uv run scripts/fetch_osbap.py`.
