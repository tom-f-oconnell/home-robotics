# Failures of all batches

One file per batch, written by [`tools/batch.py`](../../../tools/batch.py): how many layouts ran, passed and were skipped, and the failures grouped by first failed check, step and parts. `python tools/batch.py --tally` adds them up, so that common
failures stand out. The clips are on the page named in each file, in the project's shared folder and not in the repository.
