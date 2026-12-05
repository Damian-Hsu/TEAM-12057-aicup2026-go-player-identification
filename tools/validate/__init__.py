"""Provide independent-pool checks, feature audits, and CSV comparison.

submission compares already generated CSVs; it does not feed reference predictions
into inference. features and acceptance_preflight inspect the indexed recipe,
coverage, and provenance required by the selected execution mode.
"""
