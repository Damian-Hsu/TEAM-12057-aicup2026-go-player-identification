"""Provide pool-local inference, ranking, and submission adapters.

The public orchestration entry is delivery.prepare_delivery/run_delivery.
Neural, evidence, selected, foundation, ensemble, and legacy modules implement
the stages called by tools.pipeline.Pipeline. Importing this package alone does
not launch workers, read model weights, or create inference outputs.
"""
