"""Provide source reconstruction, training, fitting, and publication workflows.

workflow.preflight reports registered assets and blockers; workflow.rebuild_models
dispatches supported families under an explicit input policy. Family workflows
separate planning from execution, preserve incomplete runs, and publish verified
assets through registry/acceptance. Importing this package starts no training.
"""
