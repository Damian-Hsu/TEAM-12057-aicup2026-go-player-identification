"""Provide model definitions and mathematical components shared by workflows.

assets resolves functional parameter names, while architecture and scoring modules
are used by training and inference adapters. Byte-pinned selected_math snapshots
are loaded through selected_producers; their source is retained unchanged.
"""
