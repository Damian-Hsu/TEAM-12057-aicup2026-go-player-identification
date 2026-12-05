"""Feature engineering: per-move KataGo features, tracked by _features/index.sqlite.

    from tools import features
    # Fill every missing feature for the new-format public pool on this machine's GPU:
    features.extract(["humansl_3k", "humansl_9d"], dataset="official", pool="pub2")
    # Same, adding two Colab L4 workers (needs the Colab CLI; see colab.py):
    features.extract(["humansl_3k", "humansl_9d"], dataset="official", pool="pub2", use_colab=True)
    reader = features.FeatureReader("humansl_3k")

Board replay (CPU) is done once per game and shared by all extractors that read the
same inputs; GPUs only run the networks (dispatch.py, worker.py).
"""
from .extract import FeatureReader, extract as extract_single
from .index import FeatureIndex, open_index
from .recipes import EXTRACTORS
from .dispatch import extract  # imported last: the function, not the extract submodule

__all__ = ["EXTRACTORS", "FeatureIndex", "FeatureReader", "extract", "extract_single", "open_index"]
