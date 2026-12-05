"""Go player identification: preprocessing, features, modeling, training, validate, inference."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Data file locations are stored relative to the project root (DATA_ROOT).
DATA_ROOT = PROJECT_ROOT
TESTING_DIR = PROJECT_ROOT / "dataset" / "testing"   # official test set, kept in the project
TRAINING_DIR = PROJECT_ROOT / "_training"            # official training set v1.1, downloaded
FEATURES_DIR = PROJECT_ROOT / "_features"
SUBMISSIONS_DIR = PROJECT_ROOT / "_submissions"
MODELS_DIR = PROJECT_ROOT / "models"
