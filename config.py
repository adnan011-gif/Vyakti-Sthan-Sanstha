"""Central configuration: fixed seeds, dataset/model constants, and repo paths."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
RESULTS_DIR = ROOT_DIR / "results"
DATA_REPORTS_DIR = ROOT_DIR / "data_reports"
DATA_DIR = ROOT_DIR / "data"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# Reproducibility seeds
SEED = 42
SECONDARY_SEED = 123

# Dataset
DATASET_NAME = "ai4bharat/naamapadam"
DATASET_CONFIG = "hi"
ENTITY_TYPES = ("PER", "ORG", "LOC")

# Hugging Face Hub repository templates (fill <hf-username> via env var HF_USERNAME or CLI arg)
HF_MODEL_REPO_NAME = "vyakti-sthan-sanstha-lora"
HF_DATASET_REPO_NAME = "vyakti-sthan-sanstha-data"

# Decoding defaults (shared between baseline and fine-tuned evaluation)
MAX_NEW_TOKENS = 256
DO_SAMPLE = False
