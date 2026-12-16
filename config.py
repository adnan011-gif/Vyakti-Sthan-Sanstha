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

# Model (strictly < 2B total parameters, Apache-2.0)
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL_TOTAL_PARAMS = 1_543_714_304
BASE_MODEL_LICENSE = "apache-2.0"

# Decoding & data/training defaults
MAX_NEW_TOKENS = 256
DO_SAMPLE = False
EVAL_BATCH_SIZE = 16
BASELINE_VAL_SAMPLE_SIZE = 200
TRAIN_SUBSET_SIZE = 20_000
MAX_SEQ_LEN = 768
