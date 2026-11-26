import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_DIR.parent / "Datasets_for_Explainability_Methods"

parent_dir = str(PROJECT_DIR.parent) + os.sep
default_path = str(PROJECT_DIR)