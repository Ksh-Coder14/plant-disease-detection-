"""Central configuration for the plant disease detection project."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
PLANTDOC_DIR = Path(os.getenv("PLANTDOC_DIR", DATA_DIR / "plantdoc"))
FIELDPLANT_DIR = Path(os.getenv("FIELDPLANT_DIR", DATA_DIR / "fieldplant"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT_DIR / "models"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT_DIR / "outputs"))

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH", MODEL_DIR / "plant_disease_efficientnetb0_mobilenetv2.keras"
))
CLASS_NAMES_PATH = Path(os.getenv(
    "CLASS_NAMES_PATH",
    MODEL_DIR / "class_names_efficientnetb0_mobilenetv2.json",
))
HIERARCHICAL_MODEL_PATH = Path(os.getenv(
    "HIERARCHICAL_MODEL_PATH",
    MODEL_DIR / "plant_disease_hierarchical_efficientnetb0_mobilenetv2.keras",
))
HIERARCHICAL_CLASS_NAMES_PATH = Path(os.getenv(
    "HIERARCHICAL_CLASS_NAMES_PATH",
    MODEL_DIR / "class_names_hierarchical_efficientnetb0_mobilenetv2.json",
))
PLANT_NAMES_PATH = Path(os.getenv(
    "PLANT_NAMES_PATH",
    MODEL_DIR / "plant_names_hierarchical_efficientnetb0_mobilenetv2.json",
))
HIERARCHICAL_APPROVAL_PATH = Path(os.getenv(
    "HIERARCHICAL_APPROVAL_PATH",
    MODEL_DIR / "hierarchical_model_approved.json",
))
SPLIT_FILE = OUTPUT_DIR / "data_split.csv"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = OUTPUT_DIR / "training_curves.png"
TRAINING_SUMMARY_PATH = Path(os.getenv(
    "TRAINING_SUMMARY_PATH", OUTPUT_DIR / "combined_training_summary.json"
))
PLANTDOC_CLASS_MAP_PATH = ROOT_DIR / "plantdoc_class_map.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
SEED = int(os.getenv("SEED", "42"))
EPOCHS_HEAD = int(os.getenv("EPOCHS_HEAD", "12"))
EPOCHS_FINE = int(os.getenv("EPOCHS_FINE", "8"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.0001"))
FINE_TUNE_LEARNING_RATE = float(os.getenv("FINE_TUNE_LEARNING_RATE", "0.00001"))
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
