from pathlib import Path

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
ARTIF_MODELS = ARTIFACTS / "models"
ARTIF_PREP = ARTIFACTS / "preprocessing"
ARTIF_BINNING = ARTIFACTS / "binning"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
LOGS = PROJECT_ROOT / "logs"

# --- data ---
RAW_CSV = DATA_RAW / "cs-training.csv"
TARGET  = "SeriousDlqin2yrs"

# (opsiyonel) harici test dosyası (Kaggle cs-test.csv hedef içermez)
EXTERNAL_TEST_CSV = DATA_RAW / "cs-test.csv"

# id benzeri kolonlar (modele sokma)
ID_CANDIDATES = ["Unnamed: 0","id","ID","customer_id","client_id","loan_id","member_id"]

# --- ML / CV ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
N_SPLITS = 5

# --- class imbalance options ---
USE_UNDERSAMPLE = False       # True yaparsan: sadece train'de majority under-sample
MINORITY_LABEL = 1
SCALE_POS_WEIGHT = None       # XGB için; None → otomatik oran

# --- scorecard scaling (PDO yöntemi) ---
PDO = 20                      # points to double the odds
BASE_ODDS = 50                # good:bad = 50:1
BASE_SCORE = 600

# --- WOE binning ---
NUM_BINS = 5
MIN_BIN_PCT = 0.05
EPS = 1e-6

# --- plotting ---
FIG_DPI = 130

# --- feature lists (opsiyonel sabitleme) ---
FIXED_CATEGORICAL = []
FIXED_NUMERIC = []

USE_RICH = True
PRINT_ABS_PATHS = False  
MAX_ROWS_PRINT = 10