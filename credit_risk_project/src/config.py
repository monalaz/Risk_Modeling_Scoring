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
RAW_CSV = DATA_RAW / "credit.csv"   # <-- veri dosyanın adı
TARGET = "default"                  # <-- hedef kolonu BURAYA yaz (örn. default_payment_next_month / SeriousDlqin2yrs / loan_default)

# id benzeri kolon adları
ID_CANDIDATES = ["id","ID","customer_id","client_id","loan_id","member_id"]

# --- ML / CV ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # eğitim seti içinden ayrılır
N_SPLITS = 5

# --- class imbalance options ---
USE_UNDERSAMPLE = False
MINORITY_LABEL = 1
SCALE_POS_WEIGHT = None  # XGB için; otomatik hesaplanabilir

# --- scorecard scaling (PDO) ---
PDO = 20
BASE_ODDS = 50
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
