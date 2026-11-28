"""Project-wide settings: paths, seeds, data sources, checkpoints, splits, name maps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_CSV = ROOT / "reports" / "results.csv"

SEED = 42

CRICSHEET_BASE_URL = "https://cricsheet.org/downloads/"

# Each format gets its own models: a 50-over total is a different quantity from a 20-over one.
# "overs" = full innings length; "checkpoints" = Task A situations (state after this many overs).
# Zip names checked on https://cricsheet.org/downloads/ on 2026-11-29 (male-only, official internationals:
# t20s = T20 Internationals; it20s = non-official internationals, not used).
FORMATS = {
    "T20": {"overs": 20, "checkpoints": [6, 10, 15],
            "competitions": {"IPL": "ipl_male_json.zip", "BPL": "bpl_male_json.zip",
                             "T20I": "t20s_male_json.zip"}},
    "ODI": {"overs": 50, "checkpoints": [10, 20, 30, 40],
            "competitions": {"ODI": "odis_male_json.zip"}},
}
CRICSHEET_ZIPS = {comp: zip_name for fmt in FORMATS.values() for comp, zip_name in fmt["competitions"].items()}
COMPETITION_FORMAT = {comp: name for name, fmt in FORMATS.items() for comp in fmt["competitions"]}


def format_dir(base: Path, fmt: str) -> Path:
    """Per-format output folder, e.g. models/ODI or reports/figures/T20 (created if missing)."""
    path = base / fmt
    path.mkdir(parents=True, exist_ok=True)
    return path

FORM_WINDOW = 10  # "recent form" = a team's last 10 earlier matches

# Wicket kinds that do not count as a dismissal towards "all out".
NOT_DISMISSALS = ("retired hurt", "retired not out")

# Time-based split by season (season = calendar year played), same cut-offs for both formats.
# IPL+BPL: 2008-2023 ~1,300 matches train, 2024 ~120 valid, 2025-26 ~224 test. T20I adds ~1,900 / 611 / 1,077;
# ODI: 2002-2023 ~2,300 / 89 / 227.
TRAIN_END_SEASON = 2023
VALID_SEASONS = [2024]
TEST_SEASONS = [2025, 2026]

# Old team name -> current name (same franchise, renamed).
# Deccan Chargers -> Sunrisers and Gujarat Lions -> Gujarat Titans are different franchises, so not merged.
# BPL franchises change owners and names almost every season with no clear lineage, so BPL names are
# kept as-is; their "form" history simply restarts under a new name.
TEAM_NAME_MAP: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Swaziland": "Eswatini",  # country renamed in 2018
}

# Same ground under different names -> one name. (Chittagong Stadium is a different ground, kept separate.)
VENUE_NAME_MAP: dict[str, str] = {
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Zahur Ahmed Chowdhury Stadium, Chittagong": "Zahur Ahmed Chowdhury Stadium, Chattogram",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh":
        "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",  # rebuilt and renamed
    "St George's Park, Port Elizabeth": "St George's Park, Gqeberha",  # city renamed
    "Sao Fernando Polo and Cricket Club": "Sao Fernando Polo and Cricket Club, Campo Sede",
}
# Not merged on purpose: same-name grounds in different cities (National Stadium Karachi / Hamilton,
# Nehru Stadium in 4 cities, Gymkhana Club Ground Nairobi / Dar-es-Salaam, The County Ground x2).
