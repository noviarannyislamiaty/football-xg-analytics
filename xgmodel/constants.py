"""Shared vocabularies and pitch dimensions (metres, attacking towards x = 105)."""

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32
GOAL_X = PITCH_LENGTH
GOAL_Y = PITCH_WIDTH / 2.0
PENALTY_SPOT_X = PITCH_LENGTH - 11.0

BODY_PARTS = ("right_foot", "left_foot", "head", "other")
ASSIST_TYPES = ("none", "through_ball", "cross", "cutback", "pass", "set_piece")
SITUATIONS = ("open_play", "counter", "corner", "free_kick", "penalty")

LEAGUE_NAME = "Coral Coast Premier League (fictional)"

TEAMS = (
    "Harbourview Gulls",
    "Mistral Peak Rovers",
    "Saltmarsh Athletic",
    "Lanternfield United",
    "Copperleaf Wanderers",
    "Driftwood Borough",
    "Quillstone City",
    "Emberwick Town",
)

FIRST_NAMES = (
    "Arlo", "Bexley", "Caspian", "Dorian", "Elio", "Fennick", "Gideon", "Halvard",
    "Ilario", "Jory", "Kestrel", "Lucan", "Merrin", "Nilo", "Orrin", "Peregrin",
    "Quill", "Rafferty", "Sorrel", "Tamsin", "Ulric", "Vesper", "Wren", "Yarrow",
)
LAST_NAMES = (
    "Ashgrove", "Brindlemoor", "Cobbleworth", "Dunmarrow", "Elderhatch", "Fernwhistle",
    "Gallowmere", "Hollinbrook", "Ironvale", "Juniperstone", "Kettleby", "Larkspurne",
    "Marrowfield", "Nettlecombe", "Oakhallow", "Pebbleshaw", "Quarrington", "Rookwood",
)
