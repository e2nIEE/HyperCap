"""
Standard asset catalogs used for post-processing.
"""


PIPE_CATALOG = {
    "DN20": {
        "diameter_m": 0.020,
        "cost_eur_per_km": 30_000,
    },
    "DN25": {
        "diameter_m": 0.025,
        "cost_eur_per_km": 40_000,
    },
    "DN32": {
        "diameter_m": 0.032,
        "cost_eur_per_km": 50_000,
    },
    "DN40": {
        "diameter_m": 0.040,
        "cost_eur_per_km": 60_000,
    },
    "DN50": {
        "diameter_m": 0.050,
        "cost_eur_per_km": 75_000,
    },
    "DN65": {
        "diameter_m": 0.065,
        "cost_eur_per_km": 90_000,
    },
    "DN80": {
        "diameter_m": 0.080,
        "cost_eur_per_km": 110_000,
    },
    "DN100": {
        "diameter_m": 0.100,
        "cost_eur_per_km": 140_000,
    },
    "DN125": {
        "diameter_m": 0.125,
        "cost_eur_per_km": 180_000,
    },
    "DN150": {
        "diameter_m": 0.150,
        "cost_eur_per_km": 220_000,
    },
    "DN200": {
        "diameter_m": 0.200,
        "cost_eur_per_km": 300_000,
    },
    "DN250": {
        "diameter_m": 0.250,
        "cost_eur_per_km": 400_000,
    },
    "DN300": {
        "diameter_m": 0.300,
        "cost_eur_per_km": 550_000,
    },
}


LINE_CATALOG = {
    "NAYY_4x50": {
        "max_i_ka": 0.142,
        "cost_eur_per_km": 50_000,
    },
    "NAYY_4x120": {
        "max_i_ka": 0.242,
        "cost_eur_per_km": 70_000,
    },
    "NAYY_4x150": {
        "max_i_ka": 0.270,
        "cost_eur_per_km": 90_000,
    },
    "NAYY_4x240": {
        "max_i_ka": 0.392,
        "cost_eur_per_km": 120_000,
    },
    "NAYY_4x300": {
        "max_i_ka": 0.471,
        "cost_eur_per_km": 145_000,
    },
    "NAYY_4x400": {
        "max_i_ka": 0.601,
        "cost_eur_per_km": 180_000
    },
}