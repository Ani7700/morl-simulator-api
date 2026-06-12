"""
diseases.py — Disease-specific parameter sets for SDESimEnv.

WHY THIS FILE EXISTS
--------------------
SDESimEnv is a generic stochastic SIR-type model originally parameterised for
COVID. To make it represent distinct childhood diseases, we do NOT hand-tune
the simulator constants. Instead we look up FOUR published epidemiological
numbers per disease and DERIVE the simulator parameters from them, so every
number is traceable to a source.

THE FOUR SOURCE INPUTS (per disease)
------------------------------------
  R0                 basic reproduction number (fully-susceptible spread)
  infectious_days    mean duration a case is infectious
  cfr                case-fatality ratio (deaths / cases)
  vaccine_efficacy   protection of a fully-vaccinated person (relevant dose)

THE CONVERSION (derived from SDESimEnv.step() with interventions OFF)
---------------------------------------------------------------------
With closure=0 and health_Q=0 the model collapses to a textbook SIR:
    infection inflow  =  mu * sigma * S * (I/N)        -> transmission beta = mu*sigma
    outflow from I    =  (phi + nu + a) * I            -> removal rate gamma
Hence the model's basic reproduction number is:

    R0 = (mu * sigma) / (phi + nu + a)

Inverting that, plus the natural definitions of recovery/death rates, gives:

    phi   = 1 / infectious_days            # recovery rate per day
    nu    = cfr / infectious_days          # death rate per day  (cumulative ~= cfr)
    sigma = R0 * (phi + nu + a) / mu       # solve the R0 formula for sigma
    delta = sigma * (1 - vaccine_efficacy) # residual transmission via immune (H) compartment
    H0_fraction = coverage * vaccine_efficacy   # initial *protected* fraction (not raw coverage)

a (natural death) and mu (daily contacts) are kept at the simulator's
structural defaults; only sigma/phi/nu/delta are disease-specific.

SOURCES are cited inline per number. R0 / infectious period from systematic
reviews + CDC Pink Book; efficacy from CDC/Green Book; CFR for high-income
settings. Swap any value for the exact Green Book figure before publishing.
"""

# Structural constants of the model (NOT disease-specific) -------------------
MU = 10          # mean daily contacts (SDESimEnv default 'mu')
A = 2.7e-5       # natural (non-disease) death rate per day (SDESimEnv default 'a')


# Source inputs per disease.
# Each value carries a short provenance note so it is trackable.
DISEASE_INPUTS = {
    "measles": {
        "label": "Measles (MMR)",
        "R0": 15.0,            # midpoint of 12-18; Guerra et al. 2017 Lancet Infect Dis systematic review
        "infectious_days": 8,  # ~4 days before to 4 days after rash onset; CDC / UKHSA Green Book ch.21
        "cfr": 0.001,          # ~0.1% in high-income settings; CDC measles mortality
        "vaccine_efficacy": 0.99,  # 2 doses MMR vs measles; CDC/Green Book (>99%)
    },
    "pertussis": {
        "label": "Pertussis (DTaP)",
        "R0": 13.0,            # classic 12-17 (some recent estimates 9-12); CDC Pink Book ch.16
        "infectious_days": 21, # mean infectious period ~21 days untreated; CDC Pink Book
        "cfr": 0.001,          # population-wide low (much higher in unvaccinated infants ~1%); note age-dependence
        "vaccine_efficacy": 0.85,  # ~84-89% fully vaccinated, WANES over years; CDC/PLoS Comput Biol 2015
    },
    "mumps": {
        "label": "Mumps (MMR)",
        "R0": 5.5,             # commonly cited 4-7 (debated, some up to 10-12); secondary review tables
        "infectious_days": 7,  # ~2 days before to ~5 days after parotitis onset; CDC
        "cfr": 1e-4,           # mumps deaths very rare; near-zero, kept tiny for numerical stability
        "vaccine_efficacy": 0.86,  # 2-dose mumps component, least effective of the three; CDC (~88%)
    },
    "rubella": {
        "label": "Rubella (MMR)",
        "R0": 6.0,             # commonly 6-7; seroprevalence-based estimates
        "infectious_days": 9,  # ~7 days before to 7 days after rash; CDC
        # NOTE: acquired rubella is mild and rarely fatal — mortality is the WRONG
        # outcome for rubella (the real harm is congenital rubella syndrome in
        # pregnancy, which this S/I/D model does not represent). cfr kept ~0.
        "cfr": 1e-5,
        "vaccine_efficacy": 0.97,  # 2-dose rubella component; CDC (>97%)
    },
}


# UI vaccine button code -> disease biology.
# MMR1 and MMR2 are dose 1 / dose 2 of the SAME vaccine against measles; they
# differ in COVERAGE data, not in disease parameters. DTaP -> pertussis.
VACCINE_TO_DISEASE = {
    "mmr1": "measles",
    "mmr2": "measles",
    "dtap": "pertussis",
    # "mumps" / "rubella" available in DISEASE_INPUTS if you later add buttons.
}


def derive_params(disease: str) -> dict:
    """Return the SDESimEnv param overrides for a disease, derived from its
    four source inputs. Raises KeyError for unknown diseases."""
    src = DISEASE_INPUTS[disease]
    phi = 1.0 / src["infectious_days"]
    nu = src["cfr"] / src["infectious_days"]
    gamma = phi + nu + A
    sigma = src["R0"] * gamma / MU
    delta = sigma * (1.0 - src["vaccine_efficacy"])
    return {
        "sigma": sigma,
        "phi": phi,
        "nu": nu,
        "delta": delta,
        # echo the provenance so callers/logs stay trackable
        "_derived_from": {
            "R0": src["R0"],
            "infectious_days": src["infectious_days"],
            "cfr": src["cfr"],
            "vaccine_efficacy": src["vaccine_efficacy"],
            "effective_R0_check": round(MU * sigma / gamma, 2),  # should equal R0
        },
    }


def vaccine_efficacy(disease: str) -> float:
    return DISEASE_INPUTS[disease]["vaccine_efficacy"]


def resolve_disease(name: str) -> str:
    """Accept either a disease name ('measles') or a UI vaccine code ('mmr2')."""
    name = name.lower()
    if name in DISEASE_INPUTS:
        return name
    if name in VACCINE_TO_DISEASE:
        return VACCINE_TO_DISEASE[name]
    raise KeyError(f"Unknown disease/vaccine '{name}'. "
                   f"Diseases: {list(DISEASE_INPUTS)}; vaccines: {list(VACCINE_TO_DISEASE)}")


if __name__ == "__main__":
    # Quick self-check: print derived params and confirm R0 round-trips.
    for d in DISEASE_INPUTS:
        p = derive_params(d)
        chk = p["_derived_from"]
        print(f"{d:10s} R0={chk['R0']:>4}  ->  sigma={p['sigma']:.4f} "
              f"phi={p['phi']:.4f} nu={p['nu']:.2e} delta={p['delta']:.4f} "
              f"(R0 check={chk['effective_R0_check']})")
