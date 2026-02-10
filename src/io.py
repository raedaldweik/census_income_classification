import numpy as np
import pandas as pd

# IMPORTANT: must match the dataset exactly
COLUMNS = [
    "age",
    "class_of_worker",
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "education",
    "wage_per_hour",
    "enroll_in_edu_inst_last_wk",
    "marital_status",
    "major_industry_code",
    "major_occupation_code",
    "race",
    "hispanic_origin",
    "sex",
    "member_of_labor_union",
    "reason_for_unemployment",
    "full_or_part_time_employment_stat",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "tax_filer_status",
    "region_of_previous_residence",
    "state_of_previous_residence",
    "detailed_household_family_status",
    "detailed_household_summary",
    "instance_weight",
    "migration_code_change_in_msa",
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "live_in_this_house_1_year_ago",
    "migration_prev_res_in_sunbelt",
    "num_persons_worked_for_employer",
    "family_members_under_18",
    "country_birth_father",
    "country_birth_mother",
    "country_birth_self",
    "citizenship",
    "own_business_or_self_employed",
    "fill_inc_questionnaire_for_veterans_admin",  # <-- THIS WAS MISSING
    "veterans_benefits",
    "weeks_worked_in_year",
    "year",
    "income",
]

def load_census_csv(path) -> pd.DataFrame:
    """Load census CSV with consistent headers."""
    return pd.read_csv(path, header=None, names=COLUMNS)

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning used in the notebook."""
    out = df.copy()
    out.replace(["?", "Not in universe"], np.nan, inplace=True)
    out = out.applymap(lambda x: x.strip() if isinstance(x, str) else x)

    # Map target if present
    if "income" in out.columns:
        out["income"] = out["income"].map({"- 50000.": 0, "50000+.": 1})

    return out
