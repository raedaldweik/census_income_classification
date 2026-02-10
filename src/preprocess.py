import pandas as pd

def get_edu_map() -> dict:
    """Map raw education categories into ordered tiers."""
    return {
        "Children": "Low",
        "Less than 1st grade": "Low",
        "1st 2nd 3rd or 4th grade": "Low",
        "5th or 6th grade": "Low",
        "7th and 8th grade": "Low",
        "9th grade": "Low",
        "10th grade": "Low",
        "11th grade": "Low",
        "12th grade no diploma": "Low",
        "High school graduate": "Medium",
        "Some college but no degree": "Medium",
        "Associates degree-academic program": "Medium",
        "Associates degree-occup /vocational": "Medium",
        "Bachelors degree(BA AB BS)": "High",
        "Masters degree(MA MS MEng MEd MSW MBA)": "High",
        "Doctorate degree(PhD EdD)": "High",
        "Prof school degree (MD DDS DVM LLB JD)": "High",
    }

def build_features(df_in: pd.DataFrame, edu_map: dict) -> pd.DataFrame:
    """Feature engineering used for final model. Must be identical for train and test."""
    df = df_in.copy()

    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"],
        right=False
    )

    # Keep interval bin too, prevents schema mismatch
    df["age_bin"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        right=False
    )

    df["full_year_employed"] = (df["weeks_worked_in_year"] >= 48).astype(int)
    df["part_year_employed"] = (
        (df["weeks_worked_in_year"] > 0) &
        (df["weeks_worked_in_year"] < 48)
    ).astype(int)

    df["education_tier"] = df["education"].map(edu_map)
    df["foreign_born"] = (df["country_birth_self"] != "United States").astype(int)

    return df
