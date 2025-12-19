import pandas as pd
import re


def clean_and_unify_data():
    """Load raw data, unify sport names, and save cleaned files."""
    print("Starting data cleaning and unification...")

    # 1. Load raw data
    try:
        athletes_df = pd.read_csv('2025_Problem_C_Data/summerOly_athletes.csv')
        programs_df = pd.read_csv(
            '2025_Problem_C_Data/summerOly_programs.csv',
            encoding="latin1"
        )
    except FileNotFoundError as e:
        print(f"Error: Raw data file not found. {e}")
        return

    # --- Part A: Create unified medal counts --- #

    # Filter for actual medals and group by (Year, NOC, Sport)
    medals_only = athletes_df[athletes_df["Medal"] != "No medal"].copy()
    unified_medal_counts = (
        medals_only.groupby(["Year", "NOC", "Sport"], as_index=False)["Medal"]
        .count()
        .rename(columns={"Medal": "Medal_Count"})
    )
    unified_medal_counts.to_csv("cleaned/unified_medal_counts.csv", index=False)
    print(f"Saved unified_medal_counts.csv with {len(unified_medal_counts)} rows.")

    # --- Part B: Create unified program events with a robust mapping --- #

    # Get the set of sport names used in the medal data
    medal_sports = set(unified_medal_counts["Sport"].unique())

    # Helper for cleaning event numbers in programs_df
    def clean_events_value(val):
        s = re.sub(r'\[[^\]]*\]', '', str(val)) # Remove footnotes like [s1]
        s = re.sub(r'[^0-9]', '', s) # Keep only digits
        return pd.to_numeric(s, errors='coerce')

    # Melt programs_df to long format
    year_cols = [c for c in programs_df.columns if c.replace('*','').isdigit()]
    programs_long = programs_df.melt(
        id_vars=["Sport", "Discipline"],
        value_vars=year_cols,
        var_name="Year",
        value_name="Num_Events"
    )
    programs_long["Year"] = programs_long["Year"].str.replace('*', '', regex=False).astype(int)
    programs_long["Num_Events"] = programs_long["Num_Events"].apply(clean_events_value).fillna(0).astype(int)

    # Filter out summary rows
    programs_long = programs_long[~programs_long["Sport"].str.contains("Total", na=False)]

    # Define the mapping logic
    def map_sport_names(row):
        sport = str(row["Sport"]) if pd.notna(row["Sport"]) else ""
        disc = str(row["Discipline"]) if pd.notna(row["Discipline"]) else ""

        # Direct matches first (high precision)
        if disc in medal_sports: return disc
        if sport in medal_sports: return sport

        # Manual mapping for common cases
        if sport == "Aquatics":
            return disc if disc in medal_sports else None # Swimming, Diving, etc.
        if sport == "Gymnastics":
            return "Gymnastics" # Aggregate all disciplines
        if sport == "Cycling":
            return "Cycling"
        if sport == "Wrestling":
            return "Wrestling"
        if "Archery" in sport or "Archery" in disc: return "Archery"
        if "Fencing" in sport or "Fencing" in disc: return "Fencing"
        if "Canoeing" in sport or "Canoeing" in disc: return "Canoeing"

        return None # Return None if no match found

    # Apply mapping and aggregate
    programs_long["Unified_Sport"] = programs_long.apply(map_sport_names, axis=1)
    valid_programs = programs_long.dropna(subset=["Unified_Sport"])

    unified_program_events = (
        valid_programs.groupby(["Year", "Unified_Sport"], as_index=False)["Num_Events"]
        .sum()
        .rename(columns={"Unified_Sport": "Sport"})
    )

    unified_program_events.to_csv("cleaned/unified_program_events.csv", index=False)
    print(f"Saved unified_program_events.csv with {len(unified_program_events)} rows.")

    # --- Part C: Verify the intersection --- #
    merged_check = pd.merge(
        unified_medal_counts, unified_program_events, on=["Year", "Sport"], how="inner"
    )
    print(f"\nVerification: The intersection of the two cleaned files has {len(merged_check)} rows.")
    if not merged_check.empty:
        print("Intersection sample:")
        print(merged_check.head())

if __name__ == "__main__":
    clean_and_unify_data()
