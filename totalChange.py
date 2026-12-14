import numpy as np
import pandas as pd


def compute_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Computes summary statistics overall and broken down by unit type."""
    # Clean Price($) column to numeric
    prices = pd.to_numeric(
        df["Price($)"].astype(str).str.replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )
    df = df.assign(clean_price=prices).dropna(subset=["clean_price"])

    # Normalize unittype labels to match report categories
    # Adjust mapping keys if your raw CSV uses slightly different labels
    type_map = {
        "apartment": "Apt.",
        "apt": "Apt.",
        "house": "House",
        "condo": "Condo",
        "basement": "Basemt.",
        "basemt": "Basemt.",
        "duplex": "Dup/Tri",
        "triplex": "Dup/Tri",
        "duplex/triplex": "Dup/Tri",
        "townhouse": "Town H.",
        "town house": "Town H.",
    }
    df["category"] = (
        df["unittype"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(type_map)
        .fillna(df["unittype"])
    )

    categories = [
        "Total",
        "Apt.",
        "House",
        "Condo",
        "Basemt.",
        "Dup/Tri",
        "Town H.",
    ]
    results = {}

    for cat in categories:
        subset = (
            df["clean_price"]
            if cat == "Total"
            else df.loc[df["category"] == cat, "clean_price"]
        )

        if len(subset) == 0:
            results[cat] = [0] + [np.nan] * 7
            continue

        mean_val = subset.mean()
        median_val = subset.median()

        # Mean Absolute Deviation (MAD) around the mean
        mad_val = (subset - mean_val).abs().mean()
        # Median Absolute Deviation (MedAD) around the median (unscaled)
        medad_val = (subset - median_val).abs().median()

        results[cat] = [
            int(len(subset)),  # Valid entries
            subset.min(),  # Minimum ($)
            subset.max(),  # Maximum ($)
            mean_val,  # Mean Price ($)
            median_val,  # Median Price ($)
            subset.std(ddof=1),  # SD ($) (Sample standard deviation)
            mad_val,  # MAD ($)
            medad_val,  # MedAD ($)
        ]

    metrics = [
        "Valid entries",
        "Minimum ($)",
        "Maximum ($)",
        "Mean Price ($)",
        "Median Price ($)",
        "SD ($)",
        "MAD ($)",
        "MedAD ($)",
    ]
    return pd.DataFrame(results, index=metrics)


# --- 1. Load the two datasets (update filenames as needed) ---
df_nov = pd.read_csv("Nov26_total_cleaned.csv")
df_dec = pd.read_csv("Dec26_total_cleaned.csv")

# --- 2. Compute stats for each period ---
stats_nov = compute_stats(df_nov)
stats_dec = compute_stats(df_dec)

# --- 3. Compute Percentage Change: ((Dec - Nov) / Nov) * 100 ---
pct_change = ((stats_dec - stats_nov) / stats_nov) * 100

# --- 4. Display formatted results ---
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

print("=== Nov. 5-2026; Q4 ===")
print(stats_nov.round(2))

print("\n=== Dec. 9-2026; Q4 ===")
print(stats_dec.round(2))

print("\n=== Percentage Change (%): Nov. 5 -> Dec. 9 ===")
print(pct_change.round(2).astype(str) + "%")

# --- 5. Export comparison tables to CSV ---
with open("Q4_comparison_report.csv", "w", newline="") as f:
    f.write("Nov. 5-2026; Q4\n")
    stats_nov.round(2).to_csv(f)
    f.write("\nDec. 9-2026; Q4\n")
    stats_dec.round(2).to_csv(f)
    f.write("\nPercentage Change (%)\n")
    pct_change.round(2).to_csv(f)

print("\nSaved full comparison report to 'Q4_comparison_report.csv'")