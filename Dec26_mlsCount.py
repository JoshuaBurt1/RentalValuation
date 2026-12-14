import pandas as pd

df = pd.read_csv("Dec26_total_cleaned.csv")

# Replace blank/whitespace-only strings with NaN, then fill missing values with 'no'
df["mls_number"] = (
    df["mls_number"].replace(r"^\s*$", pd.NA, regex=True).fillna("no")
)

# Save the updated CSV
df.to_csv("Dec26_total_cleaned.csv", index=False)

# Count rows that have an actual MLS number (excluding 'no')
has_mls = df["mls_number"].astype(str).str.strip().str.lower() != "no"
print(f"Rows with an MLS number: {has_mls.sum()}")