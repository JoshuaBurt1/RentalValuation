import pandas as pd

# Load the dataset
df = pd.read_csv("Dec26_total_cleaned.csv")

# Clean string values and exclude NaN, blank strings, and "no"
mls_clean = df["mls_number"].fillna("").astype(str).str.strip().str.lower()
has_mls = (mls_clean != "") & (mls_clean != "no")

# Print only the total count
print(f"Total entries WITH an MLS number: {has_mls.sum():,}")