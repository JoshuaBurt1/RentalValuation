import pandas as pd

# Load the dataset
df = pd.read_csv("Dec26_total_cleaned.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

# Auto-detect 'areainfeet' and 'url' columns (case-insensitive)
area_col = next((c for c in df.columns if c.lower() == "areainfeet"), None)
url_col = next((c for c in df.columns if c.lower() == "url"), None)

if area_col is None:
    raise KeyError(f"No 'areainfeet' column found. Available columns: {list(df.columns)}")
if url_col is None:
    raise KeyError(f"No 'url' column found. Available columns: {list(df.columns)}")

# Convert area strings (e.g., "45 sq ft", "45.5", "", NaN) to numeric values
numeric_area = pd.to_numeric(
    df[area_col].fillna("").astype(str).str.replace(r"[^\d.]", "", regex=True),
    errors="coerce"
)

# Filter for entries where areainfeet < 100 (excludes NaN/empty values)
small_area_df = df[numeric_area < 100].copy()

print(f"Total rows in dataset:         {len(df):,}")
print(f"Entries with areainfeet < 100:  {len(small_area_df):,}\n")

if len(small_area_df) > 0:
    for idx, row in small_area_df.iterrows():
        print(f"Row {idx} | Area: {row[area_col]!r} | URL: {row[url_col]}")
else:
    print("No entries found with areainfeet < 100.")