import pandas as pd

file_path = "Dec26_total_new.csv"

# Load the dataset
df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

# Auto-detect the price column (case-insensitive)
price_col = next((c for c in df.columns if "price" in c.lower()), None)
if price_col is None:
    raise KeyError(f"No price column found. Available columns: {list(df.columns)}")

# Convert price strings (e.g., "$1,200", "", NaN) to numeric values
numeric_price = pd.to_numeric(
    df[price_col].fillna("").astype(str).str.replace(r"[^\d.]", "", regex=True),
    errors="coerce"
)

# Keep only rows that have a valid price (use `numeric_price.notna() & (numeric_price > 0)` to also drop $0)
cleaned_df = df[numeric_price.notna()].copy()

# Save back to CSV (change output filename if you want to keep a backup)
cleaned_df.to_csv(file_path, index=False, encoding="utf-8-sig")

print(f"Original rows: {len(df):,}")
print(f"Removed rows:  {len(df) - len(cleaned_df):,}")
print(f"Remaining rows: {len(cleaned_df):,}")