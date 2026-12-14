import pandas as pd

# Load the dataset
df = pd.read_csv("Dec26_total_new.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

# Auto-detect the price column (case-insensitive)
price_col = next((c for c in df.columns if "price" in c.lower()), None)
if price_col is None:
    raise KeyError(f"No price column found. Available columns: {list(df.columns)}")

# Convert price strings (e.g., "$1,200" or "$50.00") to numeric values
numeric_price = pd.to_numeric(
    df[price_col].astype(str).str.replace(r"[^\d.]", "", regex=True),
    errors="coerce"
)

# Filter for prices between $1 and $400 (inclusive)
low_price_df = df[(numeric_price >= 300) & (numeric_price <= 400)].copy()

print(f"Using price column: '{price_col}'")
print(f"Total rows in dataset:       {len(df):,}")
print(f"Entries between $1 and $400: {len(low_price_df):,}\n")

if len(low_price_df) > 0:
    # Select key columns to keep terminal output readable (plus url)
    cols_to_show = [
        c for c in [price_col, "Date Posted", "unittype", "numberbedrooms", "areainfeet", "url"]
        if c in df.columns
    ]
    print(low_price_df[cols_to_show].to_string(index=True))
else:
    print("No entries found between $1 and $400.")