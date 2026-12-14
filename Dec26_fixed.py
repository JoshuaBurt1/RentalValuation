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

# Mask for entries between $1 and $200 (inclusive)
mask = (numeric_price >= 1) & (numeric_price <= 200)

print(f"Using price column: '{price_col}'")
print(f"Total rows in dataset:       {len(df):,}")
print(f"Entries between $1 and $200: {mask.sum():,}\n")

if mask.sum() > 0:
    # Keep a copy of the original prices for the before/after printout
    old_prices = numeric_price[mask].copy()
    
    # Update the main DataFrame with cleaned numeric prices, multiplying masked rows by 100
    df[price_col] = numeric_price
    df.loc[mask, price_col] = df.loc[mask, price_col] * 100

    # Build a preview showing Old vs. New price alongside key columns
    preview = df.loc[mask, [c for c in ["Date Posted", "unittype", "numberbedrooms", "areainfeet", "url"] if c in df.columns]].copy()
    preview.insert(0, "Old_Price", old_prices)
    preview.insert(1, "New_Price", df.loc[mask, price_col])

    print(preview.to_string(index=True))

    # Save updated dataset to a new CSV
    output_file = "Dec26_total_fixed.csv"
    df.to_csv(output_file, index=False)
    print(f"\nSaved updated dataset to '{output_file}'.")
else:
    print("No entries found between $1 and $200.")