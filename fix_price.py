import pandas as pd

csv_file = "kijiji_rental_ads_canonical_scarborough_20261208_163536.csv"

df = pd.read_csv(csv_file)

# Convert cents to dollars (leaves rows already in dollars untouched)
df["Price($)"] = pd.to_numeric(df["Price($)"], errors="coerce").apply(
    lambda x: round(x / 100.00, 2) if pd.notna(x) and x >= 10000 else x
)

df.to_csv(csv_file, index=False, encoding="utf-8-sig")
print(f"Updated {len(df)} rows in '{csv_file}'.")
print(df[["Title", "Price($)"]].head())