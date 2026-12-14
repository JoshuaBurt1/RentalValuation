import pandas as pd

# Load the main dataset
df = pd.read_csv("Dec26_total_new.csv")

# Load the headerless URL list
delete_df = pd.read_csv("Dec26_delete.csv", header=None, names=["url"])

# Normalize URLs (strip whitespace) to prevent missed matches
urls_to_delete = set(delete_df["url"].dropna().str.strip())

# Filter out matching URLs
before_count = len(df)
df_cleaned = df[~df["url"].str.strip().isin(urls_to_delete)].copy()
after_count = len(df_cleaned)

# Save to a new CSV
df_cleaned.to_csv("Dec26_total_cleaned.csv", index=False)

print(f"Original rows:  {before_count:,}")
print(f"Deleted rows:   {before_count - after_count:,}")
print(f"Remaining rows: {after_count:,}")