import pandas as pd

# Load the dataset
df = pd.read_csv("Nov26_total_new_mls_calc_deduped.csv")

# 1. Normalize URLs (strip whitespace; convert blank strings to NaN)
df["url_clean"] = df["url"].astype("string").str.strip().replace("", pd.NA)

# 2. Parse 'Date Posted' into datetime (unparseable values become NaT)
df["date_parsed"] = pd.to_datetime(df["Date Posted"], errors="coerce")

# 3. Sort oldest to newest so the most recent entry is last
# na_position="first" ensures rows with valid dates beat missing/invalid dates
df_sorted = df.sort_values(by="date_parsed", ascending=True, na_position="first")

# 4. Drop duplicate URLs, keeping the most recent entry
has_url = df_sorted["url_clean"].notna()
df_deduped = pd.concat([
    df_sorted[has_url].drop_duplicates(subset=["url_clean"], keep="last"),
    df_sorted[~has_url]  # Preserve rows where URL is missing
]).sort_index()

# 5. Clean up helper columns and save
df_deduped = df_deduped.drop(columns=["url_clean", "date_parsed"])
df_deduped.to_csv("Nov26_total_new_mls_calc_deduped.csv", index=False)

print(f"Original rows: {len(df):,}")
print(f"Deduplicated rows: {len(df_deduped):,}")
print(f"Removed duplicates: {len(df) - len(df_deduped):,}")