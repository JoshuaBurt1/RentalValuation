# Filter 1 - prices under $700 -> 52 entries removed
# $1 listings
# ERRONOUS ENTRIES IN LONG-TERM RENTALS: garage, recording space, parking spaces, storage locker, weekend only rental

# Filter 2 - looking for a room -> 14 entries removed

import pandas as pd

# Load the dataset
df = pd.read_csv("Dec26_total_new.csv")

# Clean currency symbols/commas and convert to numeric
df["Price($)"] = (
    df["Price($)"]
    .astype(str)
    .str.replace(r"[\$,]", "", regex=True)
)
df["Price($)"] = pd.to_numeric(df["Price($)"], errors="coerce")

# Filter rows where Price($) is between 501 and 600 (inclusive)
price_0_500_df = df[df["Price($)"].notna() & (df["Price($)"] >= 0) & (df["Price($)"] <= 500)]

# Extract all URL values
urls_0_500 = price_0_500_df["url"].dropna()

# Display counts and list out each URL
print(f"Total entries with Price($) between 0 and 500: {len(urls_0_500):,}\n")
print("--- URLs with Price between $0 and $500 ---")
for url in urls_0_500:
    print(url)

# Save the list of URLs to a text file
with open("price_under_501_600.txt", "w") as f:
    f.write(f"Total entries with Price($) between 0 and 500: {len(urls_0_500):,}\n\n")
    for url in urls_0_500:
        f.write(f"{url}\n")

print("\nSaved URL list to urls_0_500.txt")