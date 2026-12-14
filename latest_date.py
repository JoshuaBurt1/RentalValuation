import pandas as pd

# Load the CSV file (update extension if needed)
df = pd.read_csv("Nov26_total_new_original.csv")

# Parse 'Date Posted' into datetime objects, coercing invalid/missing values to NaT
dates = pd.to_datetime(df["Date Posted"], errors="coerce")

# Find and print the latest date
latest_date = dates.max()
print("Latest Date Posted:", latest_date)