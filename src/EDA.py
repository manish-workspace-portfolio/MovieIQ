# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")

# %%
df = pd.read_csv("../data/raw/movies.csv")

print("Dataset loaded successfully!")

# %%
df.head()

# %%
df.shape

# %%
df.columns.tolist()

# %%
df.dtypes

# %%
df.isnull().sum()

# %%
df.describe()

# %%
df.info()

# %%
print("Budget zeros:", (df["budget"] == 0).sum())

print("Revenue zeros:", (df["revenue"] == 0).sum())

# %%
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version)

# %%
# Initial Dataset Inspection

print("DATASET SHAPE")
print(df.shape)

print("\nFIRST 5 RECORDS")
display(df.head())

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nDATA TYPES")
print(df.dtypes)

# %%
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

display(df.head())

# %%
# Stage 5.2 - Data Quality Investigation

print("1. ZERO VALUES")

print("Budget zeros:", (df["budget"] == 0).sum())
print("Revenue zeros:", (df["revenue"] == 0).sum())
print("Runtime zeros:", (df["runtime"] == 0).sum())


print("\n2. NEGATIVE VALUES")

print("Negative budget:", (df["budget"] < 0).sum())
print("Negative revenue:", (df["revenue"] < 0).sum())
print("Negative runtime:", (df["runtime"] < 0).sum())
print("Negative popularity:", (df["popularity"] < 0).sum())


print("\n3. RATING VALIDATION")

print("Ratings below 0:", (df["vote_average"] < 0).sum())
print("Ratings above 10:", (df["vote_average"] > 10).sum())


print("\n4. TITLE VALIDATION")

print("Empty titles:", df["title"].isna().sum())
print("Blank titles:", df["title"].astype(str).str.strip().eq("").sum())
print("Duplicate titles:", df["title"].duplicated().sum())


print("\n5. GENRE VALIDATION")

print("Empty genres:",
      df["genres"].astype(str).str.strip().eq("").sum())


print("\n6. NUMERICAL SUMMARY")

display(df.describe())

# %%
# Genre Structure Investigation

import ast

print("FIRST 10 GENRE RECORDS")

for genre in df["genres"].head(10):
    print(genre)


print("\nUNIQUE GENRE VALUES")

print("Unique genre combinations:",
      df["genres"].nunique())


print("\nGENRE FORMAT VALIDATION")

def check_genre_format(value):
    try:
        parsed = ast.literal_eval(value)

        return (
            isinstance(parsed, list)
            and all(
                isinstance(item, dict)
                and "name" in item
                for item in parsed
            )
        )

    except (ValueError, SyntaxError, TypeError):
        return False


print(
    "Valid genre formats:",
    df["genres"].apply(check_genre_format).sum()
)

print(
    "Invalid genre formats:",
    (~df["genres"].apply(check_genre_format)).sum()
)

# %%
# Genre Standardization

import ast

# Create a separate cleaned DataFrame
df_clean = df.copy()

# Extract genre names
def extract_genres(value):
    genres_list = ast.literal_eval(value)

    return ", ".join(
        genre["name"].strip()
        for genre in genres_list
    )

# Create standardized genre column
df_clean["genres"] = df_clean["genres"].apply(extract_genres)

# Verify transformation
print("ORIGINAL GENRE")
print(df["genres"].head())

print("\nSTANDARDIZED GENRE")
print(df_clean["genres"].head())

print("\nUNIQUE GENRE VALUES")
print(df_clean["genres"].nunique())

print("\nGENRE DISTRIBUTION")
print(df_clean["genres"].value_counts())

# %%
# Investigate Missing Genres

import ast

# Count records containing empty genre lists

empty_genre_count = df["genres"].apply(
    lambda x: len(ast.literal_eval(x)) == 0
).sum()

print("Records with empty genre lists:", empty_genre_count)


# Display records with empty genres

empty_genres = df_clean[
    df_clean["genres"].str.strip() == ""
]

print("\nEMPTY GENRE RECORDS")
print("Total:", len(empty_genres))

display(empty_genres.head(10))


# Check original genre values

print("\nORIGINAL GENRE VALUES")

display(df.loc[empty_genres.index, ["title", "genres"]].head(10))

# %%
# Standardize Missing Genre Information

# Replace blank genre values with Unknown

df_clean["genres"] = df_clean["genres"].replace(
    "", "Unknown"
)

# Verify the transformation

print("GENRE CLEANING RESULTS")

print("\nUnknown genre records:",
      (df_clean["genres"] == "Unknown").sum())

print("\nRemaining blank genres:",
      df_clean["genres"].str.strip().eq("").sum())

print("\nTotal records:", len(df_clean))

print("\nUpdated genre distribution:")

print(df_clean["genres"].value_counts())

# %%
# Final Data Validation

print("FINAL DATA VALIDATION")

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print(df_clean.shape)

# 2. Missing values
print("\n2. MISSING VALUES")
print(df_clean.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATE ROWS")
print(df_clean.duplicated().sum())

# 4. Blank text values
print("\n4. BLANK TEXT VALUES")

for col in ["title", "genres"]:
    print(
        col,
        ":",
        df_clean[col].astype(str).str.strip().eq("").sum()
    )

# 5. Numerical validation
print("\n5. NUMERICAL VALIDATION")

print("Negative budget:",
      (df_clean["budget"] < 0).sum())

print("Negative revenue:",
      (df_clean["revenue"] < 0).sum())

print("Negative runtime:",
      (df_clean["runtime"] < 0).sum())

print("Invalid ratings:",
      ((df_clean["vote_average"] < 0) |
       (df_clean["vote_average"] > 10)).sum())

# 6. Unknown genres
print("\n6. UNKNOWN GENRES")
print((df_clean["genres"] == "Unknown").sum())

# 7. Original vs cleaned record count
print("\n7. RECORD COUNT COMPARISON")
print("Original records:", len(df))
print("Cleaned records:", len(df_clean))

# %%
# Export Cleaned Dataset

from pathlib import Path

# Locate MovieIQ project folder
current_path = Path.cwd()

project_root = next(
    (
        path for path in [current_path, *current_path.parents]
        if (path / "data").is_dir()
    ),
    None
)

if project_root is None:
    raise FileNotFoundError("MovieIQ project folder not found.")

# Create processed folder if necessary
processed_folder = project_root / "data" / "processed"
processed_folder.mkdir(parents=True, exist_ok=True)

# Define output file
output_path = processed_folder / "movies_cleaned.csv"

# Export cleaned dataset
df_clean.to_csv(output_path, index=False)

# Verify exported file
print("DATASET EXPORT SUCCESSFUL!")

print("\nFile location:")
print(output_path)

print("\nFile exists:", output_path.exists())

print("Exported records:", len(df_clean))

print("Exported columns:", len(df_clean.columns))

# %%
# Verify Exported Cleaned Dataset

import pandas as pd

# Read exported CSV
df_verified = pd.read_csv(output_path)

print("EXPORTED DATASET VERIFICATION")

print("\nDataset shape:", df_verified.shape)

print("\nMissing values:")
print(df_verified.isnull().sum())

print("\nDuplicate rows:")
print(df_verified.duplicated().sum())

print("\nUnknown genre records:")
print((df_verified["genres"] == "Unknown").sum())

print("\nFirst 5 records:")
display(df_verified.head())

print("\nExport verification completed!")

# %%
import pandas as pd

# Load the processed dataset
df = pd.read_csv("data/processed/movies_cleaned.csv")

# Check dataset dimensions
print("Dataset Shape:", df.shape)

# Check available columns
print("\nColumns:")
print(df.columns.tolist())

# Verify success column
if "success" in df.columns:
    print("\nSuccess column already exists.")

    print("\nSuccess distribution:")
    print(df["success"].value_counts())

    print("\nSuccess percentages:")
    print(df["success"].value_counts(normalize=True) * 100)

else:
    print("\nSuccess column does not exist yet.")

# %%
import os

# Check current working directory
print("Current Working Directory:")
print(os.getcwd())

# Check files and folders available here
print("\nAvailable files and folders:")
print(os.listdir())

# %%
from pathlib import Path

# Check the correct dataset location
file_path = Path("../data/processed/movies_cleaned.csv")

print("Dataset exists:", file_path.exists())
print("Dataset path:", file_path.resolve())

# %%
import pandas as pd

# Load processed dataset
df = pd.read_csv("../data/processed/movies_cleaned.csv")

# Dataset dimensions
print("Dataset Shape:", df.shape)

# Dataset columns
print("\nDataset Columns:")
print(df.columns.tolist())

# Display first five records
print("\nFirst Five Records:")
display(df.head())

# Check data types
print("\nColumn Data Types:")
print(df.dtypes)

# %%
# Check whether success column already exists

if "success" in df.columns:
    print("Success column already exists.")
else:
    print("Success column does not exist.")
    print("Creating success column using project definition.")

    df["success"] = (df["revenue"] > df["budget"]).astype(int)


# Count successful and unsuccessful movies

success_counts = df["success"].value_counts().sort_index()

print("\nMovie Success Distribution:")

print("Successful Movies (1):", success_counts.get(1, 0))
print("Unsuccessful Movies (0):", success_counts.get(0, 0))


# Calculate percentages

success_percentages = df["success"].value_counts(normalize=True) * 100

print("\nSuccess Percentages:")

print(success_percentages.sort_index())


# Verify total records

print("\nTotal Movies:", len(df))
print("Total Classified Movies:", df["success"].count())

# %%
# Save the updated cleaned dataset with the Success column

from pathlib import Path

# Define the cleaned data output path
output_path = Path("../data/processed/movies_cleaned.csv")

# Save the updated DataFrame
df.to_csv(output_path, index=False)

print("Updated cleaned dataset saved successfully!")
print(f"File location: {output_path}")
print(f"Dataset shape: {df.shape}")

# %%
# Read the saved CSV file again

df_saved = pd.read_csv(output_path)

# Verify saved Success column
print("Saved dataset shape:", df_saved.shape)

print("\nAvailable columns:")
print(df_saved.columns.tolist())

print("\nSuccess distribution:")
print(df_saved["success"].value_counts())

print("\nSuccess percentage:")
print(df_saved["success"].value_counts(normalize=True) * 100)

# %%
# Check missing values
print("Missing Values:")
print(df.isnull().sum())

# Check zero values in budget and revenue
print("\nZero Values:")

print("Budget zeros:", (df["budget"] == 0).sum())

print("Revenue zeros:", (df["revenue"] == 0).sum())

# Check negative values
print("\nNegative Values:")

print("Negative budgets:", (df["budget"] < 0).sum())

print("Negative revenues:", (df["revenue"] < 0).sum())

# Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# %%
# Inspect genre information

print("Total unique genre values:")
print(df["genres"].nunique())

print("\nMost common genre values:")
print(df["genres"].value_counts().head(15))

print("\nUnknown genre records:")
print((df["genres"] == "Unknown").sum())

print("\nSample genre records:")
display(df[["title", "genres"]].head(15))

# %%
import pandas as pd

# Load original dataset
raw_df = pd.read_csv("../data/raw/movies.csv")

# Check original genre information
print("Original Dataset Shape:", raw_df.shape)

print("\nOriginal Genre Samples:")
display(raw_df[["title", "genres"]].head(20))

# Check unique original genre values
print("\nOriginal Unique Genre Values:")
print(raw_df["genres"].nunique())

# Check whether genres contain multiple categories
print("\nRecords containing commas:")
print(raw_df["genres"].astype(str).str.contains(",").sum())

print("\nRecords containing pipes:")
print(raw_df["genres"].astype(str).str.contains("|", regex=False).sum())

# %%
import ast

# Function to extract the number of genres per movie
def count_genres(value):

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return len(parsed)

        return 0

    except (ValueError, SyntaxError, TypeError):
        return 0


# Count genres in original dataset
raw_df["genre_count"] = raw_df["genres"].apply(count_genres)

print("Genre Count Distribution:")
print(raw_df["genre_count"].value_counts().sort_index())

print("\nMovies with multiple genres:")
print((raw_df["genre_count"] > 1).sum())

print("\nMovies with one genre:")
print((raw_df["genre_count"] == 1).sum())

print("\nMovies with no genres:")
print((raw_df["genre_count"] == 0).sum())

print("\nTotal movies:")
print(len(raw_df))

# %%
# Verify the existing saved MovieIQ dataset

from pathlib import Path
import pandas as pd

# Locate the processed dataset
file_path = Path("../data/processed/movies_cleaned.csv")

# Check whether the file exists
print("Dataset exists:", file_path.exists())

# Read the saved dataset
df_saved = pd.read_csv(file_path)

# Verify dataset dimensions
print("Dataset shape:", df_saved.shape)

# Verify the success column
print("Success column exists:", "success" in df_saved.columns)

# Display success distribution
print("\nSuccess distribution:")
print(df_saved["success"].value_counts())

# Display success percentage
print("\nSuccess percentage:")
print(df_saved["success"].value_counts(normalize=True) * 100)

# %%
# Stage 1 - Q1: Numerical Summary Statistics

# Select numerical columns
numerical_columns = [
    "budget",
    "revenue",
    "popularity",
    "runtime",
    "vote_average"
]

# Calculate summary statistics
summary_statistics = df_saved[numerical_columns].describe().T

# Display the required statistical measures
print("MOVIEIQ - NUMERICAL SUMMARY STATISTICS")

print(
    summary_statistics[
        ["mean", "std", "min", "25%", "50%", "75%", "max"]
    ]
)

# %%
# Stage 1 Q3 - Success Distribution Visualisation

import matplotlib.pyplot as plt

# Count successful and unsuccessful movies
success_counts = df_saved["success"].value_counts().sort_index()

# Create bar chart
plt.figure(figsize=(7, 5))

plt.bar(
    ["Unsuccessful", "Successful"],
    [success_counts.get(0, 0), success_counts.get(1, 0)]
)

plt.title("MovieIQ - Movie Success Distribution")
plt.xlabel("Movie Classification")
plt.ylabel("Number of Movies")

plt.tight_layout()

# Save visual
plt.savefig("../assets/success_distribution.png", dpi=300)

plt.show()

# %%
# Stage 1 Q4 - Inspect original genre values

print("Sample genre values:")

print(raw_df["genres"].head(10).to_list())

print("\nGenre column data type:")

print(raw_df["genres"].dtype)

print("\nActual missing genre values:")

print(raw_df["genres"].isna().sum())

# %%
# Stage 1 Q4 - Inspect original genre values (Corrected code)

from pathlib import Path
import pandas as pd

# Load the original dataset
raw_path = Path("../data/raw/movies.csv")

raw_df = pd.read_csv(raw_path)

# Inspect sample genre values
print("Sample genre values:")
print(raw_df["genres"].head(10).to_list())

# Check genre column data type
print("\nGenre column data type:")
print(raw_df["genres"].dtype)

# Check genuinely missing genre values
print("\nActual missing genre values:")
print(raw_df["genres"].isna().sum())

# %%
# Stage 1 Q4 - Diagnose genre parsing (especially for 181 records counted as zero genres)

import ast

# Examine records previously counted as zero genres
zero_genre_records = raw_df[
    raw_df["genre_count"] == 0
]

print("Records counted as zero genres:")
print(len(zero_genre_records))

print("\nSample original genre values:")
print(zero_genre_records["genres"].head(10).to_list())

# Check whether the values can be parsed
def check_genre_parsing(value):
    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return "Valid list"

        return "Not a list"

    except (ValueError, SyntaxError, TypeError):
        return "Parsing error"


zero_genre_records = zero_genre_records.copy()

zero_genre_records["parsing_status"] = (
    zero_genre_records["genres"].apply(check_genre_parsing)
)

print("\nGenre parsing status:")
print(zero_genre_records["parsing_status"].value_counts())

# %%
# Stage 1 Q4 - Diagnose genre parsing (corrected code for especially for 181 records counted as zero genres)

import ast
import pandas as pd

# Reconstruct genre counts and identify parsing issues
def inspect_genres(value):

    if pd.isna(value):
        return "Missing", 0

    try:
        parsed = ast.literal_eval(value)

        if not isinstance(parsed, list):
            return "Not a list", 0

        if len(parsed) == 0:
            return "Empty list", 0

        if all(
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            for item in parsed
        ):
            return "Valid genre list", len(parsed)

        return "Unexpected structure", 0

    except (ValueError, SyntaxError, TypeError):
        return "Parsing error", 0


# Apply genre inspection to the original dataset
genre_results = raw_df["genres"].apply(inspect_genres)

raw_df["genre_status"] = genre_results.apply(lambda x: x[0])
raw_df["genre_count"] = genre_results.apply(lambda x: x[1])

# Display actual findings
print("Genre parsing status:")
print(raw_df["genre_status"].value_counts())

print("\nGenre count distribution:")
print(raw_df["genre_count"].value_counts().sort_index())

print("\nTotal movies:", len(raw_df))

# %%
# Stage 1 Q4 - Extract individual genre names

import ast

# Extract genre names from the original genre column
def extract_genre_names(value):

    parsed = ast.literal_eval(value)

    return [genre["name"] for genre in parsed]


# Create a new genre names column
raw_df["genre_names"] = raw_df["genres"].apply(
    extract_genre_names
)

# Verify extracted genres
print("Sample extracted genres:")
print(raw_df["genre_names"].head(10).to_list())

print("\nMovies with extracted genres:")
print((raw_df["genre_names"].str.len() > 0).sum())

print("\nMovies without genres:")
print((raw_df["genre_names"].str.len() == 0).sum())

# %% [markdown]
# Stage 2 – Exploratory Data Analysis (EDA)
# 
# Q1. Budget vs Revenue Analysis
# 
# Objective
# 
# To investigate the relationship between movie production budgets and movie revenue using a scatter plot.
# 
# Business Question
# 
# Do movies with higher production budgets generally generate higher revenues?

# %% [markdown]
# 

# %%
from pathlib import Path
import pandas as pd

# Locate the processed dataset
possible_paths = [
    Path("data/processed/movies_cleaned.csv"),
    Path("../data/processed/movies_cleaned.csv")
]

dataset_path = next(
    (path for path in possible_paths if path.exists()),
    None
)

if dataset_path is None:
    print("Dataset not found. Current directory:", Path.cwd())
else:
    print("Dataset found:", dataset_path)

    eda_df = pd.read_csv(dataset_path)

    print("\nDataset dimensions:")
    print(eda_df.shape)

    print("\nAvailable columns:")
    print(eda_df.columns.tolist())

    print("\nBudget and Revenue sample:")
    print(eda_df.head())

# %%
# Stage 2 - Q1: Budget and Revenue Data Quality Check & Analysis

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Check missing values
print("Missing values:")
print(eda_df[["budget", "revenue"]].isnull().sum())

# Check zero values
print("\nZero values:")
print((eda_df[["budget", "revenue"]] == 0).sum())

# Check negative values
print("\nNegative values:")
print((eda_df[["budget", "revenue"]] < 0).sum())

# Summary statistics
print("\nBudget and Revenue Summary:")
print(eda_df[["budget", "revenue"]].describe())

# %%
# Prepare valid Budget and Revenue records

financial_data = eda_df[["budget", "revenue"]].copy()

financial_data["budget"] = pd.to_numeric(
    financial_data["budget"], errors="coerce"
)

financial_data["revenue"] = pd.to_numeric(
    financial_data["revenue"], errors="coerce"
)

financial_data = financial_data.replace(
    [np.inf, -np.inf], np.nan
).dropna()

# Keep positive Budget and Revenue values
financial_data = financial_data[
    (financial_data["budget"] > 0) &
    (financial_data["revenue"] > 0)
]

print("Valid movies for analysis:", len(financial_data))

# Create scatter plot
plt.figure(figsize=(10, 6))

plt.scatter(
    financial_data["budget"],
    financial_data["revenue"],
    alpha=0.6
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Movie Budget (Log Scale)")
plt.ylabel("Movie Revenue (Log Scale)")

plt.title("Movie Budget vs Revenue")

plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save chart inside MovieIQ/assets
assets_path = Path("../assets")

if not assets_path.exists():
    assets_path = Path("assets")

assets_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    assets_path / "budget_vs_revenue_scatter.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nScatter plot saved successfully.")

# %%
# Calculate correlation between Budget and Revenue

pearson_corr = financial_data["budget"].corr(
    financial_data["revenue"],
    method="pearson"
)

spearman_corr = financial_data["budget"].corr(
    financial_data["revenue"],
    method="spearman"
)

print("Pearson Correlation:", round(pearson_corr, 4))

print("Spearman Correlation:", round(spearman_corr, 4))

# %% [markdown]
# Q2. Most Common Movie Genres
# 
# Objective
# 
# To identify and compare the frequency of different movie genres in the dataset.
# 
# Business Question
# 
# Which movie genres are most commonly represented in the dataset and which are most successful?

# %% [markdown]
# And Genre-wise Movie Success Analysis
# 
# Objective
# 
# To investigate the success rate of movies across different genres using the existing success classification.
# 
# Business Question
# 
# Which movie genres have the highest proportion of successful movies?

# %%
# Stage 2 - Q2: Most Common Movie Genres

# Calculate genre frequencies
genre_counts = (
    eda_df["genres"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
    .replace("", "Unknown")
    .value_counts()
)

print("Movie Genre Frequency:")
print(genre_counts)

print("\nTotal movies:", genre_counts.sum())

print("\nNumber of recognised genres:",
      len(genre_counts.drop("Unknown", errors="ignore")))

# %%
# Stage 2 - Q2: Genre Distribution Visualization

# Exclude Unknown from recognised genre ranking

recognised_genres = genre_counts.drop(
    "Unknown",
    errors="ignore"
)

# Create horizontal bar chart

plt.figure(figsize=(10, 6))

recognised_genres.sort_values().plot(
    kind="barh"
)

plt.xlabel("Number of Movies")
plt.ylabel("Movie Genre")

plt.title("Distribution of Movies by Genre")

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

# Save chart in MovieIQ assets folder

plt.savefig(
    assets_path / "genre_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Genre distribution chart saved successfully.")

# %%
# Stage 2 - Q2: Genre-wise Success Analysis

# Group movies by genre and calculate success metrics

genre_success = (
    eda_df[eda_df["genres"].notna()]
    .groupby("genres")
    .agg(
        total_movies=("success", "count"),
        successful_movies=("success", "sum"),
        success_rate=("success", "mean")
    )
)

# Convert success rate into percentage

genre_success["success_rate"] *= 100

# Sort genres by success rate

genre_success = genre_success.sort_values(
    by="success_rate",
    ascending=False
)

print("Genre-wise Movie Success Analysis:")
print(genre_success.round(2))

# %%
# Stage 2 - Q2: Genre-wise Success Rate Visualization

# Exclude Unknown genre from the chart

recognised_genre_success = genre_success.drop(
    "Unknown",
    errors="ignore"
)

# Sort by success rate

recognised_genre_success = (
    recognised_genre_success.sort_values(
        by="success_rate",
        ascending=True
    )
)

# Create horizontal bar chart

plt.figure(figsize=(10, 6))

plt.barh(
    recognised_genre_success.index,
    recognised_genre_success["success_rate"]
)

plt.xlabel("Success Rate (%)")
plt.ylabel("Movie Genre")

plt.title("Movie Success Rate by Genre")

plt.xlim(0, 100)

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

# Save chart

plt.savefig(
    assets_path / "genre_success_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Genre-wise success rate chart saved successfully.")

# %% [markdown]
# Q3. Relationship Between Popularity, Runtime and Vote Average with Movie Success
# 
# Objective
# 
# To examine how popularity, runtime and vote_average relate to movie success.
# 
# Business Question
# 
# Which of these three features looks most associated with a successful movie?

# %% [markdown]
# 

# %%
# Stage 2 - Q3: Feature Relationship with Movie Success

# Select the required columns

q4_features = [
    "popularity",
    "runtime",
    "vote_average",
    "success"
]

q4_df = eda_df[q4_features].copy()

# Check data types and missing values

print("Data Types:")
print(q4_df.dtypes)

print("\nMissing Values:")
print(q4_df.isnull().sum())

print("\nSuccess Classification:")
print(q4_df["success"].value_counts().sort_index())

# %%
# Stage 2 - Q3: Compare Features by Success Classification

success_comparison = (
    q4_df.groupby("success")[
        ["popularity", "runtime", "vote_average"]
    ]
    .agg(["count", "mean", "median", "std"])
)

print("Feature Comparison by Movie Success:")
print(success_comparison.round(2))

# %%
# Stage 2 - Q3: Correlation Analysis

# Pearson correlation
pearson_results = (
    q4_df.corr(method="pearson")["success"]
    .drop("success")
)

# Spearman correlation
spearman_results = (
    q4_df.corr(method="spearman")["success"]
    .drop("success")
)

# Combine results
correlation_comparison = pd.DataFrame({
    "Pearson Correlation": pearson_results,
    "Spearman Correlation": spearman_results
})

print("Feature Association with Movie Success:")
print(correlation_comparison.round(4))

print("\nStrongest Pearson Association:")

print(
    correlation_comparison["Pearson Correlation"]
    .abs()
    .idxmax()
)

print("\nStrongest Spearman Association:")

print(
    correlation_comparison["Spearman Correlation"]
    .abs()
    .idxmax()
)

# %%
# Stage 2 - Q3: Feature Comparison Visualizations

features = ["popularity", "runtime", "vote_average"]

feature_titles = {
    "popularity": "Popularity vs Movie Success",
    "runtime": "Runtime vs Movie Success",
    "vote_average": "Vote Average vs Movie Success"
}

for feature in features:

    plt.figure(figsize=(8, 5))

    q4_df.boxplot(
        column=feature,
        by="success"
    )

    plt.title(feature_titles[feature])
    plt.suptitle("")

    plt.xlabel("Movie Success (0 = Unsuccessful, 1 = Successful)")
    plt.ylabel(feature.replace("_", " ").title())

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        assets_path / f"{feature}_vs_success.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"{feature} chart saved successfully.")

# %%
# Stage 2 - Q4: Correlation Analysis

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Select numerical features
numeric_df = eda_df.select_dtypes(include="number")

# Calculate correlation matrix
correlation_matrix = numeric_df.corr()

# Display correlation values
print("Correlation Matrix:")
display(correlation_matrix.round(3))

# Create assets folder if it does not exist
assets_path = Path("assets")
assets_path.mkdir(exist_ok=True)

# Create correlation heatmap
plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0,
    square=True
)

plt.title(
    "MovieIQ - Correlation Heatmap of Numerical Features",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

# Save visualization
plt.savefig(
    assets_path / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCorrelation heatmap saved successfully.")

# %%
# Stage 2 - Q4: Correlation Analysis

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load the processed dataset directly
dataset_path = Path("../data/processed/movies_cleaned.csv")

eda_df = pd.read_csv(dataset_path)

print("Dataset loaded successfully.")
print("Dataset dimensions:", eda_df.shape)

# Select numerical features
numeric_df = eda_df.select_dtypes(include="number")

# Calculate correlation matrix
correlation_matrix = numeric_df.corr()

print("\nCorrelation Matrix:")
display(correlation_matrix.round(3))

# Create assets folder
assets_path = Path("../assets")
assets_path.mkdir(exist_ok=True)

# Generate heatmap
plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0,
    square=True
)

plt.title(
    "MovieIQ - Correlation Heatmap of Numerical Features",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

# Save heatmap
plt.savefig(
    assets_path / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCorrelation heatmap saved successfully.")

# %% [markdown]
# # Stage 3 - Statistical Testing
# 
# ## Q1 - Independent Samples T-Test

# %% [markdown]
# 

# %%
# Stage 3 - Q1: Independent Samples T-Test

import pandas as pd
from pathlib import Path
from scipy.stats import ttest_ind

# Load processed dataset
dataset_path = Path("../data/processed/movies_cleaned.csv")
eda_df = pd.read_csv(dataset_path)

# Separate popularity values by movie success
successful_movies = eda_df.loc[
    eda_df["success"] == 1, "popularity"
].dropna()

unsuccessful_movies = eda_df.loc[
    eda_df["success"] == 0, "popularity"
].dropna()

# Display group statistics
print("Successful Movies:")
print("Count:", len(successful_movies))
print("Mean Popularity:", successful_movies.mean())

print("\nUnsuccessful Movies:")
print("Count:", len(unsuccessful_movies))
print("Mean Popularity:", unsuccessful_movies.mean())

# Perform Welch's Independent Samples T-Test
t_statistic, p_value = ttest_ind(
    successful_movies,
    unsuccessful_movies,
    equal_var=False
)

# Display test results
print("\nIndependent Samples T-Test Results")
print("----------------------------------")
print("T-statistic:", round(t_statistic, 4))
print("P-value:", p_value)

# Interpret statistical significance
alpha = 0.05

if p_value < alpha:
    print("\nConclusion: Reject the null hypothesis.")
    print("There is a statistically significant difference in")
    print("mean popularity between successful and unsuccessful movies.")
else:
    print("\nConclusion: Fail to reject the null hypothesis.")
    print("There is insufficient evidence of a statistically")
    print("significant difference in mean popularity.")

# %%
print("Genre examples:")
display(eda_df["genres"].head(15))

print("\nUnique genre values:")
print(eda_df["genres"].nunique())

print("\nSample genre entries:")
print(eda_df["genres"].dropna().sample(10, random_state=42).tolist())

# %% [markdown]
# # Stage 3 - Q2 - Chi-Square Test of Independence

# %% [markdown]
# 

# %%
# Stage 3 - Q2: Chi-Square Test of Independence

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency

# Load processed dataset
dataset_path = Path("../data/processed/movies_cleaned.csv")
chi_df = pd.read_csv(dataset_path)

# Remove rows with missing genre or success
chi_df = chi_df.dropna(subset=["genres", "success"]).copy()

# Create contingency table
contingency_table = pd.crosstab(
    chi_df["genres"],
    chi_df["success"]
)

print("Genre vs Movie Success Contingency Table:")
display(contingency_table)

# Perform Chi-Square Test
chi2_stat, p_value, degrees_freedom, expected = chi2_contingency(
    contingency_table
)

# Display statistical results
print("\nChi-Square Test Results")
print("-----------------------")
print("Chi-Square Statistic:", round(chi2_stat, 4))
print("P-value:", round(p_value, 6))
print("Degrees of Freedom:", degrees_freedom)

# Check expected frequency assumptions
expected_df = pd.DataFrame(
    expected,
    index=contingency_table.index,
    columns=contingency_table.columns
)

print("\nExpected Frequencies:")
display(expected_df.round(2))

print(
    "Minimum Expected Frequency:",
    round(expected.min(), 2)
)

print(
    "Expected Frequencies Below 5:",
    (expected < 5).sum()
)

# Calculate Cramer's V for association strength
n = contingency_table.to_numpy().sum()
minimum_dimension = min(contingency_table.shape) - 1

cramers_v = np.sqrt(
    chi2_stat / (n * minimum_dimension)
)

print("\nCramer's V:", round(cramers_v, 4))

# Interpret statistical significance
alpha = 0.05

if p_value < alpha:
    print("\nConclusion: Reject the null hypothesis.")
    print(
        "There is a statistically significant association "
        "between movie genre and movie success."
    )
else:
    print("\nConclusion: Fail to reject the null hypothesis.")
    print(
        "There is insufficient statistical evidence of an "
        "association between movie genre and movie success."
    )

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 1: FRESH DATASET VERIFICATION
# ==========================================

import pandas as pd
from pathlib import Path

# Define processed dataset path
processed_path = Path("../data/processed/movies_cleaned.csv")

# Verify dataset availability
print("Checking processed dataset...")

if processed_path.exists():

    print("SUCCESS: Cleaned dataset found.")

    # Load processed dataset
    df_ml = pd.read_csv(processed_path)

    # Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print("Rows:", df_ml.shape[0])
    print("Columns:", df_ml.shape[1])

    # Column names
    print("\n2. COLUMN NAMES")
    print(df_ml.columns.tolist())

    # Data types
    print("\n3. DATA TYPES")
    print(df_ml.dtypes)

    # Missing values
    print("\n4. MISSING VALUES")
    print(df_ml.isnull().sum())

    # Duplicate records
    print("\n5. DUPLICATE RECORDS")
    print(df_ml.duplicated().sum())

    # Target column verification
    print("\n6. SUCCESS COLUMN VERIFICATION")

    if "success" in df_ml.columns:

        print("Success column exists.")

        print("\nSuccess distribution:")
        print(df_ml["success"].value_counts(dropna=False))

        print("\nSuccess percentages:")
        print(
            df_ml["success"]
            .value_counts(normalize=True, dropna=False) * 100
        )

    else:
        print("WARNING: Success column not found.")

else:

    print("ERROR: Processed dataset not found.")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 2: MODELLING INPUT VERIFICATION
# ==========================================

print("STAGE 4 - MODELLING INPUT VERIFICATION")

# 1. Complete missing value analysis

print("\n1. MISSING VALUE ANALYSIS")

missing_report = pd.DataFrame({
    "Missing Count": df_ml.isnull().sum(),
    "Missing Percentage": (
        df_ml.isnull().sum() / len(df_ml) * 100
    ).round(2)
})

print(missing_report.to_string())


# 2. Verify success definition

print("\n2. SUCCESS DEFINITION VERIFICATION")

expected_success = (
    df_ml["revenue"] > df_ml["budget"]
).astype(int)

print(
    "Records matching original success formula:",
    (df_ml["success"] == expected_success).sum()
)

print(
    "Records not matching original success formula:",
    (df_ml["success"] != expected_success).sum()
)


# 3. Inspect genre values

print("\n3. GENRE INSPECTION")

print("Unique genre examples:")

print(df_ml["genres"].dropna().unique()[:15])


# 4. Inspect numerical feature statistics

print("\n4. NUMERICAL FEATURE SUMMARY")

print(
    df_ml[
        ["budget", "runtime"]
    ].describe()
)


# 5. Verify target classes

print("\n5. TARGET CLASS VERIFICATION")

print(df_ml["success"].value_counts())

print("\nSTAGE 4 INPUT VERIFICATION COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 3: FEATURE ENGINEERING
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split

print("STAGE 4 - FEATURE ENGINEERING")

# 1. Select approved modelling columns

model_data = df_ml[
    ["budget", "runtime", "genres", "success"]
].copy()

print("\n1. Selected modelling columns:")
print(model_data.columns.tolist())


# 2. Verify missing values

print("\n2. Missing values:")
print(model_data.isnull().sum())


# 3. Encode movie genres

model_data = pd.get_dummies(
    model_data,
    columns=["genres"],
    prefix="genre",
    dtype=int
)

print("\n3. Encoded genre columns:")
print(
    [col for col in model_data.columns
     if col.startswith("genre_")]
)


# 4. Separate independent and dependent variables

X = model_data.drop(columns=["success"])

y = model_data["success"]


# 5. Verify feature and target dimensions

print("\n4. FEATURE MATRIX (X)")
print("Shape:", X.shape)

print("\n5. TARGET VARIABLE (y)")
print("Shape:", y.shape)


# 6. Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 7. Verify training and testing datasets

print("\n6. TRAINING DATA")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\n7. TESTING DATA")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# 8. Verify class distribution

print("\n8. TRAINING CLASS DISTRIBUTION")
print(y_train.value_counts())

print("\n9. TESTING CLASS DISTRIBUTION")
print(y_test.value_counts())


print("\nSTAGE 4 - FEATURE ENGINEERING COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 4: RANDOM FOREST MODEL TRAINING
# ==========================================

from sklearn.ensemble import RandomForestClassifier

print("STAGE 4 - RANDOM FOREST MODEL TRAINING")

# 1. Initialise Random Forest Classifier

rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\n1. Random Forest model initialised.")

# 2. Train the model

print("\n2. Training model...")

rf_model.fit(X_train, y_train)

print("Model training completed successfully.")

# 3. Generate predictions

print("\n3. Generating predictions...")

y_pred = rf_model.predict(X_test)

print("Predictions generated successfully.")

# 4. Display model information

print("\n4. MODEL INFORMATION")

print("Algorithm: Random Forest Classifier")
print("Number of Trees:", rf_model.n_estimators)
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Number of Features:", X_train.shape[1])
print("Class Weight:", rf_model.class_weight)

print("\nSTAGE 4 - RANDOM FOREST TRAINING COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 5: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("STAGE 4 - MODEL EVALUATION")

# 1. Accuracy
accuracy = accuracy_score(y_test, y_pred)

# 2. Precision
precision = precision_score(y_test, y_pred)

# 3. Recall
recall = recall_score(y_test, y_pred)

# 4. F1 Score
f1 = f1_score(y_test, y_pred)

# 5. ROC-AUC
y_probability = rf_model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_probability)

print("\n1. PERFORMANCE METRICS")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# 6. Confusion Matrix

print("\n2. CONFUSION MATRIX")

cm = confusion_matrix(y_test, y_pred)

print(cm)

# 7. Classification Report

print("\n3. CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Unsuccessful",
            "Successful"
        ]
    )
)

print("\nSTAGE 4 - MODEL EVALUATION COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 6: BASELINE MODEL COMPARISON
# ==========================================

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

print("STAGE 4 - BASELINE MODEL COMPARISON")

# 1. Create majority-class baseline

baseline_model = DummyClassifier(
    strategy="most_frequent"
)

# 2. Train baseline model

baseline_model.fit(X_train, y_train)

# 3. Generate baseline predictions

baseline_pred = baseline_model.predict(X_test)

# 4. Calculate performance

baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y_test,
    baseline_pred
)

rf_balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

# 5. Display comparison

print("\nMODEL PERFORMANCE COMPARISON")

print("\nRandom Forest:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced Accuracy: {rf_balanced_accuracy:.4f}")

print("\nMajority Class Baseline:")
print(f"Accuracy: {baseline_accuracy:.4f}")
print(f"Balanced Accuracy: {baseline_balanced_accuracy:.4f}")

print("\nSTAGE 4 - BASELINE COMPARISON COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 7: FEATURE IMPORTANCE ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

print("STAGE 4 - FEATURE IMPORTANCE ANALYSIS")

# 1. Extract feature importance

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
})

# 2. Sort features

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n1. FEATURE IMPORTANCE RANKING")

print(feature_importance.to_string(index=False))


# 3. Visualise feature importance

plt.figure(figsize=(11, 7))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.title(
    "MovieIQ - Random Forest Feature Importance"
)

plt.gca().invert_yaxis()

plt.tight_layout()

# 4. Save chart

plt.savefig(
    "../assets/random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFeature importance chart saved successfully.")

print("\nSTAGE 4 - FEATURE IMPORTANCE COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 8: FEATURE RELATIONSHIP INVESTIGATION
# ==========================================

import pandas as pd

print("STAGE 4 - FEATURE RELATIONSHIP INVESTIGATION")

# 1. Budget relationship with success

print("\n1. SUCCESS RATE BY BUDGET GROUP")

df_ml["budget_group"] = pd.qcut(
    df_ml["budget"],
    q=4,
    duplicates="drop"
)

budget_analysis = df_ml.groupby(
    "budget_group",
    observed=True
)["success"].agg(
    ["count", "mean"]
)

budget_analysis["success_percentage"] = (
    budget_analysis["mean"] * 100
).round(2)

print(budget_analysis)


# 2. Runtime relationship with success

print("\n2. SUCCESS RATE BY RUNTIME GROUP")

df_ml["runtime_group"] = pd.cut(
    df_ml["runtime"],
    bins=[0, 100, 120, 140, 160, float("inf")]
)

runtime_analysis = df_ml.groupby(
    "runtime_group",
    observed=True
)["success"].agg(
    ["count", "mean"]
)

runtime_analysis["success_percentage"] = (
    runtime_analysis["mean"] * 100
).round(2)

print(runtime_analysis)


# 3. Genre relationship with success

print("\n3. SUCCESS RATE BY GENRE")

genre_analysis = df_ml.groupby(
    "genres"
)["success"].agg(
    ["count", "mean"]
)

genre_analysis["success_percentage"] = (
    genre_analysis["mean"] * 100
).round(2)

print(
    genre_analysis.sort_values(
        by="success_percentage",
        ascending=False
    )
)


print("\nSTAGE 4 - FEATURE RELATIONSHIP INVESTIGATION COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 9: RANDOM FOREST HYPERPARAMETER TUNING
# ==========================================

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier

print("STAGE 4 - HYPERPARAMETER OPTIMISATION")

# 1. Define parameter combinations

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt"],
    "class_weight": ["balanced"]
}

# 2. Configure cross-validation

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 3. Initialise GridSearchCV

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ),

    param_grid=param_grid,

    scoring="balanced_accuracy",

    cv=cv_strategy,

    n_jobs=-1,

    verbose=1
)

# 4. Train and optimise

print("\nSearching for the best model configuration...")

grid_search.fit(X_train, y_train)

# 5. Display best parameters

print("\n1. BEST PARAMETERS")

print(grid_search.best_params_)

# 6. Display best cross-validation score

print("\n2. BEST CROSS-VALIDATION SCORE")

print(
    round(grid_search.best_score_, 4)
)

# 7. Save best estimator in memory

best_rf_model = grid_search.best_estimator_

print("\n3. BEST MODEL SELECTED")

print(best_rf_model)

print("\nSTAGE 4 - HYPERPARAMETER OPTIMISATION COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 10: OPTIMISED MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("STAGE 4 - OPTIMISED MODEL EVALUATION")

# 1. Generate optimised model predictions

best_y_pred = best_rf_model.predict(X_test)

best_y_probability = best_rf_model.predict_proba(X_test)[:, 1]


# 2. Calculate performance metrics

best_accuracy = accuracy_score(y_test, best_y_pred)

best_balanced_accuracy = balanced_accuracy_score(
    y_test, best_y_pred
)

best_precision = precision_score(y_test, best_y_pred)

best_recall = recall_score(y_test, best_y_pred)

best_f1 = f1_score(y_test, best_y_pred)

best_roc_auc = roc_auc_score(
    y_test, best_y_probability
)


# 3. Display performance

print("\n1. OPTIMISED MODEL PERFORMANCE")

print(f"Accuracy:           {best_accuracy:.4f}")
print(f"Balanced Accuracy:  {best_balanced_accuracy:.4f}")
print(f"Precision:          {best_precision:.4f}")
print(f"Recall:             {best_recall:.4f}")
print(f"F1 Score:           {best_f1:.4f}")
print(f"ROC-AUC:            {best_roc_auc:.4f}")


# 4. Confusion matrix

print("\n2. OPTIMISED MODEL CONFUSION MATRIX")

best_cm = confusion_matrix(y_test, best_y_pred)

print(best_cm)


# 5. Classification report

print("\n3. OPTIMISED MODEL CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        best_y_pred,
        target_names=["Unsuccessful", "Successful"]
    )
)


# 6. Compare original and optimised models

print("\n4. ORIGINAL VS OPTIMISED MODEL")

comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Original Model": [
        accuracy,
        rf_balanced_accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ],

    "Optimised Model": [
        best_accuracy,
        best_balanced_accuracy,
        best_precision,
        best_recall,
        best_f1,
        best_roc_auc
    ]
})

print(comparison.to_string(index=False))

print("\nSTAGE 4 - OPTIMISED MODEL EVALUATION COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# STEP 11: SAVE EXPERIMENTAL MODEL
# ==========================================

import joblib
import json
from pathlib import Path

print("STAGE 4 - SAVING EXPERIMENTAL MODEL")

# 1. Define model directory

model_dir = Path("../models")

model_dir.mkdir(
    parents=True,
    exist_ok=True
)

# 2. Save original Random Forest

model_path = model_dir / "movieiq_random_forest_baseline.joblib"

joblib.dump(
    rf_model,
    model_path
)

print("\n1. Original Random Forest saved.")
print("Location:", model_path)

# 3. Save model metadata

model_metadata = {

    "project": "MovieIQ",

    "model": "Random Forest Classifier",

    "model_status": "Experimental baseline",

    "n_estimators": 300,

    "random_state": 42,

    "training_records": 1600,

    "testing_records": 400,

    "number_of_features": 12,

    "features": X_train.columns.tolist(),

    "target": "success",

    "accuracy": float(accuracy),

    "balanced_accuracy": float(rf_balanced_accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "roc_auc": float(roc_auc)

}

metadata_path = model_dir / "model_metadata.json"

with open(metadata_path, "w") as file:

    json.dump(
        model_metadata,
        file,
        indent=4
    )

print("\n2. Model metadata saved.")

print("Location:", metadata_path)

print("\n3. MODEL FILE VERIFICATION")

print("Model exists:", model_path.exists())

print("Metadata exists:", metadata_path.exists())

print("\nSTAGE 4 - MODEL SAVING COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# ACTIVITY A1: CONFUSION MATRIX VISUAL
# ==========================================

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from pathlib import Path

print("GENERATING RANDOM FOREST CONFUSION MATRIX")

# Create assets directory
assets_dir = Path("../assets")
assets_dir.mkdir(parents=True, exist_ok=True)

# Generate confusion matrix visual
fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Unsuccessful", "Successful"],
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title(
    "MovieIQ - Random Forest Confusion Matrix"
)

plt.tight_layout()

# Save chart
confusion_path = (
    assets_dir / "random_forest_confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved successfully.")
print("Location:", confusion_path)

print("\nACTIVITY A1 COMPLETED")

# %%
# ==========================================
# MOVIEIQ - STAGE 4
# ACTIVITY A2: MODEL PERFORMANCE COMPARISON
# ==========================================

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

print("GENERATING MODEL PERFORMANCE COMPARISON")

# Model names
models = [
    "Majority Baseline",
    "Original Random Forest",
    "Optimised Random Forest"
]

# Actual results from model evaluation
accuracy_values = [
    0.8075,
    0.6925,
    0.5975
]

balanced_accuracy_values = [
    0.5000,
    0.517812,
    0.513389
]

# Create chart
x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width/2,
    accuracy_values,
    width,
    label="Accuracy"
)

ax.bar(
    x + width/2,
    balanced_accuracy_values,
    width,
    label="Balanced Accuracy"
)

# Formatting
ax.set_title(
    "MovieIQ - Model Performance Comparison",
    fontsize=14
)

ax.set_ylabel("Performance Score")

ax.set_xlabel("Models")

ax.set_xticks(x)

ax.set_xticklabels(
    models,
    rotation=10,
    ha="right"
)

ax.set_ylim(0, 1)

ax.legend()

plt.tight_layout()

# Save visual
assets_dir = Path("../assets")

assets_dir.mkdir(
    parents=True,
    exist_ok=True
)

comparison_path = (
    assets_dir / "model_performance_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nModel comparison chart saved successfully.")

print("Location:", comparison_path)

print("\nACTIVITY A2 COMPLETED")

# %%
import sys

print("Python executable:")
print(sys.executable)

print("\nPython version:")
print(sys.version)


