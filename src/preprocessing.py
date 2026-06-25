"""
preprocessing.py
----------------
Functions for loading, filtering, and cleaning the CFPB complaint dataset.

Used by:
  - notebooks/eda_preprocessing.ipynb (Task 1)
  - src/embed_and_index.py           (Task 2)
"""

import os
import re
import logging
import pandas as pd
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

# Canonical column names in the CFPB CSV
COLUMNS_OF_INTEREST = [
    "Complaint ID",
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Consumer complaint narrative",
    "Company",
    "State",
    "Date received",
]

# Product categories to retain (mapped to canonical names)
PRODUCT_MAP = {
    # Credit card variants
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    # Personal loan / consumer loan variants
    "Consumer Loan": "Personal Loan",
    "Personal loan": "Personal Loan",
    "Payday loan, title loan, or personal loan": "Personal Loan",
    "Student loan": "Personal Loan",  # broadened if needed
    # Savings account variants
    "Bank account or service": "Savings Account",
    "Checking or savings account": "Savings Account",
    "Savings account": "Savings Account",
    # Money transfer variants
    "Money transfers": "Money Transfer",
    "Money transfer, virtual currency, or money service": "Money Transfer",
    "Prepaid card": "Money Transfer",
    "Virtual currency": "Money Transfer",
}

TARGET_CATEGORIES = [
    "Credit Card",
    "Personal Loan",
    "Savings Account",
    "Money Transfer",
]

# Boilerplate phrases commonly found in CFPB narratives
BOILERPLATE_PATTERNS = [
    r"i am writing to file a complaint[^\n]*",
    r"i am writing to submit a complaint[^\n]*",
    r"dear cfpb[^\n]*",
    r"dear sir or madam[^\n]*",
    r"to whom it may concern[^\n]*",
    r"i am filing this complaint[^\n]*",
    r"this is a complaint against[^\n]*",
    r"i would like to file a complaint[^\n]*",
    r"please help me resolve[^\n]*",
    r"thank you for your assistance[^\n]*",
    r"sincerely[^\n]*",
    r"xxxx",  # CFPB redaction placeholder
    r"\bxx+\b",  # multiple x's (redacted data)
]

# Special character cleaner (keep alphanumeric, spaces, basic punctuation)
_RE_SPECIAL = re.compile(r"[^a-z0-9\s.,;:!?'\"-]")
_RE_MULTI_SPACE = re.compile(r"\s+")
_RE_BOILERPLATE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


# ─── Loading ──────────────────────────────────────────────────────────────────

def load_raw_complaints(csv_path: str, nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Load the raw CFPB complaints CSV.

    Parameters
    ----------
    csv_path : str
        Path to complaints.csv
    nrows : int, optional
        Limit rows for quick testing

    Returns
    -------
    pd.DataFrame
    """
    logger.info(f"Loading complaints from: {csv_path}")
    df = pd.read_csv(
        csv_path,
        dtype=str,
        nrows=nrows,
        on_bad_lines="skip",
        encoding="utf-8",
        low_memory=False,
    )
    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")
    return df


# ─── Filtering ────────────────────────────────────────────────────────────────

def add_product_category(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw product names to our 4 canonical categories."""
    df = df.copy()
    df["product_category"] = df["Product"].map(PRODUCT_MAP)
    return df


def filter_products(df: pd.DataFrame) -> pd.DataFrame:
    """Retain only rows belonging to the 4 target product categories."""
    df = add_product_category(df)
    mask = df["product_category"].isin(TARGET_CATEGORIES)
    filtered = df[mask].copy()
    logger.info(
        f"After product filter: {len(filtered):,} rows "
        f"({mask.sum() / len(df) * 100:.1f}% of original)"
    )
    return filtered


def filter_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with empty/null consumer complaint narratives."""
    col = "Consumer complaint narrative"
    mask = (
        df[col].notna()
        & (df[col].str.strip() != "")
        & (df[col].str.strip().str.lower() != "nan")
    )
    filtered = df[mask].copy()
    logger.info(
        f"After narrative filter: {len(filtered):,} rows "
        f"(removed {(~mask).sum():,} empty narratives)"
    )
    return filtered


# ─── Cleaning ─────────────────────────────────────────────────────────────────

def clean_narrative(text: str) -> str:
    """
    Clean a single complaint narrative:
      1. Lowercase
      2. Remove boilerplate phrases
      3. Remove non-ASCII / special characters
      4. Collapse whitespace
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove boilerplate
    text = _RE_BOILERPLATE.sub(" ", text)

    # 3. Remove special characters
    text = _RE_SPECIAL.sub(" ", text)

    # 4. Collapse whitespace
    text = _RE_MULTI_SPACE.sub(" ", text).strip()

    return text


def clean_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """Apply clean_narrative to the Consumer complaint narrative column."""
    df = df.copy()
    df["cleaned_narrative"] = df["Consumer complaint narrative"].apply(clean_narrative)

    # Drop rows where cleaning results in empty text
    mask = df["cleaned_narrative"].str.strip() != ""
    df = df[mask].copy()
    logger.info(f"After narrative cleaning: {len(df):,} rows remain.")
    return df


# ─── Full Pipeline ─────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(
    csv_path: str,
    output_path: str,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      1. Load raw data
      2. Filter by product
      3. Filter out empty narratives
      4. Clean narratives
      5. Save to output_path

    Returns the processed DataFrame.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load
    df = load_raw_complaints(csv_path, nrows=nrows)

    # Standardise column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # Filter
    df = filter_products(df)
    df = filter_narratives(df)

    # Clean
    df = clean_narratives(df)

    # Select & rename output columns
    rename_map = {
        "Complaint ID": "complaint_id",
        "Product": "product",
        "Sub-product": "sub_product",
        "Issue": "issue",
        "Sub-issue": "sub_issue",
        "Company": "company",
        "State": "state",
        "Date received": "date_received",
        "Consumer complaint narrative": "original_narrative",
    }
    keep = [c for c in rename_map.keys() if c in df.columns] + [
        "product_category",
        "cleaned_narrative",
    ]
    df = df[keep].rename(columns=rename_map)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"✓ Saved {len(df):,} cleaned complaints to: {output_path}")

    return df


# ─── Word Count Utility ────────────────────────────────────────────────────────

def compute_word_counts(df: pd.DataFrame, col: str = "original_narrative") -> pd.Series:
    """Return a Series of word counts for a text column."""
    return df[col].dropna().apply(lambda x: len(str(x).split()))
