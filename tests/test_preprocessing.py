"""
test_preprocessing.py
---------------------
Unit tests for src/preprocessing.py
"""

import sys
import os
import pytest
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import (
    add_product_category,
    filter_products,
    filter_narratives,
    clean_narrative,
    clean_narratives,
    compute_word_counts,
    TARGET_CATEGORIES,
    PRODUCT_MAP,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Small sample DataFrame mimicking CFPB structure."""
    return pd.DataFrame({
        "Complaint ID": ["1001", "1002", "1003", "1004", "1005"],
        "Product": [
            "Credit card or prepaid card",   # → Credit Card
            "Checking or savings account",   # → Savings Account
            "Mortgage",                       # → Not in target (filtered)
            "Payday loan, title loan, or personal loan",  # → Personal Loan
            "Money transfers",               # → Money Transfer
        ],
        "Consumer complaint narrative": [
            "I was charged an unexpected fee on my credit card.",
            "My savings account was closed without notice. XXXX",
            "The bank denied my mortgage application.",
            "",                              # Empty — should be filtered
            "I am writing to file a complaint about my money transfer. It was delayed.",
        ],
        "Company": ["Bank A", "Bank B", "Bank C", "Bank D", "Bank E"],
        "State": ["CA", "TX", "NY", "FL", "WA"],
        "Issue": ["Fees", "Account closure", "Denial", "Delay", "Transfer delay"],
        "Sub-issue": ["", "", "", "", ""],
        "Sub-product": ["", "", "", "", ""],
        "Date received": ["2023-01-01"] * 5,
    })


# ─── Tests: Product Mapping ────────────────────────────────────────────────────

class TestProductMapping:

    def test_credit_card_mapped(self, sample_df):
        df = add_product_category(sample_df)
        assert df.loc[df["Product"] == "Credit card or prepaid card", "product_category"].iloc[0] == "Credit Card"

    def test_savings_account_mapped(self, sample_df):
        df = add_product_category(sample_df)
        assert df.loc[df["Product"] == "Checking or savings account", "product_category"].iloc[0] == "Savings Account"

    def test_personal_loan_mapped(self, sample_df):
        df = add_product_category(sample_df)
        assert df.loc[df["Product"] == "Payday loan, title loan, or personal loan", "product_category"].iloc[0] == "Personal Loan"

    def test_money_transfer_mapped(self, sample_df):
        df = add_product_category(sample_df)
        assert df.loc[df["Product"] == "Money transfers", "product_category"].iloc[0] == "Money Transfer"

    def test_unmapped_product_is_nan(self, sample_df):
        df = add_product_category(sample_df)
        assert pd.isna(df.loc[df["Product"] == "Mortgage", "product_category"].iloc[0])


# ─── Tests: Product Filtering ─────────────────────────────────────────────────

class TestProductFilter:

    def test_mortgage_excluded(self, sample_df):
        df = filter_products(sample_df)
        assert "Mortgage" not in df["Product"].values

    def test_target_categories_present(self, sample_df):
        df = filter_products(sample_df)
        for cat in ["Credit Card", "Savings Account", "Personal Loan", "Money Transfer"]:
            # Mortgage row gone; Personal Loan has empty narrative (filtered next step)
            if cat != "Personal Loan":
                assert cat in df["product_category"].values

    def test_row_count_reduced(self, sample_df):
        df = filter_products(sample_df)
        assert len(df) < len(sample_df)


# ─── Tests: Narrative Filtering ───────────────────────────────────────────────

class TestNarrativeFilter:

    def test_empty_narrative_removed(self, sample_df):
        df = filter_products(sample_df)
        df = filter_narratives(df)
        assert "" not in df["Consumer complaint narrative"].values
        # Row 1004 (Personal Loan with empty narrative) should be gone
        assert "1004" not in df["Complaint ID"].values

    def test_non_empty_narratives_kept(self, sample_df):
        df = filter_products(sample_df)
        df = filter_narratives(df)
        assert "1001" in df["Complaint ID"].values


# ─── Tests: Text Cleaning ─────────────────────────────────────────────────────

class TestCleanNarrative:

    def test_lowercase(self):
        result = clean_narrative("HELLO WORLD This Is A TEST")
        assert result == result.lower()

    def test_boilerplate_removed(self):
        text = "I am writing to file a complaint about my credit card fees."
        result = clean_narrative(text)
        assert "i am writing to file a complaint" not in result

    def test_xxxx_removed(self):
        result = clean_narrative("My account XXXX was charged $100.")
        assert "xxxx" not in result

    def test_special_chars_removed(self):
        result = clean_narrative("Hello! This has $pecial char$ & symbols @#%")
        # Should not contain $ @ # %
        for char in ["$", "@", "#", "%"]:
            assert char not in result

    def test_empty_input_returns_empty(self):
        assert clean_narrative("") == ""
        assert clean_narrative(None) == ""

    def test_whitespace_collapsed(self):
        result = clean_narrative("too    many   spaces")
        assert "  " not in result

    def test_legitimate_content_preserved(self):
        text = "The bank charged me three times for the same transaction."
        result = clean_narrative(text)
        assert "bank" in result
        assert "charged" in result
        assert "transaction" in result


# ─── Tests: Word Count Utility ────────────────────────────────────────────────

class TestWordCounts:

    def test_word_count_returns_series(self, sample_df):
        df = filter_products(sample_df)
        df = filter_narratives(df)
        counts = compute_word_counts(df, col="Consumer complaint narrative")
        assert isinstance(counts, pd.Series)

    def test_word_count_positive(self, sample_df):
        df = filter_products(sample_df)
        df = filter_narratives(df)
        counts = compute_word_counts(df, col="Consumer complaint narrative")
        assert (counts > 0).all()
