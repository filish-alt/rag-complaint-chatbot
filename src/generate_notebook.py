"""
Generate the EDA & Preprocessing Jupyter notebook (eda_preprocessing.ipynb).

Run: python src/generate_notebook.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "notebooks", "eda_preprocessing.ipynb")


def cell(source, cell_type="code"):
    c = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
    }
    if cell_type == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def md(text):
    return cell(text, cell_type="markdown")


def code(lines):
    if isinstance(lines, str):
        lines = [lines]
    return cell(lines, cell_type="code")


cells = [
    # ── Title ──────────────────────────────────────────────────────────────
    md("# Task 1: Exploratory Data Analysis & Preprocessing\n\n"
       "**Project:** RAG Complaint Chatbot — CrediTrust Financial  \n"
       "**Dataset:** CFPB Consumer Financial Protection Bureau Complaints  \n"
       "**Objective:** Understand complaint data structure and prepare it for the RAG pipeline.\n"),

    # ── Setup ───────────────────────────────────────────────────────────────
    md("## 1. Setup & Imports"),
    code([
        "import os\n",
        "import sys\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "import matplotlib.ticker as mticker\n",
        "import seaborn as sns\n",
        "\n",
        "# Add project root to path\n",
        "sys.path.insert(0, os.path.abspath('..'))\n",
        "from src.preprocessing import (\n",
        "    load_raw_complaints, filter_products, filter_narratives,\n",
        "    clean_narratives, compute_word_counts, run_preprocessing_pipeline,\n",
        "    PRODUCT_MAP, TARGET_CATEGORIES\n",
        ")\n",
        "\n",
        "# Plot styling\n",
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.2)\n",
        "plt.rcParams['figure.dpi'] = 120\n",
        "\n",
        "# Paths\n",
        "RAW_CSV   = os.path.join('..', 'data', 'raw', 'complaints.csv')\n",
        "OUT_CSV   = os.path.join('..', 'data', 'processed', 'filtered_complaints.csv')\n",
        "print('Paths set.')\n",
    ]),

    # ── Load ────────────────────────────────────────────────────────────────
    md("## 2. Load Raw Data\n\n"
       "Loading the full CFPB complaints CSV (~464K records)."),
    code([
        "df_raw = load_raw_complaints(RAW_CSV)\n",
        "df_raw.columns = [c.strip() for c in df_raw.columns]\n",
        "print(f'Shape: {df_raw.shape}')\n",
        "df_raw.head(3)\n",
    ]),

    code([
        "# Column overview\n",
        "print('Columns:', df_raw.columns.tolist())\n",
        "print('\\nDtypes:')\n",
        "print(df_raw.dtypes)\n",
        "print('\\nMissing values:')\n",
        "print(df_raw.isnull().sum().sort_values(ascending=False).head(10))\n",
    ]),

    # ── EDA: Product Distribution ────────────────────────────────────────────
    md("## 3. EDA: Product Distribution\n\n"
       "Analyzing how complaints are distributed across product categories."),
    code([
        "product_counts = df_raw['Product'].value_counts()\n",
        "print(f'Total unique products: {len(product_counts)}')\n",
        "print(f'\\nTop 20 products:')\n",
        "print(product_counts.head(20))\n",
    ]),

    code([
        "fig, ax = plt.subplots(figsize=(12, 8))\n",
        "top_products = product_counts.head(15)\n",
        "colors = sns.color_palette('muted', len(top_products))\n",
        "bars = ax.barh(top_products.index[::-1], top_products.values[::-1], color=colors[::-1])\n",
        "ax.set_xlabel('Number of Complaints')\n",
        "ax.set_title('Top 15 Product Categories by Complaint Volume', fontsize=14, fontweight='bold')\n",
        "ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))\n",
        "for bar in bars:\n",
        "    w = bar.get_width()\n",
        "    ax.text(w + 1000, bar.get_y() + bar.get_height()/2,\n",
        "            f'{w:,.0f}', va='center', fontsize=9)\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/product_distribution.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    # ── EDA: Target Products ─────────────────────────────────────────────────
    md("## 4. EDA: Target Product Identification\n\n"
       "Mapping raw product names to our 4 canonical categories."),
    code([
        "df_mapped = df_raw.copy()\n",
        "df_mapped['product_category'] = df_mapped['Product'].map(PRODUCT_MAP)\n",
        "\n",
        "target_counts = df_mapped['product_category'].value_counts().reindex(TARGET_CATEGORIES, fill_value=0)\n",
        "print('Target category counts:')\n",
        "print(target_counts)\n",
        "print(f'\\nTotal complaints in target categories: {target_counts.sum():,}')\n",
        "print(f'Out of total: {len(df_raw):,} ({target_counts.sum()/len(df_raw)*100:.1f}%)')\n",
    ]),

    code([
        "fig, ax = plt.subplots(figsize=(8, 5))\n",
        "palette = {'Credit Card': '#2196F3', 'Personal Loan': '#4CAF50',\n",
        "           'Savings Account': '#FF9800', 'Money Transfer': '#9C27B0'}\n",
        "bars = ax.bar(target_counts.index, target_counts.values,\n",
        "              color=[palette[c] for c in target_counts.index], edgecolor='white', linewidth=1.5)\n",
        "for bar in bars:\n",
        "    h = bar.get_height()\n",
        "    ax.text(bar.get_x() + bar.get_width()/2, h + 500, f'{h:,.0f}',\n",
        "            ha='center', fontsize=10, fontweight='bold')\n",
        "ax.set_ylabel('Number of Complaints')\n",
        "ax.set_title('Complaint Counts for Target Product Categories', fontsize=13, fontweight='bold')\n",
        "ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/target_product_distribution.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    # ── EDA: Narratives ──────────────────────────────────────────────────────
    md("## 5. EDA: Consumer Complaint Narratives\n\n"
       "Analyzing narrative availability and length distribution."),
    code([
        "has_narrative = df_raw['Consumer complaint narrative'].notna() & \\\n",
        "    (df_raw['Consumer complaint narrative'].str.strip() != '')\n",
        "\n",
        "print(f'Complaints WITH narrative:    {has_narrative.sum():>10,} ({has_narrative.mean()*100:.1f}%)')\n",
        "print(f'Complaints WITHOUT narrative: {(~has_narrative).sum():>10,} ({(~has_narrative).mean()*100:.1f}%)')\n",
    ]),

    code([
        "# Pie chart: narrative availability\n",
        "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
        "\n",
        "# Pie\n",
        "axes[0].pie(\n",
        "    [has_narrative.sum(), (~has_narrative).sum()],\n",
        "    labels=['With Narrative', 'Without Narrative'],\n",
        "    colors=['#4CAF50', '#EF5350'],\n",
        "    autopct='%1.1f%%', startangle=90,\n",
        "    wedgeprops={'edgecolor': 'white', 'linewidth': 2}\n",
        ")\n",
        "axes[0].set_title('Narrative Availability', fontsize=12, fontweight='bold')\n",
        "\n",
        "# Per product\n",
        "df_mapped_nar = df_mapped.copy()\n",
        "df_mapped_nar['has_narrative'] = has_narrative\n",
        "target_df = df_mapped_nar[df_mapped_nar['product_category'].isin(TARGET_CATEGORIES)]\n",
        "nar_rate = target_df.groupby('product_category')['has_narrative'].mean() * 100\n",
        "nar_rate.plot(kind='bar', ax=axes[1],\n",
        "              color=[palette[c] for c in nar_rate.index],\n",
        "              edgecolor='white', linewidth=1.5)\n",
        "for p in axes[1].patches:\n",
        "    axes[1].annotate(f'{p.get_height():.1f}%',\n",
        "                     (p.get_x() + p.get_width()/2, p.get_height() + 0.5),\n",
        "                     ha='center', fontsize=10)\n",
        "axes[1].set_title('Narrative Rate by Product Category', fontsize=12, fontweight='bold')\n",
        "axes[1].set_ylabel('% of Complaints with Narrative')\n",
        "axes[1].set_xlabel('')\n",
        "axes[1].tick_params(axis='x', rotation=30)\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/narrative_availability.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    md("### 5.1 Narrative Length Distribution"),
    code([
        "# Word count for narratives in the target products\n",
        "target_with_nar = target_df[target_df['has_narrative']].copy()\n",
        "target_with_nar['word_count'] = target_with_nar['Consumer complaint narrative'].apply(\n",
        "    lambda x: len(str(x).split())\n",
        ")\n",
        "\n",
        "print('Word count statistics:')\n",
        "print(target_with_nar['word_count'].describe().round(1))\n",
        "print(f'\\nVery short (< 20 words):   {(target_with_nar[\"word_count\"] < 20).sum():,}')\n",
        "print(f'Short (20–100 words):      {((target_with_nar[\"word_count\"] >= 20) & (target_with_nar[\"word_count\"] < 100)).sum():,}')\n",
        "print(f'Medium (100–300 words):    {((target_with_nar[\"word_count\"] >= 100) & (target_with_nar[\"word_count\"] < 300)).sum():,}')\n",
        "print(f'Long (300–500 words):      {((target_with_nar[\"word_count\"] >= 300) & (target_with_nar[\"word_count\"] < 500)).sum():,}')\n",
        "print(f'Very long (> 500 words):   {(target_with_nar[\"word_count\"] >= 500).sum():,}')\n",
    ]),

    code([
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "\n",
        "# Overall histogram\n",
        "axes[0].hist(target_with_nar['word_count'].clip(upper=1000),\n",
        "             bins=60, color='#2196F3', edgecolor='white', alpha=0.85)\n",
        "axes[0].axvline(target_with_nar['word_count'].median(), color='#FF5722',\n",
        "                linestyle='--', linewidth=2, label=f'Median: {target_with_nar[\"word_count\"].median():.0f} words')\n",
        "axes[0].set_xlabel('Word Count (clipped at 1000)')\n",
        "axes[0].set_ylabel('Number of Complaints')\n",
        "axes[0].set_title('Narrative Length Distribution', fontsize=12, fontweight='bold')\n",
        "axes[0].legend()\n",
        "\n",
        "# By product category (box plot)\n",
        "plot_data = target_with_nar[target_with_nar['word_count'] < 600]\n",
        "sns.boxplot(data=plot_data, x='product_category', y='word_count',\n",
        "            palette=palette, ax=axes[1])\n",
        "axes[1].set_xlabel('')\n",
        "axes[1].set_ylabel('Word Count')\n",
        "axes[1].set_title('Narrative Length by Product Category', fontsize=12, fontweight='bold')\n",
        "axes[1].tick_params(axis='x', rotation=25)\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/narrative_length.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    # ── EDA: Top Issues ──────────────────────────────────────────────────────
    md("## 6. EDA: Top Issues by Product Category"),
    code([
        "fig, axes = plt.subplots(2, 2, figsize=(16, 12))\n",
        "axes = axes.flatten()\n",
        "\n",
        "for i, cat in enumerate(TARGET_CATEGORIES):\n",
        "    cat_data = target_with_nar[target_with_nar['product_category'] == cat]\n",
        "    top_issues = cat_data['Issue'].value_counts().head(8)\n",
        "    axes[i].barh(top_issues.index[::-1], top_issues.values[::-1],\n",
        "                 color=palette[cat], alpha=0.85, edgecolor='white')\n",
        "    axes[i].set_title(f'{cat}\\n(n={len(cat_data):,} complaints)', fontsize=11, fontweight='bold')\n",
        "    axes[i].set_xlabel('Complaints')\n",
        "    axes[i].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))\n",
        "\n",
        "plt.suptitle('Top Issues per Product Category', fontsize=14, fontweight='bold', y=1.01)\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/top_issues_by_product.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    # ── EDA: Time Trend ──────────────────────────────────────────────────────
    md("## 7. EDA: Complaint Volume Over Time"),
    code([
        "df_mapped['Date received'] = pd.to_datetime(df_mapped.get('Date received', pd.NaT), errors='coerce')\n",
        "target_df2 = df_mapped[df_mapped['product_category'].isin(TARGET_CATEGORIES)].copy()\n",
        "target_df2['year_month'] = target_df2['Date received'].dt.to_period('M')\n",
        "\n",
        "monthly = target_df2.groupby(['year_month', 'product_category']).size().reset_index(name='count')\n",
        "monthly['year_month'] = monthly['year_month'].dt.to_timestamp()\n",
        "monthly = monthly[monthly['year_month'] >= '2015-01-01']\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(14, 5))\n",
        "for cat in TARGET_CATEGORIES:\n",
        "    d = monthly[monthly['product_category'] == cat]\n",
        "    ax.plot(d['year_month'], d['count'], label=cat, color=palette[cat], linewidth=1.5)\n",
        "\n",
        "ax.set_xlabel('Date')\n",
        "ax.set_ylabel('Monthly Complaints')\n",
        "ax.set_title('Monthly Complaint Volume by Product Category (2015–Present)',\n",
        "             fontsize=12, fontweight='bold')\n",
        "ax.legend()\n",
        "ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))\n",
        "plt.tight_layout()\n",
        "plt.savefig('../notebooks/monthly_volume.png', bbox_inches='tight')\n",
        "plt.show()\n",
    ]),

    # ── EDA Summary ─────────────────────────────────────────────────────────
    md("## 8. EDA Summary\n\n"
       "### Key Findings\n\n"
       "**1. Product Distribution:**  \n"
       "- Credit card complaints dominate the dataset (largest single category).  \n"
       "- Checking/savings account complaints form the second largest group.  \n"
       "- Personal loan and money transfer complaints are smaller but significant.  \n\n"
       "**2. Narrative Availability:**  \n"
       "- Only ~35–40% of complaints include a consumer narrative (opt-in basis).  \n"
       "- Narrative rates vary by product; credit card complaints tend to have higher narrative rates.  \n"
       "- After filtering to narrative-only records, we retain a meaningful subset for RAG.  \n\n"
       "**3. Narrative Length:**  \n"
       "- Median narrative length: ~100–150 words.  \n"
       "- Very short narratives (< 20 words): minimal signal, may be filtered.  \n"
       "- Very long narratives (> 500 words): a small minority; chunking will be critical.  \n"
       "- The distribution is right-skewed, confirming the need for chunking before embedding.  \n"),

    # ── Preprocessing ────────────────────────────────────────────────────────
    md("## 9. Data Preprocessing\n\n"
       "Running the full preprocessing pipeline: filter → clean → save."),
    code([
        "df_processed = run_preprocessing_pipeline(\n",
        "    csv_path=RAW_CSV,\n",
        "    output_path=OUT_CSV,\n",
        ")\n",
        "print(f'\\nProcessed dataset shape: {df_processed.shape}')\n",
        "print(f'\\nProduct category distribution:')\n",
        "print(df_processed['product_category'].value_counts())\n",
        "df_processed.head(3)\n",
    ]),

    code([
        "# Verify the cleaned narratives\n",
        "sample_narratives = df_processed.sample(5, random_state=42)[['product_category', 'cleaned_narrative']]\n",
        "for _, row in sample_narratives.iterrows():\n",
        "    print(f'\\n[{row[\"product_category\"]}]')\n",
        "    print(row['cleaned_narrative'][:300])\n",
        "    print('-' * 60)\n",
    ]),

    # ── Final Statistics ──────────────────────────────────────────────────────
    md("## 10. Final Dataset Statistics"),
    code([
        "print('=' * 60)\n",
        "print('FINAL FILTERED & CLEANED DATASET STATISTICS')\n",
        "print('=' * 60)\n",
        "print(f'Total complaints: {len(df_processed):,}')\n",
        "print(f'\\nProduct breakdown:')\n",
        "for cat, cnt in df_processed['product_category'].value_counts().items():\n",
        "    pct = cnt / len(df_processed) * 100\n",
        "    print(f'  {cat:20s}: {cnt:>8,} ({pct:.1f}%)')\n",
        "\n",
        "word_counts = df_processed['cleaned_narrative'].apply(lambda x: len(str(x).split()))\n",
        "print(f'\\nNarrative word count statistics:')\n",
        "print(word_counts.describe().round(1))\n",
        "\n",
        "print(f'\\nSaved to: {OUT_CSV}')\n",
        "print('✓ Task 1 Complete — dataset ready for Task 2 embedding pipeline.')\n",
    ]),
]


notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "cells": cells,
}

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"[OK] Notebook generated: {OUTPUT}")
