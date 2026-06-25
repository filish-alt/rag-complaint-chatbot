"""
generate_synthetic_data.py
--------------------------
Generates a realistic synthetic CFPB-style complaint dataset (50,000 rows)
for pipeline development and testing. The schema matches the real CFPB CSV
so that all downstream code (preprocessing, embedding, RAG) works identically.

When the real dataset is available, simply replace data/raw/complaints.csv
and re-run the pipeline — no code changes needed.

Usage:
    python src/generate_synthetic_data.py
"""

import os
import sys
import random
import csv
from datetime import datetime, timedelta

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_RAW = os.path.join(ROOT_DIR, "data", "raw", "complaints.csv")
OUTPUT_FILTERED = os.path.join(ROOT_DIR, "data", "processed", "filtered_complaints.csv")
N_ROWS = 50_000
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ─── Schema ────────────────────────────────────────────────────────────────────

PRODUCTS = {
    "Credit card or prepaid card": 0.30,
    "Checking or savings account": 0.25,
    "Payday loan, title loan, or personal loan": 0.15,
    "Money transfers": 0.10,
    "Mortgage": 0.12,
    "Debt collection": 0.05,
    "Vehicle loan or lease": 0.03,
}

ISSUES = {
    "Credit card or prepaid card": [
        "Billing disputes",
        "Unauthorized charges on my account",
        "Incorrect information on your report",
        "Problem with a purchase shown on your statement",
        "Fees or interest",
        "Getting a credit card",
        "Trouble using your card",
        "Credit card company isn't resolving a dispute",
        "Problem when making payments",
        "Charged fees I didn't expect",
    ],
    "Checking or savings account": [
        "Managing an account",
        "Closing an account",
        "Opening an account",
        "Problem with a lender or other company charging your account",
        "Unexpected or other fees",
        "Deposits and withdrawals",
        "Banking errors",
        "Problem using a debit or ATM card",
        "Funds not handled or disbursed as instructed",
        "Problem caused by your funds being low",
    ],
    "Payday loan, title loan, or personal loan": [
        "Getting the loan",
        "Problem when making payments",
        "Charged fees or interest you didn't expect",
        "Can't get other flexible options for repaying your loan",
        "Struggling to pay your loan",
        "Loan payment wasn't credited to your account",
        "Incorrect information on your report",
        "Was charged excessive interest or fees",
    ],
    "Money transfers": [
        "Money was not available when promised",
        "Other transaction problem",
        "Other service problem",
        "Fraud or scam",
        "Wrong amount charged or received",
        "Money was not available when promised",
        "Unauthorized transactions or other transaction problem",
    ],
    "Mortgage": [
        "Trouble during payment process",
        "Struggling to pay mortgage",
        "Applying for a mortgage or refinancing an existing mortgage",
        "Incorrect information on your report",
    ],
    "Debt collection": [
        "Attempts to collect debt not owed",
        "Written notification about debt",
        "Communication tactics",
    ],
    "Vehicle loan or lease": [
        "Managing the loan or lease",
        "Getting a loan or lease",
        "Problem with a credit reporting company's investigation into an existing problem",
    ],
}

STATES = [
    "CA", "TX", "FL", "NY", "PA", "OH", "IL", "GA", "NC", "MI",
    "NJ", "VA", "WA", "AZ", "MA", "TN", "IN", "MO", "MD", "WI",
    "CO", "MN", "SC", "AL", "LA", "KY", "OR", "OK", "CT", "UT",
    "NV", "AR", "MS", "KS", "NE", "ID", "NM", "WV", "HI", "NH",
    "ME", "RI", "MT", "DE", "SD", "ND", "AK", "DC", "VT", "WY",
]

COMPANIES = [
    "BANK OF AMERICA, NATIONAL ASSOCIATION",
    "Wells Fargo Bank, National Association",
    "JPMORGAN CHASE BANK, NATIONAL ASSOCIATION",
    "Citibank, N.A.",
    "EQUIFAX, INC.",
    "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
    "Experian Information Solutions Inc.",
    "SYNCHRONY FINANCIAL",
    "Capital One Financial Corporation",
    "NAVY FEDERAL CREDIT UNION",
    "Discover Bank",
    "U.S. BANCORP",
    "Nationstar Mortgage",
    "Ocwen Loan Servicing, LLC",
    "ENCORE CAPITAL GROUP INC.",
    "Portfolio Recovery Associates LLC",
    "PNC Bank N.A.",
    "TD Bank, N.A.",
    "Regions Bank",
    "SunTrust Bank",
    "BB&T Corporation",
    "PayPal, Inc.",
    "Western Union Financial Services Inc.",
    "MoneyGram Payment Systems Inc.",
    "Avant, LLC",
    "LoanMe Inc.",
    "OppFi-LLC",
    "LendUp",
]

# ─── Narrative Templates ────────────────────────────────────────────────────────

CREDIT_CARD_NARRATIVES = [
    "I noticed an unauthorized charge of ${amount} on my credit card statement dated {date}. "
    "I did not authorize this transaction and immediately contacted {company} to dispute it. "
    "The customer service representative told me the dispute process would take 30 days, but after "
    "60 days I still have not received a resolution. The charge remains on my statement and I am "
    "being charged interest on an amount I never agreed to pay. This is affecting my credit score "
    "and causing me significant financial hardship. I have called multiple times and each representative "
    "gives me a different answer about the status of my dispute.",

    "I applied for a credit card through {company} and was approved with a credit limit of ${amount}. "
    "However, upon receiving my first statement, I discovered that the annual fee and interest rate "
    "are significantly higher than what was disclosed during the application process. The APR listed "
    "in my cardholder agreement is {pct}% but I was told it would be {pct2}% at the time of application. "
    "I feel I was misled and the terms changed without proper disclosure. I have tried to resolve this "
    "issue with the company but they refuse to honor the original rate I was promised.",

    "My credit card was charged a late fee even though I made my payment on time. I have automatic "
    "payments set up through my bank and the payment was processed on {date}, which is before the due "
    "date. Despite providing proof of the timely payment, {company} refuses to waive the late fee of "
    "${amount}. This is the third time this has happened in the past year. My credit score has been "
    "negatively impacted as the company also reported a late payment to the credit bureaus, which is "
    "inaccurate and damaging to my financial reputation.",

    "I have been a loyal customer of {company} for over {years} years. Last month my credit limit was "
    "reduced from ${amount} to ${amount2} without any prior notice or explanation. This reduction "
    "dramatically increased my credit utilization ratio and has significantly damaged my credit score. "
    "When I called to ask why, the representative said it was due to a 'periodic account review' but "
    "could not provide specific reasons. I have always paid my bill on time and never exceeded my limit. "
    "This action seems arbitrary and punitive, and it has caused me real financial harm.",

    "I am disputing a charge of ${amount} from a merchant called {merchant}. I never received the "
    "goods or services for which I was charged. I contacted the merchant first, and they refused to "
    "issue a refund. I then filed a dispute with {company}, my credit card issuer. After investigation, "
    "they ruled in the merchant's favor without ever contacting me for evidence. I have receipts, "
    "emails, and screenshots proving I never received what I paid for. The decision was made without "
    "giving me a fair opportunity to present my case.",
]

SAVINGS_NARRATIVES = [
    "My checking account was closed by {company} without any notice or explanation. I had a balance "
    "of ${amount} in the account which has not been returned to me despite multiple calls and requests. "
    "I have been banking with {company} for {years} years and have never had any issues. The closure "
    "has left me unable to pay my bills as my direct deposit was linked to this account. I have filed "
    "multiple complaints with the bank but receive only form letter responses saying my case is under "
    "review. It has been over {days} days and I still have not received my money.",

    "I noticed that {company} has been charging me unexpected maintenance fees on my savings account. "
    "When I opened the account, I was told there would be no monthly fees as long as I maintained a "
    "minimum balance of ${amount}. My balance has never dropped below this threshold, yet I continue "
    "to be charged ${fee} per month. Over the past {months} months, I have been overcharged ${total}. "
    "When I contacted customer service, they said the fee structure changed but I was never notified "
    "of this change in writing as required by my account agreement.",

    "I attempted to make a withdrawal from my {company} savings account and was told my account had "
    "been frozen due to 'suspicious activity.' I have not been notified of what specific activity "
    "triggered the freeze. My entire savings of ${amount} is inaccessible and I have urgent financial "
    "obligations. The bank has not provided a timeline for when the hold will be lifted or what steps "
    "I need to take to resolve this. I have visited the branch in person and spoken with multiple "
    "representatives who all tell me different things.",

    "A direct deposit from my employer was not credited to my {company} checking account on {date}. "
    "My employer confirmed the payment was sent on the correct date. The funds were clearly deducted "
    "from my employer's account but have not appeared in mine after {days} business days. When I "
    "called {company}, they said there was a 'processing delay' but could not give me a specific "
    "reason or timeline. As a result, I missed my rent payment and incurred overdraft fees totaling "
    "${amount} which the bank is refusing to waive despite the error being on their end.",
]

PERSONAL_LOAN_NARRATIVES = [
    "I took out a personal loan with {company} for ${amount} at an agreed interest rate of {pct}%. "
    "However, my monthly statements show that I am being charged {pct2}% APR, which is significantly "
    "higher than what was disclosed in my loan agreement. Over the {months}-month term of my loan, "
    "this discrepancy will cost me an extra ${extra} in interest payments. I have contacted {company} "
    "numerous times and they acknowledge the error but continue to bill me at the incorrect rate while "
    "they 'investigate' the matter.",

    "I have been struggling to repay my personal loan with {company} due to a recent job loss. I "
    "contacted the company to request a hardship deferment or modified payment plan. They denied my "
    "request without providing a reason and continue to charge late fees even though I explained my "
    "situation. The loan amount is ${amount} and my current monthly payment of ${payment} is not "
    "feasible given my reduced income. I am now at risk of defaulting, which will devastate my credit "
    "score. Other lenders have offered hardship programs during COVID-19 but {company} refuses.",

    "I paid off my personal loan with {company} on {date} and received a payoff confirmation letter. "
    "However, {company} continues to report my account as having an outstanding balance of ${amount} "
    "to the credit bureaus. I have sent them the payoff letter multiple times and each time they "
    "acknowledge the error but fail to update my credit report. This inaccurate reporting is preventing "
    "me from qualifying for a mortgage and is causing me significant stress and financial harm. It has "
    "been {months} months since I paid off the loan.",

    "I was charged an origination fee of ${amount} on my personal loan with {company} that was not "
    "disclosed before I signed the loan agreement. The fee was deducted from my loan proceeds, meaning "
    "I received less than the ${total} I expected. This fee was buried in the fine print and not "
    "adequately explained during the application process. When I asked about refunding the fee, the "
    "company said it was non-refundable. I feel this is predatory lending practice, especially targeting "
    "consumers with limited financial literacy.",
]

MONEY_TRANSFER_NARRATIVES = [
    "I sent ${amount} via {company} to my family member in {country} on {date}. The money was "
    "deducted from my account immediately but has not been received by the intended recipient after "
    "{days} days. When I contact {company} customer service, I am put on hold for over an hour and "
    "then told the transfer is 'still processing.' The recipient urgently needs these funds for medical "
    "expenses. I am requesting an immediate refund or delivery of the funds. This is completely "
    "unacceptable and the delay is causing serious harm to my family.",

    "I was a victim of a scam where someone posing as a government official instructed me to send "
    "${amount} via {company} as payment to avoid legal trouble. I realize now this was a scam. I "
    "contacted {company} within minutes of sending the transfer to cancel it, but they said they could "
    "not stop the transaction. However, I later learned that the transfer had not yet been picked up "
    "by the recipient. Despite this, {company} refused to refund my money and I lost my entire savings "
    "of ${amount}. I believe {company} needs to do more to prevent and reverse fraudulent transfers.",

    "I used {company} to send money internationally and was quoted an exchange rate of {rate} at the "
    "time of the transaction. However, the actual amount received by my family in {country} reflected "
    "a significantly lower exchange rate, resulting in them receiving ${diff} less than expected. This "
    "is a deceptive practice as the advertised rate does not match the actual rate applied to the "
    "transaction. The fees and exchange rate manipulation are not clearly disclosed at the time of "
    "initiating the transfer, misleading consumers about the true cost of the service.",

    "My account with {company} was frozen and my pending transfer of ${amount} was cancelled without "
    "explanation. I rely on this service to support my family abroad and this action has left them "
    "without the financial support they depend on. {company} cited 'compliance review' as the reason "
    "but has not provided any specific information about what triggered the review or what I can do "
    "to resolve it. I have provided all requested identity documents and the account has been in good "
    "standing for {years} years.",
]

JUNK_NARRATIVES = [
    "The company's service was terrible and I am very unhappy.",
    "Please help me with my account issue.",
    "I need assistance with my banking problem.",
    "This company needs to be investigated.",
]

NARRATIVE_POOLS = {
    "Credit card or prepaid card": CREDIT_CARD_NARRATIVES,
    "Checking or savings account": SAVINGS_NARRATIVES,
    "Payday loan, title loan, or personal loan": PERSONAL_LOAN_NARRATIVES,
    "Money transfers": MONEY_TRANSFER_NARRATIVES,
    "Mortgage": JUNK_NARRATIVES,
    "Debt collection": JUNK_NARRATIVES,
    "Vehicle loan or lease": JUNK_NARRATIVES,
}

MERCHANTS = ["Amazon", "Walmart", "Apple", "Netflix", "Best Buy", "Home Depot", "Target", "Costco"]
COUNTRIES = ["Mexico", "Nigeria", "India", "Philippines", "China", "Guatemala", "El Salvador", "Honduras"]


def fill_template(template: str, company: str) -> str:
    """Fill a narrative template with random values."""
    return template.format(
        amount=f"{random.randint(50, 5000):,}",
        amount2=f"{random.randint(200, 3000):,}",
        extra=f"{random.randint(100, 2000):,}",
        total=f"{random.randint(500, 10000):,}",
        fee=f"{random.randint(5, 35)}",
        payment=f"{random.randint(50, 500)}",
        diff=f"{random.randint(20, 200)}",
        pct=round(random.uniform(5.9, 24.99), 2),
        pct2=round(random.uniform(5.9, 24.99), 2),
        rate=round(random.uniform(0.85, 1.15), 4),
        years=random.randint(1, 15),
        days=random.randint(5, 45),
        months=random.randint(3, 24),
        date=(datetime(2022, 1, 1) + timedelta(days=random.randint(0, 900))).strftime("%m/%d/%Y"),
        company=company,
        merchant=random.choice(MERCHANTS),
        country=random.choice(COUNTRIES),
    )


def random_date(start_year=2018, end_year=2024) -> str:
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    return (start + timedelta(days=random.randint(0, delta.days))).strftime("%Y-%m-%d")


def generate_row(complaint_id: int) -> dict:
    # Pick product
    products = list(PRODUCTS.keys())
    weights = list(PRODUCTS.values())
    product = random.choices(products, weights=weights)[0]
    company = random.choice(COMPANIES)

    # Pick issue
    issues = ISSUES.get(product, ["General complaint"])
    issue = random.choice(issues)

    # Narrative (80% of rows have one)
    has_narrative = random.random() < 0.80
    narrative = ""
    if has_narrative:
        pool = NARRATIVE_POOLS.get(product, JUNK_NARRATIVES)
        template = random.choice(pool)
        narrative = fill_template(template, company)

    return {
        "Date received": random_date(),
        "Product": product,
        "Sub-product": "",
        "Issue": issue,
        "Sub-issue": "",
        "Consumer complaint narrative": narrative,
        "Company public response": "",
        "Company": company,
        "State": random.choice(STATES),
        "ZIP code": f"{random.randint(10000, 99999):05d}",
        "Tags": "",
        "Consumer consent provided?": "Consent provided" if has_narrative else "",
        "Submitted via": random.choice(["Web", "Phone", "Referral", "Postal mail"]),
        "Date sent to company": random_date(),
        "Company response to consumer": random.choice([
            "Closed with explanation",
            "Closed with monetary relief",
            "Closed with non-monetary relief",
            "Closed without relief",
            "In progress",
        ]),
        "Timely response?": random.choice(["Yes", "No"]),
        "Consumer disputed?": random.choice(["Yes", "No", ""]),
        "Complaint ID": str(complaint_id),
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_RAW), exist_ok=True)
    print(f"Generating {N_ROWS:,} synthetic complaint rows...")

    FIELDNAMES = [
        "Date received", "Product", "Sub-product", "Issue", "Sub-issue",
        "Consumer complaint narrative", "Company public response", "Company",
        "State", "ZIP code", "Tags", "Consumer consent provided?",
        "Submitted via", "Date sent to company", "Company response to consumer",
        "Timely response?", "Consumer disputed?", "Complaint ID",
    ]

    with open(OUTPUT_RAW, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for i in range(1, N_ROWS + 1):
            writer.writerow(generate_row(i))
            if i % 10_000 == 0:
                print(f"  Generated {i:,}/{N_ROWS:,} rows...")

    size_mb = os.path.getsize(OUTPUT_RAW) / 1e6
    print(f"[OK] Synthetic raw data saved to: {OUTPUT_RAW} ({size_mb:.1f} MB)")

    # Now run the filtering pipeline
    print("\nRunning preprocessing pipeline on synthetic data...")
    sys.path.insert(0, ROOT_DIR)
    from src.preprocessing import run_preprocessing_pipeline
    df = run_preprocessing_pipeline(OUTPUT_RAW, OUTPUT_FILTERED)
    print(f"[OK] Filtered dataset: {len(df):,} rows -> {OUTPUT_FILTERED}")
    print("\nProduct distribution:")
    print(df["product_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
