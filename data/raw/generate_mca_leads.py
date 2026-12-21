"""
generate_mca_leads.py
---------------------
Generates realistic synthetic MCA lead data with domain-specific signals:
  - Monthly receivables (core MCA underwriting metric)
  - Bank statement health (NSF, daily balance, deposit consistency)
  - Prior MCA history (stacking, payoff behavior, UCC filings)
  - Credit profile (owner FICO + business Paydex)
  - Industry risk tiers, location, ownership structure
  - Legal flags (tax liens, judgments)
  - Application completeness

Run: python data/raw/generate_mca_leads.py
"""
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

np.random.seed(2024)
random.seed(2024)

N = 3000

INDUSTRIES = {
    "Restaurant":            {"risk": "high",      "rev_base": 55_000,  "weight": 0.14},
    "Retail":                {"risk": "medium",    "rev_base": 70_000,  "weight": 0.12},
    "Auto Repair":           {"risk": "medium",    "rev_base": 65_000,  "weight": 0.08},
    "Construction":          {"risk": "high",      "rev_base": 120_000, "weight": 0.10},
    "Trucking/Transport":    {"risk": "high",      "rev_base": 95_000,  "weight": 0.09},
    "Healthcare/Medical":    {"risk": "low",       "rev_base": 110_000, "weight": 0.08},
    "Salon/Beauty":          {"risk": "medium",    "rev_base": 35_000,  "weight": 0.06},
    "Landscaping":           {"risk": "medium",    "rev_base": 50_000,  "weight": 0.05},
    "Cleaning Services":     {"risk": "low",       "rev_base": 45_000,  "weight": 0.05},
    "E-commerce":            {"risk": "medium",    "rev_base": 80_000,  "weight": 0.06},
    "Wholesale/Distributor": {"risk": "low",       "rev_base": 150_000, "weight": 0.06},
    "Bar/Nightclub":         {"risk": "very_high", "rev_base": 60_000,  "weight": 0.04},
    "Staffing Agency":       {"risk": "medium",    "rev_base": 200_000, "weight": 0.04},
    "Gas Station":           {"risk": "low",       "rev_base": 180_000, "weight": 0.03},
}

STATES = {
    "FL": 0.12, "TX": 0.11, "CA": 0.13, "NY": 0.10, "IL": 0.06,
    "GA": 0.06, "PA": 0.05, "OH": 0.05, "NJ": 0.04, "NC": 0.04,
    "AZ": 0.04, "MI": 0.04, "VA": 0.03, "WA": 0.03, "MA": 0.03,
    "CO": 0.03, "TN": 0.02, "MN": 0.02, "MO": 0.02, "WI": 0.02,
}

LEAD_SOURCES   = ["ISO Broker", "Direct Mail", "Web Inquiry", "Referral",
                  "Cold Call", "Renewal/Repeat", "Online Marketplace"]
OWNERSHIP_TYPES = ["Sole Proprietor", "LLC", "S-Corp", "C-Corp", "Partnership"]
BANK_NAMES      = ["Chase", "Bank of America", "Wells Fargo", "TD Bank",
                   "Citibank", "Regions", "Fifth Third", "Truist", "PNC", "US Bank"]
PAYOFF_BEHAVIORS = ["paid_early", "paid_on_time", "paid_late", "defaulted", "settled"]


def sample_weighted(choices_dict, n):
    keys    = list(choices_dict.keys())
    weights = np.array([choices_dict[k] if isinstance(choices_dict[k], float)
                        else choices_dict[k]["weight"] for k in keys])
    weights /= weights.sum()
    return np.random.choice(keys, n, p=weights)


def monthly_receivables(industry, yib):
    base = INDUSTRIES[industry]["rev_base"]
    return max(8_000, int(base * min(1 + yib * 0.08, 3.0) * np.random.lognormal(0, 0.35)))


def simulate_leads(n: int) -> pd.DataFrame:
    industries  = sample_weighted(INDUSTRIES, n)
    states      = sample_weighted(STATES, n)
    yib         = np.clip(np.random.exponential(4.5, n), 0.25, 30).round(2)

    # Core financials
    avg_monthly_recv = np.array([monthly_receivables(ind, y) for ind, y in zip(industries, yib)])
    rev_volatility   = np.clip(np.random.beta(2, 5, n), 0.05, 0.80).round(3)
    requested_amt    = (avg_monthly_recv * np.random.uniform(0.8, 1.8, n)).astype(int)

    # Credit
    owner_fico        = np.clip(np.random.normal(620, 85, n).astype(int), 400, 820)
    business_paydex   = np.clip(np.random.normal(60, 18, n).astype(int), 1, 100)

    # Bank statement health
    nsf_3mo           = np.random.choice([0,1,2,3,4,5,8,10], n, p=[0.35,0.22,0.15,0.10,0.08,0.05,0.03,0.02])
    daily_bal_pct     = np.clip(np.random.beta(2, 4, n) * 0.6 + 0.05, 0.03, 0.80).round(3)
    avg_daily_balance = (avg_monthly_recv * daily_bal_pct).astype(int)
    neg_days_mo       = np.where(nsf_3mo > 2, np.random.randint(2, 15, n), np.random.choice([0,0,0,1,2], n))
    deposit_consist   = np.clip(np.random.beta(3, 2, n), 0.1, 1.0).round(3)
    deposit_sources   = np.random.choice([1,2,3,4,5,6,7,8], n, p=[0.10,0.18,0.22,0.20,0.14,0.08,0.05,0.03])

    # MCA history
    has_prior         = np.random.choice([0,1], n, p=[0.38, 0.62])
    num_prior         = np.where(has_prior, np.random.choice([1,2,3,4,5,6], n, p=[0.30,0.28,0.20,0.12,0.07,0.03]), 0)
    stacked           = np.where(num_prior >= 2, np.random.choice([0,1], n, p=[0.55,0.45]), 0)
    active_pos        = np.where(stacked, np.random.choice([2,3,4], n, p=[0.60,0.30,0.10]),
                         np.where(has_prior, np.random.choice([0,1], n, p=[0.50,0.50]), 0))
    payoff_beh        = np.where(has_prior,
                         np.random.choice(PAYOFF_BEHAVIORS, n, p=[0.20,0.45,0.18,0.09,0.08]),
                         "no_history")
    mo_since_last     = np.where(has_prior, np.random.choice(range(1,37), n), np.nan).astype(float)
    is_renewal        = np.where((has_prior == 1) & (payoff_beh == "paid_on_time"),
                         np.random.choice([0,1], n, p=[0.40,0.60]), 0)
    ucc_filings       = np.where(has_prior,
                         np.random.choice([0,1,2,3,4], n, p=[0.10,0.35,0.30,0.15,0.10]),
                         np.random.choice([0,1], n, p=[0.90,0.10]))

    # Business profile
    employees         = np.random.choice([1,2,3,5,8,10,15,20,30,50], n,
                         p=[0.12,0.14,0.15,0.18,0.14,0.10,0.08,0.05,0.03,0.01])
    ownership_type    = np.random.choice(OWNERSHIP_TYPES, n, p=[0.28,0.42,0.16,0.08,0.06])
    bank_name         = np.random.choice(BANK_NAMES, n)
    mo_with_bank      = np.clip(np.random.exponential(30, n).astype(int), 1, 240)
    has_tax_lien      = np.random.choice([0,1], n, p=[0.88,0.12])
    has_judgments     = np.random.choice([0,1], n, p=[0.85,0.15])
    lead_source       = np.random.choice(LEAD_SOURCES, n, p=[0.28,0.12,0.18,0.15,0.10,0.10,0.07])
    days_since_sub    = np.random.choice(range(0, 61), n)
    app_complete      = np.clip(np.random.beta(5, 2, n), 0.40, 1.0).round(2)

    # Factor rate proxy
    factor_rate = np.clip(
        1.15
        + (1 - owner_fico / 820) * 0.20
        + nsf_3mo * 0.015
        + stacked * 0.08
        + has_tax_lien * 0.05
        + np.random.normal(0, 0.02, n),
        1.14, 1.59
    ).round(3)

    # Target: funded
    payoff_score = np.select(
        [payoff_beh == "paid_early", payoff_beh == "paid_on_time",
         payoff_beh == "paid_late",  payoff_beh == "defaulted",
         payoff_beh == "settled"],
        [0.25, 0.15, -0.05, -0.30, -0.20], default=0.0
    ).astype(float)

    raw = (
        0.18 * np.clip(owner_fico / 750, 0, 1)
      + 0.16 * np.clip(daily_bal_pct / 0.40, 0, 1)
      + 0.12 * (1 - np.clip(nsf_3mo / 8, 0, 1))
      + 0.10 * np.clip(avg_monthly_recv / 100_000, 0, 1)
      + 0.10 * payoff_score
      + 0.08 * (1 - np.clip(neg_days_mo / 10, 0, 1))
      + 0.08 * deposit_consist
      + 0.06 * (1 - stacked * 0.9)
      + 0.05 * (1 - has_tax_lien * 0.9)
      + 0.04 * (1 - has_judgments * 0.7)
      + 0.03 * app_complete
      + np.random.normal(0, 0.06, n)
    )
    funded = (raw > 0.38).astype(int)

    created = [(datetime.now() - timedelta(days=random.randint(1, 540))).strftime("%Y-%m-%d")
               for _ in range(n)]

    df = pd.DataFrame({
        "lead_id":                    [f"MCA{i:06d}" for i in range(1, n+1)],
        "business_name":              [f"Business #{i}" for i in range(1, n+1)],
        "owner_name":                 [f"Owner {i}" for i in range(1, n+1)],
        "contact_email":              [f"owner{i}@biz{i}.com" for i in range(1, n+1)],
        "phone":                      [f"({random.randint(200,999)}) {random.randint(200,999)}-{random.randint(1000,9999)}" for _ in range(n)],
        "state":                      states,
        "industry":                   industries,
        "ownership_type":             ownership_type,
        "bank_name":                  bank_name,
        "lead_source":                lead_source,
        "years_in_business":          yib,
        "num_employees":              employees,
        "months_with_current_bank":   mo_with_bank,
        "avg_monthly_receivables":    avg_monthly_recv,
        "revenue_volatility_pct":     rev_volatility,
        "requested_advance_amount":   requested_amt,
        "avg_daily_balance":          avg_daily_balance,
        "avg_daily_balance_pct":      daily_bal_pct,
        "nsf_count_last_3mo":         nsf_3mo,
        "negative_days_last_mo":      neg_days_mo,
        "deposit_consistency_score":  deposit_consist,
        "num_deposit_sources":        deposit_sources,
        "num_prior_mcas":             num_prior,
        "currently_stacked":          stacked,
        "active_positions":           active_pos,
        "last_mca_payoff_behavior":   payoff_beh,
        "months_since_last_mca":      mo_since_last,
        "is_renewal":                 is_renewal,
        "ucc_filings":                ucc_filings,
        "owner_fico_score":           owner_fico.astype(float),
        "business_paydex_score":      business_paydex.astype(float),
        "has_tax_lien":               has_tax_lien,
        "has_judgments":              has_judgments,
        "factor_rate_offered":        factor_rate,
        "app_completeness_pct":       app_complete,
        "days_since_submission":      days_since_sub,
        "created_at":                 created,
        "funded":                     funded,
    })

    # Inject realistic missingness
    for col, cnt in [("owner_fico_score",120), ("business_paydex_score",90),
                     ("avg_monthly_receivables",60), ("months_since_last_mca",45),
                     ("revenue_volatility_pct",30), ("deposit_consistency_score",25)]:
        df.loc[np.random.choice(n, cnt, replace=False), col] = np.nan

    # Project the simulated attributes onto the same contract as the API and loader.
    df = df.rename(columns={
        "created_at": "submitted_at", "lead_source": "iso_source",
        "avg_monthly_receivables": "monthly_gross_receivables",
        "requested_advance_amount": "advance_amount_requested",
        "nsf_count_last_3mo": "nsf_count_3mo",
        "negative_days_last_mo": "negative_balance_days_mo",
        "num_prior_mcas": "prior_mca_count", "owner_fico_score": "owner_fico",
        "days_since_submission": "days_since_application",
    })
    df["time_in_business_months"] = (yib * 12).astype(int)
    df["industry_risk_tier"] = [
        {"low": "A", "medium": "B", "high": "C"}.get(INDUSTRIES[i]["risk"], "D")
        for i in industries
    ]
    df["mca_position"] = active_pos + 1
    df["current_mca_balance"] = (avg_monthly_recv * active_pos * 0.35).round(2)
    df["bank_statement_months"] = np.minimum(mo_with_bank, 3)
    df["prior_default_flag"] = (payoff_beh == "defaulted").astype(int)

    # ~2.5% duplicates (ISO resubmissions)
    dupes = df.sample(75, random_state=77)
    df = pd.concat([df, dupes], ignore_index=True).reset_index(drop=True)
    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "mca_leads.csv")
    df  = simulate_leads(N)
    df.to_csv(out, index=False)
    n_funded = int(df["funded"].sum())
    print(f"✓ Generated {len(df):,} MCA leads → {out}")
    print(f"  Funded: {n_funded:,} ({n_funded/len(df):.1%} rate)")
    print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
