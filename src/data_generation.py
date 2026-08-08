"""
Synthetic loan-application data generator.

Real retail-lending data is confidential and regulated, so this module
generates a realistic, internally-consistent synthetic portfolio of loan
applicants instead. Feature relationships (debt-to-income, delinquency
history, utilization, credit history length, etc.) are wired directly into
the default-generating process using coefficients drawn from standard
underwriting heuristics, so the resulting dataset behaves the way a real
bureau-scored portfolio would: meaningful, explainable signal, PLUS
realistic irreducible noise (no single feature perfectly determines the
outcome — if it did, a model hitting 0.99 AUC on it would be a red flag,
not an achievement).

Currency is INR to reflect a retail lending book in India.

Responsible AI note: no protected/demographic attributes (gender, marital
status, religion, caste, etc.) are generated or used anywhere in this
project. See src/config.py for the full rationale.
"""
import numpy as np
import pandas as pd

from src import config


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def generate_loan_portfolio(n_samples: int = config.N_SAMPLES,
                             seed: int = config.RANDOM_SEED,
                             stress_scenario: bool = False) -> pd.DataFrame:
    """Generate a synthetic loan-applicant portfolio.

    Parameters
    ----------
    n_samples : number of applicants to generate
    seed : RNG seed for reproducibility
    stress_scenario : if True, shifts the population toward a mild economic
        downturn (lower incomes, higher DTI/utilization/delinquency) — used
        to demonstrate portfolio stress-testing / PSI drift monitoring.
    """
    rng = np.random.default_rng(seed)

    # ---------------- applicant / employment attributes ----------------
    age = np.clip(rng.normal(38, 11, n_samples), 21, 70).astype(int)

    employment_type = rng.choice(
        ["Salaried", "Self-Employed", "Business Owner", "Contract/Freelance"],
        size=n_samples, p=[0.55, 0.20, 0.15, 0.10],
    )

    employment_length_years = np.clip(
        rng.exponential(6, n_samples) * (1 + (employment_type == "Salaried") * 0.25),
        0, 40,
    ).round(1)

    income_shock = 0.82 if stress_scenario else 1.0
    base_income = rng.lognormal(mean=10.62, sigma=0.50, size=n_samples)
    income_multiplier = np.select(
        [employment_type == "Business Owner", employment_type == "Self-Employed"],
        [1.35, 1.15], default=1.0,
    )
    monthly_income = np.clip(base_income * income_multiplier * income_shock, 12000, 500000).round(-2)
    annual_income = monthly_income * 12

    home_ownership = rng.choice(["Rented", "Mortgaged", "Owned"], size=n_samples, p=[0.45, 0.30, 0.25])
    residence_years = np.clip(rng.exponential(4, n_samples), 0, 30).round(1)
    num_dependents = rng.poisson(1.1, n_samples).clip(0, 6)

    # ---------------- credit bureau-style attributes ----------------
    credit_history_length_years = np.clip(
        rng.normal(8, 5, n_samples) + 0.15 * age, 0, 35
    ).round(1)

    num_open_accounts = rng.poisson(4, n_samples).clip(0, 20)
    num_credit_inquiries_6m = rng.poisson(1.3, n_samples).clip(0, 12)

    delinq_shock = 1.6 if stress_scenario else 1.0
    delinquencies_2yrs = rng.poisson(0.35 * delinq_shock, n_samples).clip(0, 12)
    public_records = rng.poisson(0.06, n_samples).clip(0, 4)
    bankruptcy_flag = (rng.random(n_samples) < 0.025).astype(int)

    util_shock = 12 if stress_scenario else 0
    credit_utilization_pct = np.clip(
        rng.beta(2, 5, n_samples) * 100 + delinquencies_2yrs * 2 + util_shock, 0, 100
    ).round(1)

    savings_balance = np.clip(
        rng.lognormal(mean=9.7, sigma=1.1, size=n_samples) - delinquencies_2yrs * 3000,
        0, None,
    ).round(-2)

    # ---------------- loan attributes ----------------
    loan_purpose = rng.choice(
        ["Debt Consolidation", "Home Improvement", "Vehicle", "Education",
         "Medical", "Wedding", "Business", "Personal/Other"],
        size=n_samples,
        p=[0.22, 0.14, 0.16, 0.09, 0.08, 0.10, 0.11, 0.10],
    )

    loan_term_months = rng.choice(
        [12, 24, 36, 48, 60, 84, 120], size=n_samples,
        p=[0.10, 0.18, 0.24, 0.18, 0.16, 0.09, 0.05],
    )

    purpose_mult = pd.Series(loan_purpose).map({
        "Debt Consolidation": 1.0, "Home Improvement": 1.4, "Vehicle": 1.1,
        "Education": 1.3, "Medical": 0.7, "Wedding": 1.2, "Business": 1.8,
        "Personal/Other": 0.8,
    }).to_numpy()

    loan_amount = np.clip(
        annual_income * rng.uniform(0.15, 0.9, n_samples) * purpose_mult / 1.2,
        50_000, 4_000_000,
    ).round(-3)

    interest_rate_pct = np.clip(
        10.5
        + 3.0 * (credit_utilization_pct / 100)
        + 1.2 * delinquencies_2yrs
        - 0.05 * credit_history_length_years
        + rng.normal(0, 1.2, n_samples),
        8.0, 26.0,
    ).round(2)

    r = interest_rate_pct / 1200.0
    n = loan_term_months
    emi = loan_amount * r * (1 + r) ** n / ((1 + r) ** n - 1)

    existing_monthly_debt = np.clip(
        monthly_income * rng.uniform(0.0, 0.35, n_samples), 0, None
    ).round(-2)

    front_end_dti = np.clip(emi / monthly_income, 0, 3).round(3)
    debt_to_income_ratio = np.clip((existing_monthly_debt + emi) / monthly_income, 0, 3).round(3)
    loan_to_income_ratio = np.clip(loan_amount / annual_income, 0, 20).round(3)

    df = pd.DataFrame({
        "applicant_id": [f"APP{100000 + i}" for i in range(n_samples)],
        "age": age,
        "employment_type": employment_type,
        "employment_length_years": employment_length_years,
        "monthly_income": monthly_income,
        "annual_income": annual_income,
        "home_ownership": home_ownership,
        "residence_years": residence_years,
        "num_dependents": num_dependents,
        "credit_history_length_years": credit_history_length_years,
        "num_open_accounts": num_open_accounts,
        "num_credit_inquiries_6m": num_credit_inquiries_6m,
        "delinquencies_2yrs": delinquencies_2yrs,
        "public_records": public_records,
        "bankruptcy_flag": bankruptcy_flag,
        "credit_utilization_pct": credit_utilization_pct,
        "savings_balance": savings_balance,
        "loan_purpose": loan_purpose,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "interest_rate_pct": interest_rate_pct,
        "existing_monthly_debt": existing_monthly_debt,
        "estimated_emi": emi.round(2),
        "front_end_dti": front_end_dti,
        "debt_to_income_ratio": debt_to_income_ratio,
        "loan_to_income_ratio": loan_to_income_ratio,
    })

    # ---------------- ground-truth default generating process ----------------
    z_dti = _z(df["debt_to_income_ratio"])
    z_util = _z(df["credit_utilization_pct"])
    z_delinq = _z(df["delinquencies_2yrs"])
    z_history = _z(df["credit_history_length_years"])

    logit = (
        -2.35
        + 1.05 * z_dti
        + 0.85 * z_delinq
        + 0.65 * z_util
        + 0.40 * _z(df["num_credit_inquiries_6m"])
        - 0.55 * z_history
        - 0.45 * _z(df["employment_length_years"])
        - 0.35 * _z(df["annual_income"] / df["loan_amount"])
        + 0.70 * df["bankruptcy_flag"]
        + 0.30 * _z(df["public_records"])
        - 0.25 * _z(df["savings_balance"])
        + 0.15 * _z(df["loan_to_income_ratio"])
        # Non-linear interaction effects: real underwriting risk compounds when
        # multiple bad signals co-occur, beyond a simple additive combination.
        # These are NOT exposed to the models as engineered features, so a
        # linear-in-raw-features model (logistic regression) is genuinely
        # mis-specified relative to this process, while tree ensembles can
        # recover the interaction automatically from splits — this is the
        # textbook reason gradient boosting tends to edge out plain logistic
        # regression on tabular risk data.
        + 0.35 * z_dti * z_util               # over-leveraged AND maxed-out revolving credit
        + 0.30 * z_delinq * (-z_history)       # a recent miss hurts more with a short track record
    )
    noise = rng.normal(0, 0.65, n_samples)  # irreducible randomness
    default_prob_true = _sigmoid(logit + noise)
    df["default"] = (rng.random(n_samples) < default_prob_true).astype(int)

    df = df.drop(columns=["annual_income"])  # redundant with monthly_income (x12)
    return df


if __name__ == "__main__":
    data = generate_loan_portfolio()
    data.to_csv(config.RAW_DATA_PATH, index=False)
    data.head(200).to_csv(config.DATA_RAW_DIR / "sample_loan_applications.csv", index=False)
    print(f"Generated {len(data):,} rows -> {config.RAW_DATA_PATH}")
    print(f"Default rate: {data['default'].mean():.2%}")
    print(data.dtypes)
