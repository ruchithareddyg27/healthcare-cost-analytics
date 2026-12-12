"""Synthetic member, claims, admission and visit data for 2025.

The generator is driven by a known model, so the analyses can be checked against the truth:

* annual cost depends on age, sex, plan and chronic conditions (diabetes, hypertension, CHF, COPD, CKD,
  depression), with a heavy right tail from rare catastrophic events
* inpatient admissions are likelier with CHF, COPD and CKD; a 30-day readmission is likelier for CHF and COPD,
  after discharge to a skilled nursing facility, and **without a follow-up visit within 7 days**
* a handful of providers bill the top-level office visit (CPT 99215) far more often than their peers
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["diabetes", "hypertension", "chf", "copd", "ckd", "depression"]
# baseline prevalence at age 45; rises with age (except depression)
PREVALENCE = {"diabetes": 0.10, "hypertension": 0.22, "chf": 0.02, "copd": 0.04, "ckd": 0.04, "depression": 0.09}
COST_MULT = {"diabetes": 1.55, "hypertension": 1.20, "chf": 2.60, "copd": 1.90, "ckd": 2.10, "depression": 1.35}
PLANS = {"HMO-GOLD": 1.00, "PPO-SILVER": 1.08, "EPO-BRONZE": 0.92, "MCR-ADV": 1.10}
SPECIALTIES = ["Family Medicine", "Internal Medicine", "Cardiology", "Endocrinology", "Pulmonology", "Nephrology"]
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def generate(n_members: int = 20_000, n_providers: int = 400, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- members
    plan = rng.choice(list(PLANS), size=n_members, p=[0.32, 0.30, 0.18, 0.20])
    age = np.where(plan == "MCR-ADV", rng.integers(65, 92, n_members), rng.integers(0, 65, n_members))
    sex = rng.choice(["F", "M"], size=n_members)
    members = pd.DataFrame(
        {"member_id": [f"M{300000 + i}" for i in range(n_members)], "age": age, "sex": sex, "plan_code": plan}
    )
    age_factor = np.clip((age - 20) / 25, 0.15, 3.0)
    for cond, base in PREVALENCE.items():
        p = base if cond == "depression" else np.clip(base * age_factor, 0, 0.7)
        members[cond] = rng.random(n_members) < p
    members["condition_count"] = members[CONDITIONS].sum(axis=1)

    # ---------------------------------------------------------------- annual cost (true multiplicative model)
    mult = np.ones(n_members)
    for cond in CONDITIONS:
        mult *= np.where(members[cond], COST_MULT[cond], 1.0)
    mult *= np.vectorize(PLANS.get)(plan)
    mult *= np.where(sex == "F", 1.10, 1.0) * np.where(age < 18, 0.75, 1.0) * (1 + np.maximum(age - 40, 0) * 0.012)
    base_cost = 1900 * mult * rng.gamma(shape=1.4, scale=1 / 1.4, size=n_members)
    catastrophic = rng.random(n_members) < 0.006 * (1 + members["condition_count"])
    base_cost += catastrophic * rng.lognormal(mean=11.0, sigma=0.6, size=n_members)
    members["annual_allowed"] = np.round(base_cost, 2)

    # ---------------------------------------------------------------- providers
    providers = pd.DataFrame(
        {
            "npi": [str(1_400_000_000 + i * 104729) for i in range(n_providers)],
            "specialty": rng.choice(SPECIALTIES, size=n_providers, p=[0.34, 0.26, 0.12, 0.08, 0.10, 0.10]),
        }
    )
    level5_rate = np.clip(rng.normal(0.12, 0.03, n_providers), 0.02, 0.30)
    outliers = rng.choice(n_providers, size=6, replace=False)
    level5_rate[outliers] = rng.uniform(0.38, 0.55, size=6)  # planted upcoding pattern
    providers["true_level5_rate"] = np.round(level5_rate, 3)
    providers["planted_outlier"] = False
    providers.loc[outliers, "planted_outlier"] = True

    # ---------------------------------------------------------------- office visits (E/M levels)
    visits_per_member = rng.poisson(1.5 + 0.9 * members["condition_count"].to_numpy())
    member_idx = np.repeat(np.arange(n_members), visits_per_member)
    prov_idx = rng.integers(0, n_providers, size=member_idx.size)
    p5 = level5_rate[prov_idx]
    u = rng.random(member_idx.size)
    code = np.where(u < p5, "99215", np.where(u < p5 + 0.45, "99214", np.where(u < p5 + 0.85, "99213", "99212")))
    visit_day = rng.integers(0, 365, size=member_idx.size)
    visits = pd.DataFrame(
        {
            "member_id": members["member_id"].to_numpy()[member_idx],
            "npi": providers["npi"].to_numpy()[prov_idx],
            "cpt_code": code,
            "visit_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(visit_day, unit="D"),
        }
    )

    # ---------------------------------------------------------------- inpatient admissions + readmissions
    risk = (
        0.03
        + 0.25 * members["chf"]
        + 0.15 * members["copd"]
        + 0.10 * members["ckd"]
        + 0.02 * members["condition_count"]
        + 0.04 * (members["age"] >= 75)
    ).to_numpy()
    n_index = rng.poisson(risk)
    rows = []
    for i in np.flatnonzero(n_index):
        m = members.iloc[i]
        for _ in range(n_index[i]):
            admit = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 330)))
            los = int(max(1, rng.gamma(2.0, 2.2 + 1.5 * (m["chf"] or m["copd"]))))
            discharge = admit + pd.Timedelta(days=los)
            disposition = rng.choice(["home", "home_health", "snf"], p=[0.62, 0.23, 0.15])
            followup_7d = rng.random() < (0.58 if disposition != "snf" else 0.35)
            logit = (
                -2.3
                + 0.75 * m["chf"]
                + 0.45 * m["copd"]
                + 0.30 * m["ckd"]
                + 0.10 * m["condition_count"]
                + 0.45 * (disposition == "snf")
                + 0.15 * (disposition == "home_health")
                - 0.65 * followup_7d
                + 0.012 * (m["age"] - 60)
            )
            readmit = rng.random() < 1 / (1 + np.exp(-logit))
            rows.append(
                {
                    "member_id": m["member_id"],
                    "admit_date": admit,
                    "discharge_date": discharge,
                    "length_of_stay": los,
                    "discharge_disposition": disposition,
                    "followup_within_7d": followup_7d,
                    "allowed": round(float(rng.lognormal(9.6, 0.5)), 2),
                }
            )
            if readmit:
                re_admit = discharge + pd.Timedelta(days=int(rng.integers(1, 31)))
                re_los = int(max(1, rng.gamma(2.0, 2.5)))
                rows.append(
                    {
                        "member_id": m["member_id"],
                        "admit_date": re_admit,
                        "discharge_date": re_admit + pd.Timedelta(days=re_los),
                        "length_of_stay": re_los,
                        "discharge_disposition": rng.choice(["home", "home_health", "snf"], p=[0.5, 0.3, 0.2]),
                        "followup_within_7d": bool(rng.random() < 0.5),
                        "allowed": round(float(rng.lognormal(9.8, 0.5)), 2),
                    }
                )
    admissions = pd.DataFrame(rows).sort_values(["member_id", "admit_date"]).reset_index(drop=True)
    admissions.insert(0, "admission_id", [f"A{900000 + i}" for i in range(len(admissions))])

    return {"members": members, "providers": providers, "visits": visits, "admissions": admissions}


def write(out: Path = DATA_DIR, **kwargs) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    tables = generate(**kwargs)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    return {name: len(df) for name, df in tables.items()}


def ensure_data(out: Path = DATA_DIR) -> Path:
    if not (out / "members.parquet").exists():
        write(out)
    return out


if __name__ == "__main__":
    print(write())
