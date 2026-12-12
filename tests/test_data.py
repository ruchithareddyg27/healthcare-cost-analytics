import pandas as pd
import pytest

from cost_analytics.data import CONDITIONS, generate
from cost_analytics.sql import query


def test_generator_is_deterministic():
    a, b = generate(n_members=500, n_providers=40), generate(n_members=500, n_providers=40)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_generated_tables_are_consistent():
    t = generate(n_members=2000, n_providers=60)
    members, providers, visits, adm = t["members"], t["providers"], t["visits"], t["admissions"]
    assert members.member_id.is_unique and providers.npi.is_unique
    assert set(visits.member_id) <= set(members.member_id)
    assert set(visits.npi) <= set(providers.npi)
    assert set(adm.member_id) <= set(members.member_id)
    assert (adm.discharge_date >= adm.admit_date).all()
    assert members[CONDITIONS].dtypes.eq(bool).all()
    assert (members.plan_code.eq("MCR-ADV") == members.age.ge(65)).all()
    assert providers.planted_outlier.sum() > 0


def test_member_cost_profile_reconciles_to_source(tmp_path):
    from cost_analytics.data import write

    write(tmp_path, n_members=1500, n_providers=50)
    profile = query("member_cost_profile", data_dir=tmp_path)
    members = pd.read_parquet(tmp_path / "members.parquet")
    adm = pd.read_parquet(tmp_path / "admissions.parquet")
    assert len(profile) == len(members) == 1500
    assert profile.member_id.is_unique
    assert profile.annual_allowed.sum() == pytest.approx(members.annual_allowed.sum())
    assert profile.admissions.sum() == len(adm)
    assert profile.inpatient_allowed.sum() == pytest.approx(adm.allowed.sum())
    assert profile.cost_percentile.between(0, 1).all()


def test_provider_level5_share_matches_a_pandas_recount(tmp_path):
    from cost_analytics.data import write

    write(tmp_path, n_members=1500, n_providers=50)
    prov = query("provider_level5_share", data_dir=tmp_path).set_index("npi")
    visits = pd.read_parquet(tmp_path / "visits.parquet")
    recount = visits.assign(l5=visits.cpt_code.eq("99215")).groupby("npi").l5.agg(["sum", "size"])
    common = prov.index.intersection(recount.index)
    assert len(common) == len(prov)
    assert (prov.loc[common, "visits"] == recount.loc[common, "size"]).all()
    assert (prov.loc[common, "level5_visits"] == recount.loc[common, "sum"]).all()
