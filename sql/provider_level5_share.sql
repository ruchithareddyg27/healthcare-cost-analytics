-- Share of established-patient office visits billed at the top level (99215), per provider,
-- next to the specialty median and the average complexity (chronic conditions) of each provider's patients.
with visits as (
    select
        v.npi,
        count(*)                                                      as visits,
        count(*) filter (where v.cpt_code = '99215')                  as level5_visits,
        avg(m.condition_count)                                        as avg_patient_conditions
    from read_parquet('{data}/visits.parquet') v
    join read_parquet('{data}/members.parquet') m using (member_id)
    group by v.npi
)

select
    p.npi,
    p.specialty,
    v.visits,
    v.level5_visits,
    v.level5_visits / v.visits                                        as level5_share,
    median(v.level5_visits / v.visits) over (partition by p.specialty) as specialty_median_share,
    v.avg_patient_conditions,
    p.planted_outlier
from read_parquet('{data}/providers.parquet') p
join visits v using (npi)
order by level5_share desc
