-- One row per member: annual allowed cost, cost percentile, inpatient use and the cost decile.
with admits as (
    select member_id, count(*) as admissions, sum(allowed) as inpatient_allowed
    from read_parquet('{data}/admissions.parquet')
    group by member_id
)

select
    m.*,
    coalesce(a.admissions, 0)                                         as admissions,
    coalesce(a.inpatient_allowed, 0)                                  as inpatient_allowed,
    percent_rank() over (order by m.annual_allowed)                   as cost_percentile,
    ntile(10) over (order by m.annual_allowed)                        as cost_decile
from read_parquet('{data}/members.parquet') m
left join admits a using (member_id)
