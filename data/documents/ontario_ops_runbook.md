# Ontario Refill Operations Runbook

**Region:** Ontario  
**Owner:** Pharmacy Operations  
**Last updated:** 2025-05-10

## Monitoring Refill Eligibility Drops

When weekly eligibility rate drops more than 3 percentage points:

1. Check OHIP batch validation latency (target < 2s p95).
2. Review denial reason distribution — D-02 (coverage lapse) often spikes after long weekends.
3. Compare feature store `days_since_last_fill` and `coverage_valid` aggregates by store cluster.
4. Inspect open incidents tagged `refill` + `Ontario`.

## Known Incident Patterns

- **Holiday weekends:** Temporary D-02 spikes; usually self-correct within 72h.
- **Formulary updates:** D-03 increases for 5–7 days post-update.
- **Migration windows:** Identity verification failures elevate D-04 for 48h.

## Contact

Escalate to `@pharmacy-ops-oncall` if eligibility < 85% for 2+ consecutive days.
