# Incident Report — Ontario Eligibility Dip (Week 20, 2025)

**Incident ID:** INC-REF-2025-1842  
**Region:** Ontario  
**Severity:** S2  
**Status:** Resolved

## Summary

Refill eligibility rate in Ontario decreased from 91.2% to 87.4% between May 12–18, 2025.

## Root Cause

OHIP eligibility batch API experienced elevated latency (p95 8.2s vs SLA 2s), causing timeout-based denials coded as D-02 (coverage lapse). Not an actual coverage policy change.

## Remediation

- Scaled validation workers + increased timeout buffer (May 16).
- Backfilled affected profiles (12,400 patients).
- Eligibility recovered to 90.8% by May 19.

## Lessons Learned

Feature store metric `ohip_validation_latency_p95` should trigger proactive alerts before customer-facing eligibility drops.
