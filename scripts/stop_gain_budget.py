"""Bound a single cached-data training allocation inside the carried USD70 cap."""
import math
from scripts.audit_compare_study import require


def guard(prior, hourly, failed_reserve=0.):
    require(math.isfinite(prior+hourly+failed_reserve) and 68. <= prior < 70.
        and 1. <= hourly <= 1.1 and failed_reserve >= 0., 'Invalid carried training account')
    reserve = .30; shutdown = 120
    available = math.floor((70.-prior-reserve-failed_reserve)/hourly*3600)-shutdown
    seconds = min(2200, available)
    require(seconds >= 2000, 'Insufficient allowance for all five models and safe export')
    return dict(prior_closed_planning_usd=prior, project_total_limit_usd=70., allowance_reset=False,
        hourly_guard_usd=hourly, storage_network_reserve_usd=reserve, failed_request_reserve_usd=failed_reserve,
        provider_seconds_limit=seconds, guest_seconds_limit=min(1760, seconds-440),
        shutdown_cushion_seconds=shutdown,
        worst_cumulative_planning_usd=prior+reserve+failed_reserve+(seconds+shutdown)*hourly/3600)
