#!/usr/bin/env python3
"""Reuse the frozen response audit with an isolated local retry-margin oracle.

The angular ledger remains strict q=.98 for every arm. Each private module has
its own retry_scale function, leaving the original response audit untouched.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

LABELS=('margin98','margin92','margin90')
PERCENT=dict(margin98=98,margin92=92,margin90=90)
_MODULES={}


def retry_scale(angle,lower,upper,corrected,margin,gain_lower,gain_upper,delta,percent):
    # This is the same independently recomputed 48-step geometry used in the
    # response audit. Only the interior coefficient varies; q stays .98.
    def feasible(local):
        total=math.hypot(angle,local)/.98
        lo,hi=lower+gain_lower,upper+gain_upper
        if total>=math.pi/2:
            return False
        projected=lo+2*math.log(math.cos(total))
        lower_pass=projected>math.log1p(-delta) if delta>0 else projected>=0
        return lower_pass and hi<=math.log1p(delta)
    if corrected<=margin or feasible(corrected) or not feasible(margin):
        return None
    sine=math.sin(corrected-margin)
    if not (sine>0 and math.isfinite(sine)):
        return None
    lo,hi=0.,1.
    for _ in range(48):
        mid=lo+(hi-lo)*.5
        local=math.asin(min(1.,max(0.,mid*sine)))+margin
        if feasible(local):lo=mid
        else:hi=mid
    return (percent/100.)*lo


def private_audit(percent):
    if percent not in _MODULES:
        path=Path(__file__).with_name('response_audit.py')
        spec=importlib.util.spec_from_file_location('_retry_margin_response_'+str(percent),path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.retry_scale=lambda *args:retry_scale(*args,percent)
        _MODULES[percent]=module
    return _MODULES[percent]


def audit_record(record,label,case,return_code):
    if label not in PERCENT:
        raise ValueError('unknown local retry margin arm')
    percent=PERCENT[label]
    if record['config'].get('research_fidelity_compensated_retry_percent')!=percent:
        raise ValueError('local retry margin config mismatch')
    row=private_audit(percent).audit_record(record,'dual98',case,return_code)
    row.update(label=label,local_retry_percent=percent)
    return row
