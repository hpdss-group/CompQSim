#!/usr/bin/env python3
"""Compare two BMQSim summary.json files and print per-case timing deltas.

Usage:
    python3 diff_summary.py OLD/summary.json NEW/summary.json [--fail-over PCT]

Records are keyed by case id (``ghz_n24``) or repeat id (``ghz_n24__r02``).
Exit code 2 when any passed case slows down by more than PCT percent
(default: disabled). Informational by default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f'{path}: expected a JSON object keyed by case id')
    return data


def fmt_ms(value) -> str:
    return 'n/a' if value is None else f'{value:.1f}'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('--fail-over', type=float, metavar='PCT', default=None,
                        help='exit 2 when any passed case slows down more than PCT percent')
    args = parser.parse_args()

    old, new = load(args.old), load(args.new)
    keys = sorted(set(old) | set(new))

    regressions = []
    print(f'{"case":<24} {"status":<20} {"sim_old":>10} {"sim_new":>10} {"delta":>9} {"ratio":>7}')
    for key in keys:
        a, b = old.get(key), new.get(key)
        status_a = (a or {}).get('status', 'MISSING')
        status_b = (b or {}).get('status', 'MISSING')
        status = status_a if status_a == status_b else f'{status_a}->{status_b}'
        sim_a = (a or {}).get('simulation_ms')
        sim_b = (b or {}).get('simulation_ms')
        if sim_a is not None and sim_b is not None:
            delta = sim_b - sim_a
            ratio = sim_b / sim_a if sim_a else float('inf')
            delta_s = f'{delta:+.1f}'
            ratio_s = f'{ratio:.3f}'
            if delta > 0 and args.fail_over is not None and ratio * 100 - 100 > args.fail_over \
                    and status_a == status_b == 'passed':
                regressions.append(key)
        else:
            delta_s = ratio_s = '-'
        print(f'{key:<24} {status:<20} {fmt_ms(sim_a):>10} {fmt_ms(sim_b):>10} {delta_s:>9} {ratio_s:>7}')

    passed_new = sum(r.get('status') == 'passed' for r in new.values())
    passed_old = sum(r.get('status') == 'passed' for r in old.values())
    print(f'\npassed: {passed_old} -> {passed_new} of {len(old)} / {len(new)} records')
    if regressions:
        print(f'slowdown > {args.fail_over}%: {", ".join(regressions)}')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
