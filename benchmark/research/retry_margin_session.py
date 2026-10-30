#!/usr/bin/env python3
"""Use the unchanged stage-norm pidfd reservation and watchdog for local retry margin."""
from pathlib import Path

import retry_margin_native as bench
import stage_norm_session as shared

_launch_owned = shared.launch_owned


def launch_owned(argv, dest, control, env, timeout, check):
    # The frozen lifecycle has one fixed scientific-runner entrypoint. Replace
    # only that entrypoint; preflight, child registration and watchdogs remain
    # the original implementation, including cleanup before worker release.
    old = str(Path(__file__).with_name('stage_norm_native.py').resolve())
    if dest.name == '999-experiment':
        bench.require(len(argv)>2 and argv[2]==old,'unexpected experiment launch entrypoint')
        argv = list(argv)
        argv[2] = str(Path(__file__).with_name('retry_margin_native.py').resolve())
    return _launch_owned(argv,dest,control,env,timeout,check)


def main():
    shared.bench = bench
    shared.SELF = Path(__file__).resolve()
    shared.launch_owned = launch_owned
    return shared.main()


if __name__ == '__main__':
    raise SystemExit(main())
