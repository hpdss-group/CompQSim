#!/usr/bin/env python3
"""Descriptive postprocessing of frozen dither evidence; no new device work."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import dither_quantization as dq


def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args();p=a.directory
    summary=json.loads((p/'summary.json').read_text());probes=[]
    for f in sorted(p.glob('*.conditional.json')):
        r=json.loads(f.read_text());saved=np.load(p/f"{r['case']}.frozen.npz")
        before=saved['before'];delta,guard=dq.delta_for(before.view(np.float32),r['epsilon'],'guarded')
        nominal_var=delta*delta*r['old_error_energy']/3
        observed_var=r['dither_cross_std']**2
        probes.append(dict(case=r['case'],samples=r['samples'],native_cross=r['native_deterministic_cross'],
            mean_cross=r['dither_cross_mean'],standard_error=r['dither_cross_standard_error'],
            mean_over_standard_error=r['dither_cross_mean']/r['dither_cross_standard_error'],
            delta=delta,guard=guard,old_error_energy=r['old_error_energy'],
            nominal_continuous_uniform_cross_variance=nominal_var,observed_cross_variance=observed_var,
            observed_to_nominal_variance=observed_var/nominal_var,
            abs_violating_scalars=sum(x['abs_violating_scalars'] for x in r['results'])))
    rows=[json.loads(f.read_text()) for f in p.glob('*.e*.s*.json')]
    cohorts=[]
    for mode in ['native_pfpl','naive','guarded']:
        rr=[r for r in rows if r['mode']==mode]
        ratios=np.array([r['cross_over_defect_energy'] for r in rr]);angle=np.array([r['angle_squared_over_rss'] for r in rr])
        cohorts.append(dict(mode=mode,trajectories=len(rr),minimum_H=min(r['H'] for r in rr),
            H_failed=sum(not r['H_pass'] for r in rr),abs_violating_scalars=sum(r['abs_violating_scalars'] for r in rr),
            final_cross_over_defect_energy=dict(mean=float(ratios.mean()),p05=float(np.quantile(ratios,.05)),p95=float(np.quantile(ratios,.95)),minimum=float(ratios.min()),maximum=float(ratios.max())),
            angle_squared_over_rss=dict(mean=float(angle.mean()),p05=float(np.quantile(angle,.05)),p95=float(np.quantile(angle,.95)),minimum=float(angle.min()),maximum=float(angle.max())),
            total_zero_codec_blocks=sum(t['zero_blocks'] for r in rr for t in r['trace']),
            total_native_codec_blocks=sum(t['native_blocks'] for r in rr for t in r['trace']),
            stages=len(rr)*12))
    grid=[]
    for case in sorted({r['case'] for r in rows}):
        for mode in ['native_pfpl','naive','guarded']:
            candidates=[r for r in summary['results'] if r['case']==case and r['mode']==mode and r['H_failures']==0 and r['abs_violating_scalars']==0]
            best=min(candidates,key=lambda r:r['mean_packet_bytes']) if candidates else None
            grid.append(dict(case=case,mode=mode,best_observed_feasible_point=best,
                scope='posthoc three-grid readout with all observed seeds H>=.999; not optimized same-H validation'))
    out=dict(status='COMPLETE',conditional_probes=probes,cohorts=cohorts,observed_H_feasible_grid=grid,
        theory_scope='Delta^2||Eold||^2/3 is the ideal continuous independent scalar-uniform Var(C); finite discrete PRNG and floating arithmetic are measured deviations, not proven conditional bounds',
        inference_scope='64 draws per frozen input; means and standard errors are descriptive, no rare-event or online guarantee',
        zero_scope='zero codec index packets still regenerate/subtract dither; no skip mask or skip-conditioning')
    (p/'statistics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'variance_ratios':[r['observed_to_nominal_variance'] for r in probes],
        'mean_SE_ratios':[r['mean_over_standard_error'] for r in probes], 'cohorts':cohorts},indent=2))


if __name__=='__main__':main()
