#!/usr/bin/env python3
"""Summarize all frozen arms, including regressions and H failures."""
import argparse,json
from pathlib import Path
import square_sum_native_ab as b
ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);args=ap.parse_args();out=args.directory
rows=json.loads((out/'summary.json').read_text())['rows'];by={(r['case'],r['label']):r for r in rows}
comparisons=[]
for case in dict.fromkeys(r['case'] for r in rows):
 if any((case,label) not in by for label in ['cap2','lambda1','dynamic']):continue
 d=by[case,'dynamic'];entry=dict(case=case,dynamic_ratio=d['compression_ratio'],dynamic_ms=d['median_wall_ms'],dynamic_H_min=d['H_min'])
 for base in ['cap2','lambda1']:
  a=by[case,base];entry[base]=dict(ratio=a['compression_ratio'],ms=a['median_wall_ms'],H_min=a['H_min'],
   packet_change_pct=100*(d['serialized_bytes_mean']/a['serialized_bytes_mean']-1),time_change_pct=100*(d['median_wall_ms']/a['median_wall_ms']-1),
   rejections=sum(not t['accepted'] for t in a['all_trials_last_repeat']))
 entry['dynamic_rejections']=sum(not t['accepted'] for t in d['all_trials_last_repeat']);comparisons.append(entry)
b.save(out/'comparison.json',dict(points=len(rows),formal_samples=sum(len(r['samples']) for r in rows),comparisons=comparisons,
 H_min=min(r['H_min'] for r in rows),H_failed_points=sum(r['status']!='success' for r in rows),
 limitations='Five deliberately selected exploratory cases only. Heuristic constants frozen beforehand. No universal or probabilistic guarantee. All packet/time regressions retained.'))
print(json.dumps(comparisons,indent=2))
