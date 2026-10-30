#!/usr/bin/env python3
"""Audit and summarize the deduplicated fixed-cap2 native RSS evidence."""
import argparse
import json
import math
from pathlib import Path
import statistics
import square_sum_native_ab as b

ROOT=b.ROOT

def pair_rows(rows,scope):
    by={}
    for r in rows:
        if 'cap' in r and r['cap']!=2:continue
        key=(r['case'],r['variant'])
        b.require(key not in by,'duplicate case/arm within panel')
        by[key]=r
    result=[]
    for case in dict.fromkeys(r['case'] for r in rows):
        a=by[(case,'triangle')];c=by[(case,'square_sum')]
        b.require(a['stages']==c['stages'],'different planner stages')
        result.append(dict(case=case,family=a['family'],stages=a['stages'],scope=scope,
            triangle_ratio=a['compression_ratio'],square_sum_ratio=c['compression_ratio'],
            packet_change_pct=100*(c['serialized_bytes_mean']/a['serialized_bytes_mean']-1),
            triangle_ms=a['median_wall_ms'],square_sum_ms=c['median_wall_ms'],
            time_change_pct=100*(c['median_wall_ms']/a['median_wall_ms']-1),
            triangle_H_min=a['H_min'],square_sum_H_min=c['H_min'],
            triangle_H_pass=a['status']=='success',square_sum_H_pass=c['status']=='success',
            triangle_rejections=[s['codec_work']['rejected_trials'] for s in a['samples']],
            square_sum_rejections=[s['codec_work']['rejected_trials'] for s in c['samples']],
            triangle_exact=[s['codec_work']['accepted_exact_trials'] for s in a['samples']],
            square_sum_exact=[s['codec_work']['accepted_exact_trials'] for s in c['samples']]))
    return result


def aggregate(rows):
    a=[r['packet_change_pct'] for r in rows]
    return dict(circuits=len(rows),rss_H_failed_circuits=sum(not r['square_sum_H_pass'] for r in rows),
        triangle_H_failed_circuits=sum(not r['triangle_H_pass'] for r in rows),
        packet_smaller=sum(x<0 for x in a),packet_larger=sum(x>0 for x in a),packet_equal=sum(x==0 for x in a),
        smaller_over_1pct=sum(x<-1 for x in a),larger_over_1pct=sum(x>1 for x in a),within_1pct=sum(abs(x)<=1 for x in a),
        median_packet_change_pct=statistics.median(a),
        geometric_packet_change_pct=100*(math.exp(statistics.mean(math.log1p(x/100) for x in a))-1),
        median_time_change_pct=statistics.median(r['time_change_pct'] for r in rows),
        square_sum_min_H=min(r['square_sum_H_min'] for r in rows),triangle_min_H=min(r['triangle_H_min'] for r in rows))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args();p=a.directory.resolve()
    complete=json.loads((p/'completion.json').read_text());b.require(complete['status']=='COMPLETE','matrix incomplete')
    m=json.loads((p/'manifest.json').read_text());d=json.loads((p/'summary.json').read_text());rows=d['rows']
    b.require(len(rows)==36 and len(m['cases'])==18,'new matrix size')
    b.require(b.sha(ROOT/'benchmark/research/square_sum_expanded_native.py')==m['source_sha256'],'driver changed')
    b.require(b.sha(Path(b.__file__))==m['base_validator_sha256'],'validator changed')
    b.require(b.sha(m['exporter'])==m['exporter_sha256'],'exporter changed')
    for variant,i in m['runners'].items():
        b.require(b.sha(i['path'])==i['sha256'],'runner changed')
        cache=Path(i['path']).with_name('CMakeCache.txt')
        b.require(b.sha(cache)==i['cache_sha256'],'runner cache changed')
    for c in m['cases']:
        b.require(b.sha(c['qasm'])==c['qasm_sha256'],'QASM changed')
        b.require(b.sha(c['reference'])==c['reference_sha256'],'reference changed')
        b.require(Path(c['reference']).stat().st_size==16*(1<<24),'reference size')
        b.require(c['reference_metadata']['identity']['exporter_sha256']==m['exporter_sha256'],'reference exporter identity')
        b.require(c['reference_metadata']['identity']['qasm_sha256']==c['qasm_sha256'],'reference QASM identity')
        for variant in ['triangle','square_sum']:
            log=p/'runs'/c['case']/variant/'runner.jsonl'
            record=b.read_runner_record(log,'')
            row=next(r for r in rows if r['case']==c['case'] and r['variant']==variant)
            rebuilt=b.validate_result(record,c,variant,row['return_code'])
            for key in ['samples','accepted_trace_last_repeat','compression_ratio','median_wall_ms','H_min']:
                b.require(rebuilt[key]==row[key],'saved summary differs from raw result')
    new_pairs=pair_rows(rows,'new')
    old_rows=[];old_cases=[]
    for sub in ['expanded-01','supplement-01']:
        oldp=ROOT/'build/research-growth-cap'/sub
        old_rows += [r for r in json.loads((oldp/'summary.json').read_text())['rows'] if r['cap']==2]
        om=json.loads((oldp/'manifest.json').read_text())
        old_cases += om['cases'] if 'cases' in om else [om['case']]
    old_pairs=pair_rows(old_rows,'previous')
    b.require(not {c['qasm_sha256'] for c in m['cases']} & {c['qasm_sha256'] for c in old_cases},'new hashes overlap old')
    b.require(not {r['case'] for r in new_pairs} & {r['case'] for r in old_pairs},'new cases overlap old')
    primary=[r for r in old_pairs+new_pairs if r['stages']>=3]
    diagnostic=[r for r in old_pairs+new_pairs if r['stages']<3]
    b.require(len(primary)==30 and len(diagnostic)==1,'deduplicated case count')
    report=dict(status='COMPLETE',new_circuits=18,new_points=36,new_formal_samples=108,
        primary_cumulative_circuits=30,primary_cumulative_formal_samples=180,
        diagnostic_circuits=1,diagnostic_formal_samples=6,
        new_aggregate=aggregate(new_pairs),cumulative_aggregate=aggregate(primary),
        new_by_family={f:aggregate([r for r in new_pairs if r['family']==f]) for f in ['QAOA','QFT','VQE']},
        cumulative_by_family={f:aggregate([r for r in primary if r['family']==f]) for f in ['QAOA','QFT','VQE']},
        new_pairs=new_pairs,cumulative_primary=primary,diagnostic=diagnostic,
        timing_scope='within-circuit same-card native simulate median of 3, external full-state H excluded',
        packet_scope='complete serialized FP32 complex final state including envelopes and ABS fields',
        population_scope='selected distinct QASM circuits, not a random population sample or failure probability estimate')
    b.save(p/'report.json',report)
    b.save(p/'final-audit.json',dict(status='PASS',new_points=36,new_formal_samples=108,
        reference_and_binary_hashes_match=True,raw_record_summaries_reproduced=True,
        distinct_new_qasm_hashes=18,primary_cumulative_distinct_cases=30,auditor_sha256=b.sha(__file__)))
    print(json.dumps({k:v for k,v in report.items() if k not in ['new_pairs','cumulative_primary','diagnostic']},indent=2))


if __name__=='__main__':main()
