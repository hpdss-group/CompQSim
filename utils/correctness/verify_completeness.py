#!/usr/bin/env python3
"""分片调度的完整性检查(verify_baseline.sh 调用;亦可独立用于故障注入测试)。

按构建分别核对每遍记录:与 matrix.txt(唯一矩阵定义的产物)双向对账——
每例出现且仅出现一次、无 RUN_FAIL 行、所有 SHARD 尾行 rc=0、每例实际退出
状态符合预期(退出码检查在 run_shard 内做,此处复核 RUN_FAIL 与 SHARD 汇总)。
注意:这不是冻结比对器——数值正确性由 verify_baseline.sh 内嵌的原比对器
负责;本检查通过后比对器才会运行。

用法: verify_completeness.py <run_dir> rel [prof]
输入: <run_dir>/matrix.txt(每行 kind|qasm|codec|eb|b|g|flags)
      <run_dir>/logs/<pass>_<family>.txt(shard 日志:OK/REJECT/RUN_FAIL/CASE_MS/SHARD 行)
退出码: 0 = 每遍记录齐全且干净; 1 = 任何缺例/重例/多余/RUN_FAIL/shard 失败。
"""
import os
import re
import sys


def effective_b(b_arg, case):
    """与 utils/correctness/baseline_dump.cpp 的打印口径一致:b=0 时打印生效块宽 min(n,16)。"""
    m = re.search(r"_(\d+)q\.qasm$", case)
    n = int(m.group(1)) if m else 0
    return str(min(n, 16)) if b_arg == "0" else b_arg


def expected_from_matrix(path):
    exp = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        kind, qasm, codec, eb, b, g, flags = line.split("|")
        case = os.path.basename(qasm)
        # REJECT 行无 codec/b/g 字段,键只用 (kind, case);OK 用全键(打印口径)。
        if kind == "reject":
            key = ("REJECT", case)
        else:
            key = ("OK", case, codec, effective_b(b, case), g)
        exp[key] = exp.get(key, 0) + 1
    return exp


def actual_from_logs(run_dir, prefix):
    act, fails, shard_bad, shard_seen, rc_list = {}, [], [], 0, []
    logdir = os.path.join(run_dir, "logs")
    for name in sorted(os.listdir(logdir)):
        if not name.startswith(prefix + "_") or not name.endswith(".txt"):
            continue
        shard_seen += 1
        for line in open(os.path.join(logdir, name)):
            line = line.strip()
            if line.startswith("RUN_FAIL"):
                fails.append(name + ": " + line)
                continue
            m = re.match(r"OK case=(\S+) (.*)", line)
            if m:
                f = dict(kv.split("=", 1) for kv in m.group(2).split())
                key = ("OK", m.group(1), f.get("codec"), f.get("b"), f.get("g"))
                act[key] = act.get(key, 0) + 1
                continue
            m = re.match(r"REJECT case=(\S+) kind=(\S+)", line)
            if m:
                key = ("REJECT", m.group(1))
                act[key] = act.get(key, 0) + 1
                continue
            m = re.match(r"CASE_MS .* rc=(\S+)", line)
            if m:
                rc_list.append(m.group(1))
                continue
            m = re.match(r"SHARD task=(\S+) dev=(\S+) rc=(\S+)", line)
            if m:
                if m.group(3) != "0":
                    shard_bad.append(name + ": " + line)
                shard_seen -= 1  # 尾行不计为待核对项
    return act, fails, shard_bad, shard_seen, rc_list


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    run_dir, passes = sys.argv[1], sys.argv[2:]
    exp_all = expected_from_matrix(os.path.join(run_dir, "matrix.txt"))
    all_ok = True
    for prefix, label in (("rel", "release"), ("prof", "profiling")):
        if prefix not in passes:
            continue
        act, fails, shard_bad, missing_footer, rc_list = actual_from_logs(run_dir, prefix)
        n_ok = sum(v for k, v in act.items() if k[0] == "OK")
        n_rej = sum(v for k, v in act.items() if k[0] == "REJECT")
        e_ok = sum(v for k, v in exp_all.items() if k[0] == "OK")
        e_rej = sum(v for k, v in exp_all.items() if k[0] == "REJECT")
        for k in sorted(set(exp_all) | set(act), key=str):
            if exp_all.get(k, 0) != act.get(k, 0):
                print(f"completeness[{label}]: case {k}: expected {exp_all.get(k, 0)}x, "
                      f"found {act.get(k, 0)}x")
                all_ok = False
        for line in fails:
            print(f"completeness[{label}]: {line}")
            all_ok = False
        for line in shard_bad:
            print(f"completeness[{label}]: shard failed: {line}")
            all_ok = False
        if missing_footer:
            print(f"completeness[{label}]: {missing_footer} shard log(s) missing SHARD footer "
                  "(interrupted?)")
            all_ok = False
        # 退出码分布交叉核对:每遍应为 84×rc=0(正常例)+1×rc=3(拒绝例)。
        want = {"0": e_ok, "3": e_rej}
        got = {}
        for v in rc_list:
            got[v] = got.get(v, 0) + 1
        if got != want:
            detail = ", ".join(f"rc={k}×{v}" for k, v in sorted(got.items(), key=str))
            print(f"completeness[{label}]: rc distribution mismatch: expected "
                  f"rc=0×{e_ok}+rc=3×{e_rej}, got {detail or 'no CASE_MS lines'}")
            all_ok = False
        print(f"completeness[{label}]: records OK={n_ok}/{e_ok} REJECT={n_rej}/{e_rej}")
    if not all_ok:
        print("verify_baseline: COMPLETENESS FAIL (not running frozen comparator)")
        return 1
    print("verify_baseline: completeness OK (per-pass records complete, no RUN_FAIL, "
          "shard exits clean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
