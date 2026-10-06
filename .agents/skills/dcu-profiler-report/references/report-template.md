# DCU Profile Digest 模板

```markdown
### DCU Profile Digest: <operator> @ <version>

Environment
- project root:
- Repo commit:
- GPU / gfx:
- Device status command:
- Selected HIP_VISIBLE_DEVICES:
- HCU utilization / VRAM before run:
- DTK package / compiler / HIP runtime / PyTorch / profiler versions:
- Build command:
- Benchmark command:
- Shape / dtype:
- Baseline or parent profile:
- Candidate profile:
- Artifacts:

Headline
- Bottleneck class:
- Dominant time sink or hotspot:
- Confidence: High | Medium | Low
- Why this profile is valid:

Evidence
| Signal | Baseline | Candidate | Delta | Interpretation |
|---|---:|---:|---:|---|
| <metric/log line> | <value> | <value> | <delta> | <meaning> |

Profiler Hotspots
- <kernel/API/copy/config branch>: <measured signal> -> <meaning>

Deep Analysis Artifacts
- Selected profiler and raw format:
- Target counters (if collected):
- SQTT raw format and matching viewer (if collected):
- Target-supported disassembler:
- code-object resource usage:
- LDS/register/occupancy:

Counter / ISA Analysis
- Counter source:
- Hot instruction window:
- Suspected codegen or resource issue:
- Instruction-level or launch-level edit:

Inference Chain
1. Measured signal:
2. Likely mechanism:
3. Why other hypotheses are weaker:
4. Risk:
5. Validation command after edit:

Next Edit
- <exactly one concrete project code, binding, config, or benchmark edit>
```


[主工作流](../SKILL.md)。
