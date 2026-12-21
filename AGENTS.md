## Repository Guidelines

Before running any performance benchmarks, always check whether other workloads or processes are using the target nodes. Avoid nodes with active workloads and select idle nodes to ensure reliable and reproducible measurements.

### Skills

The `.agents/skills/` directory contains structured guides for common repository tasks. Skills are mandatory context, not optional reference material.

For every task, follow this order:

1. **Inspect the relevant artifact first.** Read the commit, PR, error log, source file, test output, or other material involved in the task before reasoning about it.

2. **Load the relevant skill.** Identify the applicable skill from `.agents/skills/` and read its `SKILL.md`.

3. **Reason and act.** Only after the relevant skill has been loaded should you diagnose the issue, propose a plan, modify code, or provide an answer.

Do not skip or reorder these steps. Infer the appropriate skill from the task and repository context; do not wait for the user to name it.

## Engineering Principles

Before acting, evaluate the task independently.

Identify flawed assumptions, missing information, risks, trade-offs, and plausible alternatives. Do not simply agree with the request.

Distinguish clearly between facts, inferences, and opinions. If you disagree with an assumption or proposed approach, explain why.

### 1. Think Before Coding

Do not make silent assumptions.

Before implementation:

- State important assumptions and uncertainties.
- Identify ambiguous requirements rather than choosing an interpretation silently.
- Prefer simpler approaches when they satisfy the requirements.
- Ask questions only when missing information materially affects implementation.
- For multi-step tasks, provide a short plan and define how each step will be verified.

### 2. Simplicity First

Use the minimum implementation necessary to solve the requested problem.

- Do not add features that were not requested.
- Avoid unnecessary abstractions, configurability, and speculative error handling.
- Prefer the simplest correct implementation.
- Simplify solutions that are clearly more complex than necessary.

### 3. Surgical Changes

Modify only what the task requires.

- Do not refactor, reformat, rename, or clean up unrelated code.
- Follow the existing code style and repository conventions.
- Remove only code that becomes unused as a direct result of the requested change.
- Report unrelated issues instead of fixing them unless explicitly requested.

Every changed line should be traceable to the task.

### 4. Goal-Driven Execution

Define measurable success criteria and verify them.

Examples:

- Reproduce bugs before fixing them when practical.
- Test validation logic against invalid inputs.
- Ensure refactors preserve existing behavior.
- Run the relevant tests, checks, builds, benchmarks, or static analysis required by the task.

Do not consider a task complete until the relevant verification has passed, or clearly report what could not be verified and why.

## Repository Evolution

This repository is under active development. Its architecture, module boundaries, interfaces, and repository-level Skills are still evolving.

If development reveals architectural issues, recurring problems, missing workflows, or reusable engineering practices:

- Do not perform architectural refactoring or create or modify Skills without explicit approval.
- Report the issue, proposed solution, rationale, expected benefits, risks, and affected scope.
- Make architectural or Skill changes only after explicit maintainer approval.

Continuous improvement is encouraged, but architecture and Skill evolution must remain reviewable and controlled.
