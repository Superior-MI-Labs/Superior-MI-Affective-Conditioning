# Affective Conditioning research coding contract

Read README.md and the applicable experiment protocol, objective, dataset, evaluation and review docs in experiments/relational-learning or the earlier workbench architecture. Preserve experimental assumptions and evidence provenance. Distinguish synthetic/unreviewed comparisons, blind review, training and independent evaluation; do not manufacture human review, claim measured learning without experiments, or treat illustrative output as verified model capability.

For relational work use the documented challenge generator check, dataset validator and relational unittest suite. For the earlier workbench use `node --test tests/*.test.mjs` and the documented Python suite as applicable. Preserve negative results; do not launch paid training or disclose private data.

## Shared agent-assisted development

Follow the [Superior MI agent-assisted engineering standard](https://github.com/Superior-MI-Labs/.github/blob/main/docs/architecture/AGENT-CODING.md) for coding tasks, within this repository's existing owner, scope and release gates.

- Start from live branch/revision, applicable instructions and relevant source/tests; check ongoing PRs. Clarify the outcome and acceptance evidence; isolate independent changes and keep one owner per responsibility.
- Reproduce or characterize behavior first when feasible; make a focused patch, then run the existing applicable checks. For UI changes, inspect actual local/fixture behavior. Never weaken tests or invent verification.
- Review the exact diff; report revision, checks and actual outcomes, limitations and remaining gates. No new privileges, paid usage, external effects or release authority are granted by these instructions.
