# Scientific question and preregistered experiment protocol

## Question and hypothesis

The scientific question is: **does DeltaNet recurrence improve UI-design sequence
consistency relative to a parameter-matched dense causal Transformer?** The directional
hypothesis is that the frozen SamatNext-UI Hybrid yields higher held-out design-consistency
scores at equal training compute and data exposure.

Smoke tests are implementation checks and provide no scientific evidence for or against this
hypothesis.

## Frozen comparison

The model architectures, tokenizer, packing, initialization, optimizer, schedule, seeds,
generation settings, and official parameter reports are frozen before experiments. The
Hybrid and Transformer receive the same ordered examples and token budget. Architecture or
metric changes require a new preregistration rather than retrospective adjustment.

Run three independent seeds: 31,415, 31,416, and 31,417. For each model and seed, train to
identical scheduled token budgets and save checkpoints at 25%, 50%, 75%, and 100% of the
budget. Stop only for a predeclared token-budget endpoint or a non-finite/error condition;
do not use validation performance for early stopping.

## Data and evaluation

Create immutable train, validation, and final-test manifests with recorded hashes. Validation
supports operational monitoring only. Evaluate the final test set once after all choices are
frozen; never select a checkpoint, seed, metric, or generation setting on final-test results.
All comparisons use identical deterministic greedy generation settings and context limits.

The primary metric is exact synthetic attribute accuracy for controlled synthetic evaluation,
and prompt-constraint satisfaction on the curated final corpus. Secondary metrics are parse
validity, schema validity, global theme, typography, spacing, animation preset, repeated
component, responsive-rule, and section-order consistency. Real-corpus metrics must have a
documented implementation before use; placeholders marked `meaningful: false` are excluded.

## Analysis and decision rule

Aggregate per-example paired model differences within each seed, then report seed-level means,
the across-seed mean effect, and a 95% paired bootstrap confidence interval (10,000 resamples,
fixed seed 27,182). Report all secondary metrics and uncertainty without treating them as
independent confirmatory tests.

The hypothesis is supported only if the Hybrid improves the primary metric by at least 2.0
percentage points and the 95% confidence interval for the paired improvement excludes zero.
Otherwise report the result as inconclusive or not supporting the hypothesis; parameter count,
training loss, and smoke convergence are diagnostic controls, not substitutes for the primary
effect size.
