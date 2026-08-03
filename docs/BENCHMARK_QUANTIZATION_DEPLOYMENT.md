# Benchmark, Quantization, and Deployment Plan

## Benchmark suite

The benchmark must evaluate the complete UI-generation loop while preserving component-level diagnostics.

### Part A — Planner benchmark

Inputs:

- text prompts;
- compiler profile;
- explicit and hidden constraints;
- optional existing design graph for editing.

Metrics:

- graph parse and schema validity;
- exact constraint satisfaction;
- component-profile legality;
- responsive-rule completeness;
- design-token consistency;
- graph-edit locality;
- generation latency and token count.

### Part B — Project benchmark

Metrics:

- dependency resolution;
- TypeScript success;
- production build success;
- browser runtime errors;
- deterministic compile output;
- source formatting;
- patch size;
- unused or dead component rate.

### Part C — Render benchmark

Viewports should include at least:

- 1440×900 desktop;
- 1024×768 compact desktop/tablet;
- 390×844 mobile;
- 360×800 narrow mobile.

Metrics:

- render completion;
- overflow and clipping;
- text collision;
- horizontal scrolling;
- layout shift;
- visual hierarchy;
- responsive adaptation;
- reduced-motion behavior;
- interaction reachability.

### Part D — Visual critic benchmark

Evaluate:

- defect detection;
- defect-region localization;
- severity calibration;
- correct abstention;
- graph-repair success;
- code-repair success;
- no-regression rate;
- post-repair human preference.

### Part E — End-to-end benchmark

Measure:

- valid first preview rate;
- verified final preview rate;
- first-preview latency;
- final latency;
- repair count;
- peak CPU/GPU memory;
- generated tokens;
- build time;
- visual preference.

## Dataset partitions

Use at least:

- training;
- development;
- frozen selection;
- frozen final;
- adversarial near-template set;
- long-content set;
- mobile-first set;
- accessibility-constrained set.

Prevent leakage by hashing:

- prompt text;
- normalized component tree;
- source template ancestry;
- screenshot perceptual signature;
- project dependency manifest.

Near-duplicate pages must not cross partitions.

## Baselines

Select baselines before final execution. Include:

- untuned Qwen3.5-2B under the same generation contract;
- the specialized checkpoint without visual repair;
- the complete specialized system;
- one or more larger general-purpose coding models;
- a deterministic template/compiler baseline;
- optional direct-code versus design-graph ablation.

Report model-only and system-level comparisons separately.

## Core ablations

1. Direct code generation versus design graph plus compiler.
2. Planner adapter only versus planner plus repair training.
3. Text-only planner versus screenshot-conditioned critic.
4. No critic versus one critic repair versus two repairs.
5. shadcn application profile versus premium Magic UI extension.
6. Full precision versus quantized inference.
7. Separate planner/critic adapters versus one multitask adapter.

## Quantization plan

Quantization is an admission stage, not an afterthought.

Recommended order:

1. BF16 reference checkpoint.
2. 8-bit weight-only deployment candidate.
3. 4-bit weight-only candidate.
4. Quantization-aware or recovery fine-tuning only if required.
5. Platform-specific export.

For every candidate record:

- artifact hash;
- exact quantization method;
- group size and compute dtype;
- model file size;
- peak runtime memory;
- planner graph-validity delta;
- build-pass delta;
- visual-preference delta;
- critic-repair delta;
- latency and energy where measurable.

A quantized checkpoint is admitted only if it remains within frozen tolerances. Suggested initial limits:

- graph-validity decrease ≤ 1 percentage point;
- build-pass decrease ≤ 1 percentage point;
- prompt-constraint decrease ≤ 2 percentage points;
- blinded preference decrease ≤ 3 percentage points;
- no material increase in malformed repairs.

## Deployment targets

### Hosted preview service

First supported environment:

- GPU or optimized inference server;
- sandboxed compiler/build worker;
- preinstalled dependency profiles;
- cached browser renderer;
- streaming planner output;
- hot-reload after repair.

### Desktop/local developer mode

Target:

- local model runtime;
- local compiler and browser;
- source export;
- private project editing;
- optional GPU acceleration.

### Browser deployment

Long-term target:

- WebGPU-compatible quantized planner;
- graph generation in browser;
- deterministic TypeScript/React compiler in a worker;
- sandboxed preview iframe;
- optional smaller local critic or hosted critic fallback.

Browser deployment must be evaluated on actual supported devices rather than inferred from model file size.

### Mobile deployment

Long-term target:

- 4-bit planner model;
- compact context and graph grammar;
- native or web-based preview;
- bounded generation and repair;
- thermal and memory measurements.

## Release artifacts

Each admitted release should contain:

- model card;
- checkpoint and adapter hashes;
- fine-tuning configuration;
- design-graph schema;
- compiler lockfile;
- benchmark protocol;
- aggregate result report;
- failed-case taxonomy;
- quantization report;
- deployment compatibility matrix;
- known limitations.
