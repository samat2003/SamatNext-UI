# First Credible Target and Admission Protocol

## Target statement

The first credible result is:

> On a frozen set of 500 held-out UI requests, the specialized Qwen3.5-2B system generates projects using the approved frontend stack that build successfully, render correctly at desktop and mobile widths, pass mandatory accessibility and runtime checks, and receive higher blinded visual preference than selected substantially larger general-purpose coding models under matched generation and repair conditions.

This is a system claim, not a pure-model claim. The admitted system identity includes:

- base model and revision;
- adapter or fine-tuned checkpoint hash;
- prompt template;
- design-graph schema;
- compiler version;
- component-library lockfile;
- renderer image;
- verifier configuration;
- repair budget;
- quantization mode where applicable.

## Evaluation set

Create 500 final prompts across at least these categories:

- SaaS landing pages;
- product marketing pages;
- analytics dashboards;
- finance interfaces;
- developer tools;
- commerce pages;
- portfolio/editorial pages;
- mobile-responsive application shells;
- animation-forward campaign pages;
- accessibility-constrained interfaces.

Each prompt must include hidden machine-checkable constraints. The final set must be template-disjoint from training and selection data.

## Comparison conditions

All compared systems receive:

- the same user prompt;
- the same project-profile constraints where supported;
- the same maximum wall-clock or token budget;
- the same number of repair attempts;
- the same dependency allow-list;
- the same build and rendering environment;
- the same desktop and mobile viewport set.

If a baseline cannot emit the design graph, it may emit source code directly, but it receives no hidden implementation advantage from manual correction.

## Mandatory engineering gates

A candidate run is ineligible unless it satisfies:

- graph parse rate ≥ 99%;
- graph schema-valid rate ≥ 98%;
- dependency allow-list violations = 0;
- install/build success ≥ 95%;
- TypeScript pass ≥ 95%;
- browser fatal-error-free rate ≥ 97%;
- desktop render completion ≥ 97%;
- mobile render completion ≥ 97%;
- severe accessibility violation rate ≤ 3%;
- catastrophic overflow/clipping rate ≤ 3%;
- checkpoint and artifact manifests complete = 100%.

These are starting thresholds and must be frozen before final execution.

## Quality targets

The candidate should additionally target:

- blinded visual preference win rate > 55% against each selected larger baseline, with uncertainty reported;
- prompt-constraint satisfaction ≥ 90%;
- responsive-quality pass ≥ 90%;
- motion-quality pass ≥ 90% on motion-requested prompts;
- introduced-regression rate after critic repair ≤ 5%;
- critic repair improves more pages than it degrades by a predeclared margin;
- median valid first-preview latency reported separately from final verified latency.

Do not collapse engineering failures into an aesthetic score. A page that does not build is a failure.

## Blinded visual evaluation

Human judges should see:

- normalized screenshots or interactive captures;
- no model or system identity;
- the original prompt and constraints;
- randomized left/right ordering.

Judge dimensions:

- overall preference;
- hierarchy;
- typography;
- spacing;
- originality;
- usability;
- mobile quality;
- motion quality where applicable.

Report judge agreement and confidence intervals.

## Admission ladder

### Gate 1 — Planner validity

The graph generator passes held-out schema and constraint tests.

### Gate 2 — Compiler reliability

Graphs compile deterministically and satisfy build/type/runtime gates.

### Gate 3 — Visual quality

Rendered outputs achieve the frozen blinded preference target.

### Gate 4 — Critic utility

One bounded visual-critic repair improves held-out outputs without unacceptable regression.

### Gate 5 — Quantized retention

The deployment checkpoint remains inside frozen quality tolerances after quantization.

### Gate 6 — Reproduction

A fresh environment reproduces aggregate results and artifact hashes within documented numerical boundaries.

Only after all gates pass may the project claim a credible specialized UI-generation result.

## Explicit non-claims

The first target does not establish:

- superiority at general coding;
- unrestricted application development;
- backend correctness;
- autonomous production deployment;
- universal aesthetic preference;
- superiority of Qwen3.5-2B without the compiler and verifier system.
