# Qwen3.5-2B UI Fine-Tuning Plan

## Scope

Specialize Qwen3.5-2B for structured UI planning, React project generation, visual critique, and verified repair. Do not pretrain a foundation model from scratch.

The first implementation should preserve the original model architecture and use parameter-efficient adaptation before considering full-model tuning.

## Model milestones

### Milestone A — UI Planner

Input:

- natural-language product request;
- optional brand, layout, device, content, and motion constraints;
- selected compiler profile.

Output:

- valid `design-graph-v1` only.

Primary metrics:

- graph parse rate;
- schema validity;
- prompt-constraint satisfaction;
- component-profile validity;
- responsive-rule completeness;
- design-token consistency.

### Milestone B — UI Code and Patch Model

Inputs:

- design graph to project;
- project plus edit instruction;
- compiler or TypeScript diagnostics;
- failed browser checks.

Outputs:

- complete bounded project files for unsupported custom components;
- structured graph patches;
- structured file patches.

Primary metrics:

- install/build success;
- TypeScript success;
- valid imports;
- test success;
- patch minimality;
- introduced-regression rate.

### Milestone C — Visual Critic

Inputs:

- desktop and mobile screenshots;
- design graph;
- selected project files;
- prompt and constraints;
- automated visual and accessibility diagnostics.

Outputs:

- structured critique;
- ranked defects;
- graph or code repair plan;
- calibrated `accept`, `repair`, or `abstain` decision.

Primary metrics:

- defect localization;
- repair success;
- blinded visual preference improvement;
- false-repair rate;
- no-regression rate.

## Training stages

### Stage 0 — Data and evaluation freeze

Before training:

- freeze tokenizer/model revision;
- freeze design-graph schema version;
- freeze component compiler version;
- freeze rendering environment;
- create repository-disjoint and template-disjoint evaluation partitions;
- hash all manifests;
- prohibit final benchmark prompts from training and model selection.

### Stage 1 — Planner SFT

Train prompt-to-graph and graph-edit behavior.

Recommended task mixture:

| Task | Share |
|---|---:|
| Prompt to design graph | 35% |
| Existing graph plus edit to graph patch | 20% |
| Graph completion and infilling | 15% |
| Responsive transformation | 10% |
| Animation planning | 10% |
| Component-profile selection | 5% |
| Accessibility repair planning | 5% |

Use LoRA or QLoRA initially. Candidate target modules should include attention and MLP projections, but exact modules must be selected from verified Qwen3.5-2B parameter names rather than assumed.

### Stage 2 — Compiler-grounded SFT

Generate or curate examples containing:

- prompt;
- accepted graph;
- compiled project;
- build result;
- desktop/mobile screenshots;
- verifier metrics.

Reject examples with invalid builds, unresolved imports, schema violations, serious accessibility failures, or duplicated low-quality templates.

### Stage 3 — Repair trajectory training

Train on bounded trajectories:

```text
initial graph/project
→ compiler/build/screenshot failure
→ structured diagnosis
→ graph or code patch
→ verified result
```

Do not train only on successful final outputs. Include realistic model failures and the smallest verified correction.

### Stage 4 — Visual preference optimization

Use preference pairs where both candidates build and render. Rank by:

- human preference;
- hierarchy;
- typography;
- spacing;
- originality;
- mobile quality;
- animation restraint;
- accessibility;
- performance.

Automatic scores may filter examples but must not be treated as a complete aesthetic oracle.

### Stage 5 — Joint planner/critic admission

A candidate checkpoint is admitted only after:

- planner benchmarks pass;
- build and TypeScript gates pass;
- visual critic improves held-out candidates without unacceptable regressions;
- deterministic reruns reproduce decisions under the frozen stack;
- quantized deployment remains inside quality thresholds.

## Initial data record

```json
{
  "id": "stable-id",
  "task": "prompt_to_design_graph",
  "model_input": {
    "prompt": "Build a premium analytics dashboard...",
    "profile": "premium-shadcn",
    "constraints": {
      "responsive": true,
      "motion": "restrained"
    }
  },
  "target": {
    "schema": "design-graph-v1",
    "graph": {}
  },
  "artifacts": {
    "project_manifest": "sha256:...",
    "desktop_render": "sha256:...",
    "mobile_render": "sha256:..."
  },
  "verification": {
    "build_pass": true,
    "typescript_pass": true,
    "accessibility_pass": true,
    "responsive_pass": true
  },
  "provenance": {
    "source": "curated-or-generated",
    "license": "...",
    "split": "train"
  }
}
```

## Parameter-efficient experiments

Run matched experiments in this order:

1. LoRA planner-only baseline.
2. QLoRA planner-only baseline.
3. LoRA planner plus code/repair mixture.
4. Separate planner and critic adapters.
5. Merged multitask adapter.
6. Optional continual, versioned compiler-profile adapters.

Record:

- trainable parameters;
- peak memory;
- tokens and examples;
- wall-clock time;
- build pass rate;
- graph validity;
- visual preference;
- quantized quality.

Do not merge an adapter into the base checkpoint until its exact evaluation artifact is preserved.

## Non-goals for the first release

- unrestricted full-stack application generation;
- arbitrary npm packages;
- backend/database generation;
- autonomous deployment;
- claiming general coding superiority;
- claiming frontier visual quality from synthetic smoke tests.
