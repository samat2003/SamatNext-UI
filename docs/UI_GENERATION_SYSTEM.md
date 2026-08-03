# UI Generation System Architecture

## End-to-end contract

```text
User prompt
    ↓
Qwen3.5-2B UI planner
    ↓
Design graph
    ↓
Schema validator
    ↓
Component compiler
    ↓
React project
    ↓
TypeScript/build/accessibility verifier
    ↓
Browser renderer
    ↓
Desktop and mobile screenshots
    ↓
Qwen3.5-2B visual critic
    ↓
Graph or code repair
    ↓
Verified live preview
```

The first render may be shown as soon as the project builds. Verification and one bounded repair pass may continue before the result is marked final.

## Design graph

The design graph is the canonical source for page structure and common components. It should be:

- versioned;
- deterministic to validate;
- compact enough for low-latency generation;
- independent of exact library syntax;
- capable of representing layout, typography, tokens, motion, responsive behavior, and interactions;
- diffable and patchable.

Suggested top-level shape:

```json
{
  "schema": "design-graph-v1",
  "profile": "premium-shadcn",
  "page": {
    "kind": "landing",
    "theme": {},
    "tokens": {},
    "sections": [],
    "responsive": {},
    "motion": {}
  }
}
```

The schema must use allow-lists for component types, variants, interaction primitives, and animation presets. Arbitrary executable code is not permitted inside the graph.

## Compiler profiles

### `premium-shadcn`

- React
- TypeScript
- Tailwind CSS
- shadcn/ui
- Radix UI
- Motion
- Lucide icons
- optional allow-listed Magic UI components

This is the flagship profile.

### `application-shadcn`

- shadcn/ui
- Radix UI
- Tailwind CSS
- Motion

Optimized for dashboards, SaaS applications, and internal tools.

### `heroui`

- HeroUI
- Tailwind CSS
- Motion

Treat HeroUI as an independent target rather than mixing equivalent HeroUI and shadcn components.

### `daisyui`

- DaisyUI
- Tailwind CSS
- limited Motion presets

Optimized for fast themed prototypes.

## Component compiler

The compiler must own:

- exact package versions;
- import paths;
- component APIs;
- default accessibility behavior;
- class generation;
- dependency manifest;
- animation preset implementations;
- project file layout;
- deterministic formatting.

The model selects semantic components and properties. It should not need to memorize every library API.

Compiler output must be deterministic for the same graph, compiler version, and seed.

## Verification sequence

Every generated project runs through:

1. graph schema validation;
2. dependency allow-list validation;
3. source generation;
4. formatting;
5. TypeScript check;
6. production build;
7. browser console check;
8. desktop render;
9. mobile render;
10. accessibility scan;
11. responsive overflow and clipping checks;
12. motion and reduced-motion checks;
13. critic decision;
14. at most a bounded number of repair attempts.

A result must not be marked verified if any mandatory gate fails.

## Visual critic output

The critic must produce structured output such as:

```json
{
  "decision": "repair",
  "confidence": 0.91,
  "defects": [
    {
      "kind": "weak_hierarchy",
      "region": "hero",
      "severity": "major",
      "evidence": "Primary CTA is visually subordinate to decorative cards."
    }
  ],
  "repair": {
    "target": "design_graph",
    "operations": []
  }
}
```

The critic should prefer graph repair. Direct code repair is reserved for compiler gaps or custom components.

## Safety and reliability boundaries

- Only allow-listed dependencies are installable.
- Generated code runs in an isolated sandbox.
- Network access is disabled during build and render unless explicitly required by a fixture.
- External images and fonts are proxied or replaced by deterministic fixtures during evaluation.
- Build logs, screenshots, graph, compiler identity, and generated files are preserved for benchmark runs.
- The critic cannot change benchmark prompts or evaluation thresholds.

## Latency objective

The system should optimize for perceived speed:

1. planner emits a compact graph;
2. compiler creates files deterministically;
3. build cache and preinstalled dependencies reduce startup time;
4. first valid preview is displayed;
5. optional critic repair hot-reloads the page.

Long-term target: a useful first preview in seconds on hosted hardware and practical local generation after quantization.
