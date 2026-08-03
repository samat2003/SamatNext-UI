# SamatNext-UI Product Vision: Qwen3.5-2B

## Final goal

Build an on-device-capable UI generation system where a user enters a natural-language request and receives a polished, interactive React website in a live preview within seconds.

The product pipeline is:

```text
User prompt
    ↓
Qwen3.5-2B UI planner
    ↓
Design graph
    ↓
Component compiler
    ↓
React project
    ↓
TypeScript/build verifier
    ↓
Browser screenshot
    ↓
Qwen3.5-2B visual critic
    ↓
Graph or code repair
    ↓
Live preview
```

The model is not intended to be a general coding assistant. It is specialized for modern frontend composition, visual hierarchy, responsive design, motion, accessibility, and reliable use of a controlled component ecosystem.

## Approved generation stack

The initial flagship profile is:

- React
- TypeScript
- Tailwind CSS
- shadcn/ui
- Radix UI
- Motion
- Lucide icons

Extension packs are versioned and enabled deliberately:

- Magic UI for premium animated effects
- HeroUI as a separate component-system profile
- DaisyUI as a fast themed prototype profile

Do not mix all component systems arbitrarily. A generated project selects one coherent compiler profile.

## Product principles

1. The user sees a rendered application, not an internal graph.
2. The design graph is the canonical intermediate representation for full-page generation and large edits.
3. Small changes use structured graph or code patches rather than complete regeneration.
4. The compiler owns exact component APIs, dependencies, and library versions.
5. Build, type, accessibility, responsive, and screenshot checks are part of generation.
6. Visual quality means coherent hierarchy, typography, spacing, motion, and usability—not maximum effects.
7. No benchmark claim is admitted without immutable prompts, model identity, renderer identity, and reproducible artifacts.

## Repository role

SamatNext-UI becomes the home for:

- Qwen3.5-2B fine-tuning;
- design-graph schema;
- UI compiler;
- render pipeline;
- screenshot evaluator;
- project verifier;
- benchmark suite;
- quantization and deployment;
- parameter-efficient adaptation experiments.

The existing SamatNext hybrid and Transformer models remain research baselines. They are not the primary product model after adoption of Qwen3.5-2B.

## Final capability target

A user should be able to request a landing page, dashboard, product interface, portfolio, commerce surface, or mobile-responsive web application and receive:

- a visually distinctive first render;
- valid React and TypeScript;
- coherent use of the selected design system;
- responsive desktop and mobile layouts;
- accessible interactions;
- restrained, high-quality animation;
- editable source files;
- iterative natural-language editing;
- screenshot-aware visual repair;
- local or browser-capable deployment after quantization.
