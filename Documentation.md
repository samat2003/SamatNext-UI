# Frontend Dataset Pool Agent Harness Plan

## 1. Objective

Build a simple agent harness that collects frontend repositories into one reproducible source pool for later dataset preparation.

The harness will:

- acquire approved repositories;
- pin every repository to an exact commit;
- preserve relevant source, documentation, examples, tests, stories, and fixtures;
- identify framework and component-library usage;
- calculate file, byte, and Qwen tokenizer counts;
- install and build repositories where practical;
- run available lint, type, test, Storybook, and browser checks;
- record all results in structured metadata;
- retain unsuccessful repositories without using them as verified examples;
- produce one unified, versioned raw pool.

This phase does not perform quality filtering, deduplication, dataset formatting, or training-example generation.

---
## Model target

This harness supports data preparation for Qwen3.5-2B specialization.

The pre-existing SamatNext custom language models remain research baselines and are outside the implementation scope of this harness.

## 2. Core principle

The raw source pool and verification results must remain separate.

A repository is never deleted because it:

- fails to install;
- fails to build;
- has incomplete tests;
- uses an unsupported package manager;
- contains uncertain assets;
- requires unavailable environment variables.

Instead, the harness records its status.

Each repository receives one of these states:

- `acquired`
- `verified`
- `partially_verified`
- `build_failed`
- `unsupported`
- `license_review_required`

This gives us a complete pool without pretending every repository is immediately training-ready.

---

## 3. Acquisition groups

### Group A — Official component systems

Acquire pinned versions of:

- shadcn/ui
- Base UI
- Radix Primitives
- Ark UI
- Zag.js
- React Aria and Spectrum
- Chakra UI
- Mantine
- MUI
- Ant Design
- Ant Design Pro and ProComponents
- HeroUI
- Magic UI
- Carbon
- Fluent UI
- PrimeReact

Collect:

- source code;
- documentation and MDX;
- component examples;
- Storybook stories;
- tests;
- interaction tests;
- accessibility fixtures;
- demo applications;
- migration guides;
- official templates;
- registries;
- package metadata.

### Group B — Official examples and templates

Acquire independently licensed:

- shadcn blocks and registries;
- Magic UI templates;
- HeroUI templates;
- Ant Design Pro applications;
- Carbon examples and product packages;
- Vercel templates with explicit permissive licenses;
- official MUI, Mantine, Chakra, React Aria, and Fluent examples;
- Storybook and browser-test projects.

Every repository is treated as a separate source with its own commit and license record.

### Group C — Real applications

Acquire React and Next.js repositories that appear to use approved frontend libraries.

Discovery should prioritize repositories containing dependencies such as:

- `@radix-ui/*`
- `@mui/*`
- `@chakra-ui/*`
- `@mantine/*`
- `@heroui/*`
- `react-aria-components`
- `antd`
- `@ant-design/pro-components`
- `@carbon/react`
- `@fluentui/react-components`
- `tailwindcss`
- `motion`
- `framer-motion`

Discovery results are added to an acquisition queue. They are not automatically treated as approved or verified.

---

## 4. Harness architecture

```text
Source manifest
      ↓
Repository acquisition agent
      ↓
Immutable repository snapshot
      ↓
Repository inspector
      ↓
Environment detector
      ↓
Install and verification runner
      ↓
Tokenizer and statistics worker
      ↓
Metadata database
      ↓
Unified raw pool manifest
```

The system should remain a straightforward queue of independent repository jobs.

It does not need a complex multi-agent framework.

---

## 5. Agent roles

## Acquisition agent

Responsibilities:

- clone the repository;
- resolve the selected branch, tag, or commit;
- pin the exact commit SHA;
- record repository URL and acquisition time;
- save license files;
- record submodules;
- prevent accidental updates after acquisition.

The acquisition agent must never work against an unpinned moving branch after the initial resolution.

## Repository inspector

Responsibilities:

- identify monorepo structure;
- locate package manifests;
- detect npm, pnpm, Yarn, Bun, Nx, Turborepo, and workspace configuration;
- identify React, Next.js, Storybook, Vite, and supported component systems;
- locate source, examples, stories, tests, fixtures, documentation, and applications;
- identify generated and dependency directories for later processing;
- detect required runtime versions.

The inspector records findings but does not remove files.

## Verification agent

Responsibilities:

- create an isolated workspace;
- select the repository’s declared package manager;
- install dependencies;
- run only declared or approved commands;
- build packages and applications;
- run available type checks, lint checks, tests, Storybook builds, and browser tests;
- capture exit codes and condensed logs;
- enforce execution time and resource limits;
- prevent access to harness credentials.

The verifier records failure without repeatedly attempting uncontrolled repairs.

## Repair agent

Qwen may perform one limited repair attempt when the failure is clearly environmental or mechanical.

Examples:

- selecting the correct workspace command;
- choosing the correct Node version;
- identifying a required build target;
- resolving a missing generated configuration step;
- determining the correct package-manager invocation.

The repair agent must not modify the archived source snapshot.

Any temporary repair is applied only inside the disposable verification workspace and saved as a separate patch record.

## Statistics agent

Responsibilities:

- count files and bytes;
- classify files by extension and role;
- calculate Qwen tokenizer counts;
- record source-token totals by repository and acquisition group;
- generate aggregate pool statistics.

---

## 6. Repository manifest

Each acquired repository should have one manifest containing:

- internal source ID;
- repository URL;
- organization and repository name;
- acquisition group;
- exact commit SHA;
- branch or tag used;
- acquisition date;
- license files found;
- declared repository license;
- asset-license notes;
- package manager;
- required Node version;
- workspace type;
- detected frameworks;
- detected component systems;
- applications and packages found;
- available build and test commands;
- verification status;
- token count;
- file count;
- byte count;
- error summary;
- location of logs and temporary repair patches.

The manifest is the authoritative index. Repository folders should not be used as the only source of metadata.

---

## 7. Storage layout

```text
frontend-pool/
  sources/
    official-libraries/
    official-examples/
    real-applications/

  manifests/
    repositories/
    acquisition-index.jsonl
    verification-index.jsonl

  licenses/
    repository-license-files/
    asset-license-notes/

  verification/
    summaries/
    logs/
    repair-patches/

  statistics/
    repository-token-counts.parquet
    file-type-counts.parquet
    pool-summary.json

  pool-manifest.json
```

The `sources` directory contains immutable snapshots.

Build outputs, package caches, browser artifacts, and temporary workspaces should live outside the source pool.

---

## 8. Installation and verification order

For each repository:

1. Acquire and pin the exact commit.
2. Record license files and repository metadata.
3. Detect Node and package-manager requirements.
4. Detect monorepo and application structure.
5. Create a disposable verification workspace.
6. Restore dependencies using the declared package manager.
7. Run the repository’s documented preparation command.
8. Run available type checks.
9. Run available lint checks.
10. Run available unit tests.
11. Run available package builds.
12. Run application production builds.
13. Build Storybook when present.
14. Run browser tests when already included.
15. Record results.
16. Count tokens from the immutable source snapshot.
17. Add the repository to the unified pool manifest.
18. Delete the disposable workspace.

A failed step does not remove the repository from the pool.

---

## 9. Execution safety

All repository commands must run inside isolated containers or disposable virtual machines.

The runner should enforce:

- no access to SSH keys;
- no access to GitHub tokens;
- no access to model credentials;
- no Docker socket access;
- limited CPU and memory;
- limited process count;
- execution timeout;
- controlled network access;
- separate writable temporary directory;
- read-only access to the archived repository snapshot.

Install scripts may execute repository-controlled code, so they must never run directly on the primary host environment.

---

## 10. Build policy

The harness should prefer repository-native commands.

Command selection order:

1. documented commands in the repository;
2. package scripts in the root manifest;
3. workspace-specific commands;
4. known framework defaults;
5. one Qwen-assisted command-selection attempt.

The harness should not invent extensive custom build procedures.

For large monorepositories, verify useful packages and example applications independently rather than requiring one global command to succeed.

---

## 11. Browser checks

Browser checks are used only to confirm that included applications run.

No screenshots are needed.

Where a runnable application exists, record:

- server startup success;
- page response success;
- uncaught browser exceptions;
- console errors;
- failed application requests;
- hydration errors;
- route load failures;
- included Playwright or browser-test results.

The harness does not judge visual quality during this phase.

---

## 12. License handling

License handling is metadata collection, not automatic legal approval.

For every source:

- save the exact license files from the pinned commit;
- record the declared repository license;
- record package-level licenses when they differ;
- flag directories with separate asset terms;
- flag fonts, icons, images, illustrations, and branding;
- record missing or conflicting license information.

Repositories with unresolved licensing remain in the acquisition pool with `license_review_required`.

They are not silently classified as training-approved.

---

## 13. Token accounting

Token counts should be calculated with the exact tokenizer selected for the future model pipeline.

Produce totals for:

- complete repository;
- source code;
- documentation;
- examples;
- stories;
- tests;
- fixtures;
- applications;
- configuration files;
- each acquisition group;
- verified and unverified repositories.

Token counting should occur after acquisition but before future filtering.

This produces the true raw-pool size.

---

## 14. Qwen interaction model

Aider with Qwen serves as the operator interface for building and maintaining the harness.

Qwen may help with:

- repository inspection;
- selecting commands;
- explaining build failures;
- creating limited temporary verification patches;
- updating source manifests;
- improving harness logic;
- investigating unsupported repository layouts.

Qwen should not make final license decisions or automatically approve a repository as training-ready.

All automated actions must produce structured records that can be reviewed later.

---

## 15. Operational sequence

### Phase 1 — Harness validation

Use approximately five repositories:

- shadcn/ui;
- Radix;
- React Spectrum;
- MUI;
- one real application.

Confirm:

- acquisition works;
- commits are pinned;
- manifests are complete;
- isolation works;
- installation and build results are captured;
- token counting works;
- failures do not stop the queue.

### Phase 2 — Official ecosystem acquisition

Process all approved official libraries, templates, registries, examples, and Storybooks.

Run with low concurrency until storage and build behavior are understood.

### Phase 3 — Real-application pool

Add discovered applications in controlled batches.

Record every acquisition and verification result.

Do not perform final selection yet.

### Phase 4 — Pool freeze

When acquisition reaches the desired size:

- freeze the source list;
- freeze all commit SHAs;
- regenerate aggregate statistics;
- produce the final raw-pool manifest;
- preserve verification and license-review status;
- create a reproducible pool release identifier.

---

## 16. Success criteria

The acquisition phase is complete when:

- every source has an exact commit;
- every source has a manifest;
- every source has recorded license evidence;
- every source has token and file counts;
- every attempted verification has a structured result;
- failed repositories remain traceable;
- no repository command has run directly on the primary host;
- all snapshots are immutable;
- aggregate totals can be reproduced;
- the entire pool can be addressed through one manifest.

The final output is one complete, traceable frontend source pool ready for later deduplication, licensing decisions, filtering, normalization, and training-data construction.
