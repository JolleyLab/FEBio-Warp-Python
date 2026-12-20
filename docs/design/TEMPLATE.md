# Area name

One paragraph: what this area covers, and the notes it leans on.

The form and its rules are in [README.md](README.md#the-form-of-a-note). A note says what the code
does today; edit it in place, and put measurements in the pull request and results that informed a
decision in a finding record.

## 1. Summary

- What the code does today, in a few lines.
- What it refuses, and why.

## 2. How it runs

```mermaid
flowchart LR
    A["Input"] --> B["Term or step"] --> C["Output"]
```

## 3. Design

What is built: the formulation, its source (FEBio source file, manual section or paper), the
interfaces in `src/febio_warp/`, and the gradient it has.

## 4. Differences from FEBio

Each difference with its derivation and the FEBio source, and the row of
[deviations.md](deviations.md) that holds it. FEBio's behavior stays one value and the default.

## 5. Standing measurements

The only place in a note with dates. One row per current setting; a row is replaced when it is
measured again.

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |

## 6. Tests

The test files that hold this area, the quantity each compares, its tolerance and the FEBio
reference.

## 7. Decision points

| Id | Question | Decision |
| --- | --- | --- |
