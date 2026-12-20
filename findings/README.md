# Findings

A finding is a result that changed, or should change, a setting, a default, a design choice or a
plan, a rejected option included. Each is kept here as one record. A run that only confirmed a test
is not a finding: its numbers go in the pull request.

Findings here are about the open code of this repository. The design notes say what the code does
today and keep one line per setting with a link to its record
([docs/design/README.md](../docs/design/README.md)); the record keeps the
evidence.

## The rule

- **One file per finding**: `findings/<date>_<short-name>.md`, from [TEMPLATE.md](TEMPLATE.md), with
  the date it was measured (`YYYY-MM-DD`).
- **A record is written once and never edited.** A measurement made again is a new record.
- **Status lives only in [INDEX.md](INDEX.md)**: `current`, `superseded by <record>`, or
  `retracted`, with one line of why. When a new record replaces an old one, the old row becomes
  `superseded`.
- **A finding is a claim about a named commit**, not about the code today. Before relying on one,
  check its status in the index and that the code path it names still exists.
- **The pull request that rests on a measurement** adds its record and its index row in the same
  change.

## What a record holds

The question; the answer in three lines or fewer, with its number; what it was measured on (the
commit, the inputs, the GPU by model and never a machine name, the library versions); and what would
change it (for example a new release of cuDSS or Warp). Where the source of a record gives no commit
or version, the record says "not recorded"; it is not guessed.

## What does not go here

- Anything about work that is not in this repository.
- Anything a library team marked not public.
- Machine names. Name a GPU by its model.

Wording about cuDSS, Warp and FEBio stays modest: what was measured, on what, and our reading.
