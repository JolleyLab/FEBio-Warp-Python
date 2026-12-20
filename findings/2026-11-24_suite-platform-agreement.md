# How far FEBio agrees with itself across platforms

**Question.** The FEBio test suite stores its values separately for Linux, macOS and Windows. How
far do FEBio's own platforms agree, and so how tight can a tolerance against those values mean
anything?

**Answer.** Of 563 suite problems with a stored value on all three platforms, 446 are identical,
28 differ by more than 1e-6, and 8 by more than 1 percent. A tolerance tighter than FEBio achieves
between its own platforms on a problem is not meaningful for that problem.

**Measured on.**

- Commit: not recorded (the suite's stored values only; no code of this repository ran)
- Inputs: the stored values of the FEBio test suite at commit `986005f`
- Device: none
- Versions: the FEBio versions that wrote the suite's stored values, not recorded

**Method.** A problem counts where `code/linuxGoldStandards.py`, `macOSGoldStandards.py` and
`windowsGoldStandards.py` all have a row (576) and its seventh entry, the solution norm, reads as a
number on all three (563); 446 of those norms are equal, and the spread is relative to the
largest. Counting rows another way gives other totals (a re-count at review: 574 and 457); the 28
and 8 are the same.

**What would change it.** New stored values in the suite, or a suite commit other than `986005f`.

**Where it is used.** `verification.md` V5 and section 5: tolerances are set per case and never
tighter than FEBio's agreement with itself.
