# Single precision loses the stress at small strain

**Question.** Is single precision (FP32) adequate for the stress of the material models, or must
some parts run in double precision?

**Answer.** Adequate for soft tissue at finite strain, not for stiff parts at small strain with a
large rotation. The FP32 stress error against FP64 grows as the strain shrinks: 2e-4 at a strain of
1e-3, 1e-2 at 1e-5. Forming b - I and J - 1 from the displacement gradient without cancellation
brings it to 1e-7 at every strain tried when the rotation is small; with a rotation of 30 degrees it
helps only by a factor of three, since the small strain is still the difference of numbers of order
one. At the finite strains of the conformance states the FP32 stress is within 2e-7 to 5e-7.

**Measured on.**

- Commit: not recorded; reported in `dfbafd7`, which moved the materials note to `docs/design`
- Inputs: material-point evaluations of neo-Hookean, isotropic elastic, isotropic Lee-Sacks and
  HGO unconstrained over uniaxial states of decreasing strain, with and without a rotation; no input
  file
- Device: CPU
- Versions: Warp 1.19.0

**What would change it.** A model written in a co-rotated frame (as a beam's strain is), or a
formulation whose small strain is formed without cancellation under rotation.

**Where it is used.** The reference tier runs in FP64 (`materials.md T11`); a nitinol frame meshed
with solids needs FP64 ([nitinol.md](../docs/design/nitinol.md)).
