<!-- Five lines, then stop: about 250 words in all. The reviewer reads the diff; do not list what was cut, moved or renamed. -->
1. What changes:
2. Why:
3. Checked against (FEBio input, quantity, tolerance, version; or N/A):
4. What ran (the header line of each run that counts; say if no GPU):
5. Left open or not run:

## Checklist

- [ ] I have read the [contributing guide](https://github.com/JolleyLab/FEBio-Warp-Python/blob/main/CONTRIBUTING.md).
- [ ] `uvx pre-commit run --all-files` passes.
- [ ] The comprehensive tier for the areas this change reaches passed locally, on CPU and, for device code, on a GPU (`docs/design/testing.md`, section 8).
- [ ] A changed design note is updated in place; open questions are in its decision points.
- [ ] Every commit is signed off (`git commit -s`).
