# Small FEBio inputs and their FEBio references

Six hundred and four small FEBio 4.0 input files for features the FEBio test suite
covers thinly for the valve and device applications, with the FEBio results
for each. Each input mirrors or extends a suite problem. All geometry is
generated; nothing here is patient data. See
[docs/design/verification.md](../../docs/design/verification.md).

| Path | Contents |
|---|---|
| `inputs/*.feb` | The FEBio input files |
| `febio/*.json`, `febio_dev/*.json` | What FEBio 4.13.0, or FEBio develop, produced for an input: logged data, FEBio version and build, and the hash of the input it came from (a record: tests do not check it, and Git may change the line endings) |
| `generate.py` | Writes the input files and the index `cases.json` |
| `shell_closed_forms.json` | The closed form of each `sh_cf_*` input, with its quantity and regime, written by `generate.py` from `generate_shell_closed_forms.py` |
| `make_references.py` | Runs FEBio on each input and writes the reference. It records FEBio's output and checks nothing |
| `febio_warp/*.json` | Runs of FEBio-Warp itself on an input, for settings that have no FEBio reference (the preset `febio_warp`): iterations, augmentation reports, attached nodes of each sticky interface, and the logged records in the layout of `febio/`, with the hash of the input, the commit, the device and the linear solver. Not a reference for the mechanics; it holds what this code does. Remade only from a new run, with the reason given here. `mc_clip_d.json`: a Tesla P100 with cuDSS, open `main` at `c2b43ee`, December 4, 2026 (tests/test_rigid_revolute.py, `OnThePreset`). `mc_clip_valve_b.json`: the same card and day, the records at the last state only (`--end-only`), the counts of every state (`ValveSizedClip`). `mc_clip_chords.json`: the same card and day, every state (`MiniClipWithChords`) |
| `make_own_runs.py` | Writes `febio_warp/<case>.json` from a run of this code (`--only CASE --device DEVICE`) |

```bash
python references/small_problems/generate.py
FEBIO_BIN=/path/to/febio4 python references/small_problems/make_references.py --only CASE --out febio_dev --build "description of the build"
```

The references here are provisional: they come from FEBio built from source, not from an official
release. Each names its build.

**New references** come from FEBio develop at `32f11dd1`, MKL Pardiso, one thread, and go in
`febio_dev/`. FEBio 4.13.0 (`e4df3f8`, MKL Pardiso, one thread) is for `--preset febio_4_13` and for
remaking a reference of `febio/` ([verification.md](../../docs/design/verification.md), section 4).
`tools/build_febio.sh` makes both builds.

`febio/se_al_reports.json`, `febio/se_al_dyn_reports.json`, `febio_dev/sa_reports.json` and
`febio_dev/sl_al_reports.json` are not references of an input: each holds what FEBio's log reports at every
augmentation, by case, and the tests of the augmented Lagrangian read it.

**Older builds.** Most references in `febio/` were made without MKL, with FEBio's skyline solver: at
`e4df3f8` or at `552138d`. Those references are not remade for the build string alone. "The pinned
build" in the list below means FEBio 4.13.0 at `e4df3f8`, skyline or Pardiso as each reference says, never a develop build. Where a term's stiffness is not symmetric and the
input asks for a symmetric one, Pardiso keeps the lower triangle and the skyline solver the upper, so
the iterations can differ by a few; the eleven references of rigid cases in that position (`rb_spin`, `rb_spin_initial`,
`bk_rigid_lid_dynamic`, `bk_rigid_lid_target_dynamic`, `bk_rigid_lid_joint`, `st_grasp_free_arm`
and the five `rl_lock_` cases) were remade with the Pardiso build of 4.13.0, and differ from the
skyline ones by 1e-13 to 2.6e-8. Skyline references of other cases stay. The seven references of `se_patch_to_target`, `se_patch_to_target_flipped`,
`se_patch_to_quad_target`, `sh_annulus_map` and the three `sl_` inputs were remade with the skyline
build on December 4, 2026, when `generate.py` began to take its comments from the docstrings without
their indentation (the same on every Python version); only the comment of each input changed, and
every logged value of the remade references is the same.

Five inputs added December 7, 2026 for shape enforcement by augmented Lagrangian (handoff AM, part AM2), written by `generate_sliding_auglag.py` as `se_patch_to_target` with `laugon` 1, with references of the build with MKL Pardiso at `e4df3f8` (made on the GPU workstation, MKL 2024.2.2 from Intel's wheels; that build gives the stored references `sd_blocks_tension`, `sd_blocks_two_pass`, `te_blocks` and `tv_small_deploy_short` exactly) and FEBio's augmentation reports and iterations in `febio/se_al_reports.json` (`python generate_sliding_auglag.py <logs>`): `se_al_patch_to_target` and `se_al_patch_to_quad_target` (`smooth_aug` 0, `tolerance` 0.1; the first two time steps end at `maxaug`), `se_al_smooth_shells` (`smooth_aug` 1 on shells: the penalty run), `se_al_dome_gaptol` (a dome target the whole patch can reach, `tolerance` 0 and `gaptol` 0.02) and `se_al_two_steps` (the penalty interface in step 1, an augmented one declared in step 2) (`tests/test_sliding_elastic_auglag.py`; docs/design/shape_enforcement.md, sections 3 and 7). `shell_patch_to_rigid_target` of `generate.py` takes `height` for the dome; the other inputs it writes are unchanged.

Two inputs added December 8, 2026 for the slide line by augmented Lagrangian (handoff AM, part AM3), written by `generate_slide_line_auglag.py` as `sl_fixed_curve` and `sl_moving_curve` with `laugon` 1 and `tolerance` 0.01: `sl_al_fixed_curve` and `sl_al_moving_curve`, with references of FEBio at `e71ed38` (develop, the commit of the slide-line linearization) built with MKL Pardiso on the GPU workstation (`febio_dev/`) and FEBio's augmentation reports and iterations in `febio_dev/sl_al_reports.json` (`python generate_slide_line_auglag.py <logs>`) (`tests/test_slide_line_auglag.py`; docs/design/shape_enforcement.md, section 7).
Eleven inputs added December 24, 2026, with references of FEBio develop at `a2a2bdac` (MKL Pardiso, one thread; `febio_dev/`): a slide line whose secondary line is a beam part, `sl_beam_target`, `sl_beam_target_soft`, `sl_beam_target_stiff`, `sl_beam_target_nonsym` and `sl_beam_static`, and a slide line declared in a step, `sl_two_steps_second`, `sl_al_two_steps` (augmented) and `sl_two_steps_first`, written by `generate_slide_line_beam.py` (`tests/test_slide_line_beam.py`; docs/design/shape_enforcement.md, section 7); self-contact of one surface under two names, `cp_fold_two_names`, `cp_fold_neighbors` and `cp_fold_neighbors_two_names`, written by `generate_contact_names.py` (`tests/test_contact_names.py`; docs/design/contact_in_run.md, section 6).

Two inputs and four references of FEBio develop at `32f11dd1` (MKL Pardiso, one thread; `febio_dev/`), added the same day: `bk_contact_potential_r0_min` and `sh_self_contact_fold_r0_min` (`generate.py`; the reference distance of a contact potential as a test of point pairs, between two bodies and, with `w_tol`, in self-contact; `tests/test_contact_febio_dev.py`), and `mp_yeoh_general` and `mp_yeoh_uniaxial`, whose tangent FEBio corrected after 4.13.0 (`tests/test_febio_agreement_material_point.py`; their references in `febio/` stay, for the preset `febio_4_13`).

Two more of `generate.py`, December 24, 2026, with references of the same build: `bk_contact_potential_higher_order` and `bk_contact_potential_higher_order_tri3`, the blocks of `bk_contact_potential_patch` with `integration_rule` 1 and `contact gap` logged, on quad4 and tri3 facets (`tests/test_contact_febio_dev.py`).

Three inputs added the same day by `generate_search_radius.py`, with references of the same build: `se_short_radius`, `se_short_radius_quad` and `se_short_radius_flipped`, the patches of `se_patch_to_target` with a `search_radius` of 0.3 mm (0.7 mm for the last), less than the distance to the target.

Two more inputs of `generate_sliding_auglag.py`, added December 8, 2026 for the outputs (handoff AM, part AM4): `se_plot_patch_to_target` and `se_al_plot_patch_to_target`, `se_patch_to_target` and `se_al_patch_to_target` with the plot variables `contact force`, `contact pressure`, `contact traction` and `contact gap`. FEBio's plot file of each is kept beside its reference (`febio/<case>.xplt`, the build with MKL Pardiso at `e4df3f8`; `KEEP_FILES` of `make_references.py`); the logged values are those of the inputs without the variables (`tests/test_sliding_elastic_outputs.py`; docs/design/output.md, section 3.10).

FEBio's four shell formulations on a pressurised cap (December 4, 2026, the pinned build), written by
`generate_patch_shell_compare.py`, for decision P2 of docs/design/patch_planning.md: a spherical cap
(base radius 10 mm, rise 2.5 mm; a quarter, with symmetry on the cut edges), rim pinned on the midsurface, a follower pressure to 30 mmHg, on tri3
and quad4 `elastic-shell`, quad4 `elastic-shell-eas` and `elastic-shell-ans`, thickness 0.1, 0.3, 1.0 mm,
mesh edge 1.0 and 0.5 mm, v = 0.3 and 0.45 (`sh_cap_*`, 48 inputs, logged at 1, 10 and 30 mmHg only).
`patch_shell_compare.json` holds the table read from them and FEBio's iterations and times
(`uv run references/small_problems/generate_patch_shell_compare.py` writes it from the references and
FEBio's logs in `outputs/`; `--print` prints the tables). FEBio-Warp is not run on them;
`tests/test_patch_shell_compare.py` holds the table to the references.

Materials on shells (December 4, 2026, the pinned build), written by `generate_shell_materials.py`:
the six uncoupled materials a patch could use on one tri3 and one quad4 `elastic-shell` element
(`sm_tri3_*`, `sm_quad4_*`), Mooney-Rivlin on a shell domain without a type
(`sm_*_mooney_rivlin_default`: `three-field-shell` on quad4, `elastic-shell` on tri3), and a bending
series with three bulk moduli on both domains (`sm_*_bend_*`), and the 18-tri3 sheet of `sh_tri3_patch`
in Mooney-Rivlin under pressure on both domains with three bulk moduli (`sm_patch_mooney_rivlin_*`)
and in each of the other five on `three-field-shell` (`sm_patch_<material>`), one tri3 and one quad4
`three-field-shell` element stretched and under a pressure (`sm_<shape>_three_<load>`), the same sheet as 9
quad4 without a type (`sm_patch_quad4_mooney_rivlin`), and as 72 tri3 (`sm_patch_fine_mooney_rivlin_three`). FEBio-Warp runs `three-field-shell` and refuses
an uncoupled material on `elastic-shell`; `tests/test_shell_materials.py` compares it with the cases it
runs and holds the others to what docs/design/elements.md (section 5, "Uncoupled materials on shells")
says they show.
The coupled patch materials (isotropic Lee-Sacks, HGO unconstrained with axes per element,
Fung-ortho-compressible, Ogden unconstrained) on one tri3 element (`sm_tri3_<material>`) and on the
18 tri3 of the `sh_tri3_patch` sheet under a pressure (`sm_patch_<material>`) are compared with
FEBio-Warp in the same test.

FEBio-Warp is compared with these references in `tests/`. Compared today: one input for `plot_stride` (FEBio develop at `a2a2bdac` with MKL Pardiso, one thread; `febio_dev/`), written by `generate_plot_stride.py`: `bk_plot_stride` (the block of the `bk_levels_*` cases in two steps whose time steps fail and are tried again, with `plot_stride`, `plot_range` and a must point, FEBio's plot file and data file kept; `tests/test_plot_stride.py`; docs/design/output.md, section 3.0); six inputs added December 6 for the outputs of the material points (log `Fxx` to `Fzz`, `x`, `y`, `z` of element_data and `ax`, `ay`, `az`; plot `velocity`, `acceleration` and `strain energy density`), written by `generate_element_outputs.py` as existing inputs with another Output section, each with the plot file of FEBio develop (`febio_dev/`, at `a2a2bdac`, 8 threads) kept: `oe_block_rhoi05` and `oe_block_midpoint` (the damped hex8 at alpha_f 2/3 and 1/2), `oe_shell_dynamic_static` (the Lee-Sacks shell patch, dynamic at alpha_f 2/3, then static), `oe_three_field_dynamic_static` (one three-field hex8, dynamic, then static) `oe_strip_rigid_block` (a shell strip and a moved rigid block, static) and `oe_truss_chords_rhoi05` (the damped block held by four linear trusses at alpha_f 2/3: F, position and J on trusses, which the project 153 inputs log) (`tests/test_element_outputs.py`; docs/design/output.md, section 3.9); eleven inputs added December 6 for a traction, a pressure from a surface map or a math expression, and initial velocities (Handoff AG5), written by `generate_loads_initial.py`, with references of FEBio develop at `a2a2bda` (MKL Pardiso, 8 threads) in `febio_dev/` only: `bk_traction_hex8`, `bk_traction_tet4`, `bk_traction_linear_patch` and `sh_traction_bottom`, and `bk_pressure_map_hex8`, `bk_pressure_map_patch`, `bk_pressure_math_tet4` and `bk_pressure_math_untyped` (`tests/test_traction_and_pressure_maps.py`; docs/design/dynamics.md, section 13), and `bk_initial_velocity`, `bk_initial_velocity_damped` and `sh_initial_shell_velocity` (`tests/test_initial_conditions.py`; docs/design/steps.md, section 14); one input added December 6 for FEBio's mass damping stiffness on trusses at alpha_f 2/3 (FEBio develop at `a2a2bdac`, MKL Pardiso), written by `generate_alpha_f.py`: `ch_truss_chords_damped_rhoi05` (the damped block on four chords of `ch_truss_chords_rhoi05` with C = 100 on the chords: FEBio's truss domain leaves alpha_f out of the damping stiffness, 406 iterations against 65 with the derivative) (`tests/test_truss_damping_tangent.py`; docs/design/deviations.md, row 1); ten inputs added December 5 for three readings the TPVR inputs of model repository project 152 need (FEBio at `e4df3f8` with MKL Pardiso, MJ, December 5; the skyline build gives the same iterations and logs within 1.3e-13), written by `generate_tpvr_readers.py`: `bk_hgo_vessel_pressure_default` and `bk_hgo_vessel_pressure_omitted` (one hex8 of the vessel's uncoupled HGO, `pressure_model` "default" and left out; `tests/test_pressure_model.py`), `bk_hgo_local_axes`, `bk_hgo_local_axes_triple`, `bk_penta6_hgo_local_axes` and `bk_hgo_local_axes_record` (`mat_axis type="local"` on distorted hex8 and penta6, and with an `ElementData` record that replaces it; `tests/test_local_axes.py`), and `bk_levels_step_final_zero0`, `bk_levels_step_final_zero1`, `bk_levels_mixed` and `bk_levels_final` (two steps with `plot_level` and `output_level` per step, FEBio's plot file and data file kept; `tests/test_output_levels.py`) (docs/design/materials.md, docs/design/output.md); one input added December 6 for FEBio's `edge-to-surface sliding contact` at a surface's open end, AF2 of handoff AF (the build of the pinned commit with MKL Pardiso, non-symmetric storage), written by `generate_edge_contact_febio.py`: `es_af2_tip_off_flat_plate` (E5's beam slid off a flat plate's edge, with no ridge) (`tests/test_edge_to_surface_sliding.py`; docs/design/contact.md); two inputs added December 6 for FEBio's `edge-to-surface sliding contact`, cases E6 and E7 of handoff AE (the build of the pinned commit with MKL Pardiso, symmetric storage for E6 and non-symmetric for E7), written by `generate_edge_contact_febio.py`: `es_e6_segment_search_radius` (E1's segment with `search_radius` 0.3, one end within it of a facet node and the other beyond, which passes through the facet with no force) and `es_e7_slide_with_retries` (E5's beam slid fast over a flat plate with `max_refs` 5 and FEBio's time stepper: 27 retries, those of the slide while nodes change facet; compared up to the first retry of the slide) (`tests/test_edge_to_surface_sliding.py`); two inputs added December 5 for FEBio's `edge-to-surface sliding contact`, the cases E1 and E2 of handoff AE (the build of the pinned commit with MKL Pardiso, symmetric storage), written by `generate_edge_contact_febio.py`: `es_e1_segment_through_tri3` and `es_e2_segment_through_warped_quad4` (a truss segment driven through one tri3 facet, the top face of a tet4, or one warped quad4 facet, the top face of a hex8, and back; the facet's nodes free in z, so the support's reaction is the contact force), compared to FEBio's digits with its iterations in every time step (`tests/test_edge_to_surface_sliding.py`; docs/design/contact.md, "Edge-to-surface sliding contact (FEBio's form)"); thirteen inputs added December 5 and 6 for FEBio's `edge-to-surface sliding contact`, the cases E3, E4, E5, E8 and E9 of handoff AE (the build of the pinned commit with MKL Pardiso, non-symmetric storage: the `linear-beam` stiffness is not symmetric), written by `generate_edge_sliding.py`: `es_e3_beam_on_tri3_plate` and `es_e4_beam_on_quad4_plate` (a cantilever bent onto a plate of tri3 or warped quad4 shells), each also `_dynamic`, `es_e5_beam_slid_tol_0p3` and `es_e5_beam_slid_tol_0p01` (the beam slid over facet boundaries, a ridge between facets that face apart, and off the plate's edge, with `search_tol` 0.3 and 0.01), `es_beam_slid_seg_up_1` and `_3` (the second with `seg_up` 1 and 3: a node changes facet only in the first iterations of a time step), `es_e8_ring_released_in_tube` (a ring of beams brought to a crimped radius by prescribed displacement with no contact, then let out by a tri3 tube that moves out on a load curve, the ring following it through an interface declared in step 2, as the TPVR inputs release the frame) and `es_e9_ring_three_steps` (the tube's interface in the model and a vessel's quad4 inner surface with interfaces declared in steps 2 and 3), each also `_dynamic`; and three added December 6 at a surface's open end (handoff AF, AF2): `es_af2_beam_past_tube_end` (a beam pressed outward in a tri3 tube and running past its open end), `es_af2_beam_out_and_back` (the beam drawn out past the end and pushed back in) and `es_af2_wire_behind_distant_facet` (a held wire 1 behind a plate, `search_radius` 0, and past its edge); compared with FEBio's form, to FEBio's digits with its iterations (E5 up to a tie at its ridge that rounding decides) (`tests/test_edge_to_surface_sliding.py`; docs/design/contact.md, "Edge-to-surface sliding contact (FEBio's form)"). Each generator function takes `refine`, which the measurement of how the difference changes with the mesh uses; eleven inputs added December 4 for FEBio's strain energy outputs of shells (log `sed` and `devsed`, plot `element strain energy`), written by `generate_shell_energy.py`, each with FEBio's plot file kept: one flat tri3 and one flat quad4 element stretched biaxially in `isotropic elastic`, neo-Hookean and Mooney-Rivlin on `three-field-shell`, where the energy has a closed form (`en_biaxial_<shape>_<material>`), the quad4 in `viscoelastic` and in `prestrain elastic`, for which FEBio writes 0 (`en_biaxial_quad4_viscoelastic`, `en_biaxial_quad4_prestrain`), one tipped element of each shape under a small pressure (`en_pressure_<shape>`), and the 18 tri3 of `sh_tri3_patch` in Mooney-Rivlin on `three-field-shell` under a pressure (`en_patch_mooney_rivlin`) (`tests/test_shell_energy.py`; docs/design/output.md, section 3.6);
two inputs added December 4 with a prestrain from a flat template on one tri3 `elastic-shell` element (the pinned build), written by `generate_template_prestrain.py`: `tp_tri3_held` and `tp_tri3_relax` (`tests/test_template_prestrain.py`; docs/design/patch_planning.md, section 6, X3); five inputs added December 15 for stage 3 of the same route, whether it holds on a curved surface (the build with MKL Pardiso at `e4df3f8`, one thread), written by `generate_template_prestrain.py`: `tp_fold_free`, `tp_fold_scaled` and `tp_fold_scaled_ramp` (two tri3 folded by 20 degrees on their exact unfolding, free; on the unfolding scaled by 0.95, held; and the same with `ramp` on a load curve) and `tp_cyl_strip_free` and `tp_cyl_strip_30mmHg` (a 90 degree strip of a cylinder of radius 10 mm in 256 tri3 on its chord-length unfolding, free, and at 30 mmHg with symmetry at the ends of the arc) (`tests/test_template_prestrain_shapes.py`; docs/design/patch_planning.md, section 6, X3); two inputs added December 15 for the cap on the same route, case 1 (the same build and thread), written by `generate_template_prestrain.py`: `tp_cap_iso` and `tp_cap_iso_mid` (the quarter cap of `generate_patch_shell_compare.py`, 320 tri3, h = 0.3 mm, the rim pinned on the midsurface by elimination, on a template as close to isometric as a radial map allows, F0 measured on the front face and on the midsurface, at 0, 10 and 30 mmHg) (`tests/test_template_prestrain_shapes.py`; docs/design/patch_planning.md, section 6, X3); seven inputs added December 15 for the cap on the midsurface convention (the mesh placed so that the shell's midsurface is the planned surface; the same build and thread), written by `generate_template_prestrain.py`: `tp_cap_mid_iso` (case 1), `tp_capdeep_iso` and `tp_capdeep_mid_iso` (a cap of rise / base 0.5, the mesh on the planned surface and on the midsurface convention), `tp_cap_mid_excess` and `tp_cap_mid_excess_penalty` (the template scaled by 1.02, the rim by elimination and by penalty), `tp_cap_mid_iso_h05` and `tp_cap_mid_excess_h05` (the 0.5 mm quarter cap, logged at 0 and 30 mmHg) (`tests/test_template_prestrain_shapes.py`; docs/design/patch_planning.md, section 6, X3); ten inputs added December 4 for a patch held at its edge by a `linear constraint` with a shell degree of freedom as child, in four stages (the pinned build), written by `generate_patch_constraints.py`: `sh_patch_offset_constant`, `sh_patch_offset_curve` and `sh_patch_offset_set` (two tri3 shells, an edge's midsurface raised), `sh_two_step_patch_edge_pin` and `sh_two_step_patch_edge_clamp` (a square's edge raised, then a pressure), `sh_two_step_patch_rim_pin`, `sh_two_step_patch_rim_clamp` and `sh_two_step_patch_rim_set` (a disk's rim drawn to a target), and `sh_two_step_patch_dart_tie` and `sh_two_step_patch_dart_set` (a dart closed) (`tests/test_patch_constraints.py`; docs/design/patch_planning.md, section 6, X2);
three inputs added December 4 with a suture on a ring of shells, held three ways (the pinned build), written by `generate_suture_ring.py`: `sh_two_step_suture_ring_prescribed`, `sh_two_step_suture_ring_linear` (a `linear constraint` with an offset on a load curve) and `sh_two_step_suture_ring_distance` (a `node distance` with its target on a load curve) (`tests/test_suture_ring.py`; docs/design/constraints.md, section 10); and three more on the same ring with S pinned and no shell dof the parent of a `linear constraint`, as the annuloplasty project writes the suture on the valve (the pinned build, the same generator and test): `sh_two_step_suture_ring_pinned_linear`, `sh_two_step_suture_ring_pinned_distance` and `sh_two_step_suture_ring_pinned_distance_tied` (a tied node's back face held by a `linear constraint` set; docs/design/constraints.md, section 10, and open_questions.md, question 33);
one input added December 4 with a dynamic step in which nothing moves and no load acts (the pinned build), written by `generate_idle_dynamic.py`: `sh_two_step_idle_map` (`tests/test_idle_dynamic_step.py`; docs/design/steps.md, section 12);
four inputs added December 2 with a static step after a dynamic one (the pinned build), written by `generate_static_after_dynamic.py` from inputs of this folder: `sh_two_step_dynamic_static`, `bk_three_field_dynamic_then_static`, `ch_truss_dynamic_static_dynamic`, and `ve_block_dynamic_then_static`, the viscoelastic block under a held force (`tests/test_static_after_dynamic.py`; docs/design/steps.md, section 13; two of them set `max_refs` to 2000 in the static step, where FEBio's own iteration converges linearly);
three static inputs added December 2 for the constraints that are terms (the pinned build), written by `generate_constraints.py`: `bk_node_distance`, `bk_linear_constraint_set` and `bk_constraints_in_step` (`tests/test_constraint_terms.py`; docs/design/constraints.md, section 8);
eleven dynamic inputs with `rhoi` 0.5 and 1 added December 2 (alpha_f below 1 and the midpoint rule; the pinned build), written by `generate_alpha_f.py` from inputs of this folder: `bk_mass_damping_rhoi05`, `bk_mass_damping_midpoint`, `bk_three_field_rhoi05`, `bk_three_field_midpoint`, `ch_truss_chords_rhoi05`, `ch_truss_chords_midpoint`, `sh_lee_sacks_pressure_rhoi05`, `sh_lee_sacks_pressure_midpoint`, `bk_tet4_mass_damping_rhoi05`, `bk_tet4_mass_damping_midpoint`, and `ve_block_creep_rhoi05`, the viscoelastic block under a held force as a dynamic step (`tests/test_alpha_f.py`; docs/design/dynamics.md, section 12; three of them set `max_refs` to 2000 because FEBio's own iteration converges linearly there);
five inputs of FEBio's `viscoelastic`
material, the first with history at the integration points, written by `generate_viscoelastic.py`
(`ve_neo_hookean_point`, `ve_three_terms_point`, `ve_block_relax`, `ve_block_creep`, and `ve_block_creep_cut`, in which FEBio cuts two time steps; `tests/test_viscoelastic.py`,
the pinned build; docs/design/materials.md); five material point inputs of
FEBio's two transversely isotropic Mooney-Rivlin forms (`mp_coupled_trans_iso_mooney_rivlin_*`,
`mp_trans_iso_mooney_rivlin_*`) and two blocks with the prestrain generator `in-situ stretch`
(`ps_in_situ_block`, `ps_in_situ_uncoupled_block`; `tests/test_prestrain.py`), and three with a prestrain
constraint (`ps_gpa_block`, `ps_in_situ_constraint_block`, `ps_gpa_uncoupled_block`), one of them also in dynamic
steps with `rhoi` 0.5 and one end pulled (`ps_in_situ_constraint_rhoi05`, FEBio develop at `a2a2bdac` with MKL Pardiso, one thread; `febio_dev/`), and three of these
blocks with every hex8 split into six tet4 (`ps_tet4_block_held`, `ps_gpa_tet4_block`,
`ps_in_situ_constraint_tet4_block`; the pinned build); sixteen material point
inputs added December 2 for leaflet and patch materials (the pinned build): `mp_mooney_rivlin_*`,
`mp_coupled_mooney_rivlin_*`, `mp_veronda_westmann_general`, `mp_coupled_veronda_westmann_general`,
`mp_arruda_boyce_general` (also in `febio_dev/`, from FEBio develop at `2be6e71`, which corrected its
coefficients), `mp_yeoh_*`, a fiber on its own (`mp_fiber_exp_pow_uniaxial`) and fibers in
a `solid mixture` and an `uncoupled solid mixture` with material axes on the mixture
(`mp_mix_fiber_exp_pow_*`, `mp_mix_fiber_pow_linear_*`, `mp_mix_uncoupled_fibers_*`); four inputs with a
prestrain material, `ps_neo_hookean_point`, `ps_fung_point`, `ps_ogden_uncoupled_point` and
`ps_block_held`, written by `generate_prestrain.py` (`tests/test_prestrain.py`, the pinned build;
docs/design/materials.md); the
material point inputs (`mp_`), which since December 1 include FEBio's two Ogden forms
under three deformations each and its two Fung orthotropic forms under two each (the pinned
build), and `ch_ogden3_uniaxial`, the cube of `ch_ogden_uniaxial` with three Ogden terms
(`tests/test_ogden_truss.py`); a pressure on tri3 facets, `sh_tri3_pressure`, `sh_tri3_pressure_bottom`,
`sh_mixed_pressure` and `bk_tet4_pressure` (`tests/test_tri3_pressure.py`, the pinned build;
docs/design/elements.md, section 6); the three chord inputs (`ch_`); the two dynamic
inputs, `bk_mass_damping` and `sh_lee_sacks_pressure` (`tests/test_dynamics.py`);
the constant body force, `bk_body_force` (`tests/test_body_force.py`; its reference
is from the build at `e4df3f8` on the GPU workstation, GCC 11.5);
load curves on mass damping `C` and on contact `kc`, `bk_mass_damping_ramped` and
`bk_contact_potential_ramped_kc` (`tests/test_parameter_load_curves.py`, same build);
body loads on an element set, `bk_element_set_loads`
(`tests/test_body_load_element_sets.py`, same build);
the extend modes of load curves, `lc_extend_modes` (`tests/test_load_curve_extend.py`,
same build);
three inputs with two analysis steps, `sh_two_step_pressure`, `bk_two_step_fix` and
`bk_two_step_contact` (`tests/test_steps.py`, same build; docs/design/steps.md);
a per-node displacement applied in step 1 and held through step 2,
`sh_two_step_held_map` (`tests/test_two_step_held_map.py`, same build);
`normal displacement` on the surface of a tube in two steps, the second with `relative`,
`bk_normal_displacement_tube` (`tests/test_normal_displacement.py`, same build; docs/design/constraints.md);
the plot variable `surface reaction force` on a held face, `bk_surface_reaction_force`, whose reference
also holds FEBio's plot file (`tests/test_surface_reaction_force.py`, same build; docs/design/output.md);
FEBio's beam, `bm_cantilever_3d`: two cantilevers of line2 and line3 `linear-beam` elements bent and
twisted out of plane, whose reference is from a build of the same commit with MKL (FEBio's skyline
solver does not take the beam's non-symmetric stiffness) and holds FEBio's plot file
(`tests/test_beam_febio.py`; docs/design/beams.md), and `bm_spun_arm`, the beam in a dynamic step, turned
about its base by a `prescribed rotation` on a load controller of type `math` (same build, same test file);
the constants of the beam's section on load curves, `bm_cantilever_curves` and
`bm_cantilever_curves_dynamic`, E stepping from 1 to 0.75 in the run (same build; `tests/test_beam_curves.py`);
must points that repeat, `cs_must_points_repeat`: the trusses of `cs_truss_cut` in two steps with `dtmax`
on a REPEAT load curve (FEBio develop at `32f11dd1`; `tests/test_run_path_checks.py`);
the beam under a constant body force, `bm_body_force`, which FEBio applies in the opposite direction to
its solids (reference from FEBio develop; `tests/test_body_force.py`; docs/design/deviations.md, row 17b);
the beam in a static step between two dynamic ones, `bm_static_after_dynamic` (same build;
`tests/test_static_after_dynamic.py`);
FEBio's `edge-to-surface contact potential`, `bk_edge_on_plate`: the edge of a bar pressed onto a plate
(`tests/test_edge_to_surface.py`, same build; docs/design/contact_in_run.md, section 9a);
penta6 solids, `bk_penta6_block` (static) and `bk_penta6_dynamic` (with mass damping), 16 wedges under a
nodal force and a body force with every node above the base free (`tests/test_penta6.py`, same build;
docs/design/elements.md, section 6);
tri3 shells, `sh_tri3_patch` (static) and `sh_tri3_dynamic` (with mass damping), a curved patch of 18
elements under a nodal force and a body force (`tests/test_tri3_shell.py`, same build;
docs/design/elements.md, section 6);
eighty-five shell inputs with closed-form answers added December 4, 2026 (Handoff X1), written by
`generate_shell_closed_forms.py` (`sh_cf_*`): uniform biaxial stretch, a cantilever strip, a square plate
clamped and simply supported on the midsurface under pressure, and Hencky's pressurised membrane with the
rim pinned on the midsurface, pinned on the front face, or clamped, each on tri3 and quad4 `elastic-shell`,
`isotropic elastic`, at thickness 0.1, 0.3 and 1.0 mm and mesh edge 1.0 and 0.5 mm. Each closed form, its
source, its regime and how the edge is held are in the generator, and `shell_closed_forms.json` holds the
values. The midsurface pin is a `linear constraint` with the parent on the displacement (x = -sx); the
eighty-fifth input, `sh_cf_hencky_mid_sx_parent_tri3_t01_h10`, writes it the other way round (sx = -x),
which FEBio 4.13.0 appears to assemble without the parent's residual (docs/design/deviations.md, row 8k)
(`tests/test_shell_closed_forms.py`, the pinned build; docs/design/elements.md, section 6);
sixty more of the same grid added December 4, 2026, the quad4 cases of the biaxial stretch, the cantilever,
the two plates and Hencky's membrane pinned on the midsurface on FEBio's `elastic-shell-eas` and
`elastic-shell-ans` (`sh_cf_<problem>_quad4_<eas|ans>_<t>_<h>`, the pinned build), which FEBio-Warp does
not build: their references measure the two formulations against the closed forms. FEBio stops
`sh_cf_hencky_mid_quad4_eas_t01_h10` in its first step with a negative Jacobian, so it has no reference
(`tests/test_shell_eas_ans.py`; docs/design/elements.md, section 5, "EAS and ANS shells");
FEBio's three-field solid with the augmented Lagrangian, `bk_hgo_three_field`, and in its penalty form, `bk_three_field_penalty` (8 hex8 of uncoupled
Holzapfel-Gasser-Ogden stretched with the sides free; `bk_hgo_three_field` without `laugon`) and
`bk_three_field_wedges` (16 penta6 of the same material under a nodal force and a body force)
(`tests/test_three_field.py`, same build; docs/design/elements.md, section 6);
a rigid body moved by the input: by prescribed components through four steps, by conditions
of the model beside those of steps, through a dynamic step, and by a revolute joint with a
prescribed rotation, `bk_rigid_lid_moved`, `bk_rigid_lid_top_level`, `bk_rigid_lid_dynamic` and
`bk_rigid_lid_joint`, and nodes of an elastic block tied to such a body, `bk_rigid_tied_nodes`
(`tests/test_rigid_moved.py`, same build);
three of these with one rigid condition taken out, so that a component of the body is open and
the body has unknowns: `bk_rigid_lid_released` (a translation open in one step of four),
`bk_rigid_lid_reopened` (a rotation that FEBio opens when a condition of a step ends) and
`bk_rigid_tied_free` (tied nodes and a free rotation) (`tests/test_rigid_unknowns.py`, same build);
the same lid released by loads of type `TARGET` and loaded with `relative`, `bk_rigid_lid_target`, and
the same in dynamic steps, `bk_rigid_lid_target_dynamic` (`tests/test_rigid_unknowns.py`, same build);
a sticky grasp by an arm that is free to turn, `st_grasp_free_arm` (`tests/test_rigid_contact.py`, same build);
a rigid body alone, spun up by moments in a dynamic step, `rb_spin` and `rb_spin_from_zero`
(`tests/test_rigid_dynamics.py`; the second has a non-symmetric stiffness, which FEBio's skyline
solver does not take, so its reference is of the build with MKL Pardiso at the same commit);
seven inputs with sticky contact, a rigid arm that turns into a shell patch and holds it
(`st_grasp_tri3`, `st_grasp_quad4`, and `st_grasp_in_step` with the interface declared in
a second step) and an elastic block held to an elastic slab, without release (`st_block_on_slab`) and with
`max_traction` and `snap_tol` (`st_block_released`), with nodes that come off and attach again
(`st_block_reattached`), and declared in a second step with `snap_tol` (`st_block_snap_in_step`)
(`tests/test_sticky.py`, same build; docs/design/contact.md, "Sticky contact");
six inputs with tied contact, node on facet, written by `generate_tied.py`: two blocks whose faces do not match
and start apart (`ti_blocks`), with `max_distance` (`ti_blocks_max_distance`), declared in a second step
(`ti_blocks_in_step`), nodes above a ridge of the secondary surface with and without the special cases of the
projection (`ti_ridge`, `ti_ridge_not_special`), and a shell on a block with `offset_shells` (`ti_shell_on_block`)
(`tests/test_tied.py`, the pinned build; docs/design/contact.md, "Tied contact, node on facet");
six inputs with sliding-elastic contact between two deformable bodies, written by `generate_sliding.py`: a block
with a convex face pressed onto a flat one and slid along it, with one pass (`sd_blocks_one_pass`), with two passes
and `auto_penalty` under a symmetric solver (`sd_blocks_two_pass`), with `tension` and an `offset`
(`sd_blocks_tension`), with friction (`sd_blocks_friction`, `sd_blocks_friction_two_pass`) and with `knmult` 1
(`sd_blocks_knmult`) (`tests/test_sliding_pair.py`; the build of the same commit with MKL Pardiso, as for the
beam; docs/design/contact.md, "Sliding-elastic between two deformable bodies");
four inputs with tied-elastic contact, written by `generate_tied_elastic.py`: two blocks held at the separation
they start with, with one pass (`te_blocks`), with two passes and the symmetric stiffness (`te_blocks_two_pass`),
with the non-symmetric stiffness under a symmetric solver (`te_blocks_stored`), and declared in a second step
(`te_blocks_in_step`) (`tests/test_tied_elastic.py`; the build of the same commit with MKL Pardiso, as for the
beam; docs/design/contact.md, "Tied-elastic contact");
a contact potential against a rigid surface that the input moves, written by `generate_clip.py` for the
edge-to-edge clip: a shell strip and a rigid block lifted and turned into it and back, `cp_strip_moved_block`,
whose reference is FEBio develop's only (`febio_dev/`, at `a2a2bdac`; `tests/test_contact_moved_rigid.py`;
docs/design/contact_in_run.md);
the `rigid lock` between an arm on an elastic block and a base, written by `generate_clip.py`: in five forms,
`rl_lock_penalty`, `rl_lock_auglag` (augmented Lagrangian with `auto_penalty`), `rl_lock_auglag_bfgs`,
`rl_lock_free_pair` and `rl_lock_free_pair_swapped` (the pinned build; `tests/test_rigid_lock.py`;
docs/design/rigid_bodies.md, section 14);
the clip's arm in small, written by `generate_clip.py`: the strip and block of `cp_strip_moved_block` with the
block free and turned by a `rigid revolute joint` to a post that the input lifts, `cp_strip_joined_block`
(`febio_dev/`; `tests/test_rigid_revolute.py`; docs/design/rigid_bodies.md, section 15); and the mini clip, two
shell strips and a clip of three rigid bodies through the steps of the published procedure, stage a with the
arms turned by revolute joints, `mc_clip_a`, and by `rigid_rotation`, `mc_clip_a_turned`, and stage b, a second
step with the pressure reversed and the clip moved toward the strips, `mc_clip_b` and `mc_clip_b_turned`,
and stage c, a third step in which the arms close and two `sticky` interfaces grasp the strips, `mc_clip_c`
and `mc_clip_c_turned`, and stage d, the release of the clip with `rigid lock` connectors and TARGET loads,
`mc_clip_d`, with the clip at density 0.01, a test setting (its reference single-threaded) (`febio_dev/`;
`tests/test_rigid_revolute.py`); and the same procedure with the clip at the size of the MitraClip G4 NT and strips
of 12 x 12 mm in cells of 0.5 mm, through step 2, `mc_clip_valve_b` (`generate_clip.py`, `valve_clip`), with no
FEBio reference: a run of this code with the preset `febio_warp` is stored in `febio_warp/` and held by
`tests/test_rigid_revolute.py` (`ValveSizedClip`, all tier). Its stages c and d (the grasp and the release) are
not stored: they do not reproduce from run to run (December 4, 2026), and regenerate from `valve_clip`; and the mini clip's stage d with each strip in contact with itself and two chords (linear trusses) from each
strip's free edge to a fixed papillary tip, `mc_clip_chords` (`generate_clip.py`, `chords_clip`), with no FEBio
reference: a run of this code with the preset `febio_warp` is stored in `febio_warp/` (`MiniClipWithChords`);
the outputs of the clip, written by `generate_clip_outputs.py`: `rl_lock_auglag`, `cp_strip_moved_block` and
`mc_clip_a` with an Output section of the rigid body plot variables, `contact traction` and `contact pressure`,
and the log records `rigid_body_data` and `rigid_connector_data`, as `ou_rigid_lock`, `ou_strip_moved_block`
and `ou_clip_a`, each with FEBio develop's plot file and data files kept (`febio_dev/`, at `a2a2bdac`, 8 threads;
`tests/test_clip_outputs.py`; docs/design/output.md, section 3.7);
rigid bodies of shell elements, written by `generate_rigid_shells.py` from those inputs with a rigid hex8 part
replaced by the tri3 shell of its outer surface (thickness 1, a placeholder): `rs_strip_moved_shell`,
`rs_strip_joined_shell`, `rs_strip_joined_mixed` (the block and its shell as one body) and the mini clip with
tri3 shell arms through its four stages, `rs_clip_a` to `rs_clip_d` (`febio_dev/`, at `a2a2bdac`, 8 threads;
`tests/test_rigid_shells.py`; docs/design/rigid_bodies.md, section 16);
material axes per element from `ElementData`, `bk_hgo_element_axes` (eight hex8 of HGO unconstrained with
eight frames; `tests/test_element_axes.py`, same build; docs/design/materials.md, "Per-element material axes");
two contact inputs, `bk_contact_potential_patch` and `sh_self_contact_fold`
(`tests/test_contact_in_run.py`), and `bk_contact_potential_w_tol`, the first with `w_tol` 0.97, where
FEBio's normal test per element pair and a test per point pair differ (same test file, the build at
`e4df3f8`, GCC 11.5);
and the outputs of the open mitral closure input on a small case, `vo_fold_with_chords`
(`tests/test_valve_outputs.py`, `tests/test_log_data.py`; docs/design/output.md), whose reference also
holds FEBio's plot file and the data files its log records name (`febio/vo_fold_with_chords.xplt`,
`febio/vo_fold_with_chords.files/`); the plot file of `ch_truss_chords` is kept too, for `truss stretch`. Two truss inputs for chordae, written by `generate_trusses.py` (which `generate.py` calls): `ch_truss_rest_length`, a truss-only network, and `vl_fold_truss_chords`, a folded leaflet with self-contact, pressure, mass damping and a branched truss network in a dynamic step (`tests/test_truss_chordae.py`; docs/design/trusses_and_springs.md, section 13). From the same file, `ch_ogden_uniaxial`: one hex8 of FEBio's solid `Ogden` in uniaxial stress, FEBio's side of the `Ogden truss` law, which FEBio does not have (`tests/test_ogden_truss.py`). A small TPVR deployment with every setting of the project 152 inputs, written by `generate_tpvr_deploy.py`: `tv_small_deploy`, a `linear-beam` frame crimped by a prescribed deformation and released in two dynamic steps by two tri3 tubes on `normal displacement` with `relative`, onto an HGO vessel on hex8 and penta6 (`pressure_model` default, `mat_axis` local and per-element records), with the four `edge-to-surface sliding contact` interfaces, two in the model and one declared in each release step, Broyden, PLOT_STEP_FINAL and OUTPUT_FINAL (Handoff AD, AD7). Its reference comes from the build of the pinned commit with MKL Pardiso, with the input's own `non-symmetric` storage (MJ, December 5, 2026), and keeps FEBio's plot file and the two `node_data` files (`febio/tv_small_deploy.xplt`, `febio/tv_small_deploy.files/`). FEBio-Warp runs it with the defaults against that reference (`tests/test_tpvr_small_deploy.py`). The same deployment with the frame resampled by `tools/remesh_frame.py` (`generate_tpvr_deploy.py`, `REMESHED`): `tv_small_deploy_sub2` (each element split in two), `tv_small_deploy_line2_L05` and `tv_small_deploy_line3_L05` (0.5 mm along each strut, line2 and line3), with references from the same build that keep FEBio's log record of the frame's vertices (`RemeshedTests`). `tv_small_deploy_short` (`generate_tpvr_deploy.py`, `shortened`) is the same deployment ending at t = 1.3, 30 of the 100 time steps of step 2 and no step 3: the run of `examples/tpvr/small_deploy.toml`, a few minutes on a CPU. Its reference, from the same build, keeps FEBio's plot file (`febio/tv_small_deploy_short.xplt`), which the example compares with (`ShortTests`). The remeshed full project 152 baselines (13 MB each) are not stored: `tools/remeshed_tpvr_baseline.json` holds each one's source, command and sha256, and `python tools/remesh_frame.py --check tools/remeshed_tpvr_baseline.json` regenerates them byte for byte. One spring input, written by `generate_springs.py` in the same way: `ch_spring_zero_lengths`, a spring that is closed to zero length and a spring of zero rest length, for the values FEBio writes there (0, -1, inf and NaN; the JSON reference holds `NaN` and `Infinity`, which Python reads, and FEBio's plot file is kept for the variables its log does not have; `tests/test_spring_outputs_and_gradients.py`). A note on `generate.py`: the comment at the head of several stored inputs is the
docstring of its function, and Python 3.13 strips the indentation of a docstring
where 3.12, the version of this project, keeps it. Run under 3.12 the script
rewrites those inputs with an indented comment, which changes their hashes and
nothing else; restore them (`git checkout -- inputs`) and keep only the new
input. The newer functions pass their docstring through `inspect.cleandoc` and
give the same file under both. The others wait on the features they need:
`bk_ring_in_tube` on the contact stiffness in the first right-hand side of a time step in which a prescribed surface moves
(it is compared through t = 1.5, `tests/test_prescribed_deformation.py`, which also runs the
`mp_` inputs through the run path), `bk_modulus_load_curve` on its comparison being written.

Prefixes: `mp_` material point (one element, uniform deformation), `ch_`
chord, `bk_` small solid problems, `sh_` shell problems, `lc_` load curves, `vo_` valve outputs, `vl_` valve-like cases,
`ve_` viscoelastic, `ps_` prestrain, `bm_` beams, `rb_` rigid bodies, `st_` sticky contact, `ti_` tied contact (node on facet),
`te_` tied-elastic contact, `sd_` sliding-elastic between two deformable bodies, `se_` sliding-elastic to a fixed target, `sl_` slide line, `en_` strain energy outputs of shells.

A beam whose time steps fail and are tried again (December 6, 2026), written by `generate_retries.py`:
`bm_retry_one_element`, one `linear-beam` element under a tip load with `max_refs` 3 and FEBio's time
stepper, so that each time step fails once or twice (6 time steps, 6 retries in FEBio). Made with the
build with MKL (Pardiso) at `e4df3f8`, one thread, as the other beam references; the plot file is
stored with it, for the nodal rotation. FEBio does not put the beam's integration points back after a
failed time step, which this case shows and `tests/test_beam_retries.py` holds
(docs/design/beams.md, section 9, "A failed time step").

Five dynamic inputs of `generate_sliding_auglag_dynamic.py`, added December 8, 2026 (handoff AM, part AM5): `se_dyn_cantilever` (the penalty form), `se_al_dyn_cantilever`, `se_al_dyn_late`, `se_al_dyn_patch_maxaug2` and `se_al_dyn_cantilever_long`. They use FINESSE's solver settings with a fixed time step. The references come from the build with MKL Pardiso at `e4df3f8`, and FEBio's reports and iterations are in `febio/se_al_dyn_reports.json` (`python generate_sliding_auglag_dynamic.py <logs>`). `se_al_dyn_cantilever_long` has no reference: FEBio fails at 0.0024, a time the reports file records (`tests/test_sliding_elastic_auglag.py`; docs/design/shape_enforcement.md, section 7).
