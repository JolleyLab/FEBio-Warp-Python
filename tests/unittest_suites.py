"""The test suites: which test files belong to which area, and the ci tier.

Read by tools/run_tests.py and checked by tests/test_suites.py. The layout
follows Warp's warp/tests/unittest_suites.py: named lists, written out, so a
new test file is placed in an area on purpose and a new test joins ci only by
being named here.

DOMAINS maps an area, named after the package of src/febio_warp/ where one
fits, to its test files. A file may be in more than one area. Every
tests/test_*.py is in at least one.

CI names the tests GitHub Actions runs, as unittest takes them: a module, a
class or one test. Every name is a quick-tier test, so a quick run covers what
Actions covers, and every area has at least one.

This file is not a test module: unittest discovery looks for test*.py.
"""

DOMAINS = {
    "model": (
        "test_activity.py",
        "test_io_model.py",
        "test_domain_settings.py",
        "test_load_curve_extend.py",
        "test_math_controller.py",
        "test_mesh_edges.py",
        "test_part_lists.py",
        "test_part_list_surfaces.py",
        "test_plot_range.py",
        "test_choices.py",
        "test_contact_from_model.py",
        "test_loads_in_step.py",
    ),
    "materials": (
        "test_material_architecture.py",
        "test_material_binding.py",
        "test_material_element_consumer.py",
        "test_material_interface.py",
        "test_material_springs.py",
        "test_material_warp_fem.py",
        "test_febio_agreement_material_point.py",
        "test_element_axes.py",
        "test_prestrain.py",
        "test_template_prestrain.py",
        "test_viscoelastic.py",
        "test_tangent_scale.py",
        "test_superelastic_against_paper.py",
        "test_ogden_truss.py",
        "test_shell_materials.py",
    ),
    "elements": (
        "test_penta6.py",
        "test_tet4_dedicated.py",
        "test_tet4_mass.py",
        "test_three_field.py",
        "test_tri3_shell.py",
        "test_shell_closed_forms.py",
        "test_shell_eas_ans.py",
        "test_patch_shell_compare.py",
        "test_run_path.py",
        "test_run_path_checks.py",
        "test_run_path_fem.py",
        "test_step_fields.py",
        "test_shell_materials.py",
        "test_shell_energy.py",
    ),
    "beams": (
        "test_beam.py",
        "test_beam_contact.py",
        "test_beam_febio.py",
        "test_fiber_beam.py",
        "test_invariant_beam.py",
        "test_invariant_beam_fibers.py",
        "test_ring_in_tube.py",
        "test_ring_inverse.py",
        "test_rigid_cylinder.py",
        "test_superelastic_against_paper.py",
        "test_truss_history.py",
    ),
    "trusses": (
        "test_truss_and_spring_elements.py",
        "test_truss_chordae.py",
        "test_truss_design_gradients.py",
        "test_truss_force_output.py",
        "test_truss_gradient_table.py",
        "test_truss_history.py",
        "test_line_element_details.py",
        "test_spring_outputs_and_gradients.py",
        "test_material_springs.py",
        "test_ogden_truss.py",
        "test_fit_with_jacobian.py",
    ),
    "contact": (
        "test_contact_element_pairs.py",
        "test_contact_febio_dev.py",
        "test_contact_from_model.py",
        "test_contact_moved_rigid.py",
        "test_rigid_revolute.py",
        "test_contact_in_run.py",
        "test_contact_intersections.py",
        "test_contact_objectives.py",
        "test_contact_potential.py",
        "test_clip_adjacent.py",
        "test_edge_to_surface.py",
        "test_sliding_elastic.py",
        "test_sliding_pair.py",
        "test_sliding_tri3.py",
        "test_sticky.py",
        "test_tied.py",
        "test_tied_elastic.py",
        "test_beam_contact.py",
        "test_rigid_contact.py",
        "test_part_list_surfaces.py",
        "test_gradients_through_anchors.py",
        "test_parameter_load_curves.py",
    ),
    "constraints": (
        "test_constraint_terms.py",
        "test_rigid_lock.py",
        "test_rigid_revolute.py",
        "test_augmentation_hook.py",
        "test_linear_constraints_bc.py",
        "test_normal_displacement.py",
        "test_prescribed_deformation.py",
        "test_prescribed_nodal_map.py",
        "test_two_step_held_map.py",
        "test_suture_ring.py",
        "test_relative_hold.py",
        "test_patch_constraints.py",
        "test_slide_line.py",
        "test_rigid_wall.py",
        "test_rigid_cylinder.py",
        "test_reduction.py",
        "test_prestrain.py",
    ),
    "rigid": (
        "test_clip_adjacent.py",
        "test_contact_moved_rigid.py",
        "test_rigid_contact.py",
        "test_rigid_dynamics.py",
        "test_rigid_lock.py",
        "test_rigid_moved.py",
        "test_rigid_nodes_in_step.py",
        "test_rigid_refusals.py",
        "test_rigid_revolute.py",
        "test_rigid_unknowns.py",
        "test_rigid_wall.py",
        "test_sliding_elastic.py",
    ),
    "loads": (
        "test_body_force.py",
        "test_body_load_element_sets.py",
        "test_mass_damping.py",
        "test_run_path_pressure.py",
        "test_tri3_pressure.py",
        "test_loads_in_step.py",
        "test_parameter_load_curves.py",
        "test_load_curve_extend.py",
    ),
    "solvers": (
        "test_linear_solvers.py",
        "test_cudss_reuse.py",
        "test_line_search.py",
        "test_quasi_newton.py",
        "test_tangent_coloring.py",
        "test_tangent_scale.py",
        "test_measure_newton.py",
        "test_augmentation_hook.py",
    ),
    "analysis": (
        "test_alpha_f.py",
        "test_dynamics.py",
        "test_dynamics_units.py",
        "test_static_after_dynamic.py",
        "test_steps.py",
        "test_restart.py",
        "test_equilibrate.py",
        "test_activity.py",
        "test_step_fields.py",
        "test_two_step_held_map.py",
        "test_idle_dynamic_step.py",
        "test_rigid_dynamics.py",
    ),
    "sensitivity": (
        "test_finesse_gradients.py",
        "test_fit_with_jacobian.py",
        "test_forward_sensitivity.py",
        "test_gradients_through_anchors.py",
        "test_history_adjoint.py",
        "test_sensitivity_over_steps.py",
        "test_truss_design_gradients.py",
        "test_truss_gradient_table.py",
        "test_equilibrate.py",
    ),
    "output": (
        "test_log_data.py",
        "test_output_registry.py",
        "test_febio_studio_plot_files.py",
        "test_strain_and_contact_output.py",
        "test_surface_reaction_force.py",
        "test_truss_force_output.py",
        "test_valve_outputs.py",
        "test_plot_range.py",
        "test_shell_energy.py",
    ),
    "valve": (
        "test_valve_closure.py",
        "test_valve_outputs.py",
        "test_model_repository.py",
        "test_truss_chordae.py",
        "test_finesse_gradients.py",
        "test_strain_and_contact_output.py",
    ),
    "febio-suite": (
        "test_febio_suite.py",
        "test_suite_scoreboard.py",
        "test_model_repository.py",
    ),
    "tooling": (
        "test_package.py",
        "test_docs_links.py",
        "test_beyond_febio.py",
        "test_cli.py",
        "test_measure_newton.py",
        "test_suite_scoreboard.py",
        "test_suites.py",
        "test_compare_with_reference.py",
    ),
}

CI = (
    # tooling: the repository checks
    "test_package",
    "test_docs_links",
    "test_beyond_febio",
    "test_suites",
    # model: reading and writing, and the choice of FEBio's value everywhere
    "test_io_model.FebReadWrite",
    "test_io_model.SingleElement.test_small_meshes_agree_with_febio",
    "test_choices.ChoiceTests.test_febio_in_every_area",
    # materials
    "test_febio_agreement_material_point.MaterialPointAgreementTest.test_stress_and_tangent_match_febio",
    "test_element_axes.FebioAgreementTests.test_block_with_a_frame_per_element",
    # elements
    "test_run_path.RunPath.test_agrees_with_febio",
    "test_tet4_dedicated.FebioAgreementTests.test_block_with_a_prescribed_displacement",
    # beams
    "test_beam_febio.FebioAgreementTests.test_displacements_and_iterations",
    # trusses
    "test_material_springs.LinearTrussTests.test_matches_febio_source",
    "test_truss_chordae.TrussChoiceTests.test_tension_only_equals_febio_while_every_chord_is_stretched",
    # contact
    "test_contact_in_run.FebioAgreementTests.test_two_blocks_pressed_together",
    "test_contact_potential.PairKernelTests.test_force_matches_energy_gradient",
    # constraints
    "test_constraint_terms.FebioAgreement.test_linear_constraint_set",
    # rigid
    "test_rigid_moved.FebioAgreementTests.test_moved_through_four_steps",
    "test_rigid_dynamics.FebioAgreementTests.test_the_rotational_mass_block",
    # loads
    "test_body_force.FebioAgreementTests.test_static_column_with_a_prescribed_face",
    "test_run_path_pressure.Pressure.test_agrees_with_the_closed_form",
    # solvers
    "test_linear_solvers.Methods.test_methods_agree_with_a_host_solve",
    "test_quasi_newton.AgainstFebio.test_iterations_and_reformations_of_the_first_steps",
    # analysis
    "test_dynamics.FebioAgreementTests.test_solid_with_mass_damping",
    # sensitivity
    "test_sensitivity_over_steps.RunGradientTests.test_load_at_time_zero_and_mass_damping",
    "test_equilibrate.Gradient.test_static_adjoint_at_a_re_equilibrated_state",
    # output
    "test_output_registry",
    "test_log_data.ClosureOutputSectionTests.test_log_records_against_febio_log",
    # valve
    "test_valve_outputs.TrussStretchTests.test_truss_stretch_against_febio",
    # febio-suite
    "test_febio_suite.SuiteProblems.test_steps_iterations_and_norm",
    "test_suite_scoreboard",
)
