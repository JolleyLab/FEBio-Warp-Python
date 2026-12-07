"""A time step that fails and is tried again; written by generate.py.

    bm_retry_one_element
        one `linear-beam` element whose time steps each fail once or twice
        (`max_refs` 3): what FEBio's beam starts a retried time step from

Kept apart from generate.py so that file changes by a few lines.
"""

import inspect

from generate import deck, load_curve, nodeset, section

#: Length of the element, and the tip load reached at t = 0.5.
LENGTH, LOAD = 0.2, -2.0


def retry_one_element():
    """A beam whose time steps fail and are tried again: one `linear-beam`
    element, no contact.

    A cantilever of one line2 element of length 0.2 along x (density 1,
    E = 1000, G = 400, A = A1 = A2 = 0.01, I1 = I2 = 1e-5). The root is
    held and clamped, the tip is guided in y and carries a nodal force in z
    that grows to -2 at t = 0.5. Static, 4 time steps of 0.05, full Newton
    with the line search, `max_refs` 3 and FEBio's time stepper
    (`max_retries` 10, `opt_iter` 10, `dtmin` 1e-5, `dtmax` 0.05). An
    attempt of 0.05 needs a fourth reformation, so every time step fails
    once or twice and is tried again with a smaller step: FEBio takes 6 time
    steps with 6 retries.

    What it shows. FEBio writes the model to a dump before a time step and
    reads it back after a failure. The beam's integration points are not in
    it (FEElasticBeamMaterialPoint has no Serialize), so the nodes return
    to the last converged state and the points keep the rotation and the
    curvature the failed attempt left: the retried time step starts from
    them (its first residual is 0.278 where the failed attempt started at
    0.04). The displacements converge to those of a run without failures;
    the nodal rotation of the tip, which the plot file has, does not (about
    -0.03 at t = 0.2 where the tip has turned by 0.62).

    The stiffness of the beam is not symmetric: made with a FEBio build with
    MKL (Pardiso), as bm_cantilever_3d. The plot file is stored with the
    reference.
    """
    material = (
        '\t\t<material id="1" name="wire" type="linear-beam">\n'
        "\t\t\t<density>1</density>\n\t\t\t<E>1000</E>\n\t\t\t<G>400</G>\n"
        "\t\t\t<A>0.01</A>\n\t\t\t<A1>0.01</A1>\n\t\t\t<A2>0.01</A2>\n"
        "\t\t\t<I1>1e-05</I1>\n\t\t\t<I2>1e-05</I2>\n\t\t</material>"
    )
    control = (
        "\t<Control>\n"
        "\t\t<analysis>STATIC</analysis>\n"
        "\t\t<time_steps>4</time_steps>\n"
        "\t\t<step_size>0.05</step_size>\n"
        '\t\t<time_stepper type="default">\n'
        "\t\t\t<max_retries>10</max_retries>\n\t\t\t<opt_iter>10</opt_iter>\n"
        "\t\t\t<dtmin>1e-05</dtmin>\n\t\t\t<dtmax>0.05</dtmax>\n"
        "\t\t</time_stepper>\n"
        '\t\t<solver type="solid">\n'
        "\t\t\t<symmetric_stiffness>non-symmetric</symmetric_stiffness>\n"
        "\t\t\t<max_refs>3</max_refs>\n"
        "\t\t\t<dtol>1e-7</dtol>\n\t\t\t<etol>1e-12</etol>\n\t\t\t<rtol>0</rtol>\n\t\t\t<lstol>0.9</lstol>\n"
        '\t\t\t<qn_method type="BFGS">\n\t\t\t\t<max_ups>0</max_ups>\n\t\t\t</qn_method>\n'
        "\t\t</solver>\n"
        "\t</Control>"
    )
    plot = "".join(
        f'\t\t\t<var type="{name}"/>\n'
        for name in ("displacement", "rotation", "beam stress", "beam stress couple", "beam strain", "beam curvature")
    )
    return deck(
        inspect.cleandoc(retry_one_element.__doc__),
        [
            control,
            section("Material", material),
            section(
                "Mesh",
                f'\t\t<Nodes name="Beam">\n\t\t\t<node id="1">0,0,0</node>\n\t\t\t<node id="2">{LENGTH:g},0,0</node>\n'
                "\t\t</Nodes>",
                '\t\t<Elements type="line2" name="Beam">\n\t\t\t<elem id="1">1,2</elem>\n\t\t</Elements>',
                nodeset("root", (1,)),
                nodeset("tip", (2,)),
            ),
            section("MeshDomains", '\t\t<BeamDomain name="Beam" mat="wire" type="linear-beam"/>'),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="root" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp" node_set="root" type="zero rotation">\n'
                "\t\t\t<u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="tip" type="zero displacement">\n\t\t\t<y_dof>1</y_dof>\n\t\t</bc>',
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="press" node_set="tip" type="nodal_load">\n'
                f'\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n\t\t\t<scale lc="1">{LOAD:g}</scale>\n'
                "\t\t</nodal_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (0.5, 1), (1, 1)])),
            section(
                "Output",
                f'\t\t<plotfile type="febio">\n{plot}\t\t</plotfile>',
                '\t\t<logfile>\n\t\t\t<node_data data="ux;uy;uz" delim=","/>\n\t\t</logfile>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "bm_retry_one_element": (
            retry_one_element(), 1, ["linear-beam", "line2", "nodal_load", "time_stepper", "max_retries"]),  # fmt: skip
    }
