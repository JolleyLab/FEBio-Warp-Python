"""Writes the reduced cases of the retry-state diagnosis (no contact).

    python make_case.py beam   -> retry_beam.feb   a cantilever of linear-beam elements
    python make_case.py truss  -> retry_truss.feb  the same nodes as linear truss (no point history)

A cantilever along x (root clamped), a nodal load in z on the other nodes,
static, full Newton with the line search, max_refs small and FEBio's time
stepper, so that the first time step fails and is tried again.
"""

import sys

N = int(sys.argv[4]) if len(sys.argv) > 4 else 6  # elements
H = 0.2
MAX_REFS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
LOAD = float(sys.argv[2]) if len(sys.argv) > 2 else -0.07


def text(kind):
    nodes = "\n".join(f'\t\t\t<node id="{i + 1}">{0.35 + H * i:g},0.8,0</node>' for i in range(N + 1))
    elems = "\n".join(f'\t\t\t<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(N))
    free = ",".join(str(i) for i in range(2, N + 2))
    if kind == "beam":
        mat = (
            '<material id="1" name="wire" type="linear-beam">\n\t\t\t<density>1</density>\n\t\t\t<E>1000</E>\n'
            "\t\t\t<G>400</G>\n\t\t\t<A>0.01</A>\n\t\t\t<A1>0.01</A1>\n\t\t\t<A2>0.01</A2>\n"
            "\t\t\t<I1>1e-05</I1>\n\t\t\t<I2>1e-05</I2>\n\t\t</material>"
        )
        dom = '<BeamDomain name="Beam" mat="wire" type="linear-beam"/>'
        clamp = (
            '\t\t<bc name="clamp" node_set="root" type="zero rotation">\n'
            "\t\t\t<u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof>\n\t\t</bc>\n"
        )
    else:
        mat = (
            '<material id="1" name="wire" type="linear truss">\n\t\t\t<density>1</density>\n'
            "\t\t\t<E>1000</E>\n\t\t</material>"
        )
        dom = (
            '<BeamDomain name="Beam" mat="wire" type="linear-truss">\n'
            "\t\t\t<cross_sectional_area>0.01</cross_sectional_area>\n\t\t</BeamDomain>"
        )
        clamp = ""
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Material>
		{mat}
	</Material>
	<Mesh>
		<Nodes name="Beam">
{nodes}
		</Nodes>
		<Elements type="line2" name="Beam">
{elems}
		</Elements>
		<NodeSet name="root">1</NodeSet>
		<NodeSet name="loaded">{free}</NodeSet>
	</Mesh>
	<MeshDomains>
		{dom}
	</MeshDomains>
	<Boundary>
		<bc name="hold" node_set="root" type="zero displacement">
			<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>
		</bc>
{clamp}		<bc name="guide" node_set="loaded" type="zero displacement">
			<y_dof>1</y_dof>
		</bc>
	</Boundary>
	<Loads>
		<nodal_load name="press" node_set="loaded" type="nodal_load">
			<relative>0</relative>
			<dof>z</dof>
			<scale lc="1">{LOAD:g}</scale>
		</nodal_load>
	</Loads>
	<Step>
		<step id="1" name="press">
			<Control>
				<analysis>STATIC</analysis>
				<time_steps>4</time_steps>
				<step_size>0.05</step_size>
				<time_stepper type="default">
					<max_retries>10</max_retries>
					<opt_iter>10</opt_iter>
					<dtmin>1e-05</dtmin>
					<dtmax>0.05</dtmax>
				</time_stepper>
				<solver type="solid">
					<symmetric_stiffness>non-symmetric</symmetric_stiffness>
					<max_refs>{MAX_REFS}</max_refs>
					<dtol>1e-7</dtol>
					<etol>1e-12</etol>
					<rtol>0</rtol>
					<lstol>0.9</lstol>
					<qn_method type="BFGS">
						<max_ups>0</max_ups>
					</qn_method>
				</solver>
			</Control>
		</step>
	</Step>
	<LoadData>
		<load_controller id="1" type="loadcurve">
			<interpolate>LINEAR</interpolate>
			<extend>CONSTANT</extend>
			<points>
				<pt>0,0</pt>
				<pt>0.5,1</pt>
				<pt>1,1</pt>
			</points>
		</load_controller>
	</LoadData>
	<Output>
		<plotfile type="febio">
			<var type="displacement"/>
		</plotfile>
		<logfile>
			<node_data data="ux;uy;uz" delim=","/>
		</logfile>
	</Output>
</febio_spec>
"""


kind = sys.argv[1]
open(f"retry_{kind}.feb", "w").write(text(kind))
