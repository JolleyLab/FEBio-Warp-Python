"""Small inputs for self-contact of one part whose surface has two names.

The pair of a contact potential for self-contact can name one surface twice
(`sh_self_contact_fold`) or two surfaces that hold the same facets of the
same part. FEBio's FEContactPotential makes a surface of its own from each
name in both cases, and it finds neighbors by the nodes two elements share
and not by the surface they are on, so the two inputs are one problem. Each
is `sh_self_contact_fold` of generate.py, a folded shell strip:

    cp_fold_two_names            the secondary surface under a second name
    cp_fold_neighbors            one name, `exclude_neighbors` 0 and `w_tol`
                                 0.05, with a `kc` of 0.002: elements that
                                 share a node press on each other as well,
                                 so every pair of the strip's own facets in
                                 range acts
    cp_fold_neighbors_two_names  the same under two names
"""

from __future__ import annotations

import inspect
import re


def fold(note: str, names: int = 1, neighbors: bool = False) -> str:
    """The input text of one case."""
    from generate import shell_self_contact

    text = shell_self_contact(doc=inspect.cleandoc(__doc__) + f"\n\nThis input: {note}")
    if names == 2:
        (surface,) = re.findall(r'\t\t<Surface name="leaflet">.*?</Surface>', text, re.S)
        again = surface.replace('name="leaflet"', 'name="leaflet_again"')
        text = text.replace(surface, f"{surface}\n{again}", 1)
        text = text.replace("<secondary>leaflet</secondary>", "<secondary>leaflet_again</secondary>", 1)
    if neighbors:
        text = text.replace("<kc>2</kc>", "<kc>0.002</kc>", 1)
        text = text.replace(
            "<w_tol>0.6</w_tol>", "<w_tol>0.05</w_tol>\n\t\t\t<exclude_neighbors>0</exclude_neighbors>", 1
        )
    return text


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["contact potential", "self-contact", "elastic-shell"]
    return {
        "cp_fold_two_names": (fold("cp_fold_two_names", names=2), 2, tags),
        "cp_fold_neighbors": (fold("cp_fold_neighbors", neighbors=True), 2, [*tags, "exclude_neighbors"]),
        "cp_fold_neighbors_two_names": (
            fold("cp_fold_neighbors_two_names", names=2, neighbors=True), 2, [*tags, "exclude_neighbors"]),  # fmt: skip
    }
