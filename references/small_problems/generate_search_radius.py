"""Small inputs for sliding-elastic contact onto a target farther away than `search_radius`.

FEBio takes the facets a point may project onto from an octree of the target
and does not test their distance on the side the ray points to
(FECore/FENormalProjection.cpp, FEOctree.cpp). Whether a point is drawn to a
facet beyond `search_radius` then depends on the boxes of the octree. These
are `se_patch_to_target` and its variants (generate.py: a shell patch drawn
to a curved target 0.5 to 1.4 mm above it) with a `search_radius` of 0.3 mm:

    se_short_radius          200 tri3 target facets: part of the patch is
                             drawn from beyond the radius, part is not
    se_short_radius_quad     100 quad4 target facets
    se_short_radius_flipped  both surfaces flipped, and 0.7 mm: the target
                             lies on the other side of the ray, where the
                             radius does limit the distance, so that the
                             points under the top of the target are attached
                             only after their neighbours have lifted them
"""

from __future__ import annotations

RADIUS = 0.3


def _short(text: str, note: str, radius: float = RADIUS) -> str:
    from generate_sliding_auglag import _comment

    old = "<search_radius>5</search_radius>"
    assert text.count(old) == 1
    return _comment(text.replace(old, f"<search_radius>{radius:g}</search_radius>"), note)


def cases() -> dict:
    from generate import shell_patch_to_rigid_target as patch

    tags = ["sliding-elastic", "tension", "search_radius"]
    note = "with search_radius 0.3 (generate_search_radius.py)."
    return {
        "se_short_radius": (_short(patch(), f"se_patch_to_target {note}"), 2, tags),
        "se_short_radius_quad": (
            _short(patch(facets="quad4"), f"se_patch_to_quad_target {note}"), 2, tags + ["quad4 target"]),  # fmt: skip
        "se_short_radius_flipped": (
            _short(patch(flip=1), f"se_patch_to_target_flipped {note.replace('0.3', '0.7')}", 0.7), 2, tags + ["flip_primary", "flip_secondary"]),  # fmt: skip
    }
