"""The reference's keypoint classes, by structure.

The English class names VerteSkel's scorer aligns a run's names to: a run name from this list
is matched outright, any other by meaning, when it can be. The list is by kind and structure, never by species; the taxon's own
name for the same joint is inside it (the last joint of a leg is the forepaw on a carnivoran,
the front hoof on an ungulate, the knuckle on a primate). Paired names take `left_`/`right_`;
numbered samples (`spine_3`) are the agent's to add and are never given.

The declare tool's description carries the same list as prose. `off_list` is what the
declaration reply uses to say which of the model's names are not reference names.
"""
import re

CLASSES = {
    "column": ["skull_front", "skull_base", "neck_base", "pelvis", "tail_base", "tail_tip"],
    "column samples": ["neck_N", "spine_N", "tail_N"],
    "forelimb": ["shoulder", "elbow", "wrist", "forepaw", "front_hoof", "knuckle"],
    "wing": ["wing_elbow", "wing_wrist", "wing_tip"],
    "hindlimb": ["hip", "knee", "ankle", "hindpaw", "hind_hoof", "toe_base"],
    "fin": ["pectoral_fin_base", "pectoral_fin_tip", "pelvic_fin_base", "pelvic_fin_tip",
            "dorsal_fin_base", "dorsal_fin_tip", "second_dorsal_fin_base", "second_dorsal_fin_tip",
            "anal_fin_base", "anal_fin_tip", "tail_fin_upper_tip", "tail_fin_lower_tip",
            "tail_fin_tip", "flipper_base", "flipper_tip",
            "hind_flipper_base", "hind_flipper_tip", "fluke_tip"],
    "appendage": ["trunk_base", "trunk_tip"],
    "appendage samples": ["trunk_N"],
}
SAMPLE_STEMS = {"neck", "spine", "tail", "trunk"}
STEMS = {n for group, names in CLASSES.items() if "samples" not in group for n in names}
_SIDE = re.compile(r"^(left|right)_")
_NUMBERED = re.compile(r"^([a-z]+(?:_[a-z]+)*)_(\d+)$")


def stem(name):
    """The class a name would align to: the side prefix off, a numbered sample to its chain."""
    n = _SIDE.sub("", str(name).strip().lower())
    m = _NUMBERED.match(n)
    if m and m.group(1) in SAMPLE_STEMS:
        return m.group(1)
    return n


def in_vocabulary(name):
    st = stem(name)
    return st in STEMS or st in SAMPLE_STEMS


def off_list(names):
    """The names that are not reference names, in order. No "nearest" is offered: spelling
    distance does not follow meaning (`rostral_tip` is close to `tail_tip`), and a wrong hint
    is worse than none."""
    return [n for n in names if not in_vocabulary(n)]
