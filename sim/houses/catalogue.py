"""What is added to a house: the things the robot's chores need, and loose things for the floor.

`up` is which of the model's own axes points up (AI2-THOR's and Objaverse's are y-up; loose things lie on a flat side),
`size` its largest dimension in metres, where the model's own is wrong. Shapes are realistic meshes, not simulated cloth:
a sock here can't be picked up properly, only seen and driven round."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Thing:
    name: str  # what it is, in the words the robot is asked for it
    src: str  # Objaverse uid, a path under objects/thor, or "make:..." for one built here from boxes
    up: str = "y"
    size: float | None = None
    squash: float = 1.0  # along `up`


# The chores' furniture that these houses lack
DISHWASHERS = (Thing("dishwasher", "85a1547d3e5c44d5a4f3016a9903ccfd"), Thing("dishwasher", "214df65d886d41aab6ac689e1692f62a"))
KNIFE_BLOCK = Thing("knife block", "make:knife_block")
LITTER_BOX = Thing("litter box", "make:litter_box")
FOLDING_TABLE = Thing("folding table", "make:folding_table")
HAMPERS = (Thing("laundry basket", "926e2afa1d5c4bf6ab1ab1e7460ff62c", size=0.60), Thing("laundry basket", "d3816d262be141ad9bcbce8993a7c1ca"))
CAT_BOWLS = Thing("cat bowls", "make:cat_bowls")

JUNK = (
    Thing("grey sock", "106392791a1849199d167a99bcd4bd0c", "x", 0.28, 0.5),
    Thing("red sock", "ee3cfcf00b2841e0929ff8c560afcbd6", "x", 0.28, 0.4),
    Thing("jeans", "583bc3fd25e645f887bf8040355ea5af", "z", 0.95, 0.4),
    Thing("crumpled towel", "6edc341457e44603ab351470ab800493", "z", 0.60, 0.8),
    Thing("patterned towel", "2fbb8f56b1ba47bdb6746d95b6fc2242", "z", 0.60, 0.7),
    Thing("green garment", "b91e5ec369a741fcb5432698e7bef812", "y", 0.40, 0.7),
    Thing("toy mouse, blue", "33f008ad1f954472b23cafe7db20fe26", "y", 0.14),
    Thing("toy mouse, plush", "3badf1a197b242c2894c0b68416f7261", "y", 0.10),
    Thing("ball of cords", "b8ec2374757e423693debee76b1082a8", "y", 0.08),
    Thing("cat food can", "5a518840fd9e48cebfeae70a17021c93", "y", 0.10, 0.45),
    Thing("fork, wooden handle", "049431d3e5134947be37c6a3d289de4f", "z", 0.19),
    Thing("fork, steel", "2e138fb06d494f80b64d8dd5d665988b", "z", 0.19),
    Thing("extension cord", "fe08691db43c43c4bbf5d3a3aa99cbac", "y", 0.28),
    Thing("slipper", "a5a5626441924552affe1ff6b61755be", "y", 0.28),
    Thing("crumpled paper", "19ea890d5b3449f19a7e259e376c16b2", "y", 0.14),
    Thing("teddy bear", "Bedroom Objects/../Miscellaneous Objects/TeddyBear/Prefabs/Teddy_Bear_2", "y", 0.35),
)


def uids():
    return [t.src for t in (*DISHWASHERS, *HAMPERS, *JUNK) if len(t.src) == 32]
