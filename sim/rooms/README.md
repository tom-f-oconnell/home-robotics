# Rooms

`room.py` makes a furnished room (seeded sizes and positions) with nothing task-specific in it.
Any floor task can use it: pass your own bodies to `room.mjcf(extra_worldbody=...)`, tell the room
about them with `add_footprint`, and give `room.keep_out` to the robot. Furniture outlines, boxes,
flat tops and floor cells can be asked for without running a simulator.

Sizes are ordinary furniture sizes, not a real home's.

`items.py` has things that lie about in a home (socks, shoes, toys, a charger with its cable, a
cardboard box, a bottle...), each with its size, weight and where it belongs, plus containers and flat
tops as house tool list entries. Cloth is a chain of soft-jointed blocks, not cloth.
