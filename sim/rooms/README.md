# Rooms

`room.py` makes a furnished room (seeded sizes and positions) with nothing task-specific in it.
Any floor task can use it: pass your own bodies to `room.mjcf(extra_worldbody=...)`, tell the room
about them with `add_footprint`, and give `room.keep_out` to the robot. Furniture outlines, boxes,
flat tops and floor cells can be asked for without running a simulator.

Sizes are ordinary furniture sizes, not Tom's rooms.
