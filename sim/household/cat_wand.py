"""A telescoping cat wand (extended) with a foam handle, standing in a cup.

Size from a shop listing (Pet Fit For Life retractable wand: 15 in shut, 40 in open, 86 g,
soft foam handle); string length, handle thickness and bend are guesses. The rod bends at
two springy joints. The string is a length limit between the rod's tip and the toy: it can go
slack and pull, but it has no thickness, so it can't wrap round or catch on anything. That
matters, because a string round a cat is the real danger with these toys.

Wand frame: origin at the bottom of the handle, z along the rod.
"""

HANDLE_L, HANDLE_R = 0.20, 0.015  # foam; the hand holds it GRASP_Z up
GRASP_Z = 0.12
LENGTH = 1.02  # bottom of the handle to the tip
STRING = 0.85
CUP_H, CUP_IN = 0.05, 0.021  # the cup it stands in: height, half width inside
TOY_R = 0.02


def mjcf(pos, toy_offset=(0.0, 0.14)) -> str:
    """The wand at `pos` (bottom of its handle), its cup, and the toy hanging from its tip, over
    the side at toy_offset."""
    x, y, z = pos
    w = 0.004
    c = CUP_IN + w
    cup = "".join(f'<geom type="box" size="{sx} {sy} {CUP_H / 2}" pos="{px} {py} {CUP_H / 2}" rgba="0.3 0.3 0.35 1"/>'
                  for sx, sy, px, py in ((w, c + w, c, 0), (w, c + w, -c, 0), (c + w, w, 0, c), (c + w, w, 0, -c)))
    a, b = 0.42, 0.72  # where it bends
    rod = 'type="capsule" rgba="0.15 0.35 0.75 1" friction="0.4 0.005 0.0001" solref="0.02 1"'
    return f'''<body name="wand_cup" pos="{x} {y} {z - 0.001}">{cup}</body>
<body name="cat_wand" pos="{x} {y} {z + 0.001}"><freejoint name="cat_wand_free"/>
  <geom name="wand_handle" type="cylinder" size="{HANDLE_R} {HANDLE_L / 2}" pos="0 0 {HANDLE_L / 2}" mass="0.040" rgba="0.12 0.12 0.12 1"
        friction="1.0 0.02 0.0002" condim="4" solref="0.01 1" solimp="0.9 0.97 0.003"/>
  <geom {rod} size="0.004" fromto="0 0 {HANDLE_L} 0 0 {a}" mass="0.022"/>
  <body name="wand_mid" pos="0 0 {a}"><joint name="wand_bend1" type="ball" stiffness="9" damping="0.12" armature="0.0005"/>
    <geom {rod} size="0.003" fromto="0 0 0 0 0 {b - a}" mass="0.014"/>
    <body name="wand_end" pos="0 0 {b - a}"><joint name="wand_bend2" type="ball" stiffness="3" damping="0.05" armature="0.0003"/>
      <geom {rod} size="0.002" fromto="0 0 0 0 0 {LENGTH - b}" mass="0.008"/>
      <site name="wand_tip" pos="0 0 {LENGTH - b}" size="0.004" rgba="1 0.3 0.1 1"/>
    </body></body>
</body>
<body name="cat_toy" pos="{x + toy_offset[0]} {y + toy_offset[1]} {z + LENGTH - STRING + 0.03}">
  <joint name="cat_toy_free" type="free" damping="0.004"/>
  <geom name="cat_toy" type="sphere" size="{TOY_R}" mass="0.010" rgba="0.9 0.15 0.35 1" friction="0.5 0.01 0.001" condim="4"/>
  <geom type="ellipsoid" size="0.012 0.035 0.006" pos="0 0.03 0.012" contype="0" conaffinity="0" mass="0" rgba="0.95 0.75 0.1 1"/>
  <site name="toy_ring" size="0.003"/>
</body>'''


TENDON = f'''<spatial name="wand_string" limited="true" range="0 {STRING}" width="0.0025" rgba="0.95 0.95 0.95 1"
  solreflimit="0.015 1"><site site="wand_tip"/><site site="toy_ring"/></spatial>'''


def string_pull(m, d) -> float:
    """How hard the string pulls now (N)."""
    import mujoco

    t = m.tendon("wand_string").id
    n = d.nefc
    hit = (d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (d.efc_id[:n] == t)
    return float(abs(d.efc_force[:n][hit]).sum()) if hit.any() else 0.0
