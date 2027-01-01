"""A telescoping cat wand (extended) with a foam handle, standing in a cup.

Size from a shop listing (Pet Fit For Life retractable wand: 15 in shut, 40 in open, 86 g,
soft foam handle); string length, handle thickness and bend are guesses. The rod bends at
two springy joints. The string is a length limit between the rod's tip and the toy: it can go
slack and pull, but it has no thickness, so it can't wrap round or catch on anything. That
matters, because a string round a cat is the real danger with these toys.

Wand frame: origin at the bottom of the handle, z along the rod.
"""
import math

HANDLE_L, HANDLE_R = 0.20, 0.015  # foam; the hand holds it GRASP_Z up
GRASP_Z = 0.14
LENGTH = 1.02  # bottom of the handle to the tip
STRING = 0.60  # tied off short: hanging free it then ends above the hand, and a short string is harder to get wrapped up in
CUP_H, CUP_IN = 0.07, 0.019  # the cup it stands in: height, half width inside
TOY_R = 0.02
FLARE, FLARE_H = 0.015, 0.018  # a funnel on top of the cup: the foot has 2.5 mm to spare in it, and a camera isn't that good
BLOCK_H = 0.10  # the cup stands on a block, so that the hand can come from a little below without meeting the furniture
# A printed clip round the handle: two ribs either side of where the fingers go, and a square foot
# that keeps the wand from turning in its cup. Two fingers pinching a round handle can't stop it
# turning about the line between them; ribs can. They lie along the hand's approach, 25 degrees
# from below, so the clip also sets the angle. AhaRobot's fingers are 2 cm wide and sit from
# 16 mm below the grasp point to 4 mm above it, across the approach.
APPROACH = (0.0, -0.906, 0.423)
ACROSS = (0.0, 0.423, 0.906)
RIB_GAP, RIB_T = 0.0025, 0.003
FOOT = 0.0165  # half side


def mjcf(pos, toy_offset=(0.0, 0.10), clip=True) -> str:
    """The wand at `pos` (bottom of its handle), its cup on a block, and the toy hanging from its tip, over
    the side at toy_offset."""
    x, y, z = pos
    w = 0.004
    c = CUP_IN + w
    cup = "".join(f'<geom type="box" size="{sx} {sy} {CUP_H / 2}" pos="{px} {py} {CUP_H / 2}" rgba="0.3 0.3 0.35 1"/>'
                  for sx, sy, px, py in ((w, c + w, c, 0), (w, c + w, -c, 0), (c + w, w, 0, c), (c + w, w, 0, -c)))
    n, half = math.hypot(FLARE, FLARE_H), CUP_IN + FLARE + 0.002
    out, up = 0.002 * FLARE_H / n, 0.002 * FLARE / n  # the plates are 4 mm thick, and lie outside the slope
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        q = CUP_IN + FLARE / 2 + out
        cup += (f'<geom type="box" size="{n / 2} {half} 0.002" pos="{a * q} {b * q} {CUP_H + FLARE_H / 2 - up}" rgba="0.3 0.3 0.35 1" '
                f'xyaxes="{a * FLARE} {b * FLARE} {FLARE_H} {-b} {a} 0" friction="0.3 0.005 0.0001"/>')
    cup += f'<geom type="box" size="{c + w} {c + w} {BLOCK_H / 2}" pos="0 0 {-BLOCK_H / 2}" rgba="0.3 0.3 0.35 1"/>'
    ribs = ""
    if clip:
        for k, off in enumerate((-0.016 - RIB_GAP - RIB_T / 2, 0.004 + RIB_GAP + RIB_T / 2)):
            px = [GRASP_Z * (i == 2) + off * ACROSS[i] - 0.004 * APPROACH[i] for i in range(3)]
            ribs += (f'<geom name="wand_rib{k}" type="box" size="0.026 0.026 {RIB_T / 2}" pos="{px[0]} {px[1]} {px[2]}" '
                     f'xyaxes="1 0 0 0 {-APPROACH[1]} {-APPROACH[2]}" mass="0.004" rgba="0.95 0.8 0.1 1" friction="0.3 0.005 0.0001" solref="0.008 1"/>')
        ribs += (f'<geom name="wand_foot" type="box" size="{FOOT} {FOOT} 0.02" pos="0 0 0.0195" mass="0.006" rgba="0.95 0.8 0.1 1" '
                 'friction="0.3 0.005 0.0001" solref="0.01 1"/>')
    a, b = 0.42, 0.72  # where it bends
    rod = 'type="capsule" rgba="0.15 0.35 0.75 1" friction="0.4 0.005 0.0001" solref="0.02 1"'
    return f'''<body name="wand_cup" pos="{x} {y} {z - 0.001}">{cup}</body>
<body name="cat_wand" pos="{x} {y} {z + 0.001}"><freejoint name="cat_wand_free"/>
  <geom name="wand_handle" type="cylinder" size="{HANDLE_R} {HANDLE_L / 2}" pos="0 0 {HANDLE_L / 2}" mass="0.040" rgba="0.12 0.12 0.12 1"
        friction="1.0 0.02 0.0002" condim="4" solref="0.01 1" solimp="0.9 0.97 0.003"/>
  {ribs}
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


# How the string gives when a cat tugs: (N/m, m it gives before it is taut).
#   plain: thin cord. elastic: 30 to 40 cm of thin bungee cord tied into it (a guess).
#   rubber: the whole string is round natural rubber cord, 2.6 mm thick: 1 MPa (typical, not measured) x 5.3 mm2 / 0.6 m is
#   9 N/m, and it can stretch to three times its length. NOT a key reel: those pull with 2 to 4 N and then stop dead at 1.2 m.
GIVES = {"plain": None, "elastic": (25.0, 0.35), "rubber": (9.0, 1.3)}


def tendon(kind: str = "rubber") -> str:
    give = GIVES[kind]
    soft = f'stiffness="{give[0]}" damping="0.6" springlength="0 {STRING}"' if give else ""
    return f'''<spatial name="wand_string" limited="true" range="0 {STRING + (give[1] if give else 0.0)}" width="0.0025" rgba="0.95 0.95 0.95 1"
  {soft} solreflimit="0.015 1"><site site="wand_tip"/><site site="toy_ring"/></spatial>'''


TENDON = tendon()


def string_pull(m, d) -> float:
    """How hard the string pulls now (N)."""
    import mujoco

    t = m.tendon("wand_string").id
    n = d.nefc
    hit = (d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (d.efc_id[:n] == t)
    taut = float(abs(d.efc_force[:n][hit]).sum()) if hit.any() else 0.0
    return taut + float(m.tendon_stiffness[t]) * max(0.0, float(d.ten_length[t] - m.tendon_lengthspring[t, 1]))
