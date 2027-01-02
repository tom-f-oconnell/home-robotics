"""The things in the home, each with a lasting name such as "toaster-1", and the list of what a chore couldn't move.

    from homebot.home_objects import Home
    home = Home.open("outputs/home")                       # a folder: objects.json and a picture of each object
    o = home.see("toaster", pos=(1.2, 0.4, 0.95), size=(0.3, 0.2, 0.2), on="counter-1", picture=rgb)
    o.id                                                   # "toaster-1": the one already known there, else a new one
    home["toaster-1"]; home.find("toaster"); home.on("counter-1"); home.near((1.0, 0.4), 0.5)
    home.may_move("toaster-1", default="yes")              # "yes", "no" or "ask": the person's answer, else the default
    home.moved("vase-1", pos=(1.3, 0.4, 0.95))             # the robot has put it there
    home.flag("toaster-1", chore="wipe_counters", code="too_heavy", why="2.9 kg (6.4 lb)", surface="counter-1", blocked_m2=0.05)
    home.flagged("toaster-1")                              # its flags, so that a later run can try again what was only "out_of_reach"
    text = home.summary("wipe_counters")                   # one message for the end of a chore, "" if there is nothing new

    python -m homebot.home_objects list FOLDER
    python -m homebot.home_objects answer FOLDER toaster-1 work_around
    python -m homebot.home_objects page FOLDER map.html    # the map with everything on it, in one file
    python -m homebot.home_objects serve FOLDER            # the same page with buttons to answer and rename, on this computer only

Positions are in metres in the map's frame: `pos` is the middle of the object, `size` its full length, width and height, and `yaw` how
far its length is turned from x. An id is never used for another thing and never changes, also not when the person gives it a new name.

A flagged object is listed for review until the person answers:
    work_around   never touch it, and don't ask again
    may_move      the chore may move it. If it still can't, the object comes back on the list with the reason
    ask           leave it, and ask each time
    this_time     may be moved until the robot next reports that it did (`moved`), then "ask" again
"no" and "ask" both mean that a chore works around the object; after "ask" it flags it again.

Every change is read, made and written under a lock, so several chores may use one folder. Nothing here sends anything: a chore passes its
summary to homebot/alerts.py.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import html
import json
import math
import os
import re
import secrets
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ANSWERS = {"work_around": "Always work around it", "may_move": "May be moved", "ask": "Ask me each time", "this_time": "Yes, this time"}
MOVE = {"work_around": "no", "may_move": "yes", "ask": "ask", "this_time": "yes"}
# Short codes for why, for the program; `why` is for the person. Others are allowed.
CODES = {"fixed": "fixed in place", "too_heavy": "too heavy", "too_wide": "too wide for the hand", "fragile": "fragile",
         "hot_or_plugged_in": "hot or plugged in", "out_of_reach": "out of reach", "not_seen": "not seen well enough to reach for it", "no_room": "no room to put it", "dropped": "slipped from the hand"}
NEAR = 0.15  # m: a thing of the same name this close to where it was, or overlapping it, is the same one


@dataclass
class Thing:
    id: str
    name: str
    pos: list
    size: list
    yaw: float = 0.0
    on: str | None = None  # the id of what it stands on
    picture: str | None = None  # a file in the folder
    score: float | None = None  # how sure the camera was of the name
    first_seen: float = 0.0
    last_seen: float = 0.0
    sightings: int = 0
    called: list = field(default_factory=list)  # other names it is found under, such as the detector's after a person renamed it
    answer: str | None = None
    answered: float = 0.0


@dataclass
class Flag:
    thing: str
    chore: str
    why: str
    surface: str | None = None
    blocked_m2: float | None = None
    first: float = 0.0
    last: float = 0.0
    times: int = 1
    told: float = 0.0  # when a summary last had it
    code: str = ""  # one of CODES, or the chore's own

    @property
    def reason(self):
        code = CODES.get(self.code, self.code.replace("_", " "))
        return ", ".join(x for x in (code, self.why) if x) or "couldn't be moved"


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "thing"


RENAMED = {"cat bowls": "pet bowls"}  # names that homes saved earlier still have


def _of(cls, d):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in known})


def _numbers(v, n, what, least=None):
    v = [round(float(x), 4) for x in v]
    if len(v) != n or not all(math.isfinite(x) for x in v) or (least is not None and min(v) < least):
        raise ValueError(f"{what} should be {n} numbers in metres, not {v}")
    return v


def _extent(t):
    """Half its room along x and y."""
    c, s = abs(math.cos(t.yaw)), abs(math.sin(t.yaw))
    return (c * t.size[0] + s * t.size[1]) / 2, (s * t.size[0] + c * t.size[1]) / 2


def apart(a, b):
    """How far apart two things' middles are, or None if they can't be the same one."""
    d = math.dist(a.pos, b.pos)
    ea, eb = _extent(a), _extent(b)
    over = [min(a.pos[i] + ea[i], b.pos[i] + eb[i]) - max(a.pos[i] - ea[i], b.pos[i] - eb[i]) for i in (0, 1)]
    over.append(min(a.pos[2] + a.size[2] / 2, b.pos[2] + b.size[2] / 2) - max(a.pos[2] - a.size[2] / 2, b.pos[2] - b.size[2] / 2))
    small = min(4 * ea[0] * ea[1], 4 * eb[0] * eb[1])
    lie_over = min(over) > 0 and over[0] * over[1] > 0.3 * small
    return d if d <= NEAR or lie_over else None


class Home:
    def __init__(self, folder, clock=time.time):
        self.folder, self.clock = Path(folder), clock
        self.things: dict[str, Thing] = {}
        self.flags: list[Flag] = []
        self.numbers: dict[str, int] = {}  # the last number given out for each name
        self.plan: dict | None = None
        self._deep = 0
        self._load()

    @classmethod
    def open(cls, folder, **k):
        return cls(folder, **k)

    # ---- the file
    def _load(self):
        try:
            d = json.loads((self.folder / "objects.json").read_text())
        except FileNotFoundError:
            return
        self.things = {t["id"]: _of(Thing, {**t, "name": RENAMED.get(t["name"], t["name"])}) for t in d["things"]}
        self.flags = [_of(Flag, f) for f in d["flags"]]
        self.numbers, self.plan = d["numbers"], d.get("plan")

    @contextlib.contextmanager
    def _change(self):
        if self._deep:  # part of a larger change
            yield
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._load()
            self._deep = 1
            try:
                yield
                d = dict(things=[asdict(t) for t in self.things.values()], flags=[asdict(f) for f in self.flags], numbers=self.numbers, plan=self.plan)
                new = self.folder / "objects.json.new"
                new.write_text(json.dumps(d, indent=1))
                os.replace(new, self.folder / "objects.json")
            except BaseException:
                self.things, self.flags, self.numbers, self.plan = {}, [], {}, None
                self._load()  # as it was before
                raise
            finally:
                self._deep = 0

    # ---- what is where
    def __getitem__(self, id) -> Thing:
        return self.things[id]

    def __contains__(self, id):
        return id in self.things

    def __iter__(self):
        return iter(self.things.values())

    def __len__(self):
        return len(self.things)

    def find(self, name) -> list:
        """Everything of that name, the last seen first."""
        n = name.lower().strip()
        return sorted((t for t in self if n == t.name or n in t.called or n == t.id), key=lambda t: -t.last_seen)

    def on(self, surface) -> list:
        return [t for t in self if t.on == surface]

    def near(self, xy, r=0.5) -> list:
        return sorted((t for t in self if math.dist(t.pos[:2], xy[:2]) <= r), key=lambda t: math.dist(t.pos[:2], xy[:2]))

    def see(self, name, pos, size, yaw=0.0, on=None, picture=None, score=None, id=None) -> Thing:
        """The camera has seen it. Give `id` if the chore knows which one it is, as when it has just moved it."""
        name = name.lower().strip()
        with self._change():
            now = self.clock()
            new = Thing("", name, _numbers(pos, 3, "pos"), _numbers(size, 3, "size", 0.0), round(float(yaw), 4), on, None, score, now, now)
            if id is not None:
                t = self.things[id]
            else:
                there = [(d, o.id) for o in self if name == o.name or name in o.called for d in [apart(o, new)] if d is not None]
                t = self.things[min(there)[1]] if there else None
            if t is None:
                k = _slug(name)
                self.numbers[k] = self.numbers.get(k, 0) + 1
                new.id = f"{k}-{self.numbers[k]}"
                t = self.things[new.id] = new
            else:
                t.pos, t.size, t.yaw, t.last_seen = new.pos, new.size, new.yaw, now
                t.on = on if on is not None else t.on
                t.score = score if score is not None else t.score
            t.sightings += 1
            if picture is not None:
                t.picture = self._picture(t.id, picture)
            return t

    def _picture(self, id, picture):
        from PIL import Image

        im = Image.open(picture) if isinstance(picture, (str, os.PathLike)) else Image.fromarray(picture)
        im = im.convert("RGB")
        im.thumbnail((480, 480))
        (self.folder / "pictures").mkdir(exist_ok=True)
        name = f"pictures/{id}.jpg"
        im.save(self.folder / name, quality=85)
        return name

    def moved(self, id, pos, yaw=None, on=None) -> Thing:
        """The robot has put it there."""
        with self._change():
            t = self.things[id]
            t.pos = _numbers(pos, 3, "pos")
            t.yaw = t.yaw if yaw is None else round(float(yaw), 4)
            t.on = on if on is not None else t.on
            if t.answer == "this_time":
                t.answer = "ask"
            return t

    def rename(self, id, name) -> Thing:
        """A person's name for it. It keeps its id, and is still known by the name the camera gives it."""
        name = " ".join(name.lower().split())[:60]
        if not name:
            raise ValueError("a name can't be empty")
        with self._change():
            t = self.things[id]
            if name != t.name:
                t.called = [c for c in [*t.called, t.name] if c != name]
                t.name = name
            return t

    def forget(self, id):
        """It was no thing, or it is gone for good. Its id isn't given out again."""
        with self._change():
            t = self.things.pop(id)
            self.flags = [f for f in self.flags if f.thing != id]
            for o in self:
                o.on = None if o.on == id else o.on
            if t.picture:
                (self.folder / t.picture).unlink(missing_ok=True)

    # ---- what may be moved
    def may_move(self, id, default="ask") -> str:
        t = self.things[id]
        return MOVE[t.answer] if t.answer else default

    def flag(self, id, chore, why="", surface=None, blocked_m2=None, code="") -> Flag:
        """A chore had to work around it."""
        with self._change():
            self.things[id]  # a KeyError for what isn't on the map: `see` it first
            now = self.clock()
            f = next((f for f in self.flags if (f.thing, f.chore, f.surface) == (id, chore, surface)), None)
            if f is None:
                f = Flag(id, chore, why, surface, blocked_m2, now, now, code=code)
                self.flags.append(f)
            else:
                f.why, f.code, f.blocked_m2, f.last, f.times = why, code, blocked_m2, now, f.times + 1
            return f

    def flagged(self, id, chore=None) -> list:
        """Every flag on it, also those already answered, the last first."""
        return sorted((f for f in self.flags if f.thing == id and chore in (None, f.chore)), key=lambda f: -f.last)

    def answer(self, id, answer) -> Thing:
        if answer not in ANSWERS:
            raise ValueError(f"the answers are {', '.join(ANSWERS)}")
        with self._change():
            t = self.things[id]
            t.answer, t.answered = answer, self.clock()
            return t

    def _open(self, f):
        t = self.things[f.thing]
        return t.answer != "work_around" and (t.answer is None or f.last > t.answered)

    def to_review(self, chore=None) -> list:
        """(thing, its flags) still waiting for an answer, the most blocked first."""
        by = {}
        for f in self.flags:
            if self._open(f) and chore in (None, f.chore):
                by.setdefault(f.thing, []).append(f)
        return sorted(((self.things[i], fs) for i, fs in by.items()), key=lambda x: -sum(f.blocked_m2 or 0 for f in x[1]))

    def summary(self, chore, most=5) -> str:
        """What this chore worked around and the person hasn't been told of. Telling counts once: a second call gives ""."""
        with self._change():
            new = [f for f in self.flags if f.chore == chore and self._open(f) and f.last > f.told]
            if not new:
                return ""
            new.sort(key=lambda f: -(f.blocked_m2 or 0))
            n = len({f.thing for f in new})
            lines = [f"{chore.replace('_', ' ').capitalize()}: worked around {n} thing{'s' * (n != 1)}."]
            for f in new[:most]:
                where = f" on {self._say(f.surface)}" if f.surface else ""
                lines.append(f"- {self._say(f.thing)}{where}: {f.reason}")
            if len(new) > most:
                lines.append(f"- and {len(new) - most} more")
            lines.append("Say on the map what may be moved.")
            for f in new:
                f.told = self.clock()
            return "\n".join(lines)

    def _say(self, id):
        t = self.things.get(id)
        return id if t is None or t.id.startswith(_slug(t.name) + "-") else f"{t.name} ({id})"

    # ---- to look at
    def set_plan(self, picture, x0, y0, cell):
        """The floor map to draw under the objects: a picture with north (+y) up, its lower left corner at (x0, y0), `cell` metres a pixel."""
        from PIL import Image

        with self._change():
            im = Image.fromarray(picture)
            im.save(self.folder / "plan.png")
            self.plan = dict(x0=float(x0), y0=float(y0), w=im.width * cell, h=im.height * cell)

    def page(self, path=None, token=None) -> str:
        """The map as one web page. With a token (from `serve`) it has buttons."""
        text = _page(self, token)
        if path is not None:
            Path(path).write_text(text)
        return text


def _data(path, kind):
    try:
        return f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()
    except OSError:
        return ""


def _page(home, token):
    things = sorted(home, key=lambda t: t.id)
    waiting = {t.id: fs for t, fs in home.to_review()}
    if home.plan:
        p = home.plan
        x0, y0, w, h = p["x0"], p["y0"], p["w"], p["h"]
    else:
        xs, ys = [t.pos[0] for t in things] or [0], [t.pos[1] for t in things] or [0]
        x0, y0 = min(xs) - 1, min(ys) - 1
        w, h = max(xs) + 1 - x0, max(ys) + 1 - y0
    esc = lambda s: html.escape(str(s), quote=True)
    r = max(w, h) / 55
    svg = [f'<svg viewBox="0 0 {w:.3f} {h:.3f}" role="img" aria-label="Map of the home">']
    if home.plan:
        svg.append(f'<image href="{_data(home.folder / "plan.png", "png")}" width="{w:.3f}" height="{h:.3f}"/>')
    for t in sorted(things, key=lambda t: (t.id in waiting, -t.size[0] * t.size[1])):  # small and waiting ones on top
        x, y = t.pos[0] - x0, h - (t.pos[1] - y0)
        c = "thing wait" if t.id in waiting else "thing"
        svg.append(f'<g class="{c}" data-id="{esc(t.id)}" tabindex="0"><title>{esc(t.id)}</title><rect x="{-t.size[0] / 2:.3f}" y="{-t.size[1] / 2:.3f}" '
                   f'width="{t.size[0]:.3f}" height="{t.size[1]:.3f}" transform="translate({x:.3f} {y:.3f}) rotate({-math.degrees(t.yaw):.1f})"/>'
                   f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}"/><text x="{x:.3f}" y="{y:.3f}" font-size="{r * 1.1:.3f}">{things.index(t) + 1}</text></g>')
    svg.append("</svg>")
    cards = []
    for t in sorted(things, key=lambda t: (t.id not in waiting, t.id)):
        pic = _data(home.folder / t.picture, "jpeg") if t.picture else ""
        img = f'<img src="{pic}" alt="">' if pic else '<div class="none">no picture</div>'
        cm = " × ".join(f"{100 * v:.0f}" for v in t.size)
        on = f", on {esc(home._say(t.on))}" if t.on else ""
        name = "" if t.id.startswith(_slug(t.name) + "-") else f" <span>{esc(t.name)}</span>"
        rows = [f"<h3><b>{things.index(t) + 1}</b> {esc(t.id)}{name}</h3><p>{cm} cm{on}, last seen {time.strftime('%d %b %H:%M', time.localtime(t.last_seen))}</p>"]
        for f in waiting.get(t.id, []):
            part = f", {1e4 * f.blocked_m2:.0f} cm² not done" if f.blocked_m2 else ""
            rows.append(f'<p class="why">{esc(f.chore.replace("_", " ").capitalize())}: {esc(f.reason)}{part}</p>')
        if t.answer:
            rows.append(f"<p>Your answer: {esc(ANSWERS[t.answer])}</p>")
        if token:
            buttons = "".join(f'<button name="answer" value="{k}">{v}</button>' for k, v in ANSWERS.items())
            rows.append(f'<form method="post"><input type="hidden" name="token" value="{esc(token)}"><input type="hidden" name="id" value="{esc(t.id)}">{buttons}</form>'
                        f'<form method="post"><input type="hidden" name="token" value="{esc(token)}"><input type="hidden" name="id" value="{esc(t.id)}">'
                        f'<input name="name" value="{esc(t.name)}" aria-label="Name" maxlength="60"><button>Rename</button></form>')
        cards.append(f'<article id="{esc(t.id)}" class="{"wait" if t.id in waiting else ""}">{img}<div>{"".join(rows)}</div></article>')
    head = f"{len(things)} things, {len(waiting)} waiting for your answer" if waiting else f"{len(things)} things, none waiting for your answer"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Things in the home</title>
<style>{STYLE}</style><header><h1>Things in the home</h1><p>{head}. Click one on the map or in the list.</p></header>
<main><div class="map">{"".join(svg)}</div><div class="list">{"".join(cards)}</div></main><script>{SCRIPT}</script></html>"""


STYLE = """:root{--bg:#f6f7f5;--card:#fff;--ink:#1d2421;--dim:#5d6863;--line:#d5dbd7;--mark:#1f6f5c;--wait:#b3470f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{padding:16px 20px 8px}h1{font-size:20px;margin:0}header p,article p{margin:2px 0;color:var(--dim)}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(300px,2fr);gap:16px;padding:8px 20px 20px;align-items:start}
.map{position:sticky;top:8px;background:#fff;border:1px solid var(--line)}svg{display:block;width:100%;max-height:calc(100vh - 20px)}image{image-rendering:pixelated}
.thing{cursor:pointer;outline:none}.thing rect{fill:var(--mark);fill-opacity:.18;stroke:var(--mark);stroke-width:.02}.thing circle{fill:var(--mark)}
.thing text{fill:#fff;text-anchor:middle;dominant-baseline:central;font-weight:600}.thing.wait rect{fill:var(--wait);stroke:var(--wait)}.thing.wait circle{fill:var(--wait)}
.thing.on circle,.thing:focus circle{stroke:#111;stroke-width:.08}.thing.on rect{fill-opacity:.5}
.list{display:grid;gap:8px}article{display:flex;gap:12px;background:var(--card);border:1px solid var(--line);padding:10px;cursor:pointer}article>div:last-child{min-width:0}
article.on{outline:2px solid var(--ink)}article img,.none{width:112px;height:112px;object-fit:contain;background:#e9ecea;flex:none}.none{display:grid;place-items:center;color:var(--dim);font-size:13px}
h3{margin:0;font-size:15px}h3 b{display:inline-block;min-width:1.6em;color:#fff;background:var(--mark);text-align:center;border-radius:1em;font-size:13px}.wait h3 b{background:var(--wait)}h3 span{font-weight:400;color:var(--dim)}
article .why{color:var(--wait)}form{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}button,input{font:inherit;font-size:13px;padding:4px 8px;border:1px solid var(--line);background:#fff;color:var(--ink)}button{cursor:pointer}button:hover{border-color:var(--ink)}
@media(max-width:800px){main{grid-template-columns:minmax(0,1fr);padding:8px}.map{position:static}svg{max-height:60vh}}"""
SCRIPT = """function pick(id,from){document.querySelectorAll('.on').forEach(e=>e.classList.remove('on'));
const a=document.getElementById(id),g=document.querySelector('.thing[data-id="'+id+'"]');if(!a)return;a.classList.add('on');if(g)g.classList.add('on');
if(from!=='list')a.scrollIntoView({block:'nearest'});history.replaceState(null,'','#'+id)}
document.querySelectorAll('.thing').forEach(g=>{g.onclick=()=>pick(g.dataset.id);g.onkeydown=e=>{if(e.key==='Enter')pick(g.dataset.id)}});
document.querySelectorAll('article').forEach(a=>a.onclick=e=>{if(!e.target.closest('form'))pick(a.id,'list')});if(location.hash)pick(location.hash.slice(1));"""


def server(folder, port=8137):
    """The page with buttons, for this computer only. Another website open in the same browser can't answer in the person's place: a change
    needs the token that stands in the page, and the page is only given out under this computer's own name."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs

    token = secrets.token_urlsafe(16)

    class Page(BaseHTTPRequestHandler):
        def _own(self):
            ok = (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")
            if not ok:
                self.send_error(403)
            return ok

        def do_GET(self):
            if not self._own():
                return
            if self.path != "/":
                return self.send_error(404)
            body = Home.open(folder).page(token=token).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self._own():
                return
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n < 10_000:
                return self.send_error(400)
            q = {k: v[0] for k, v in parse_qs(self.rfile.read(n).decode(errors="replace")).items()}
            if not secrets.compare_digest(q.get("token", "").encode(), token.encode()):
                return self.send_error(403)
            home = Home.open(folder)
            try:
                if "answer" in q:
                    home.answer(q["id"], q["answer"])
                else:
                    home.rename(q["id"], q.get("name", ""))
            except (KeyError, ValueError):
                return self.send_error(400)
            self.send_response(303)
            self.send_header("Location", "/#" + q["id"])
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Page)


def main(argv) -> int:
    what = argv[0] if argv else ""
    if what not in ("list", "answer", "page", "serve") or len(argv) < 2 or (what == "answer" and len(argv) != 4):
        print(__doc__)
        return 2
    if not (Path(argv[1]) / "objects.json").exists():
        print(f"no objects.json in {argv[1]}", file=sys.stderr)
        return 1
    home = Home.open(argv[1])
    if what == "answer":
        try:
            print(f"{argv[2]}: {ANSWERS[home.answer(argv[2], argv[3]).answer]}")
        except KeyError:
            print(f"nothing on the map is called {argv[2]}", file=sys.stderr)
            return 1
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
    elif what == "page":
        out = argv[2] if len(argv) > 2 else "map.html"
        home.page(out)
        print(out)
    elif what == "serve":
        s = server(argv[1])
        print(f"http://127.0.0.1:{s.server_port}/  (Ctrl-C to stop)")
        with contextlib.suppress(KeyboardInterrupt):
            s.serve_forever()
    else:
        waiting = {t.id: fs for t, fs in home.to_review()}
        for t in sorted(home, key=lambda t: (t.id not in waiting, t.id)):
            why = "; ".join(f"{f.chore}: {f.reason}" for f in waiting.get(t.id, []))
            print(f"{t.id:24} {t.name:20} ({t.pos[0]:.2f}, {t.pos[1]:.2f}, {t.pos[2]:.2f})  {t.answer or '-':12} {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
