/// The map: floor, the way the robot has gone, things, chore icons and the robot itself. Drag to move, pinch to zoom, tap a thing.
library;

import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';

import 'look.dart';
import 'robot.dart';

/// Where a place in the home (m, y up) is on the screen. A home that is wider than tall is shown turned by a quarter on an upright phone.
class MapFrame {
  MapFrame(this.grid, Size view) {
    var x0 = grid.w, y0 = grid.h, x1 = 0, y1 = 0;
    for (var j = 0; j < grid.h; j++) {
      for (var i = 0; i < grid.w; i++) {
        if (grid.cells[j * grid.w + i] != FloorGrid.unseen) {
          x0 = math.min(x0, i);
          x1 = math.max(x1, i + 1);
          y0 = math.min(y0, j);
          y1 = math.max(y1, j + 1);
        }
      }
    }
    if (x1 <= x0) (x0, y0, x1, y1) = (0, 0, grid.w, grid.h);
    left = grid.x0 + x0 * grid.cell;
    bottom = grid.y0 + y0 * grid.cell;
    final w = (x1 - x0) * grid.cell, h = (y1 - y0) * grid.cell;
    turned = (w - h) * (view.width - view.height) < 0 && math.max(w, h) > 1.15 * math.min(w, h);
    _w = w;
    _h = h;
    final a = turned ? h : w, b = turned ? w : h;
    const edge = 18.0;
    scale = math.min((view.width - 2 * edge) / a, (view.height - 2 * edge) / b);
    _off = Offset((view.width - a * scale) / 2, (view.height - b * scale) / 2);
  }

  final FloorGrid grid;
  late final double left, bottom, scale, _w, _h;
  late final bool turned;
  late final Offset _off;

  Offset at(double x, double y) {
    final u = x - left, v = y - bottom;
    return _off + (turned ? Offset(v, u) : Offset(u, _h - v)) * scale;
  }

  Offset world(Offset p) {
    final q = (p - _off) / scale;
    return turned ? Offset(left + q.dy, bottom + q.dx) : Offset(left + q.dx, bottom + _h - q.dy);
  }

  /// An angle in the home as one on the screen (clockwise from the right).
  double angle(double yaw) => turned ? math.pi / 2 - yaw : -yaw;

  double get homeWidth => _w;
}

Future<ui.Image> floorImage(FloorGrid g, MapLook look, RoomGrid? rooms, Brightness b) {
  final px = Uint8List(g.w * g.h * 4);
  final of = [const Color(0x00000000), look.floor, look.taken, look.wall];
  final same = rooms != null && rooms.w == g.w && rooms.h == g.h;
  final tint = {for (final r in rooms?.rooms ?? const <Room>[]) r.id: roomColor(r.colour, b)};
  final dark = {for (final e in tint.entries) e.key: Color.lerp(e.value, look.taken, 0.7)!};
  for (var i = 0; i < g.cells.length; i++) {
    final k = g.cells[i] & 3;
    final c = (same && (k == FloorGrid.floor || k == FloorGrid.taken) ? (k == FloorGrid.floor ? tint : dark)[rooms.of[i]] : null) ?? of[k], a = (c.a * 255).round();
    px[4 * i] = (c.r * a).round();
    px[4 * i + 1] = (c.g * a).round();
    px[4 * i + 2] = (c.b * a).round();
    px[4 * i + 3] = a;
  }
  final done = Completer<ui.Image>();
  ui.decodeImageFromPixels(px, g.w, g.h, ui.PixelFormat.rgba8888, done.complete);
  return done.future;
}

/// What a finger draws on the map, while it is being edited.
enum Pen { none, line, box, outline }

class MapView extends StatefulWidget {
  const MapView(this.robot,
      {super.key, this.onThing, this.onIcon, this.picked, this.look, this.onZone, this.onPlace, this.pen = Pen.none, this.onDrawn, this.rooms = const {}, this.zone, this.plain = false, this.ink = amber});
  final Robot robot;
  final void Function(Thing)? onThing;
  final void Function(Map<String, dynamic>)? onIcon;
  final String? picked;
  final ({double x, double y})? look; // a place to point out
  final void Function(Zone)? onZone;
  final void Function(double x, double y)? onPlace; // a tap anywhere on the floor
  final Pen pen;
  final void Function(List<List<double>>)? onDrawn;
  final Set<int> rooms; // the picked ones
  final String? zone; // the picked one
  final bool plain; // only the floor, rooms and zones
  final Color ink; // of what is being drawn

  @override
  State<MapView> createState() => _MapViewState();
}

class _MapViewState extends State<MapView> with SingleTickerProviderStateMixin {
  final _zoom = TransformationController();
  late final AnimationController _go = AnimationController(vsync: this, duration: const Duration(milliseconds: 260));
  ui.Image? _floor;
  int _of = -1;
  Brightness? _in;
  MapFrame? _frame;
  Size? _size;
  List<double>? _from, _to;
  List<Offset> _drawn = [];

  /// The corners of what has been drawn so far, on the screen.
  List<Offset> get _shape {
    if (_drawn.length < 2) return _drawn;
    final a = _drawn.first, b = _drawn.last;
    return switch (widget.pen) { Pen.line => [a, b], Pen.box => [a, Offset(b.dx, a.dy), b, Offset(a.dx, b.dy)], _ => _drawn };
  }

  void _done() {
    final f = _frame, p = _shape;
    setState(() => _drawn = []);
    if (f == null || p.length < 2) return;
    var size = 0.0;
    for (final q in p) {
      size = math.max(size, (q - p.first).distance);
    }
    if (size < 8 / _zoom.value.getMaxScaleOnAxis()) return; // a slip of the finger
    widget.onDrawn?.call([
      for (final q in p)
        if (f.world(q) case final w) [w.dx, w.dy]
    ]);
  }

  Robot get r => widget.robot;

  @override
  void initState() {
    super.initState();
    r.addListener(_changed);
    _changed();
  }

  @override
  void dispose() {
    r.removeListener(_changed);
    _go.dispose();
    _zoom.dispose();
    super.dispose();
  }

  void _changed() {
    final at = r.at;
    if (at != null && (_to == null || at[0] != _to![0] || at[1] != _to![1] || at[2] != _to![2])) {
      _from = _shown ?? at;
      _to = at;
      _go.forward(from: 0);
    }
    if (mounted) setState(() {});
  }

  /// The robot glides from one report to the next.
  List<double>? get _shown {
    final a = _from, b = _to;
    if (a == null || b == null) return b;
    final t = _go.value, turn = (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi;
    if ((b[0] - a[0]).abs() + (b[1] - a[1]).abs() > 1) return b;
    return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * turn];
  }

  void _tap(TapUpDetails d) {
    final f = _frame;
    if (f == null) return;
    final reach = 26 / _zoom.value.getMaxScaleOnAxis(), here = f.world(d.localPosition);
    if (widget.onPlace != null) return widget.onPlace!(here.dx, here.dy);
    for (final i in r.icons) {
      final p = f.at((i['at'][0] as num).toDouble(), (i['at'][1] as num).toDouble());
      if ((p - d.localPosition).distance < reach * 0.8) return widget.onIcon?.call(i);
    }
    Thing? best;
    var near = reach;
    for (final t in r.things) {
      final d0 = (f.at(t.x, t.y) - d.localPosition).distance;
      if (d0 < near) (best, near) = (t, d0);
    }
    if (best != null) return widget.onThing?.call(best);
    for (final z in r.zones) {
      if (z.sure || widget.onZone == null) continue;
      if (zonePath(f, z).getBounds().inflate(reach / 2).contains(d.localPosition)) return widget.onZone!(z);
    }
  }

  @override
  Widget build(BuildContext context) {
    final g = r.map, look = MapLook.of(context);
    if (g == null) {
      return Center(child: Text(r.everReached ? 'No map yet. It comes with the first chore.' : 'Looking for the robot…', style: Theme.of(context).textTheme.bodyLarge));
    }
    final b = Theme.of(context).brightness;
    if (_of != r.mapVersion || _in != b) {
      _of = r.mapVersion;
      _in = b;
      _frame = null;
      floorImage(g, look, r.rooms, b).then((im) {
        if (mounted) setState(() => _floor = im);
      });
    }
    return LayoutBuilder(builder: (context, box) {
      final size = box.biggest;
      if (_frame == null || _size != size) {
        _frame = MapFrame(g, size);
        _size = size;
      }
      return InteractiveViewer(
        transformationController: _zoom,
        minScale: 0.8,
        maxScale: 10,
        boundaryMargin: const EdgeInsets.all(160),
        panEnabled: widget.pen == Pen.none,
        scaleEnabled: widget.pen == Pen.none,
        child: GestureDetector(
          onTapUp: _tap,
          onPanStart: widget.pen == Pen.none ? null : (d) => setState(() => _drawn = [d.localPosition]),
          onPanUpdate: widget.pen == Pen.none
              ? null
              : (d) {
                  final gap = (_drawn.last - d.localPosition).distance * _zoom.value.getMaxScaleOnAxis();
                  if (widget.pen != Pen.outline) {
                    setState(() => _drawn = [_drawn.first, d.localPosition]);
                  } else if (gap > 6 && _drawn.length < 390) {
                    setState(() => _drawn = [..._drawn, d.localPosition]);
                  }
                },
          onPanEnd: widget.pen == Pen.none ? null : (_) => _done(),
          child: RepaintBoundary(
            child: CustomPaint(
              size: size,
              painter: _MapPainter(this, _frame!, look, Theme.of(context).colorScheme, Listenable.merge([_go, _zoom])),
            ),
          ),
        ),
      );
    });
  }
}

/// The middle of the dock's station, which stands behind the parked robot.
Offset dockPlace(MapFrame f, List<double> at) => f.at(at[0] - 0.70 * math.cos(at[2]), at[1] - 0.70 * math.sin(at[2]));

Path zonePath(MapFrame f, Zone z) => Path()..addPolygon([for (final p in z.shape) f.at(p.x, p.y)], z.shape.length > 2);

class _MapPainter extends CustomPainter {
  _MapPainter(this.s, this.f, this.look, this.scheme, Listenable again) : super(repaint: again);
  final _MapViewState s;
  final MapFrame f;
  final MapLook look;
  final ColorScheme scheme;

  @override
  void paint(Canvas canvas, Size size) {
    final r = s.r, z = s._zoom.value.getMaxScaleOnAxis(), g = f.grid;
    // the floor
    final im = s._floor;
    if (im != null) {
      canvas.save();
      final o = f.at(g.x0, g.y0), x = f.at(g.x0 + g.cell, g.y0) - o, y = f.at(g.x0, g.y0 + g.cell) - o;
      canvas.transform(Float64List.fromList([x.dx, x.dy, 0, 0, y.dx, y.dy, 0, 0, 0, 0, 1, 0, o.dx, o.dy, 0, 1]));
      canvas.drawImage(im, Offset.zero, Paint()..filterQuality = FilterQuality.none);
      canvas.restore();
    }
    _rooms(canvas, r, z);
    _zones(canvas, r, z);
    if (!s.widget.plain) {
      _path(canvas, r, z);
      _things(canvas, r, z);
      for (final i in r.icons) {
        _icon(canvas, i, z);
      }
    }
    final at = s._shown, dock = r.dock;
    if (dock != null) _dock(canvas, dock, z);
    if (at != null && !s.widget.plain) _robot(canvas, at, r, z);
    final p = s._shape;
    if (p.length > 1) {
      final d = Path()..addPolygon(p, s.widget.pen != Pen.line), c = s.widget.ink;
      if (s.widget.pen != Pen.line) canvas.drawPath(d, Paint()..color = c.withValues(alpha: 0.2));
      canvas.drawPath(d, _line(c, 3 / z));
    }
    final l = s.widget.look;
    if (l != null) {
      final p = f.at(l.x, l.y);
      canvas.drawCircle(p, 22 / z, Paint()..color = amber.withValues(alpha: 0.25));
      canvas.drawCircle(p, 22 / z, _line(amber, 2.5 / z));
    }
  }

  Paint _line(Color c, double w) => Paint()
    ..color = c
    ..style = PaintingStyle.stroke
    ..strokeWidth = w
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round;

  void _rooms(Canvas canvas, Robot r, double z) {
    final g = r.rooms;
    if (g == null || g.rooms.length < 2 && !s.widget.plain && !(g.rooms.firstOrNull?.named ?? false)) return;
    if (s.widget.rooms.isNotEmpty) {
      // the picked ones get an edge: every side between a square of theirs and one that isn't
      final edge = Path();
      for (var j = 0; j < g.h; j++) {
        for (var i = 0; i < g.w; i++) {
          if (!s.widget.rooms.contains(g.of[j * g.w + i])) continue;
          final x = g.x0 + i * g.cell, y = g.y0 + j * g.cell;
          void side(int di, int dj, double x0, double y0, double x1, double y1) {
            final a = i + di, b = j + dj;
            if (a < 0 || b < 0 || a >= g.w || b >= g.h || !s.widget.rooms.contains(g.of[b * g.w + a])) {
              final p = f.at(x0, y0), q = f.at(x1, y1);
              edge
                ..moveTo(p.dx, p.dy)
                ..lineTo(q.dx, q.dy);
            }
          }

          side(-1, 0, x, y, x, y + g.cell);
          side(1, 0, x + g.cell, y, x + g.cell, y + g.cell);
          side(0, -1, x, y, x + g.cell, y);
          side(0, 1, x, y + g.cell, x + g.cell, y + g.cell);
        }
      }
      canvas.drawPath(edge, _line(scheme.primary, 3 / z));
    }
    for (final q in g.rooms) {
      final on = s.widget.rooms.contains(q.id);
      _label(canvas, f.at(q.x, q.y), q.name, z, back: on ? scheme.primary : look.back.withValues(alpha: 0.82), ink: on ? scheme.onPrimary : look.ink);
    }
  }

  void _label(Canvas canvas, Offset p, String text, double z, {required Color back, required Color ink}) {
    final t = TextPainter(text: TextSpan(text: text, style: TextStyle(fontFamily: 'Roboto', fontWeight: FontWeight.w500, fontSize: 12 / z, color: ink)), textDirection: TextDirection.ltr, maxLines: 1, ellipsis: '…')
      ..layout(maxWidth: 130 / z);
    final box = Rect.fromCenter(center: p, width: t.width + 14 / z, height: t.height + 7 / z);
    canvas.drawRRect(RRect.fromRectAndRadius(box, Radius.circular(box.height / 2)), Paint()..color = back);
    t.paint(canvas, p - Offset(t.width / 2, t.height / 2));
    t.dispose();
  }

  void _zones(Canvas canvas, Robot r, double z) {
    for (final q in r.zones) {
      final c = zoneKinds[q.kind]?.$3 ?? amber, on = q.id == s.widget.zone, p = zonePath(f, q);
      if (q.shape.length > 2) {
        canvas.drawPath(p, Paint()..color = c.withValues(alpha: on ? 0.38 : 0.2));
        canvas.save();
        canvas.clipPath(p);
        final b = p.getBounds(), gap = 9 / z;
        for (var x = b.left - b.height; x < b.right; x += gap) {
          canvas.drawLine(Offset(x, b.bottom), Offset(x + b.height, b.top), _line(c.withValues(alpha: 0.45), 1.4 / z));
        }
        canvas.restore();
      }
      canvas.drawPath(p, _line(c, (on ? 4 : q.shape.length > 2 ? 2 : 4) / z));
      if (!q.sure) _label(canvas, p.getBounds().center, '${q.name}?', z, back: amber, ink: Colors.white);
      if (on) _label(canvas, p.getBounds().center, q.name, z, back: c, ink: Colors.white);
    }
  }

  void _path(Canvas canvas, Robot r, double z) {
    if (r.path.isEmpty) return;
    Path? line;
    PathPoint? was;
    String? chore;
    void draw() {
      if (line != null) {
        canvas.drawPath(line, _line(look.path, 3.6 / z));
        canvas.drawPath(line, _line(choreColor(r.chore(chore)?.icon), 1.8 / z));
      }
    }

    for (final p in r.path) {
      final q = f.at(p.x, p.y);
      // the robot has found out that it stands elsewhere: a line there would go through walls
      final jump = was != null && math.sqrt(math.pow(p.x - was.x, 2) + math.pow(p.y - was.y, 2)) > 0.2;
      if (line == null || jump || p.chore != chore) {
        draw();
        line = Path()..moveTo(q.dx, q.dy);
        chore = p.chore;
      } else {
        line.lineTo(q.dx, q.dy);
      }
      was = p;
    }
    draw();
  }

  void _things(Canvas canvas, Robot r, double z) {
    final held = r.held.values.toSet();
    final order = [...r.things]..sort((a, b) => a.waiting == b.waiting ? (b.length * b.width).compareTo(a.length * a.width) : (a.waiting ? 1 : -1));
    for (final t in order) {
      if (held.contains(t.name)) continue;
      final p = f.at(t.x, t.y), on = t.id == s.widget.picked, c = t.waiting ? amber : scheme.primary;
      canvas.save();
      canvas.translate(p.dx, p.dy);
      canvas.rotate(f.angle(t.yaw));
      final box = RRect.fromRectAndRadius(Rect.fromCenter(center: Offset.zero, width: t.length * f.scale, height: t.width * f.scale), Radius.circular(0.02 * f.scale));
      canvas.drawRRect(box, Paint()..color = c.withValues(alpha: on ? 0.45 : 0.2));
      canvas.drawRRect(box, _line(c.withValues(alpha: 0.8), 1.2 / z));
      canvas.restore();
      _badge(canvas, p, '${r.things.indexOf(t) + 1}', c, (t.waiting || on ? 9.5 : 8) / z, z);
    }
  }

  void _badge(Canvas canvas, Offset p, String text, Color c, double radius, double z) {
    canvas.drawCircle(p, radius + 1.2 / z, Paint()..color = Colors.white);
    canvas.drawCircle(p, radius, Paint()..color = c);
    final ink = c.computeLuminance() > 0.45 ? Colors.black : Colors.white;
    final t = TextPainter(text: TextSpan(text: text, style: TextStyle(fontFamily: 'Roboto', fontWeight: FontWeight.w700, fontSize: radius * 1.15, color: ink)), textDirection: TextDirection.ltr)
      ..layout();
    t.paint(canvas, p - Offset(t.width / 2, t.height / 2));
    t.dispose();
  }

  void _icon(Canvas canvas, Map<String, dynamic> i, double z) {
    final kind = s.r.chore(i['chore'] as String?)?.icon, c = choreColor(kind), data = choreIcon(kind);
    final p = f.at((i['at'][0] as num).toDouble(), (i['at'][1] as num).toDouble()), a = 13 / z;
    final box = RRect.fromRectAndRadius(Rect.fromCenter(center: p, width: 2 * a, height: 2 * a), Radius.circular(a * 0.55));
    canvas.drawRRect(box.inflate(1.6 / z), Paint()..color = Colors.white);
    canvas.drawRRect(box, Paint()..color = c);
    final t = TextPainter(
        text: TextSpan(text: String.fromCharCode(data.codePoint), style: TextStyle(fontFamily: data.fontFamily, package: data.fontPackage, fontSize: a * 1.45, color: Colors.white)),
        textDirection: TextDirection.ltr)
      ..layout();
    t.paint(canvas, p - Offset(t.width / 2, t.height / 2));
    t.dispose();
  }

  /// The charging dock: a station behind the place where the robot parks, so that both show while it charges.
  void _dock(Canvas canvas, List<double> at, double z) {
    final p = f.at(at[0], at[1]), k = f.scale;
    canvas.save();
    canvas.translate(p.dx, p.dy);
    canvas.rotate(f.angle(at[2]));
    final station = RRect.fromLTRBR(-0.80 * k, -0.24 * k, -0.60 * k, 0.24 * k, Radius.circular(0.05 * k));
    canvas.drawRRect(station, Paint()..color = dockColor);
    canvas.drawRRect(station, _line(Colors.white, 1.4 / z));
    canvas.restore();
    final c = dockPlace(f, at), a = 11 / z;
    canvas.drawCircle(c, a + 1.6 / z, Paint()..color = Colors.white);
    canvas.drawCircle(c, a, Paint()..color = dockColor);
    const data = dockIcon;
    final t = TextPainter(
        text: TextSpan(text: String.fromCharCode(data.codePoint), style: TextStyle(fontFamily: data.fontFamily, package: data.fontPackage, fontSize: a * 1.6, color: Colors.white)), textDirection: TextDirection.ltr)
      ..layout();
    t.paint(canvas, c - Offset(t.width / 2, t.height / 2));
    t.dispose();
    _label(canvas, c + Offset(0, (c.dy <= p.dy ? -22 : 22) / z), 'Dock', z, back: dockColor, ink: Colors.white);
  }

  /// The edges of what the cameras see, already in the robot's frame: solid for the front camera, faint and dashed for one that looks back.
  void _views(Canvas canvas, Robot r, double k, double z) {
    for (final v in r.views) {
      final from = Offset(v.x * k, -v.y * k), long = (v.front ? 1.5 : 1.0) * k;
      for (final side in const [-1, 1]) {
        final to = Offset.fromDirection(-(v.direction + side * v.half), long);
        final ink = _line(viewColor, (v.front ? 2.4 : 1.6) / z)
          ..shader = ui.Gradient.linear(from, from + to, [viewColor.withValues(alpha: v.front ? 1 : 0.5), viewColor.withValues(alpha: v.front ? 0.25 : 0.1)]);
        if (v.front) {
          canvas.drawLine(from, from + to, ink);
        } else {
          final dash = 5 / z, n = (long / (2 * dash)).floor();
          for (var i = 0; i < n; i++) {
            canvas.drawLine(from + to * (2 * i * dash / long), from + to * ((2 * i + 1) * dash / long), ink);
          }
        }
      }
    }
  }

  void _robot(Canvas canvas, List<double> at, Robot r, double z) {
    // its place is the middle of the front axle; the body reaches 58 cm back from there
    const back = -0.583, front = 0.069, half = 0.276; // to scale: everything fixed to the base, as outline_of in homebot/app/zones.py measures it
    final p = f.at(at[0], at[1]);
    canvas.save();
    canvas.translate(p.dx, p.dy);
    canvas.rotate(f.angle(at[2]));
    final k = f.scale, body = RRect.fromLTRBR(back * k, -half * k, front * k, half * k, Radius.circular(0.09 * k));
    final c = !r.reachable ? Colors.grey : r.state == 'paused' ? amber : scheme.primary;
    if (r.reachable) _views(canvas, r, k, z);
    canvas.drawRRect(body.shift(Offset(0, 1.5 / z)), Paint()
      ..color = const Color(0x55000000)
      ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 3));
    canvas.drawRRect(body, Paint()..color = Colors.white);
    canvas.drawRRect(body, _line(c, 2.2 / z));
    final nose = Path()
      ..moveTo((front - 0.05) * k, 0)
      ..lineTo((front - 0.25) * k, 0.12 * k)
      ..lineTo((front - 0.25) * k, -0.12 * k)
      ..close();
    canvas.drawPath(nose, Paint()..color = c);
    canvas.restore();
  }

  @override
  bool shouldRepaint(_MapPainter old) => true;
}
