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

Future<ui.Image> floorImage(FloorGrid g, MapLook look) {
  final px = Uint8List(g.w * g.h * 4);
  final of = [const Color(0x00000000), look.floor, look.taken, look.wall];
  for (var i = 0; i < g.cells.length; i++) {
    final c = of[g.cells[i] & 3], a = (c.a * 255).round();
    px[4 * i] = (c.r * a).round();
    px[4 * i + 1] = (c.g * a).round();
    px[4 * i + 2] = (c.b * a).round();
    px[4 * i + 3] = a;
  }
  final done = Completer<ui.Image>();
  ui.decodeImageFromPixels(px, g.w, g.h, ui.PixelFormat.rgba8888, done.complete);
  return done.future;
}

class MapView extends StatefulWidget {
  const MapView(this.robot, {super.key, this.onThing, this.onIcon, this.picked, this.look});
  final Robot robot;
  final void Function(Thing)? onThing;
  final void Function(Map<String, dynamic>)? onIcon;
  final String? picked;
  final ({double x, double y})? look; // a place to point out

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
    final reach = 26 / _zoom.value.getMaxScaleOnAxis();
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
    if (best != null) widget.onThing?.call(best);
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
      floorImage(g, look).then((im) {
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
        child: GestureDetector(
          onTapUp: _tap,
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
    _path(canvas, r, z);
    _things(canvas, r, z);
    for (final i in r.icons) {
      _icon(canvas, i, z);
    }
    final at = s._shown;
    if (at != null) _robot(canvas, at, r, z);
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

  void _robot(Canvas canvas, List<double> at, Robot r, double z) {
    // its place is the middle of the front axle; the body reaches 58 cm back from there
    const back = -0.585, front = 0.07, half = 0.277;
    final p = f.at(at[0], at[1]);
    canvas.save();
    canvas.translate(p.dx, p.dy);
    canvas.rotate(f.angle(at[2]));
    final k = f.scale, body = RRect.fromLTRBR(back * k, -half * k, front * k, half * k, Radius.circular(0.09 * k));
    final c = !r.reachable ? Colors.grey : r.state == 'paused' ? amber : scheme.primary;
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
