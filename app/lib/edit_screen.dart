/// Editing the map: rooms (name, split, merge, move a boundary) and zones. The robot makes each change and sends the result back, so that every phone shows
/// the same.
library;

import 'package:material_ui/material_ui.dart';

import 'look.dart';
import 'map_view.dart';
import 'robot.dart';

class EditScreen extends StatefulWidget {
  const EditScreen(this.robot, {super.key, this.zone});
  final Robot robot;
  final String? zone; // opened on this one

  @override
  State<EditScreen> createState() => _EditScreenState();
}

class _EditScreenState extends State<EditScreen> {
  Robot get r => widget.robot;
  late bool _zones = widget.zone != null;
  late String? _zone = widget.zone;
  final _rooms = <int>{};
  String? _tool; // split, give, or the kind of zone to draw
  Pen _pen = Pen.none;
  bool _busy = false;

  Future<Answer> _ask(String what, Map<String, dynamic> more) async {
    setState(() => _busy = true);
    final a = await r.ask(what, more);
    if (mounted) {
      setState(() => _busy = false);
      if (!a.ok) _say(a.why);
    }
    return a;
  }

  void _say(String text) => ScaffoldMessenger.of(context)
    ..hideCurrentSnackBar()
    ..showSnackBar(SnackBar(content: Text(text), behavior: SnackBarBehavior.floating));

  void _take(String? tool, Pen pen) => setState(() {
        _tool = tool;
        _pen = pen;
      });

  void _place(double x, double y) {
    if (_zones) {
      Zone? best;
      var near = 0.3;
      for (final z in r.zones) {
        final d = z.shape.length > 2 && _inside(z, x, y) ? 0.0 : _edge(z, x, y);
        if (d < near) (best, near) = (z, d);
      }
      return setState(() => _zone = best?.id);
    }
    final room = r.rooms?.at(x, y);
    setState(() {
      if (room == null) {
        _rooms.clear();
      } else if (!_rooms.remove(room.id)) {
        if (_rooms.length > 1) _rooms.remove(_rooms.first);
        _rooms.add(room.id);
      }
    });
  }

  static bool _inside(Zone z, double x, double y) {
    var odd = false;
    for (var i = 0, j = z.shape.length - 1; i < z.shape.length; j = i++) {
      final a = z.shape[i], b = z.shape[j];
      if ((a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x) odd = !odd;
    }
    return odd;
  }

  static double _edge(Zone z, double x, double y) {
    var best = double.infinity;
    for (var i = 0; i < z.shape.length; i++) {
      final a = z.shape[i], b = z.shape[(i + 1) % z.shape.length], dx = b.x - a.x, dy = b.y - a.y, n = dx * dx + dy * dy;
      final t = n == 0 ? 0.0 : (((x - a.x) * dx + (y - a.y) * dy) / n).clamp(0.0, 1.0);
      final d = Offset(a.x + t * dx - x, a.y + t * dy - y).distance;
      if (d < best) best = d;
    }
    return best;
  }

  Future<void> _drawn(List<List<double>> shape) async {
    final tool = _tool;
    if (_zones) {
      final a = await _ask('zone', {'edit': 'add', 'kind': tool, 'shape': shape});
      if (!a.ok || !mounted) return;
      _zone = a.more['zone'] as String?;
      _take(null, Pen.none);
    } else if (_rooms.isNotEmpty) {
      final a = await _ask('room', tool == 'split' ? {'edit': 'split', 'room': _rooms.first, 'line': shape} : {'edit': 'give', 'room': _rooms.first, 'outline': shape});
      if (a.ok && mounted) {
        if (a.more['room'] is int) _rooms.add(a.more['room'] as int);
        _take(null, Pen.none);
      }
    }
  }

  Future<String?> _name(String title, String now, List<String> ideas) {
    final c = TextEditingController(text: now);
    return showDialog<String>(
        context: context,
        builder: (context) => AlertDialog(
              title: Text(title),
              content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
                TextField(controller: c, autofocus: true, maxLength: 40, onSubmitted: (v) => Navigator.pop(context, v)),
                Wrap(spacing: 8, runSpacing: 8, children: [for (final i in ideas) ActionChip(label: Text(i), onPressed: () => Navigator.pop(context, i))]),
              ]),
              actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')), TextButton(onPressed: () => Navigator.pop(context, c.text), child: const Text('Save'))],
            ));
  }

  Future<void> _nameRoom() async {
    final q = r.rooms?.rooms.where((q) => q.id == _rooms.first).firstOrNull;
    if (q == null) return;
    final used = {for (final o in r.rooms!.rooms) o.name};
    final n = await _name('What is this room called?', q.named ? q.name : '',
        [for (final i in const ['Kitchen', 'Living room', 'Bedroom', 'Bathroom', 'Hallway', 'Dining room', 'Office']) if (!used.contains(i)) i]);
    if (n != null && n.trim().isNotEmpty) await _ask('room', {'edit': 'rename', 'room': q.id, 'name': n});
  }

  Future<void> _merge() async {
    final a = await _ask('room', {'edit': 'merge', 'rooms': _rooms.toList()});
    if (a.ok && mounted) {
      setState(() => _rooms
        ..clear()
        ..add(a.more['room'] as int));
    }
  }

  Future<void> _newZone() async {
    final got = await showModalBottomSheet<(String, Pen)>(
        context: context,
        showDragHandle: true,
        isScrollControlled: true,
        builder: (context) => SafeArea(
              child: Column(mainAxisSize: MainAxisSize.min, children: [
                for (final k in zoneKinds.entries)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(20, 0, 20, 14),
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Row(children: [Icon(k.value.$2, color: k.value.$3), const SizedBox(width: 10), Text(k.value.$1, style: Theme.of(context).textTheme.titleMedium)]),
                      Padding(padding: const EdgeInsets.symmetric(vertical: 4), child: Text(k.value.$4, style: Theme.of(context).textTheme.bodySmall)),
                      Wrap(spacing: 8, children: [
                        ActionChip(avatar: const Icon(Icons.crop_din, size: 18), label: const Text('Rectangle'), onPressed: () => Navigator.pop(context, (k.key, Pen.box))),
                        ActionChip(avatar: const Icon(Icons.gesture, size: 18), label: const Text('Any shape'), onPressed: () => Navigator.pop(context, (k.key, Pen.outline))),
                        if (k.key != 'keep_dry') ActionChip(avatar: const Icon(Icons.horizontal_rule, size: 18), label: const Text('Line'), onPressed: () => Navigator.pop(context, (k.key, Pen.line))),
                      ]),
                    ]),
                  ),
              ]),
            ));
    if (got != null && mounted) _take(got.$1, got.$2);
  }

  Future<void> _remove(Zone z) async {
    final yes = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
              title: Text('Take away "${z.name}"?'),
              content: Text(z.kind == 'keep_dry' ? 'The robot may mop there again.' : 'The robot may drive there again.${z.kind == 'drop' ? ' Only do this if there is no drop.' : ''}'),
              actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Keep it')), TextButton(onPressed: () => Navigator.pop(context, true), child: const Text('Take it away'))],
            ));
    if (yes == true) {
      await _ask('zone', {'edit': 'remove', 'zone': z.id});
      if (mounted) setState(() => _zone = null);
    }
  }

  String _hint(Zone? z) {
    if (_pen == Pen.line) return _zones ? 'Draw a line with one finger. It works like a wall.' : 'Draw a line across the room.';
    if (_pen == Pen.box) return 'Drag from one corner to the other.';
    if (_pen == Pen.outline) return _zones ? 'Draw round the place with one finger.' : 'Draw round the part that belongs to this room too.';
    if (_zones) return z == null ? 'Tap a zone, or add one.' : '${z.name}${z.name == zoneKinds[z.kind]?.$1 ? '' : ': ${zoneKinds[z.kind]?.$1.toLowerCase() ?? z.kind}'}${z.sure ? '' : '. The robot found this by camera. Is it right?'}';
    return switch (_rooms.length) { 0 => 'Tap a room. Tap a second one to merge them.', 1 => '${r.rooms?.rooms.where((q) => q.id == _rooms.first).firstOrNull?.name ?? ''}, ${r.rooms?.rooms.where((q) => q.id == _rooms.first).firstOrNull?.m2.toStringAsFixed(1) ?? ''} m²', _ => 'Two rooms picked.' };
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
      listenable: r,
      builder: (context, _) {
        _rooms.removeWhere((i) => !(r.rooms?.rooms.any((q) => q.id == i) ?? false));
        final z = r.zones.where((z) => z.id == _zone).firstOrNull, can = r.reachable && !_busy, s = Theme.of(context).colorScheme;
        Widget b(String label, IconData icon, VoidCallback? go) => Expanded(
              child: TextButton(
                onPressed: can ? go : null,
                style: TextButton.styleFrom(padding: const EdgeInsets.symmetric(vertical: 8)),
                child: Column(mainAxisSize: MainAxisSize.min, children: [Icon(icon), const SizedBox(height: 4), Text(label, maxLines: 1)]),
              ),
            );
        final one = _rooms.length == 1;
        return Scaffold(
          appBar: AppBar(title: const Text('Edit map'), actions: [
            if (!_zones) TextButton.icon(onPressed: can && (r.rooms?.undo ?? false) ? () => _ask('room', {'edit': 'undo'}) : null, icon: const Icon(Icons.undo), label: const Text('Undo')),
          ]),
          body: SafeArea(
            child: Column(children: [
              SegmentedButton<bool>(
                segments: const [ButtonSegment(value: false, label: Text('Rooms'), icon: Icon(Icons.meeting_room_outlined)), ButtonSegment(value: true, label: Text('Zones'), icon: Icon(Icons.do_not_disturb_on_outlined))],
                selected: {_zones},
                showSelectedIcon: false,
                onSelectionChanged: (v) {
                  _zones = v.first;
                  _zone = null;
                  _take(null, Pen.none);
                },
              ),
              if (r.check != null)
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 10, 16, 0),
                  child: Row(children: [
                    Expanded(child: Text('${r.check}. Put them right, and it may drive again.', style: const TextStyle(color: amber))),
                    TextButton(onPressed: can ? () => _ask('zone', {'edit': 'checked'}) : null, child: const Text('The map is right')),
                  ]),
                ),
              Expanded(
                child: ClipRect(
                  child: MapView(r,
                      plain: true,
                      rooms: _zones ? const {} : _rooms,
                      zone: _zones ? _zone : null,
                      pen: _pen,
                      onPlace: _place,
                      onDrawn: _drawn,
                      ink: _zones ? zoneKinds[_tool]?.$3 ?? amber : s.primary),
                ),
              ),
              Material(
                color: s.surface,
                elevation: 3,
                borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 14, 12, 10),
                  child: Column(mainAxisSize: MainAxisSize.min, children: [
                    Padding(padding: const EdgeInsets.symmetric(horizontal: 8), child: Text(_hint(z), textAlign: TextAlign.center)),
                    const SizedBox(height: 8),
                    if (_pen != Pen.none)
                      Row(children: [b('Cancel', Icons.close, () => _take(null, Pen.none))])
                    else if (!_zones)
                      Row(children: [
                        b('Name', Icons.edit_outlined, one ? _nameRoom : null),
                        b('Split', Icons.content_cut, one ? () => _take('split', Pen.line) : null),
                        b('Boundary', Icons.gesture, one ? () => _take('give', Pen.outline) : null),
                        b('Merge', Icons.join_full_outlined, _rooms.length == 2 ? _merge : null),
                      ])
                    else
                      Row(children: [
                        b('Add', Icons.add, _newZone),
                        if (z != null && !z.sure) b('It\'s right', Icons.check, () => _ask('zone', {'edit': 'change', 'zone': z.id})),
                        b('Name', Icons.edit_outlined, z == null
                            ? null
                            : () async {
                                final n = await _name('What is there?', z.name, const ['Stairs', 'Front door', 'Balcony', 'Pet bowls']);
                                if (n != null && n.trim().isNotEmpty) await _ask('zone', {'edit': 'change', 'zone': z.id, 'name': n});
                              }),
                        b('Take away', Icons.delete_outline, z == null ? null : () => _remove(z)),
                      ]),
                  ]),
                ),
              ),
            ]),
          ),
        );
      });
}
