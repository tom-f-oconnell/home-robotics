// The app against a made-up hub.
import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:homebot_app/look.dart';
import 'package:homebot_app/main.dart';
import 'package:homebot_app/map_view.dart';
import 'package:homebot_app/push.dart';
import 'package:homebot_app/robot.dart';
import 'package:homebot_app/vacuum_sheet.dart';
import 'package:material_ui/material_ui.dart';
import 'package:stream_channel/stream_channel.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

class FakeHub extends StreamChannelMixin implements WebSocketChannel {
  final _out = StreamController<dynamic>(sync: true);
  final heard = <Map<String, dynamic>>[];
  late final _Sink _sink = _Sink((m) => heard.add(jsonDecode(m as String) as Map<String, dynamic>));
  int n = 0;

  void say(Map<String, dynamic> m) => _out.add(jsonEncode(m));
  void everything(Map<String, dynamic> robot, {Map<String, dynamic>? map, List things = const [], List zones = const []}) => say({
        'n': n,
        'now': 100.0,
        'all': {
          'robot': robot,
          'hub': {'simulated': true},
          'map': map,
          'things': things,
          'rooms': map == null ? null : rooms,
          'zones': zones,
          'path': {'points': [], 'icons': []},
          'alerts': [],
          'chores': [
            {'id': 'clear_floor', 'title': 'Clear the floor', 'icon': 'floor', 'minutes': 25, 'wh': 50}
          ]
        }
      });
  void set(String section, dynamic v) => say({'n': ++n, 'now': 100.0, 'set': section, 'v': v});

  @override
  Stream get stream => _out.stream;
  @override
  WebSocketSink get sink => _sink;
  @override
  Future<void> get ready => Future.value();
  @override
  int? get closeCode => null;
  @override
  String? get closeReason => null;
  @override
  String? get protocol => null;
}

class _Way extends Way {
  Map<String, dynamic>? app;
  @override
  bool get possible => true;
  @override
  Future<String?> token(Map<String, dynamic> app) async {
    this.app = app;
    return 'an address';
  }
}

class _Sink implements WebSocketSink {
  _Sink(this._add);
  final void Function(dynamic) _add;
  @override
  void add(dynamic m) => _add(m);
  @override
  void addError(Object error, [StackTrace? stackTrace]) {}
  @override
  Future addStream(Stream stream) => stream.forEach(_add);
  @override
  Future close([int? closeCode, String? closeReason]) => Future.value();
  @override
  Future get done => Future.value();
}

const docked = {'state': 'docked', 'battery': 82, 'charging': true, 'held': <String, dynamic>{}, 'at': null, 'chore': null, 'step': null};
const working = {'state': 'working', 'battery': 80, 'charging': false, 'held': <String, dynamic>{}, 'at': [1.0, 1.0, 0.0], 'chore': 'clear_floor', 'step': 'Looking round'};
const room = {
  'cell': 0.5,
  'x0': 0.0,
  'y0': 0.0,
  'w': 4,
  'h': 3,
  'runs': [3, 4, 1, 4, 3, 4]
};

const rooms = {
  'rooms': [
    {'id': 1, 'name': 'Kitchen', 'named': true, 'colour': 0, 'm2': 0.5, 'at': [0.5, 0.75]},
    {'id': 7, 'name': 'Room 7', 'named': false, 'colour': 1, 'm2': 0.5, 'at': [1.5, 0.75]},
  ],
  'undo': false,
  'map': {
    'cell': 0.5,
    'x0': 0.0,
    'y0': 0.0,
    'w': 4,
    'h': 3,
    'runs': [0, 4, 1, 2, 7, 2, 0, 4]
  }
};

Future<(Robot, FakeHub)> show(WidgetTester t, Map<String, dynamic> robot, {Map<String, dynamic>? map, List things = const []}) async {
  final hub = FakeHub(), r = Robot(Uri.parse('ws://robot/ws'), connector: (_) => hub)..start();
  await t.pumpWidget(HomebotApp(r));
  await t.pump();
  hub.everything(robot, map: map, things: things);
  await t.pump();
  addTearDown(r.dispose);
  return (r, hub);
}

void main() {
  test('a map is unpacked by rows, the lowest first', () {
    final g = FloorGrid(room);
    expect(g.cells, [3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3]);
  });

  test('places on the screen and in the home belong together', () {
    final g = FloorGrid(room);
    for (final view in const [Size(300, 600), Size(600, 300)]) {
      final f = MapFrame(g, view), p = f.world(f.at(0.7, 1.2));
      expect(f.turned, view.width < view.height);
      expect(p.dx, closeTo(0.7, 1e-9));
      expect(p.dy, closeTo(1.2, 1e-9));
      // a robot that looks along +x looks the way +x goes on the screen, and nothing is mirrored
      final along = (f.at(1, 0) - f.at(0, 0)).direction, up = (f.at(0, 1) - f.at(0, 0)).direction;
      expect(f.angle(0), closeTo(along, 1e-9));
      expect(Offset.fromDirection(f.angle(1.5707963)).dx, closeTo(Offset.fromDirection(up).dx, 1e-6));
      expect(Offset.fromDirection(f.angle(1.5707963)).dy, closeTo(Offset.fromDirection(up).dy, 1e-6));
    }
  });

  testWidgets('every screen says that this is no emergency stop', (t) async {
    final (_, hub) = await show(t, docked);
    for (final s in ['docked', 'starting', 'working', 'pausing', 'paused', 'resuming', 'aborting', 'putting down', 'going home', 'standing', 'crashed']) {
      hub.set('robot', {...docked, 'state': s});
      await t.pump();
      expect(find.textContaining('Not an emergency stop'), findsOneWidget, reason: s);
    }
  });

  testWidgets('Pause shows as done only when the robot says so', (t) async {
    final (r, hub) = await show(t, working, map: room);
    await t.tap(find.text('Pause'));
    await t.pump();
    final asked = hub.heard.lastWhere((m) => m['do'] == 'pause');
    expect(find.text('Resume'), findsNothing);
    hub.set('robot', {...working, 'state': 'paused', 'held': {'right': 'sock'}});
    hub.say({'id': asked['id'], 'ok': true});
    await t.pump();
    expect(r.state, 'paused');
    expect(find.text('Resume'), findsOneWidget);
    expect(find.textContaining('Holding the sock'), findsOneWidget);
  });

  testWidgets('Abort holds the robot still before it asks, and ends the chore only on a yes', (t) async {
    final (_, hub) = await show(t, {...working, 'held': {'right': 'mug'}}, map: room);
    await t.tap(find.text('Abort'));
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
    expect(hub.heard.last['do'], 'pause');
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    hub.set('robot', {...working, 'state': 'paused', 'held': {'right': 'mug'}});
    await t.pump();
    expect(find.textContaining('puts the mug down'), findsOneWidget);
    await t.tap(find.text('Stay paused'));
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
    expect(hub.heard.where((m) => m['do'] == 'abort'), isEmpty);
    await t.tap(find.text('Abort'));
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
    await t.tap(find.text('End it'));
    await t.pump();
    expect(hub.heard.last['do'], 'abort');
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
  });

  testWidgets('a refusal shows its reason, and orders carry the time of the press', (t) async {
    final (_, hub) = await show(t, {...working, 'state': 'paused'}, map: room);
    await t.tap(find.text('Resume'));
    await t.pump();
    final asked = hub.heard.lastWhere((m) => m['do'] == 'resume');
    expect(asked['at'], closeTo(100.0, 1.0));
    hub.say({'id': asked['id'], 'ok': false, 'why': 'It no longer holds the mug'});
    await t.pump();
    await t.pump(const Duration(milliseconds: 500));
    expect(find.text('It no longer holds the mug'), findsOneWidget);
  });

  testWidgets('it asks for everything again when it has missed something', (t) async {
    final (r, hub) = await show(t, working);
    hub.n += 3;
    hub.set('robot', {...working, 'state': 'paused'});
    await t.pump();
    expect(r.state, 'working');
    expect(hub.heard.last['do'], 'everything');
    hub.everything({...working, 'state': 'paused'});
    await t.pump();
    expect(r.state, 'paused');
  });

  testWidgets('no answer and no connection are told apart from done', (t) async {
    final (r, _) = await show(t, working, map: room);
    await t.tap(find.text('Pause'));
    await t.pump(const Duration(seconds: 6));
    await t.pump(const Duration(milliseconds: 500));
    expect(find.textContaining('No answer from the robot'), findsOneWidget);
    expect(r.state, 'working');
  });

  testWidgets('a thing can be opened from the map', (t) async {
    final (_, hub) = await show(t, working, map: room, things: [
      {'id': 'sock-1', 'name': 'sock', 'pos': [1.4, 0.75, 0.0], 'size': [0.2, 0.1, 0.05], 'yaw': 0.3, 'photo': false, 'seen': 0, 'answer': null, 'flags': [{'chore': 'clear_floor', 'why': 'out of reach'}]}
    ]);
    await t.pumpAndSettle();
    final box = t.getRect(find.byType(MapView)), f = MapFrame(FloorGrid(room), box.size);
    await t.tapAt(box.topLeft + f.at(1.4, 0.75));
    await t.pumpAndSettle();
    expect(find.text('Sock'), findsOneWidget);
    expect(find.text('Clear the floor: out of reach'), findsOneWidget);
    await t.tap(find.text('Always work around it'));
    await t.pump();
    expect(hub.heard.last, containsPair('answer', 'work_around'));
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    await t.pump();
  });

  test('which room a place is in', () {
    final g = RoomGrid(rooms);
    expect(g.at(0.6, 0.7)?.name, 'Kitchen');
    expect(g.at(1.9, 0.7)?.id, 7);
    expect(g.at(0.6, 0.2), isNull);
    expect(g.at(-3, 9), isNull);
  });

  Future<(FakeHub, MapFrame, Offset)> edit(WidgetTester t) async {
    final (_, hub) = await show(t, docked, map: room);
    await t.tap(find.byTooltip('Edit map'));
    await t.pumpAndSettle();
    final box = t.getRect(find.byType(MapView).last);
    return (hub, MapFrame(FloorGrid(room), box.size), box.topLeft);
  }

  testWidgets('a room is split by a line drawn across it', (t) async {
    final (hub, f, o) = await edit(t);
    await t.tapAt(o + f.at(0.5, 0.75));
    await t.pump();
    expect(find.textContaining('Kitchen, 0.5 m²'), findsOneWidget);
    await t.tap(find.text('Split'));
    await t.pump();
    await t.timedDragFrom(o + f.at(0.5, 0.52), f.at(0.5, 0.98) - f.at(0.5, 0.52), const Duration(milliseconds: 300));
    await t.pump();
    final m = hub.heard.last;
    expect(m, containsPair('edit', 'split'));
    expect(m['room'], 1);
    expect(m['line'], hasLength(2));
    expect(m['line'][1][0], closeTo(0.5, 0.05));
    expect(m['line'][1][1], closeTo(0.98, 0.05));
    hub.say({'id': m['id'], 'ok': false, 'why': "The line doesn't cut this room in two"});
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
    expect(find.textContaining("doesn't cut"), findsOneWidget);
  });

  testWidgets('two rooms are merged, and never more than two are picked', (t) async {
    final (hub, f, o) = await edit(t);
    await t.tapAt(o + f.at(0.5, 0.75));
    await t.pump();
    await t.tapAt(o + f.at(1.5, 0.75));
    await t.pump();
    await t.tap(find.text('Merge'));
    await t.pump();
    expect(hub.heard.last['rooms'], [1, 7]);
    hub.say({'id': hub.heard.last['id'], 'ok': true, 'room': 1});
    await t.pump();
  });

  testWidgets('the charging dock has a marker of its own on both maps, wherever the robot is', (t) async {
    final (r, hub) = await show(t, {...working, 'at': [1.5, 0.75, 0.0]}, map: room);
    final marked = paints..something((m, a) => m == #drawCircle && (a[2] as Paint).color.toARGB32() == dockColor.toARGB32());
    Finder chart() => find.descendant(of: find.byType(MapView), matching: find.byType(CustomPaint)).last;
    expect(chart(), isNot(marked));
    hub.set('dock', [0.9, 0.75, 0.0]);
    await t.pumpAndSettle();
    expect(r.dock, [0.9, 0.75, 0.0]);
    expect(chart(), marked);
    final f = MapFrame(r.map!, const Size(400, 400)), robot = f.at(0.9, 0.75);
    expect((dockPlace(f, r.dock!) - robot).distance, closeTo(0.7 * f.scale, 0.01)); // beside the parked robot, not under it
    await t.tap(find.byTooltip('Edit map'));
    await t.pumpAndSettle();
    expect(chart(), marked);
  });

  testWidgets('the front camera has solid edges that turn with the head, a rear one dashed ones, and the robot is to scale', (t) async {
    final at = {...working, 'at': [1.0, 0.75, 0.0]};
    final (r, hub) = await show(t, {...at, 'views': [[0.05, 0.0, 0.5, 0.89, true], [-0.6, 0.0, 3.14, 0.7, false]]}, map: room);
    await t.pumpAndSettle();
    expect([for (final v in r.views) v.front], [true, false]);
    RenderObject chart() => t.renderObject(find.descendant(of: find.byType(MapView), matching: find.byType(CustomPaint)).last);
    List<(Offset, Offset)> edges() {
      final out = <(Offset, Offset)>[];
      expect(chart(), paints..everything((m, a) {
        if (m == #drawLine && (a[2] as Paint).shader != null) out.add((a[0] as Offset, a[1] as Offset));
        return true;
      }));
      return out;
    }

    final e = edges();
    final front = e.take(2).map((x) => (x.$2 - x.$1).direction).toList()..sort();
    expect(front[0], closeTo(-0.5 - 0.89, 0.01)); // the screen's y goes down
    expect(front[1], closeTo(-0.5 + 0.89, 0.01));
    expect(e.length, greaterThan(6)); // the rear one's dashes
    final scale = (e[0].$2 - e[0].$1).distance / 1.5;
    expect(chart(), paints..something((m, a) => m == #drawRRect && ((a[0] as RRect).width - 0.652 * scale).abs() < 0.01 && ((a[0] as RRect).height - 0.552 * scale).abs() < 0.01));
    hub.set('robot', {...at, 'views': []});
    await t.pumpAndSettle();
    expect(edges(), isEmpty);
  });

  testWidgets('the robot is driven only while a finger is on the button', (t) async {
    t.view
      ..physicalSize = const Size(824, 1784)
      ..devicePixelRatio = 2;
    addTearDown(t.view.reset);
    final awake = {...working, 'state': 'standing', 'chore': null, 'stands_by': true, 'can_drive': true, 'cameras': {'head_cam': 'Head', 'rear_cam': 'Rear'}};
    final (r, hub) = await show(t, awake, map: room);
    List<(num, num)> said() => [
          for (final m in hub.heard)
            if (m['do'] == 'drive') (m['ahead'] as num, m['turn'] as num)
        ];
    await t.tap(find.byTooltip('Camera and driving'));
    await t.pump();
    await t.pump(const Duration(seconds: 1));
    final watch = hub.heard.lastWhere((m) => m['do'] == 'watch');
    expect(watch['cam'], 'head_cam');
    hub.say({'id': watch['id'], 'ok': true});
    await t.pump();

    final finger = await t.startGesture(t.getCenter(find.byKey(const Key('Ahead'))));
    await t.pump(const Duration(milliseconds: 450));
    expect(said(), [for (var i = 0; i < 5; i++) (1, 0)]);
    final second = await t.startGesture(t.getCenter(find.byKey(const Key('Turn left'))), pointer: 7);
    await t.pump(const Duration(milliseconds: 100));
    expect(said().last, (1, 1));
    await second.up();
    await finger.up();
    await t.pump();
    expect(said().last, (0, 0));
    final n = said().length;
    await t.pump(const Duration(milliseconds: 500));
    expect(said().length, n);

    // the app goes to the background with the finger still down
    final held = await t.startGesture(t.getCenter(find.byKey(const Key('Back'))));
    await t.pump(const Duration(milliseconds: 100));
    expect(said().last, (-1, 0));
    t.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
    await t.pump(const Duration(milliseconds: 300));
    expect(said().last, (0, 0));
    expect(hub.heard.lastWhere((m) => m['do'] == 'watch')['cam'], isNull);
    t.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    await held.up();
    await t.pump(const Duration(milliseconds: 100));
    expect(said().last, (0, 0));

    // a chore that runs can't be driven, and the screen says what to do
    hub.set('robot', {...awake, 'state': 'working', 'can_drive': false});
    await t.pump();
    final m = said().length;
    final no = await t.startGesture(t.getCenter(find.byKey(const Key('Ahead'))));
    await t.pump(const Duration(milliseconds: 300));
    await no.up();
    expect(said().length, m);
    expect(find.textContaining('Pause it to drive'), findsOneWidget);
    hub.set('robot', {...awake, 'blocked': 'the side cabinet'});
    await t.pump();
    expect(find.textContaining('the side cabinet'), findsNothing); // only while somebody tries
    await t.pump(const Duration(seconds: 7)); // the questions that the made-up hub never answers
  });

  testWidgets('the vacuum: a question with its buttons while the robot waits, and linking one', (t) async {
    final (r, hub) = await show(t, {...working, 'step': 'Waiting for the vacuum'});
    expect(find.text('The vacuum is done'), findsNothing);
    hub.set('vacuum', {
      'name': null,
      'by_itself': false,
      'quiet': [21, 8],
      'now': {
        'state': 'asks',
        'words': 'The floor is clear. Start the vacuum, and tap here when it is done.',
        'buttons': [
          ['done', 'The vacuum is done'],
          ['skip', 'Skip the vacuum']
        ],
        'loud': true
      }
    });
    await t.pump();
    await t.tap(find.text('The vacuum is done'));
    await t.pump();
    final press = hub.heard.lastWhere((m) => m['do'] == 'vacuum');
    expect(press, containsPair('press', 'done'));
    hub.say({'id': press['id'], 'ok': true});
    hub.set('vacuum', {'name': null, 'by_itself': false, 'quiet': [21, 8], 'now': null});
    await t.pumpAndSettle();
    expect(find.text('The vacuum is done'), findsNothing);

    await t.pumpWidget(MaterialApp(home: Scaffold(body: VacuumSheet(r))));
    await t.enterText(find.byType(TextField).last, 'secret');
    await t.pump();
    await t.tap(find.text('Link'));
    await t.pump();
    expect(hub.heard.last, allOf(containsPair('edit', 'link'), containsPair('token', 'secret')));
    hub.say({
      'id': hub.heard.last['id'],
      'ok': true,
      'found': [
        {'entity': 'vacuum.a', 'name': 'Up', 'rooms': true},
        {'entity': 'vacuum.b', 'name': 'Down', 'rooms': false}
      ]
    });
    await t.pumpAndSettle();
    await t.tap(find.text('Down'));
    await t.pump();
    expect(hub.heard.last, containsPair('entity', 'vacuum.b'));
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    hub.set('vacuum', {'name': 'Down', 'by_itself': false, 'quiet': [21, 8], 'now': null});
    await t.pumpAndSettle();
    await t.tap(find.byType(Switch));
    await t.pump();
    expect(hub.heard.last, containsPair('by_itself', true));
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    await t.pumpAndSettle();
  });

  testWidgets('a zone is drawn as a rectangle, and one the robot found is confirmed', (t) async {
    final (hub, f, o) = await edit(t);
    await t.tap(find.text('Zones'));
    await t.pump();
    await t.tap(find.text('Add'));
    await t.pumpAndSettle();
    await t.tap(find.text('Rectangle').first);
    await t.pumpAndSettle();
    await t.timedDragFrom(o + f.at(0.3, 0.55), f.at(0.9, 0.95) - f.at(0.3, 0.55), const Duration(milliseconds: 300));
    await t.pump();
    final m = hub.heard.last;
    expect(m, containsPair('kind', 'drop'));
    expect(m['shape'], hasLength(4));
    final xs = [for (final p in m['shape'] as List) p[0] as double];
    expect(xs.reduce((a, b) => a > b ? a : b), closeTo(0.9, 0.05));
    hub.say({'id': m['id'], 'ok': true, 'zone': 'za'});
    hub.set('zones', [
      {'id': 'za', 'kind': 'drop', 'name': 'Stairs', 'by': 'robot', 'sure': false, 'shape': m['shape']}
    ]);
    await t.pump();
    expect(find.textContaining('Is it right?'), findsOneWidget);
    await t.tap(find.text("It's right"));
    await t.pump();
    expect(hub.heard.last, containsPair('edit', 'change'));
    hub.say({'id': hub.heard.last['id'], 'ok': true});
    await t.pump();
  });

  testWidgets('tells the robot where alerts reach it while the app is shut', (t) async {
    final (r, hub) = await show(t, {'state': 'docked'});
    final way = _Way(), push = Push(r, way: way);
    await t.pump();
    expect(hub.heard.last['do'], 'push');
    hub.say({'id': hub.heard.last['id'], 'ok': true, 'app': {'projectId': 'p'}});
    await t.pump();
    expect(way.app, {'projectId': 'p'});
    expect(hub.heard.last, containsPair('token', 'an address'));
    hub.say({'id': hub.heard.last['id'], 'ok': true, 'app': {'projectId': 'p'}});
    final n = hub.heard.length;
    hub.set('robot', {'state': 'working'});
    await t.pump();
    expect(hub.heard.length, n); // once is enough
    push.dispose();
  });
}
