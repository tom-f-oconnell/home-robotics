// The app against a made-up hub.
import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:homebot_app/main.dart';
import 'package:homebot_app/map_view.dart';
import 'package:homebot_app/robot.dart';
import 'package:material_ui/material_ui.dart';
import 'package:stream_channel/stream_channel.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

class FakeHub extends StreamChannelMixin implements WebSocketChannel {
  final _out = StreamController<dynamic>(sync: true);
  final heard = <Map<String, dynamic>>[];
  late final _Sink _sink = _Sink((m) => heard.add(jsonDecode(m as String) as Map<String, dynamic>));
  int n = 0;

  void say(Map<String, dynamic> m) => _out.add(jsonEncode(m));
  void everything(Map<String, dynamic> robot, {Map<String, dynamic>? map, List things = const []}) => say({
        'n': n,
        'now': 100.0,
        'all': {
          'robot': robot,
          'hub': {'simulated': true},
          'map': map,
          'things': things,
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
}
