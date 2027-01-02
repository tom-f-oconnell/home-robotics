/// What the app knows of the robot, and the line to its hub (homebot/app/hub.py has the other end).
library;

import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import 'paired.dart';

/// The floor in squares, packed by rows; row 0 has the lowest y.
class FloorGrid {
  FloorGrid(Map<String, dynamic> j)
      : cell = (j['cell'] as num).toDouble(),
        x0 = (j['x0'] as num).toDouble(),
        y0 = (j['y0'] as num).toDouble(),
        w = j['w'] as int,
        h = j['h'] as int,
        cells = _unpack(j['runs'] as List, (j['w'] as int) * (j['h'] as int));

  static const unseen = 0, floor = 1, taken = 2, wall = 3;
  final double cell, x0, y0;
  final int w, h;
  final Uint8List cells;

  double get width => w * cell;
  double get height => h * cell;

  static Uint8List _unpack(List runs, int n) {
    final out = Uint8List(n);
    var at = 0;
    for (var i = 0; i + 1 < runs.length; i += 2) {
      final to = math.min(n, at + (runs[i + 1] as int));
      out.fillRange(at, to, runs[i] as int);
      at = to;
    }
    return out;
  }
}

class Thing {
  Thing(Map<String, dynamic> j)
      : id = j['id'] as String,
        name = j['name'] as String,
        x = (j['pos'][0] as num).toDouble(),
        y = (j['pos'][1] as num).toDouble(),
        length = (j['size'][0] as num).toDouble(),
        width = (j['size'][1] as num).toDouble(),
        yaw = (j['yaw'] as num).toDouble(),
        photo = j['photo'] == true,
        seen = DateTime.fromMillisecondsSinceEpoch((j['seen'] as num).round() * 1000),
        answer = j['answer'] as String?,
        flags = [for (final f in j['flags'] as List) (chore: f['chore'] as String, why: f['why'] as String)];

  final String id, name;
  final double x, y, length, width, yaw;
  final bool photo;
  final DateTime seen;
  final String? answer;
  final List<({String chore, String why})> flags;
  bool get waiting => flags.isNotEmpty;
}

class Room {
  Room(Map<String, dynamic> j)
      : id = j['id'] as int,
        name = j['name'] as String,
        named = j['named'] == true,
        colour = j['colour'] as int,
        m2 = (j['m2'] as num).toDouble(),
        x = (j['at'][0] as num).toDouble(),
        y = (j['at'][1] as num).toDouble();
  final int id, colour;
  final String name;
  final bool named;
  final double m2, x, y; // where its name goes
}

/// Which room each square of the floor belongs to: 0 for none.
class RoomGrid {
  RoomGrid(Map<String, dynamic> j)
      : rooms = [for (final r in j['rooms'] as List) Room(r as Map<String, dynamic>)],
        undo = j['undo'] == true,
        cell = (j['map']['cell'] as num).toDouble(),
        x0 = (j['map']['x0'] as num).toDouble(),
        y0 = (j['map']['y0'] as num).toDouble(),
        w = j['map']['w'] as int,
        h = j['map']['h'] as int,
        of = Int32List((j['map']['w'] as int) * (j['map']['h'] as int)) {
    final runs = j['map']['runs'] as List;
    var at = 0;
    for (var i = 0; i + 1 < runs.length; i += 2) {
      final to = math.min(of.length, at + (runs[i + 1] as int));
      of.fillRange(at, to, runs[i] as int);
      at = to;
    }
  }
  final List<Room> rooms;
  final bool undo;
  final double cell, x0, y0;
  final int w, h;
  final Int32List of;

  Room? at(double x, double y) {
    final i = ((x - x0) / cell).floor(), j = ((y - y0) / cell).floor();
    if (i < 0 || j < 0 || i >= w || j >= h) return null;
    final id = of[j * w + i];
    return rooms.where((r) => r.id == id).firstOrNull;
  }
}

/// Where the robot mustn't go: a line of two points, or an outline.
class Zone {
  Zone(Map<String, dynamic> j)
      : id = j['id'] as String,
        kind = j['kind'] as String,
        name = j['name'] as String,
        sure = j['sure'] == true,
        shape = [for (final p in j['shape'] as List) (x: (p[0] as num).toDouble(), y: (p[1] as num).toDouble())];
  final String id, kind, name;
  final bool sure;
  final List<({double x, double y})> shape;
}

/// Which way a camera looks, in the robot's own frame: from where, the direction and half the angle across.
class CameraView {
  CameraView(List v)
      : x = (v[0] as num).toDouble(),
        y = (v[1] as num).toDouble(),
        direction = (v[2] as num).toDouble(),
        half = (v[3] as num).toDouble(),
        front = v[4] == true;
  final double x, y, direction, half;
  final bool front;
}

/// One picture from a camera of the robot, as the hub sends it: a line of JSON, then the JPEG (homebot/app/cameras.py).
class CameraPicture {
  CameraPicture._(this.about, this.jpeg);
  static CameraPicture? read(List<int> raw) {
    final end = raw.indexOf(10);
    if (end < 0) return null;
    return CameraPicture._(jsonDecode(utf8.decode(raw.sublist(0, end))) as Map<String, dynamic>, Uint8List.fromList(raw.sublist(end + 1)));
  }

  final Map<String, dynamic> about; // n, cam, t, w, h and where the lens was
  final Uint8List jpeg;
  final Stopwatch age = Stopwatch()..start();
  String get cam => about['cam'] as String;
  double get shape => (about['w'] as num) / (about['h'] as num);
}

class PathPoint {
  PathPoint(List p)
      : x = (p[0] as num).toDouble(),
        y = (p[1] as num).toDouble(),
        chore = p[4] as String;
  final double x, y;
  final String chore;
}

class Alert {
  Alert(Map<String, dynamic> j)
      : id = j['id'] as String,
        level = j['level'] as String,
        text = j['text'] as String,
        time = DateTime.fromMillisecondsSinceEpoch((j['time'] as num).round() * 1000),
        x = (j['at'] as List?)?[0] == null ? null : (j['at'][0] as num).toDouble(),
        y = (j['at'] as List?)?[1] == null ? null : (j['at'][1] as num).toDouble(),
        over = j['over'] == true,
        read = j['read'] == true;
  final String id, level, text;
  final DateTime time;
  final double? x, y;
  final bool over, read;
}

class Chore {
  Chore(Map<String, dynamic> j)
      : id = j['id'] as String,
        title = j['title'] as String,
        icon = j['icon'] as String? ?? 'floor',
        minutes = (j['minutes'] as num?)?.round(),
        wh = (j['wh'] as num?)?.toDouble();
  final String id, title, icon;
  final int? minutes;
  final double? wh;
}

/// What a command came to. `why` is for the person.
typedef Answer = ({bool ok, String why, Map<String, dynamic> more});

class Robot extends ChangeNotifier {
  /// The plain line, for the page and for trying things out.
  Robot(Uri this.url, {this.connector})
      : paired = null,
        onIn = null,
        opener = null;

  /// The encrypted line. [onIn] is told when the robot has let this phone in, and its address may be new.
  Robot.paired(Paired this.paired, {this.onIn, this.opener})
      : url = null,
        connector = null;

  final Uri? url;
  final WebSocketChannel Function(Uri)? connector;
  final Paired? paired;
  final void Function(Paired)? onIn;
  final Future<WebSocketChannel> Function()? opener;

  // ---- what the hub last said
  Map<String, dynamic> robot = const {};
  Map<String, dynamic> hub = const {};
  FloorGrid? map;
  List<Thing> things = const [];
  List<PathPoint> path = [];
  List<Map<String, dynamic>> icons = const [];
  List<Alert> alerts = const [];
  List<Chore> chores = const [];
  RoomGrid? rooms;
  List<Zone> zones = const [];
  List<({String id, String name, DateTime since})> phones = const [];
  Map<String, dynamic>? helper; // name, at, state: looking, ready, away or refused; why
  Map<String, dynamic> vacuum = const {}; // name, by_itself, quiet: [from, to], now: {state, words, buttons, loud} while the robot waits for it
  String? out; // why the robot doesn't let this phone in
  List<double>? dock; // where the base stands on its charging dock: x, y, yaw
  String? check; // why the person has to look at the map before the robot drives
  int pathVersion = 0, mapVersion = 0;

  /// The newest picture of the camera that `watch` asked for. Apart from the rest, so that only the picture is drawn anew.
  final picture = ValueNotifier<CameraPicture?>(null);
  String? noDriving; // why the robot didn't do what a button for driving asked

  /// Whether the robot has been heard of within the last seconds.
  bool reachable = false;
  bool everReached = false;
  DateTime? lostAt;

  String get state => robot['state'] as String? ?? 'unknown';
  int get battery => (robot['battery'] as num?)?.round() ?? 0;
  bool get charging => robot['charging'] == true;
  bool get busy => const ['starting', 'working', 'pausing', 'paused', 'resuming', 'aborting', 'putting down', 'going home'].contains(state);
  List<double>? get at => (robot['at'] as List?)?.map((v) => (v as num).toDouble()).toList();
  List<CameraView> get views => [for (final v in robot['views'] as List? ?? const []) CameraView(v as List)];
  Map<String, String> get cameras => {for (final e in (robot['cameras'] as Map<String, dynamic>? ?? const {}).entries) e.key: e.value as String};
  Map<String, dynamic> get held => robot['held'] as Map<String, dynamic>? ?? const {};
  Chore? chore(String? id) => chores.where((c) => c.id == id).firstOrNull;
  int get unread => alerts.where((a) => !a.read && !a.over).length;

  WebSocketChannel? _ws;
  StreamSubscription? _sub;
  Timer? _beat;
  final _heard = Stopwatch();
  final _clock = Stopwatch()..start();
  double? _hubAhead; // the hub's clock minus ours, s: at least this much
  int _n = -1, _id = 0, _wait = 1;
  bool _closed = false;
  final Map<int, Completer<Answer>> _asked = {};

  void start() {
    _connect();
    _beat = Timer.periodic(const Duration(seconds: 1), (_) {
      if (_heard.elapsed.inSeconds >= 2) _post({'do': 'ping', 'id': ++_id});
      if (reachable && _heard.elapsed.inMilliseconds > 6000) _lost();
    });
  }

  @override
  void dispose() {
    _closed = true;
    _beat?.cancel();
    _sub?.cancel();
    _ws?.sink.close();
    picture.dispose();
    super.dispose();
  }

  Future<void> _connect() async {
    if (_closed) return;
    try {
      final p = paired;
      final ws = _ws = p == null ? (connector ?? WebSocketChannel.connect)(url!) : await (opener ?? p.open)();
      if (_closed) {
        ws.sink.close();
        return;
      }
      await ws.ready.timeout(const Duration(seconds: 5));
      _wait = 1;
      _sub = ws.stream.listen((m) => m is String ? _hear(m) : picture.value = CameraPicture.read(m as List<int>), onDone: () => _again(ws), onError: (_) => _again(ws), cancelOnError: true);
    } catch (_) {
      _again(_ws);
    }
  }

  void _again(WebSocketChannel? ws) {
    if (_closed || ws != _ws) return;
    _ws = null;
    _sub?.cancel();
    ws?.sink.close();
    _lost();
    Timer(Duration(seconds: _wait), _connect);
    _wait = math.min(8, _wait * 2);
  }

  void _lost() {
    for (final c in _asked.values) {
      c.complete((ok: false, why: "The robot can't be reached", more: const <String, dynamic>{}));
    }
    _asked.clear();
    if (reachable) lostAt = DateTime.now();
    reachable = false;
    if (!_closed) notifyListeners();
    final ws = _ws;
    if (ws != null && _heard.elapsed.inSeconds > 12) _again(ws);
  }

  void _post(Map<String, dynamic> m) {
    try {
      _ws?.sink.add(jsonEncode(m));
    } catch (_) {
      // the stream's end tells
    }
  }

  /// The hub's clock, as far as we know: never ahead of it, so that an order is at most taken for too old.
  double get _hubNow => _clock.elapsedMicroseconds / 1e6 + (_hubAhead ?? 0);

  /// Ask the robot for something. It has done it only when the answer says so.
  Future<Answer> ask(String what, [Map<String, dynamic> more = const {}, Duration patience = const Duration(seconds: 6)]) async {
    if (!reachable) return (ok: false, why: "The robot can't be reached", more: const <String, dynamic>{});
    final id = ++_id, c = Completer<Answer>();
    _asked[id] = c;
    _post({'id': id, 'do': what, 'at': _hubNow, ...more});
    return c.future.timeout(patience, onTimeout: () {
      _asked.remove(id);
      return (ok: false, why: 'No answer from the robot. Look what it does before you press again', more: const <String, dynamic>{});
    });
  }

  /// No pictures any more: without waiting for an answer.
  void lookAway() => _post({'id': ++_id, 'do': 'watch', 'cam': null});

  /// To be said ten times a second while a button is held: -1 to 1 ahead and to the left. Without it the robot stops by itself (homebot/app/drive.py).
  void drive(double ahead, double turn) {
    if (ahead != 0 || turn != 0) noDriving = null;
    _post({'id': ++_id, 'do': 'drive', 'at': _hubNow, 'ahead': ahead, 'turn': turn});
  }

  void _hear(String text) {
    final j = jsonDecode(text) as Map<String, dynamic>;
    if (j.containsKey('hello')) {
      if (paired != null) _post(paired!.greet(j['hello'] as Map<String, dynamic>));
      return;
    }
    if (j.containsKey('out')) {
      out = j['out'] as String;
      _wait = 8;
      notifyListeners();
      return;
    }
    if (j.containsKey('in')) {
      paired!
        ..phone = j['in'] as String
        ..code = null;
      out = null;
      onIn?.call(paired!);
      return;
    }
    _heard
      ..reset()
      ..start();
    final now = (j['now'] as num?)?.toDouble();
    if (now != null) {
      final ahead = now - _clock.elapsedMicroseconds / 1e6;
      // messages come late, never early: the largest difference is the nearest to the truth. A smaller clock is a hub that has restarted
      if (_hubAhead == null || ahead > _hubAhead! || ahead < _hubAhead! - 30) _hubAhead = ahead;
    }
    if (!reachable) {
      reachable = everReached = true;
      notifyListeners();
    }
    if (j.containsKey('all')) {
      _n = j['n'] as int;
      (j['all'] as Map<String, dynamic>).forEach(_set);
      notifyListeners();
    } else if (j.containsKey('id')) {
      final asked = _asked.remove(j['id']);
      if (asked != null) {
        asked.complete((ok: j['ok'] == true, why: j['why'] as String? ?? '', more: j));
      } else if (j['ok'] == false && j['why'] != null) {
        noDriving = j['why'] as String;
        notifyListeners();
      }
    } else if (j.containsKey('n')) {
      final n = j['n'] as int;
      if (_n < 0 || n <= _n) return;
      if (n != _n + 1) {
        _n = -1; // something got lost
        _post({'do': 'everything'});
        return;
      }
      _n = n;
      if (j.containsKey('set')) _set(j['set'] as String, j['v']);
      if (j['add'] == 'path') {
        path.addAll([for (final p in j['v'] as List) PathPoint(p as List)]);
        pathVersion++;
      }
      notifyListeners();
    }
  }

  void _set(String section, dynamic v) {
    switch (section) {
      case 'robot':
        robot = v as Map<String, dynamic>;
      case 'hub':
        hub = v as Map<String, dynamic>;
      case 'map':
        map = v == null ? null : FloorGrid(v as Map<String, dynamic>);
        mapVersion++;
      case 'rooms':
        rooms = v == null ? null : RoomGrid(v as Map<String, dynamic>);
        mapVersion++;
      case 'zones':
        zones = [for (final z in v as List) Zone(z as Map<String, dynamic>)];
      case 'dock':
        dock = (v as List?)?.map((n) => (n as num).toDouble()).toList();
      case 'helper':
        helper = v as Map<String, dynamic>?;
      case 'vacuum':
        vacuum = v as Map<String, dynamic>? ?? const {};
      case 'phones':
        phones = [for (final p in v as List) (id: p['id'] as String, name: p['name'] as String, since: DateTime.fromMillisecondsSinceEpoch((p['since'] as num).round() * 1000))];
      case 'check':
        check = v == null ? null : v['why'] as String;
      case 'things':
        things = [for (final t in v as List) Thing(t as Map<String, dynamic>)];
      case 'path':
        path = [for (final p in v['points'] as List) PathPoint(p as List)];
        icons = [for (final i in v['icons'] as List) i as Map<String, dynamic>];
        pathVersion++;
      case 'alerts':
        alerts = [for (final a in v as List) Alert(a as Map<String, dynamic>)];
      case 'chores':
        chores = [for (final c in v as List) Chore(c as Map<String, dynamic>)];
    }
  }
}
