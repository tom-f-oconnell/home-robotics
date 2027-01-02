/// The encrypted line to a robot that this phone is paired with: keys, codes and where the robot is. homebot/app/pairing.py has the other end.
library;

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:bonsoir/bonsoir.dart';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import 'pinned_web.dart' if (dart.library.io) 'pinned_io.dart';

String b64(List<int> raw) => base64Url.encode(raw).replaceAll('=', '');
Uint8List unb64(String text) => base64Url.decode(text.padRight((text.length + 3) ~/ 4 * 4, '='));

/// Proof of knowing [key], for these words and no others.
String proof(List<int> key, List<String> parts) {
  final all = BytesBuilder();
  for (final p in parts) {
    final raw = utf8.encode(p);
    all
      ..add((ByteData(4)..setUint32(0, raw.length)).buffer.asUint8List())
      ..add(raw);
  }
  return b64(Hmac(sha256, key).convert(all.takeBytes()).bytes);
}

/// What a QR code says: which robot (or helper), the fingerprint of its certificate, a secret, and where it was.
class Code {
  const Code(this.what, this.id, this.name, this.fingerprint, this.secret, this.at);
  final String what, id, name, fingerprint, secret;
  final List<String> at;

  Code where(List<String> at) => Code(what, id, name, fingerprint, secret, at);

  /// Null if the text is something else.
  static Code? read(String text) {
    final u = Uri.tryParse(text.trim());
    if (u == null || u.scheme != 'homebot') return null;
    final Map<String, String> q;
    try {
      q = u.queryParameters;
      // a helper has no certificate: its line is encrypted with a key that only the robot gets (robot/compute/link.py)
      if ((u.host == 'robot' && unb64(q['fp'] ?? '').length != 32) || unb64(q['s'] ?? '').length < 16 || (q['id'] ?? '').isEmpty) return null;
    } catch (_) {
      return null;
    }
    return Code(u.host, q['id']!, q['n'] ?? 'Robot', q['fp'] ?? '', q['s']!, [
      for (final a in (q['at'] ?? '').split(','))
        if (a.isNotEmpty) a
    ]);
  }
}

/// A robot, and how this phone gets in.
class Paired {
  Paired({required this.id, required this.name, required this.fingerprint, required this.at, this.phone, this.key, this.code, this.phoneName = 'Phone'});

  /// From a code that was just scanned: this phone isn't known to the robot yet.
  factory Paired.fresh(Code c, String phoneName) {
    final r = math.Random.secure();
    return Paired(id: c.id, name: c.name, fingerprint: c.fingerprint, at: c.at, key: b64([for (var i = 0; i < 32; i++) r.nextInt(256)]), code: c.secret, phoneName: phoneName);
  }

  final String id, name, fingerprint, phoneName;
  List<String> at; // where it was last, the newest first: "192.168.1.20:8131"
  String? phone; // what the robot calls this phone
  final String? key; // this phone's own
  String? code; // of the QR code, until this phone has been let in

  /// The first words to the robot, for its question [hello].
  Map<String, dynamic> greet(Map<String, dynamic> hello) {
    final nonce = hello['nonce'] as String;
    if (phone != null) {
      return {'login': {'phone': phone, 'code': proof(unb64(key!), ['login', nonce, fingerprint])}};
    }
    return {
      'pair': {'name': phoneName, 'key': key, 'code': proof(unb64(code!), ['pair', nonce, fingerprint, phoneName, key!])}
    };
  }

  Future<WebSocketChannel> open() async {
    Object why = 'no address';
    for (final where in [at, null]) {
      for (final a in where ?? await find(id)) {
        if (where == null && at.contains(a)) continue;
        try {
          final ws = await openPinned(a, fingerprint);
          at = [a, ...at.where((x) => x != a)].take(5).toList();
          return ws;
        } catch (e) {
          why = e;
        }
      }
    }
    throw why;
  }

  Map<String, dynamic> toJson() => {'id': id, 'name': name, 'fp': fingerprint, 'at': at, 'phone': phone, 'key': key};
  factory Paired.fromJson(Map<String, dynamic> j) =>
      Paired(id: j['id'] as String, name: j['name'] as String, fingerprint: j['fp'] as String, at: [for (final a in j['at'] as List) a as String], phone: j['phone'] as String?, key: j['key'] as String?);
}

bool get onPhone => !kIsWeb && (defaultTargetPlatform == TargetPlatform.android || defaultTargetPlatform == TargetPlatform.iOS);

/// Looks for the robot in the Wi-Fi, where its address may have changed. Android and iOS only.
Future<List<String>> find(String id) async {
  if (!onPhone) return const [];
  final out = <String>[];
  try {
    final d = BonsoirDiscovery(type: '_homebot._tcp');
    await d.initialize();
    final sub = d.eventStream!.listen((e) {
      if (e is BonsoirDiscoveryServiceFoundEvent) {
        e.service.resolve(d.serviceResolver);
      } else if (e is BonsoirDiscoveryServiceResolvedEvent && e.service.attributes['id'] == id) {
        out.addAll([for (final a in e.service.hostAddresses) if (!a.contains(':')) '$a:${e.service.port}']);
      }
    });
    await d.start();
    for (var i = 0; i < 20 && out.isEmpty; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 200));
    }
    await sub.cancel();
    await d.stop();
  } catch (_) {
    // without it the known addresses have to do
  }
  return out;
}

/// The phone's locked drawer for the key. A computer that the app is being developed on has a plain file.
class KeyDrawer {
  static const _name = 'robot', _safe = FlutterSecureStorage();

  static Future<Paired?> load() async {
    try {
      final t = onPhone ? await _safe.read(key: _name) : (await SharedPreferences.getInstance()).getString(_name);
      return t == null ? null : Paired.fromJson(jsonDecode(t) as Map<String, dynamic>);
    } catch (_) {
      return null; // a drawer from another phone's backup can't be opened: pair again
    }
  }

  static Future<void> save(Paired p) async {
    final t = jsonEncode(p.toJson());
    onPhone ? await _safe.write(key: _name, value: t) : await (await SharedPreferences.getInstance()).setString(_name, t);
  }

  static Future<void> forget() async {
    onPhone ? await _safe.delete(key: _name) : await (await SharedPreferences.getInstance()).remove(_name);
  }
}
