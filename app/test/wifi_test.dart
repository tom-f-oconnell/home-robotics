// Bringing a robot into the Wi-Fi: the same numbers as tests/test_wifi_setup.py, and the dialog against a made-up robot.
import 'dart:convert';
import 'dart:typed_data';

import 'package:cryptography/cryptography.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:homebot_app/pair_screen.dart';
import 'package:homebot_app/paired.dart' hide find;
import 'package:homebot_app/wifi.dart';
import 'package:material_ui/material_ui.dart';

const key = 'YCcpjuNkI-NLaqku3iRF1L-WCwNuO-kv1-q0wJeC3zE', sealed = 'AAECAwQFBgcICQoLGnLLJgRrACi2beXvtyEQq56tkxQxaCOvtVYSiWgKaVCfz3p8ljTfZMgMGL0QZM1Tt1xO7E-1N3zWONM';
final secret = b64([for (var i = 0; i < 24; i++) i]);

class MadeUp implements Near {
  final got = BytesBuilder();
  final asked = <Map<String, dynamic>>[];
  Map<String, dynamic>? now;
  bool closed = false;

  @override
  Future<Uint8List> read(String what) async {
    if (what.startsWith('5d1e0001')) return utf8.encode(jsonEncode({'id': 'r1', 'nonce': 'a-nonce', 'v': 1}));
    if (now == null) return Uint8List(0);
    return (await AesGcm.with256bits().encrypt(utf8.encode(jsonEncode(now)), secretKey: SecretKey(unb64(key)), nonce: List.filled(12, 7), aad: utf8.encode('homebot robot'))).concatenation();
  }

  @override
  Future<void> write(Uint8List piece) async {
    expect(piece.length, lessThanOrEqualTo(181));
    got.add(piece.sublist(1));
    if (piece[0] != 1) return;
    final raw = got.takeBytes();
    final v = jsonDecode(utf8.decode(await AesGcm.with256bits().decrypt(SecretBox.fromConcatenation(raw, nonceLength: 12, macLength: 16), secretKey: SecretKey(unb64(key)), aad: utf8.encode('homebot phone')))) as Map<String, dynamic>;
    asked.add(v);
    now = v['password'] == 'right password' ? {'state': 'joined', 'why': '', 'at': ['10.0.0.5:8131']} : {'state': 'failed', 'why': 'The password isn\'t right', 'at': []};
  }

  @override
  Future<void> close() async => closed = true;
}

void main() {
  final code = Code('robot', 'r1', 'Robot', b64(List.filled(32, 1)), secret, const []);

  test('the same numbers as the robot', () async {
    expect(b64(wifiKey(secret, 'a-nonce')), key);
    expect(b64(await seal(unb64(key), {'ssid': 'Home', 'password': 'right password'}, nonce: [for (var i = 0; i < 12; i++) i])), sealed);
  });

  test('long ones go in pieces', () {
    final p = pieces(Uint8List(400));
    expect([for (final x in p) (x[0], x.length)], [(0, 181), (0, 181), (1, 41)]);
    expect(pieces(Uint8List(180)).single[0], 1);
  });

  test('a wrong password says so, the right one brings the address', () async {
    final m = MadeUp();
    await expectLater(setWifi(code, 'Home', 'wrong', find: (_) async => m, pause: Duration.zero), throwsA(isA<WifiTrouble>().having((e) => e.why, 'why', 'The password isn\'t right')));
    expect(m.closed, true);
    expect(await setWifi(code, 'Home', 'right password', find: (_) async => m, pause: Duration.zero), ['10.0.0.5:8131']);
  });

  testWidgets('a robot without a Wi-Fi offers to set it up', (t) async {
    t.view.physicalSize = const Size(900, 2400);
    addTearDown(t.view.reset);
    final m = MadeUp(), tried = <List<String>>[];
    await t.pumpWidget(MaterialApp(
        home: PairScreen((_) {}, near: (_) async => m, opener: (p) async {
          tried.add(p.at);
          throw 'nobody there';
        })));
    await t.enterText(find.byKey(const Key('code')), 'homebot://robot?id=r1&n=Robot&fp=${b64(List.filled(32, 1))}&s=$secret&at=');
    await t.testTextInput.receiveAction(TextInputAction.done);
    await t.pump();
    await t.pump(const Duration(seconds: 7));
    await t.pump();
    await t.tap(find.text('Set up its Wi-Fi'));
    await t.pumpAndSettle();
    await t.enterText(find.byKey(const Key('ssid')), 'Home');
    await t.enterText(find.byKey(const Key('password')), 'right password');
    await t.pump();
    await t.runAsync(() async {
      await t.tap(find.text('Connect it'));
      await Future<void>.delayed(const Duration(milliseconds: 1500));
    });
    await t.pump();
    await t.pump(const Duration(seconds: 1));
    expect(m.asked.single, {'ssid': 'Home', 'password': 'right password'});
    expect(tried.last, ['10.0.0.5:8131']); // and now it pairs, over the Wi-Fi
    await t.pump(const Duration(seconds: 30));
    await t.pumpWidget(const SizedBox());
    await t.pump(const Duration(seconds: 10));
  }, variant: const TargetPlatformVariant({TargetPlatform.linux})); // without the plugin for the camera
}
