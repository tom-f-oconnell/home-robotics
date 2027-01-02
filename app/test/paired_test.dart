// The app's encrypted line against the real hub, homebot/app, without the simulator. Skipped where its Python packages are missing.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:homebot_app/paired.dart';
import 'package:homebot_app/robot.dart';

const python = String.fromEnvironment('PYTHON', defaultValue: 'python3');
final ready = Process.runSync(python, ['-c', 'import aiohttp, cloudpickle, cryptography, zeroconf, segno, cv2, mujoco'], workingDirectory: '..').exitCode == 0;

Future<void> until(bool Function() done, [String what = '']) async {
  for (var i = 0; i < 150; i++) {
    if (done()) return;
    await Future<void>.delayed(const Duration(milliseconds: 100));
  }
  fail('Waited in vain for $what');
}

void main() {
  test('reads a code, and nothing else', () {
    final fp = b64(List.filled(32, 7)), s = b64(List.filled(24, 9));
    final c = Code.read('homebot://robot?id=ab12&n=Robot&fp=$fp&s=$s&at=192.168.1.5:8131,10.0.0.2:8131')!;
    expect([c.what, c.id, c.at.length], ['robot', 'ab12', 2]);
    for (final bad in ['', 'https://robot?id=ab12&fp=$fp&s=$s', 'homebot://robot?id=ab12&s=$s', 'homebot://robot?id=ab12&fp=$fp&s=x', 'homebot://robot?fp=%ZZ']) {
      expect(Code.read(bad), isNull, reason: bad);
    }
  });

  test('the proof is the same as in homebot/app/pairing.py', () {
    expect(proof(utf8.encode('key'), ['login', 'été', '']), 'iVMC8gPhfid-LjY88lihT_1xhZ_3PpnvgVPztAsppog');
  });

  test('pairs, lets in another phone, comes back, and is thrown out', () async {
    final folder = Directory.systemTemp.createTempSync('homebot');
    final hub = await Process.start(python, ['-u', '-m', 'homebot.app', '--pretend', '--lan', '--port', '18230', '--folder', folder.path], workingDirectory: '..');
    hub.stderr.transform(utf8.decoder).listen(printOnFailure);
    addTearDown(() {
      hub.kill();
      folder.deleteSync(recursive: true);
    });
    final line = await hub.stdout.transform(utf8.decoder).transform(const LineSplitter()).firstWhere((l) => l.startsWith('homebot://')).timeout(const Duration(seconds: 60));

    final first = Paired.fresh(Code.read(line)!, 'First')..at = ['127.0.0.1:18231'];
    final a = Robot.paired(first)..start();
    addTearDown(a.dispose);
    await until(() => a.reachable && a.phones.length == 1, 'the first phone');
    expect(a.phones.single.name, 'First');

    final code = (await a.ask('let_in')).more['code'] as String;
    final second = Paired.fresh(Code.read(code)!, 'Second')..at = ['127.0.0.1:18231'];
    final b = Robot.paired(second)..start();
    addTearDown(b.dispose);
    await until(() => b.reachable && a.phones.length == 2, 'the second phone');
    expect((await b.ask('start', {'chore': b.chores.first.id})).ok, isTrue);
    await until(() => a.busy, 'the chore on the first phone');

    // comes back with its own key, as after a restart of the app
    final again = Robot.paired(Paired.fromJson(jsonDecode(jsonEncode(first.toJson())) as Map<String, dynamic>))..start();
    addTearDown(again.dispose);
    await until(() => again.reachable, 'the first phone once more');

    await a.ask('remove_phone', {'phone': second.phone});
    await until(() => b.out != null && !b.reachable, 'the second phone to be out');

    // somebody else who answers at that address has another certificate
    final wrong = Paired(id: first.id, name: 'Robot', fingerprint: b64(List.filled(32, 1)), at: ['127.0.0.1:18231'], phone: first.phone, key: first.key);
    await expectLater(wrong.open(), throwsA(anything));
  }, skip: ready ? false : 'needs the hub\'s Python packages', timeout: const Timeout(Duration(minutes: 2)));
}
