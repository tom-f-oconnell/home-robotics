/// Brings a robot into this home's Wi-Fi over Bluetooth, with the secret from its QR code. homebot/app/wifi_setup.py has the other end.
library;

import 'dart:convert';
import 'dart:typed_data';

import 'package:cryptography/cryptography.dart';
import 'package:universal_ble/universal_ble.dart';

import 'paired.dart';

const _service = '5d1e0000-8c3b-4f6a-9b57-2f0a6c1d9e44', _hello = '5d1e0001-8c3b-4f6a-9b57-2f0a6c1d9e44', _ask = '5d1e0002-8c3b-4f6a-9b57-2f0a6c1d9e44', _answer = '5d1e0003-8c3b-4f6a-9b57-2f0a6c1d9e44';
final _mine = utf8.encode('homebot phone'), _robots = utf8.encode('homebot robot');
final _aes = AesGcm.with256bits();

Uint8List wifiKey(String secret, String nonce) => unb64(proof(unb64(secret), ['bluetooth', nonce]));

Future<Uint8List> seal(List<int> key, Map<String, dynamic> v, {List<int>? nonce}) async =>
    (await _aes.encrypt(utf8.encode(jsonEncode(v)), secretKey: SecretKey(key), nonce: nonce ?? _aes.newNonce(), aad: _mine)).concatenation();

Future<Map<String, dynamic>> unseal(List<int> key, List<int> raw) async =>
    jsonDecode(utf8.decode(await _aes.decrypt(SecretBox.fromConcatenation(raw, nonceLength: 12, macLength: 16), secretKey: SecretKey(key), aad: _robots))) as Map<String, dynamic>;

/// What is sent at once: each piece has a byte in front that says whether it is the last.
List<Uint8List> pieces(Uint8List raw, [int most = 180]) => [
      for (var i = 0; i < raw.length; i += most) Uint8List.fromList([i + most >= raw.length ? 1 : 0, ...raw.sublist(i, i + most > raw.length ? raw.length : i + most)])
    ];

class WifiTrouble implements Exception {
  const WifiTrouble(this.why);
  final String why;
}

/// The line to the robot that showed this code; replaced in tests.
abstract class Near {
  Future<Uint8List> read(String what);
  Future<void> write(Uint8List piece);
  Future<void> close();
}

class _Ble implements Near {
  _Ble(this.device);
  final String device;
  @override
  Future<Uint8List> read(String what) => UniversalBle.read(device, _service, what);
  @override
  Future<void> write(Uint8List piece) => UniversalBle.write(device, _service, _ask, piece);
  @override
  Future<void> close() => UniversalBle.disconnect(device);
}

/// The robot with this id, among those on the air.
Future<Near> findNear(String id) async {
  if (!onPhone) throw const WifiTrouble('This needs the app on a phone');
  if (!await UniversalBle.hasPermissions(withAndroidFineLocation: false)) await UniversalBle.requestPermissions(withAndroidFineLocation: false);
  if (await UniversalBle.getBluetoothAvailabilityState() != AvailabilityState.poweredOn) throw const WifiTrouble('Switch this phone\'s Bluetooth on');
  final seen = <String>{};
  final sub = UniversalBle.scanStream.listen((d) => seen.add(d.deviceId));
  try {
    await UniversalBle.startScan(scanFilter: ScanFilter(withServices: [_service]));
    final tried = <String>{};
    for (var i = 0; i < 60; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 250));
      for (final d in seen.difference(tried).toList()) {
        tried.add(d);
        final n = _Ble(d);
        try {
          await UniversalBle.connect(d);
          await UniversalBle.discoverServices(d);
          if ((jsonDecode(utf8.decode(await n.read(_hello))) as Map)['id'] == id) return n;
        } catch (_) {
          // another robot, or out of reach
        }
        await n.close();
      }
    }
  } finally {
    await UniversalBle.stopScan();
    await sub.cancel();
  }
  throw const WifiTrouble('No robot found nearby. It offers this for 10 minutes after it was switched on, while it has no network');
}

/// Gives the robot the Wi-Fi's name and password. Returns where it can be reached now.
Future<List<String>> setWifi(Code c, String ssid, String password, {Future<Near> Function(String id) find = findNear, Duration pause = const Duration(seconds: 1)}) async {
  final n = await find(c.id);
  try {
    final hello = jsonDecode(utf8.decode(await n.read(_hello))) as Map<String, dynamic>, key = wifiKey(c.secret, hello['nonce'] as String);
    for (final p in pieces(await seal(key, {'ssid': ssid, 'password': password}))) {
      await n.write(p);
    }
    for (var i = 0; i < 60; i++) {
      await Future<void>.delayed(pause);
      final raw = await n.read(_answer);
      if (raw.isEmpty) throw const WifiTrouble('The robot doesn\'t take this code any more. Switch it off and on, and scan again');
      final a = await unseal(key, raw);
      if (a['state'] == 'joined') return [for (final x in a['at'] as List) x as String];
      if (a['state'] == 'failed') throw WifiTrouble(a['why'] as String);
    }
    throw const WifiTrouble('The robot didn\'t get into that Wi-Fi in time');
  } finally {
    await n.close();
  }
}
