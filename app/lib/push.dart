import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';

import 'robot.dart';

/// Gets alerts to this phone while the app is shut, if the robot has a Google project for that (homebot/app/push.py). The robot hands over what the
/// app needs to know of the project, so that nothing of it is built in. Only for a paired phone: the robot tells nobody else.
class Push {
  Push(this.r, {this.way = const GoogleWay()}) {
    r.addListener(_look);
    _look();
  }

  final Robot r;
  final Way way;
  bool _busy = false, _done = false;

  Future<void> _look() async {
    if (!r.reachable) {
      _done = false; // told again at every connection: addresses change now and then
      return;
    }
    if (_busy || _done || !way.possible) return;
    _busy = _done = true;
    try {
      final app = (await r.ask('push')).more['app'] as Map<String, dynamic>?;
      final token = app == null ? null : await way.token(app);
      if (token != null) await r.ask('push', {'token': token});
    } catch (e) {
      debugPrint('push: $e'); // alerts still show in the app
    } finally {
      _busy = false;
    }
  }

  void dispose() => r.removeListener(_look);
}

/// How to get this phone's address; replaced in tests.
abstract class Way {
  const Way();
  bool get possible;
  Future<String?> token(Map<String, dynamic> app);
}

class GoogleWay extends Way {
  const GoogleWay();

  @override
  bool get possible => !kIsWeb && (defaultTargetPlatform == TargetPlatform.android || defaultTargetPlatform == TargetPlatform.iOS);

  @override
  Future<String?> token(Map<String, dynamic> app) async {
    final id = app[defaultTargetPlatform == TargetPlatform.iOS ? 'ios' : 'android'] as String?;
    if (id == null) return null;
    if (Firebase.apps.isEmpty) {
      await Firebase.initializeApp(
          options: FirebaseOptions(apiKey: app['apiKey'] as String, appId: id, messagingSenderId: '${app['messagingSenderId']}', projectId: app['projectId'] as String));
    }
    final m = FirebaseMessaging.instance;
    final may = await m.requestPermission();
    if (may.authorizationStatus == AuthorizationStatus.denied) return null;
    // ignore: deprecated_member_use
    return m.getToken(); // the newer way, by installation id, is still off by default
  }
}
