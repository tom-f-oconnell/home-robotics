package org.homebot.homebot_app

import android.app.NotificationChannel
import android.app.NotificationManager
import android.os.Build
import android.os.Bundle
import io.flutter.embedding.android.FlutterActivity

class MainActivity : FlutterActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) { // the two kinds of alerts of homebot/app/push.py, which Android lets the person mute one by one
            val m = getSystemService(NotificationManager::class.java)
            m.createNotificationChannel(NotificationChannel("alarm", "Alarms", NotificationManager.IMPORTANCE_HIGH))
            m.createNotificationChannel(NotificationChannel("alerts", "Needs you", NotificationManager.IMPORTANCE_DEFAULT))
        }
    }
}
