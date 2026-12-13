package com.ghostbust555.ttsbench;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.view.WindowManager;
import android.widget.ScrollView;
import android.widget.TextView;

/** The voice benchmark's only screen: what it's doing, and each config's speed against real time. */
public class Main extends Activity {
    static { System.loadLibrary("ttsbench"); }
    static native void run(String dir);
    static native String status();

    private TextView text;
    private final Handler handler = new Handler();

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        text = new TextView(this);
        text.setTypeface(Typeface.MONOSPACE);
        text.setTextSize(13);
        text.setTextColor(Color.WHITE);
        text.setBackgroundColor(Color.BLACK);
        text.setPadding(24, 48, 24, 24);
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(Color.BLACK);
        scroll.addView(text);
        setContentView(scroll);
        final String dir = getFilesDir().getAbsolutePath();
        new Thread(() -> run(dir), "bench").start();
        handler.post(new Runnable() {
            @Override public void run() {
                text.setText("Voice bench  (× = speed vs real time, higher is better)\n\n" + status());
                handler.postDelayed(this, 300);
            }
        });
    }
}
