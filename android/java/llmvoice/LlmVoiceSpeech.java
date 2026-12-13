package llmvoice;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.media.AudioManager;
import android.os.Bundle;
import android.os.SystemClock;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.util.Log;
import java.util.Locale;
import java.util.ArrayList;

/**
 * Speech input on Android: the system speech recogniser (the phone's own voice typing service). Copy it into
 * your Godot Android build template (android/build/src/main/java/llmvoice/, see the README); C# calls these static methods through JavaClassWrapper and polls
 * state() each frame (no callbacks into Godot). States: idle, listening, done (text() holds what was heard), error (text() why).
 *
 * Recognisers differ by device, so it has three ways to listen ({@link #MODES}) and moves to the next when one hears
 * nothing: the default service as asked (it mixes online and on-device; works on the Pixel), the default service
 * on-device only (EXTRA_PREFER_OFFLINE; on a Galaxy Tab Active4 Pro the online half answers empty every time, the
 * on-device one works), and the Google app's own recogniser. Move on after {@link #EMPTIES_TO_SWITCH} empty results in
 * a row from a hold of at least {@link #MIN_HOLD_MS} (one more if that way has worked here before: a quiet hold isn't
 * the recogniser's fault), or at once when it says the language isn't there. The one that last heard something is kept
 * (SharedPreferences "llmvoice_speech"), so each device settles on what works for it.
 */
public final class LlmVoiceSpeech {
    private static SpeechRecognizer rec;
    private static volatile String state = "idle";
    private static volatile String text = "";
    private static volatile String partial = "";
    private static volatile float level = 0f;
    /** What the recogniser did this time, short (shown when nothing was heard, and logged as LlmVoiceSpeech). */
    private static final StringBuilder trace = new StringBuilder();
    private static float peakDb = -100f;

    /** Off: always the default service as asked (the old behaviour). */
    public static final boolean AUTO_SWITCH = true;
    public static final String[] MODES = { "default", "on-device", "google app" };
    public static final int EMPTIES_TO_SWITCH = 3;   // in a row; twice that once a way has worked here (a quiet or short hold isn't its fault)
    public static final long MIN_HOLD_MS = 1000;
    private static final ComponentName GOOGLE_APP = new ComponentName(
        "com.google.android.googlequicksearchbox", "com.google.android.voicesearch.serviceapi.GoogleRecognitionService");
    private static int mode = -1;            // index in MODES; -1 = not loaded yet
    private static int recMode = -1;         // the mode rec was made for
    private static boolean modeWorked;       // this mode has heard something on this device
    private static int empties;
    private static long readyAt, stopAt;
    private static SharedPreferences prefs;

    private static synchronized void note(String s) {
        if (trace.length() > 0) trace.append(", ");
        trace.append(s);
        Log.i("LlmVoiceSpeech", s);
    }
    public static synchronized String trace() { return trace.toString() + String.format(Locale.US, " (loudest %.0f dB)", peakDb); }

    private LlmVoiceSpeech() {}

    public static boolean available(Activity a) { return SpeechRecognizer.isRecognitionAvailable(a); }
    /** The media volume (what the app plays on), 0..1; 0 also when muted. -1 if unknown. */
    public static float mediaVolume(Activity a) {
        AudioManager am = (AudioManager) a.getSystemService(Context.AUDIO_SERVICE);
        if (am == null) return -1f;
        int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
        if (am.isStreamMute(AudioManager.STREAM_MUSIC)) return 0f;
        return max > 0 ? am.getStreamVolume(AudioManager.STREAM_MUSIC) / (float) max : -1f;
    }
    public static String state() { return state; }
    /** How it's listening now (one of MODES). */
    public static String mode() { return mode < 0 ? MODES[0] : MODES[mode]; }
    public static String text() { return text; }
    public static String partial() { return partial; }
    public static float level() { return level; }
    /** After C# has taken a result. */
    public static synchronized void reset() { state = "idle"; text = ""; partial = ""; level = 0f; trace.setLength(0); peakDb = -100f; readyAt = 0; stopAt = 0; }

    private static boolean googleAppInstalled(Context c) {
        try { c.getPackageManager().getServiceInfo(GOOGLE_APP, 0); return true; } catch (Exception e) { return false; }
    }

    private static void loadMode(Activity a) {
        if (mode >= 0) return;
        prefs = a.getSharedPreferences("llmvoice_speech", Context.MODE_PRIVATE);
        mode = AUTO_SWITCH ? Math.max(0, Math.min(MODES.length - 1, prefs.getInt("mode", 0))) : 0;
        modeWorked = prefs.getBoolean("worked", false);
        if (mode == 2 && !googleAppInstalled(a)) { mode = 0; modeWorked = false; }
    }

    private static void saveMode() {
        if (prefs != null) prefs.edit().putInt("mode", mode).putBoolean("worked", modeWorked).apply();
    }

    /** This way heard nothing that it should have: use the next one from the next start. */
    private static void nextMode(Context c, String why) {
        if (!AUTO_SWITCH) return;
        int m = (mode + 1) % MODES.length;
        if (m == 2 && !googleAppInstalled(c)) m = 0;
        if (m == mode) return;
        mode = m; modeWorked = false; empties = 0;
        saveMode();
        dropRecogniser();   // now, not at the next start: the service needs a moment to let go (else error 11)
        note(why + "; next time: " + MODES[mode]);
    }

    /** One listen ended with text (or none): settle on this way, or count towards moving on. */
    private static void outcome(boolean heard) {
        if (heard) {
            empties = 0;
            if (!modeWorked) { modeWorked = true; saveMode(); }
            return;
        }
        long held = readyAt > 0 ? (stopAt > 0 ? stopAt : SystemClock.elapsedRealtime()) - readyAt : 0;
        if (held < MIN_HOLD_MS) return;   // a tap, not a try
        if (++empties >= EMPTIES_TO_SWITCH * (modeWorked ? 2 : 1)) nextMode(context, "heard nothing " + empties + " times");
    }
    private static Context context;
    private static Activity activity;
    private static boolean retried;      // this press already restarted once after a service error
    private static long startedAt;

    /** Forget the recogniser: the next start makes a new one (after a service error it stays broken: error 11 forever). */
    private static void dropRecogniser() {
        final SpeechRecognizer r = rec;
        rec = null; recMode = -1;
        if (r != null && activity != null) activity.runOnUiThread(() -> { try { r.destroy(); } catch (Exception e) { } });
    }

    /** Errors that mean the connection to the speech service is bad, not that nothing was said. */
    private static boolean serviceError(int code) {
        return code == SpeechRecognizer.ERROR_SERVER_DISCONNECTED || code == SpeechRecognizer.ERROR_CLIENT
            || code == SpeechRecognizer.ERROR_RECOGNIZER_BUSY || code == SpeechRecognizer.ERROR_TOO_MANY_REQUESTS;
    }

    public static void start(final Activity a) {
        retried = false;
        begin(a);
    }

    private static void begin(final Activity a) {
        state = "listening"; text = ""; partial = ""; level = 0f;
        activity = a;
        startedAt = SystemClock.elapsedRealtime();
        a.runOnUiThread(() -> {
            try {
                context = a.getApplicationContext();
                loadMode(a);
                if (rec == null || recMode != mode) {
                    if (rec != null) rec.destroy();
                    rec = mode == 2 ? SpeechRecognizer.createSpeechRecognizer(a, GOOGLE_APP) : SpeechRecognizer.createSpeechRecognizer(a);
                    rec.setRecognitionListener(new Listener());
                    recMode = mode;
                }
                Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
                i.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
                i.putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, a.getPackageName());
                String lang = Locale.getDefault().toLanguageTag();
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang);
                i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, lang);
                i.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
                if (mode == 1) i.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
                note("start " + lang + " (" + MODES[mode] + ")");
                rec.startListening(i);
            } catch (Exception e) {
                note("start failed " + e);
                text = e.toString();
                state = "error";
            }
        });
    }

    /** Finished speaking: it stops listening and delivers what it heard (state becomes done). */
    public static void stop(final Activity a) { note("stop"); stopAt = SystemClock.elapsedRealtime(); a.runOnUiThread(() -> { if (rec != null) rec.stopListening(); }); }

    /** Drop it: no result. */
    public static void cancel(final Activity a) {
        a.runOnUiThread(() -> { if (rec != null) rec.cancel(); });
        reset();
    }

    private static String best(Bundle b) {
        ArrayList<String> r = b == null ? null : b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
        return r == null || r.isEmpty() ? "" : r.get(0);
    }

    private static final class Listener implements RecognitionListener {
        @Override public void onReadyForSpeech(Bundle p) { note("ready"); readyAt = SystemClock.elapsedRealtime(); }
        @Override public void onBeginningOfSpeech() { note("speech"); }
        @Override public void onRmsChanged(float db) { if (db > peakDb) peakDb = db; level = Math.max(0f, Math.min(1f, (db + 2f) / 12f)); }
        @Override public void onBufferReceived(byte[] b) {}
        @Override public void onEndOfSpeech() { note("end"); level = 0f; }
        @Override public void onPartialResults(Bundle b) { String p = best(b); if (!p.isEmpty()) partial = p; }
        @Override public void onEvent(int t, Bundle b) {}
        @Override public void onResults(Bundle b) {
            String r = best(b);
            note("results '" + r + "'");
            text = r.isEmpty() ? partial : r;
            outcome(!text.isEmpty());
            state = "done";
        }
        @Override public void onError(int code) {
            note("error " + code);
            if (state.equals("idle")) return;   // cancelled
            level = 0f;
            if (serviceError(code)) {
                dropRecogniser();
                // Right after starting, while still held: try once more with a new one (the player just sees it listen).
                if (!retried && stopAt == 0 && activity != null && SystemClock.elapsedRealtime() - startedAt < 2000) {
                    retried = true;
                    note("restarting the recogniser");
                    final Activity a = activity;
                    new android.os.Handler(android.os.Looper.getMainLooper()).postDelayed(() -> { if (state.equals("listening")) begin(a); }, 400);
                    return;
                }
            }
            if (code == SpeechRecognizer.ERROR_NO_MATCH || code == SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                text = partial;   // heard nothing (or only a partial): not a fault
                outcome(!text.isEmpty());
                state = "done";
                return;
            }
            switch (code) {
                case SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS: text = "no microphone permission"; break;
                case SpeechRecognizer.ERROR_NETWORK: case SpeechRecognizer.ERROR_NETWORK_TIMEOUT: text = "speech service needs the network"; break;
                case SpeechRecognizer.ERROR_RECOGNIZER_BUSY: case SpeechRecognizer.ERROR_SERVER_DISCONNECTED:
                case SpeechRecognizer.ERROR_CLIENT: case SpeechRecognizer.ERROR_TOO_MANY_REQUESTS:
                    text = "the phone's speech service hiccuped; try again"; break;
                case SpeechRecognizer.ERROR_AUDIO: text = "microphone error"; break;
                case SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED: case SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE:
                    nextMode(context, "no language pack");
                    text = "this recogniser has no " + Locale.getDefault().toLanguageTag() + "; trying " + mode() + " next time"; break;
                default: text = "speech service error " + code; break;
            }
            state = "error";
        }
    }
}
