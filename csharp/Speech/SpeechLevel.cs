using System;

namespace LlmVoice.Speech;

/// <summary>
/// Evens out the voice's loudness. Each sentence is generated on its own and comes out at its own level (about 10 dB
/// apart, measured, and some much quieter), so each sentence is measured on its own (<see cref="BeginSentence"/>) and
/// brought to <see cref="TargetDb"/>; peaks are soft-limited. Chunks are generated ahead of playback, so measuring a
/// chunk before applying it adds no delay. Not thread-safe: one per generator thread.
///
/// The gain is worked out per 20 ms block, so it also follows a voice that fades within a long sentence (the model
/// can drift 20 dB down over ten seconds), against a gate that falls with it (<see cref="PeakReleaseDbPerSec"/>).
///
/// Why per sentence, with a relative gate: the first version carried one running level across sentences and ignored
/// blocks under a fixed -45 dB. A sentence that came out quiet then read as silence and was never turned up, and a
/// loud one left the next turned down, so over a session the voice could sink until it was barely heard.
/// </summary>
public sealed class SpeechLevel
{
    /// <summary>Off: the voice plays at whatever level each sentence came out.</summary>
    public const bool Enabled = true;
    /// <summary>Speech level aimed for (RMS of voiced 20 ms blocks).</summary>
    public const float TargetDb = -24f;   // ≈ -19 dB phrase loudness; the limiter touches ~0.05% of samples
    /// <summary>Speech is the blocks within this many dB of the sentence's loudest so far; quieter ones are gaps and breath.
    /// Relative, so a sentence that came out quiet is still measured (and turned up).</summary>
    public const float GateBelowPeakDb = 22f;
    /// <summary>How fast the gate's reference (the recent peak) falls, dB per second: quick enough to follow a voice
    /// fading through a long sentence, slow enough that a pause between words stays under the gate.</summary>
    public const float PeakReleaseDbPerSec = 6f;
    /// <summary>Below this a block is digital silence, whatever the sentence's level.</summary>
    public const float FloorDb = -75f;
    /// <summary>How far it may turn a sentence down or up.</summary>
    public const float MinGainDb = -12f, MaxGainDb = 30f;
    /// <summary>How quickly the measured level rises to louder speech (seconds): fast, so the gain drops before a loud
    /// syllable after a soft stretch is heard too loud.</summary>
    public const float AttackSeconds = 0.03f;
    /// <summary>How quickly it falls to softer speech (seconds of voiced audio): slow, so dips between syllables don't
    /// turn the voice up, while a voice fading through a sentence is still followed.</summary>
    public const float ReleaseSeconds = 0.8f;

    private readonly int _rate, _channels;
    private float _levelDb = float.NaN;               // this sentence's speech level so far
    private float _peakDb = float.NegativeInfinity;   // its loudest block so far
    private float _gain = 1f;                         // gain at the end of the last chunk (ramped from, so no steps)
    private bool _fresh = true;                       // no chunk of this sentence applied yet

    /// <summary>The last sentence's measured level and the gain it got (dB), for the log.</summary>
    public float LevelDb => _levelDb;
    public float GainDb => 20f * MathF.Log10(_gain);

    public SpeechLevel(int rate, int channels)
    {
        _rate = Math.Max(1, rate);
        _channels = Math.Max(1, channels);
    }

    /// <summary>Forget everything (a different voice).</summary>
    public void Reset() { _levelDb = float.NaN; BeginSentence(); _gain = 1f; }

    /// <summary>A new sentence: measure it from scratch. Its first chunk starts at its own gain (it starts from silence,
    /// so there's no step to hear) rather than ramping up from the last sentence's.</summary>
    public void BeginSentence()
    {
        _peakDb = float.NegativeInfinity;   // the level carries over as a start (fast attack corrects a louder one)
        _fresh = float.IsNaN(_levelDb);
    }

    /// <summary>Level <paramref name="n"/> interleaved samples in place.</summary>
    public void Process(float[] buf, int n)
    {
        if (!Enabled || n <= 0) return;
        int block = Math.Max(1, _rate / 50) * _channels;   // 20 ms
        float blockSecs = block / (float)(_rate * _channels);
        int blocks = (n + block - 1) / block;
        var dbs = new float[blocks];
        for (int b = 0; b < blocks; b++)
        {
            int at = b * block, len = Math.Min(block, n - at);
            double sum = 0;
            for (int i = at; i < at + len; i++) sum += buf[i] * buf[i];
            dbs[b] = 10f * MathF.Log10((float)(sum / len) + 1e-12f);
        }
        // A sentence's start: the yardstick is its first loud moment, not a quiet onset.
        if (float.IsNegativeInfinity(_peakDb))
            for (int b = 0; b < Math.Min(blocks, (int)(0.4f / blockSecs)); b++) _peakDb = MathF.Max(_peakDb, dbs[b]);
        float k = 1f - MathF.Exp(-blockSecs / ReleaseSeconds);
        float attack = 1f - MathF.Exp(-blockSecs / AttackSeconds);
        float release = PeakReleaseDbPerSec * blockSecs;
        // Block by block: the recent peak falls slowly (so the gate follows a voice that fades over a long sentence),
        // voiced blocks move the level, and the gain ramps to match within the block. Gaps keep the gain they had.
        for (int b = 0; b < blocks; b++)
        {
            float db = dbs[b];
            _peakDb = MathF.Max(db, _peakDb - release);
            if (db >= MathF.Max(FloorDb, _peakDb - GateBelowPeakDb))
                // Louder: follow at once (so a loud syllable after a soft stretch isn't blasted). Softer: follow slowly
                // (so the dips between syllables don't pump the gain up). A sentence starts from the last one's level.
                _levelDb = float.IsNaN(_levelDb) ? db : _levelDb + (db - _levelDb) * (db > _levelDb ? attack : k);
            if (float.IsNaN(_levelDb)) continue;   // nothing voiced yet: leave it as made
            float target = MathF.Pow(10f, Math.Clamp(TargetDb - _levelDb, MinGainDb, MaxGainDb) / 20f);
            if (_fresh) { _gain = target; _fresh = false; }   // starts from silence: no step to hear
            int at = b * block, len = Math.Min(block, n - at);
            float g0 = _gain;
            for (int i = 0; i < len; i++)
            {
                float g = g0 + (target - g0) * (i + 1) / len;
                float y = buf[at + i] * g;
                float a = MathF.Abs(y);
                if (a > 0.7f) y = MathF.Sign(y) * (0.7f + 0.3f * MathF.Tanh((a - 0.7f) / 0.3f));   // knee at 0.7, never past 1
                buf[at + i] = y;
            }
            _gain = target;
        }
    }
}
