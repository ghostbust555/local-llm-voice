using System;
using System.Collections.Generic;
using System.Text;
using System.Threading;
using Godot;

namespace LlmVoice.Llm;

/// <summary>
/// Blocking HTTP(S) on a worker thread via Godot's HTTPClient (its TLS ships its own CA bundle, which
/// System.Net.Http lacks on Android). Plain HTTP and other ports are for servers on your own network
/// (a local model server). Call from Task.Run, never the main thread.
/// </summary>
public static class GodotHttp
{
    public sealed class HttpFailure : Exception
    {
        public int Code { get; }
        public HttpFailure(int code, string message) : base(message) => Code = code;
    }

    /// <summary>Make a request; the body is handed to <paramref name="onLine"/> line by line (for SSE) and also returned whole.</summary>
    public static (int code, string body) Send(string host, HttpClient.Method method, string path, string[] headers, string? body,
        CancellationToken cancel, Action<string>? onLine = null, int port = 443, bool tls = true)
    {
        var c = new HttpClient();
        try
        {
            Check(tls ? c.ConnectToHost(host, port, TlsOptions.Client()) : c.ConnectToHost(host, port), "connect");
            while (c.GetStatus() is HttpClient.Status.Resolving or HttpClient.Status.Connecting)
            {
                cancel.ThrowIfCancellationRequested();
                c.Poll();
                Thread.Sleep(5);
            }
            if (c.GetStatus() != HttpClient.Status.Connected)
                throw new HttpFailure(0, $"could not reach {host}:{port} ({c.GetStatus()})");

            Check(body == null ? c.Request(method, path, headers) : c.Request(method, path, headers, body), "request");
            while (c.GetStatus() == HttpClient.Status.Requesting)
            {
                cancel.ThrowIfCancellationRequested();
                c.Poll();
                Thread.Sleep(5);
            }
            if (!c.HasResponse()) throw new HttpFailure(0, $"no response from {host} ({c.GetStatus()})");
            int code = c.GetResponseCode();

            var all = new List<byte>();
            var line = new List<byte>();
            while (c.GetStatus() == HttpClient.Status.Body)
            {
                cancel.ThrowIfCancellationRequested();
                c.Poll();
                var chunk = c.ReadResponseBodyChunk();
                if (chunk.Length == 0) { Thread.Sleep(2); continue; }
                all.AddRange(chunk);
                if (onLine == null) continue;
                foreach (byte b in chunk)
                {
                    if (b == (byte)'\n')
                    {
                        onLine(Encoding.UTF8.GetString(line.ToArray()).TrimEnd('\r'));
                        line.Clear();
                    }
                    else line.Add(b);
                }
            }
            if (onLine != null && line.Count > 0) onLine(Encoding.UTF8.GetString(line.ToArray()));
            return (code, Encoding.UTF8.GetString(all.ToArray()));
        }
        finally { c.Close(); }
    }

    private static void Check(Error e, string what)
    {
        if (e != Error.Ok) throw new HttpFailure(0, $"{what} failed: {e}");
    }
}
