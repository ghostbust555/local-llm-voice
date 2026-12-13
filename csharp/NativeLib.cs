using System;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LlmVoice;

/// <summary>
/// Which build of the llama.cpp bridge (libllmvoice) to load. On Android there are two: the default uses i8mm
/// (fast Q4_0/Q8_0 kernels on Pixel-class phones), which crashes with an illegal instruction on cores without it
/// (Cortex-A78/A55, e.g. a Galaxy Tab Active4 Pro); libllmvoice_v82 leaves it out. Picked from the CPU's
/// features before the first call into it (a module initializer registers the resolver, the assembly's only one: it
/// also loads <see cref="Path"/> when set).
/// </summary>
public static class NativeLib
{
    public const string Name = "llmvoice";
    /// <summary>The build without i8mm (native/build-android.sh).</summary>
    public const string NoI8mmFile = "libllmvoice_v82.so";
    /// <summary>Off: always the default build.</summary>
    public const bool PickByCpu = true;

    /// <summary>An explicit file to load (desktop: native/bin, see <see cref="Hooks.LibraryPath"/>); null = pick (Android) or the usual search.</summary>
    public static string? Path;

    /// <summary>Which one was loaded, for the log.</summary>
    public static string Loaded { get; private set; } = "";

    [ModuleInitializer]
    internal static void Register()
    {
        try { NativeLibrary.SetDllImportResolver(typeof(NativeLib).Assembly, Resolve); }
        catch (InvalidOperationException) { }   // already set
    }

    private static IntPtr Resolve(string name, Assembly asm, DllImportSearchPath? path)
    {
        if (name != Name) return IntPtr.Zero;
        if (Path != null) return NativeLibrary.TryLoad(Path, out var p) ? p : IntPtr.Zero;
        if (!PickByCpu || !OperatingSystem.IsAndroid()) return IntPtr.Zero;   // the usual search
        bool i8mm = CpuHas("i8mm");
        if (!i8mm && NativeLibrary.TryLoad(NoI8mmFile, out var h)) { Note($"{NoI8mmFile} (this CPU has no i8mm)"); return h; }
        if (NativeLibrary.TryLoad("lib" + Name + ".so", out h)) { Note($"lib{Name}.so{(i8mm ? "" : " (no i8mm build found)")}"); return h; }
        return IntPtr.Zero;
    }

    private static void Note(string what)
    {
        Loaded = what;
        Console.WriteLine("Native AI library: " + what);
        try { Godot.GD.Print("Native AI library: " + what); } catch { }
    }

    /// <summary>Whether every core lists this feature (/proc/cpuinfo "Features"). Unknown counts as yes (the old behaviour).</summary>
    private static bool CpuHas(string feature)
    {
        try
        {
            foreach (var line in File.ReadLines("/proc/cpuinfo"))
            {
                if (!line.StartsWith("Features")) continue;
                if (Array.IndexOf(line[(line.IndexOf(':') + 1)..].Split(' ', StringSplitOptions.RemoveEmptyEntries), feature) < 0) return false;
            }
            return true;   // no Features lines: unknown
        }
        catch { return true; }
    }
}
