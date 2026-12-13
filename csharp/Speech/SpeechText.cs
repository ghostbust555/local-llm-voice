using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace LlmVoice.Speech;

/// <summary>
/// Text as it should be <i>said</i>: units and shorthand spelled out for the voice ("300 t" → "300 tons",
/// "4.2 ly" → "4.2 light years", "e.g." → "for example", "H₂" → "hydrogen"). Runs on the assistant's plain text before it's split
/// into sentences. Units only expand right after a number, so ordinary words are never touched. "c" (light speed) stays
/// "c". Single letters that could be something else (s, m, h, d, y) need a space after the number ("5 s", not "1990s").
/// </summary>
public static class SpeechText
{
    /// <summary>Off: the voice reads the text as written.</summary>
    public const bool Enabled = true;

    /// <summary>Unit → (singular, plural). Spoken after a number.</summary>
    private static readonly Dictionary<string, (string one, string many)> Units = new()
    {
        ["t"] = ("ton", "tons"), ["kt"] = ("kiloton", "kilotons"), ["Mt"] = ("megaton", "megatons"), ["Gt"] = ("gigaton", "gigatons"),
        ["kg"] = ("kilogram", "kilograms"),
        ["ly"] = ("light year", "light years"), ["AU"] = ("A U", "A U"), ["pc"] = ("parsec", "parsecs"),
        ["km"] = ("kilometer", "kilometers"), ["m"] = ("meter", "meters"), ["Mm"] = ("megameter", "megameters"),
        ["c"] = ("c", "c"), ["g"] = ("gee", "gee"),
        ["ms"] = ("millisecond", "milliseconds"), ["s"] = ("second", "seconds"), ["min"] = ("minute", "minutes"),
        ["h"] = ("hour", "hours"), ["hr"] = ("hour", "hours"), ["d"] = ("day", "days"),
        ["day"] = ("day", "days"), ["days"] = ("day", "days"),
        ["yr"] = ("year", "years"), ["yrs"] = ("year", "years"), ["y"] = ("year", "years"),
        ["W"] = ("watt", "watts"), ["kW"] = ("kilowatt", "kilowatts"), ["MW"] = ("megawatt", "megawatts"),
        ["GW"] = ("gigawatt", "gigawatts"), ["TW"] = ("terawatt", "terawatts"),
        ["MJ"] = ("megajoule", "megajoules"), ["GJ"] = ("gigajoule", "gigajoules"), ["PJ"] = ("petajoule", "petajoules"),
        ["K"] = ("kelvin", "kelvin"), ["°C"] = ("degree Celsius", "degrees Celsius"), ["°"] = ("degree", "degrees"),
        ["bar"] = ("bar", "bar"), ["atm"] = ("atmosphere", "atmospheres"),
        ["RP"] = ("research point", "research points"),
        ["%"] = ("percent", "percent"), ["×"] = ("times", "times"), ["x"] = ("times", "times"),
        ["M☉"] = ("solar mass", "solar masses"), ["M⊕"] = ("Earth mass", "Earth masses"), ["R⊕"] = ("Earth radius", "Earth radii"),
    };

    /// <summary>Need a space between number and unit (attached, they're more likely something else: "1990s", "3d").</summary>
    private static readonly HashSet<string> SpacedOnly = new() { "s", "m", "h", "d", "y", "x" };

    /// <summary>What "/x" reads as after a unit ("t/yr" → "tons per year", "km/s").</summary>
    private static readonly Dictionary<string, string> Per = new()
    {
        ["s"] = "second", ["min"] = "minute", ["h"] = "hour", ["hr"] = "hour", ["d"] = "day", ["day"] = "day",
        ["yr"] = "year", ["y"] = "year", ["kg"] = "kilogram", ["t"] = "ton",
    };

    /// <summary>Shorthand anywhere in the text (whole words).</summary>
    private static readonly (string pattern, string say)[] Words =
    {
        (@"\be\.g\.,?", "for example,"), (@"\bi\.e\.,?", "that is,"), (@"\betc\.", "et cetera."), (@"\bvs\.?(?=\s)", "versus"),
        (@"\bapprox\.", "approximately"), (@"\bca\.(?=\s*\d)", "about"), (@"\bw/o\b", "without"),
        (@"\bH₂O\b|\bH2O\b", "water"), (@"\bCO₂|\bCO2\b", "carbon dioxide"), (@"\bCH₄|\bCH4\b", "methane"),
        (@"\bNH₃|\bNH3\b", "ammonia"), (@"\bH₂|\bH2\b", "hydrogen"), (@"\bO₂|\bO2\b", "oxygen"), (@"\bN₂|\bN2\b", "nitrogen"),
        (@"\bHe-3\b|\bHe3\b|³He", "helium 3"),
        (@"\bly\b(?=\s+(away|out|from|off))", "light years"), (@"\bAU\b", "A U"),
        (@"(?<!\d\s?)\bRP\b", "research points"),   // after a number it's a unit ("1 RP" → "1 research point")
        (@"≈|~(?=\s*[\d.])", " about "), (@"±", " plus or minus "), (@"≥", " at least "), (@"≤", " at most "),
        (@"½", " and a half"),
    };

    private const string Number = @"(?<![\w.])(?<n>[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))";
    private static readonly Regex UnitRx;
    private static readonly Regex[] WordRx = Words.Select(w => new Regex(w.pattern, RegexOptions.Compiled)).ToArray();
    private static readonly Regex Range = new(@"(?<=\d)\s?-\s?(?=\d)", RegexOptions.Compiled);

    static SpeechText()
    {
        static string Alt(IEnumerable<string> keys) =>
            string.Join("|", keys.OrderByDescending(k => k.Length).Select(Regex.Escape));
        // number, gap, unit, optional "/unit", then not a letter or digit
        UnitRx = new Regex(Number + @"(?<gap>[   ]?)(?<u>" + Alt(Units.Keys) + @")(?:/(?<per>" + Alt(Per.Keys) + @"))?(?![\p{L}\d])",
            RegexOptions.Compiled);
    }

    public static string Expand(string text)
    {
        if (!Enabled || text.Length == 0) return text;
        string s = text;
        for (int i = 0; i < WordRx.Length; i++) s = WordRx[i].Replace(s, Words[i].say);
        s = Range.Replace(s, " to ");
        s = UnitRx.Replace(s, m =>
        {
            string u = m.Groups["u"].Value, n = m.Groups["n"].Value;
            if (SpacedOnly.Contains(u) && m.Groups["gap"].Length == 0) return m.Value;
            if (n.StartsWith('.')) n = "0" + n;
            if (n.StartsWith('-')) n = "minus " + n[1..];
            else if (n.StartsWith('+')) n = "plus " + n[1..];
            var (one, many) = Units[u];
            string word = m.Groups["n"].Value.TrimStart('-', '+') is "1" or "1.0" ? one : many;   // before the sign became a word
            string per = m.Groups["per"].Success ? " per " + Per[m.Groups["per"].Value] : "";
            return $"{n} {word}{per}";
        });
        return Regex.Replace(s, @"\s+", " ").Replace(" ,", ",").Replace(" .", ".").Trim();
    }
}
