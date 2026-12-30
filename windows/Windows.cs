using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Windows.Forms;

internal static class DesktopApp
{
    public const string Title = "MyPhotoMap AI";
    public static readonly string Base = AppDomain.CurrentDomain.BaseDirectory;
    public static readonly string Root = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"),
        "Programs", "MyPhotoMap-AI");
    public static readonly string Home = Environment.GetEnvironmentVariable("PHOTOMAP_AI_HOME")
        ?? Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), "MyPhotoMap-AI");

    public static ProcessStartInfo Python(string folder, params string[] arguments)
    {
        var info = new ProcessStartInfo(Path.Combine(folder, @"runtime\python.exe")) {
            Arguments = "-B -m " + String.Join(" ", arguments.Select(Quote)),
            WorkingDirectory = folder, CreateNoWindow = true, UseShellExecute = false
        };
        info.EnvironmentVariables["PATH"] = Path.Combine(folder, "runtime") + ";" + Environment.SystemDirectory;
        info.EnvironmentVariables["HF_HUB_OFFLINE"] = "1";
        info.EnvironmentVariables["HF_HUB_DISABLE_TELEMETRY"] = "1";
        info.EnvironmentVariables["CUDA_CACHE_DISABLE"] = "1";
        return info;
    }

    private static string Quote(string arg)
    {
        if (arg.Contains("\"")) throw new ArgumentException();
        return "\"" + arg + new string('\\', arg.Length - arg.TrimEnd('\\').Length) + "\"";
    }

    public static bool Ask(string text)
    {
        return MessageBox.Show(text, Title, MessageBoxButtons.YesNo, MessageBoxIcon.Question,
            MessageBoxDefaultButton.Button2) == DialogResult.Yes;
    }

    public static void Alert(string text)
    {
        MessageBox.Show(text, Title, MessageBoxButtons.OK, MessageBoxIcon.Information);
    }
}
