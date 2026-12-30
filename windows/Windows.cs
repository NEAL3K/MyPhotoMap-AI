using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal static class DesktopApp
{
    public const string Title = "MyPhotoMap AI";
    public static readonly string Base = AppDomain.CurrentDomain.BaseDirectory;
    public static readonly string Root = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"),
        "Programs", "MyPhotoMap-AI");
    public static readonly string Program = Path.Combine(Root, "current", "MyPhotoMap AI.exe");
    public static readonly string Home = Environment.GetEnvironmentVariable("PHOTOMAP_AI_HOME")
        ?? Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), "MyPhotoMap-AI");

    static readonly string DeviceFile = Path.Combine(Home, "device");

    public static bool HasDevice {
        get { return Environment.GetEnvironmentVariable("PHOTOMAP_AI_DEVICE") != null || File.Exists(DeviceFile); }
    }

    // The device of the last successful start or component setup. An environment variable wins.
    public static string Device {
        get {
            string value = Environment.GetEnvironmentVariable("PHOTOMAP_AI_DEVICE");
            if (value != null) return value;
            try { value = File.ReadAllText(DeviceFile).Trim(); } catch { }
            return value == "cuda" || value == "directml" ? value : "cpu";
        }
        set {
            Directory.CreateDirectory(Home);
            File.WriteAllText(DeviceFile, value);
        }
    }

    static readonly string LocationFile = Path.Combine(Home, "location");

    // model_store/location.py writes this choice and reads it for every download and service start.
    public static string Models {
        get {
            if (!File.Exists(LocationFile)) return Path.Combine(Home, "models");
            for (int n = 0; ; n++) {
                try {
                    // Sharing everything, so that reading never blocks a move that replaces the file.
                    using (var file = new FileStream(LocationFile, FileMode.Open, FileAccess.Read,
                        FileShare.ReadWrite | FileShare.Delete))
                    using (var reader = new StreamReader(file)) return reader.ReadToEnd().Trim();
                }
                catch (FileNotFoundException) { return Path.Combine(Home, "models"); }
                catch {
                    if (n == 4) return ""; // Counts as missing. Never fall back to the default folder.
                    Thread.Sleep(50);
                }
            }
        }
    }

    // Only a chosen folder can go missing. The default one is created by the first download.
    public static bool ModelsMissing { get { return File.Exists(LocationFile) && !Directory.Exists(Models); } }

    // Shortens the middle, so that the drive and the last folder stay readable.
    public static string Shorten(string path, Font font, int width)
    {
        string text = path;
        for (int keep = path.Length - 1; keep > 8 && TextRenderer.MeasureText(text, font).Width > width; keep--)
            text = path.Substring(0, keep / 2) + "…" + path.Substring(path.Length - (keep - keep / 2));
        return text;
    }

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

// Per-user links only. Another file with the same name but a different target is never removed.
internal static class Shortcut
{
    static readonly string Programs = Path.Combine(Environment.GetEnvironmentVariable("APPDATA"),
        @"Microsoft\Windows\Start Menu\Programs");
    public static readonly string StartMenu = Path.Combine(Programs, "MyPhotoMap AI.lnk");
    public static readonly string Startup = Path.Combine(Programs, "Startup", "MyPhotoMap AI.lnk");

    public static void Create(string path, string arguments = "")
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        var link = (IShellLink)new ShellLink();
        link.SetPath(DesktopApp.Program);
        link.SetArguments(arguments);
        link.SetWorkingDirectory(Path.GetDirectoryName(DesktopApp.Program));
        ((IPersistFile)link).Save(path, true);
    }

    // A remembered device keeps an automatic start from silently using the CPU instead.
    public static void CreateStartup(string device)
    {
        Create(Startup, "--start --background --device=" + device);
    }

    public static bool Exists(string path)
    {
        if (!File.Exists(path)) return false;
        try {
            var link = (IShellLink)new ShellLink();
            ((IPersistFile)link).Load(path, 0);
            var target = new StringBuilder(1024);
            link.GetPath(target, target.Capacity, IntPtr.Zero, 0);
            return String.Equals(target.ToString(), DesktopApp.Program, StringComparison.OrdinalIgnoreCase);
        } catch (COMException) { return false; }
    }

    public static void Delete(string path)
    {
        if (Exists(path)) File.Delete(path);
    }

    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    class ShellLink { }

    // Every method up to SetPath must stay in vtable order.
    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    interface IShellLink
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder file, int size, IntPtr data, uint flags);
        void GetIDList(out IntPtr list);
        void SetIDList(IntPtr list);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder folder, int size);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string folder);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder arguments, int size);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string arguments);
        void GetHotkey(out short key);
        void SetHotkey(short key);
        void GetShowCmd(out int command);
        void SetShowCmd(int command);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder icon, int size, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string icon, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
        void Resolve(IntPtr window, uint flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string file);
    }
}
