using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

// The one window that uninstalls, opened from Windows settings or from Setup.exe. See maintenance.py for the work.
internal sealed class Uninstall : Form
{
    public class Report {
        public string path { get; set; }
        public long bytes { get; set; }
        public string problem { get; set; }
        public string detail { get; set; }
        public string[] kept { get; set; }
    }

    readonly Label what = new Label();
    readonly Label safe = new Label { Text = "照片、MyPhotoMap 和已经识别的结果都不受影响。" };
    readonly CheckBox models = new CheckBox { Checked = true };
    readonly Label unreachable = new Label();
    // A text box breaks a long path anywhere and lets the user copy it.
    readonly TextBox path = new TextBox { ReadOnly = true, Multiline = true, BorderStyle = BorderStyle.None,
        ForeColor = Color.FromArgb(90, 90, 90), BackColor = SystemColors.Control, TabStop = false };
    readonly TextBox problem = new TextBox { ReadOnly = true, Multiline = true, BorderStyle = BorderStyle.None,
        ForeColor = Color.Firebrick, BackColor = SystemColors.Control, TabStop = false };
    readonly Button remove = new Button { Text = "卸载", UseVisualStyleBackColor = true };
    readonly Button cancel = new Button { Text = "取消", UseVisualStyleBackColor = true };
    readonly ProgressBar progress = new ProgressBar { Dock = DockStyle.Bottom, Height = 4, Visible = false,
        Style = ProgressBarStyle.Marquee };
    Report found;
    bool busy;
    public string Result { get; private set; }

    static int Run(out Report report, params string[] arguments)
    {
        var start = DesktopApp.Python(Path.Combine(DesktopApp.Base, "files"),
            new[] { "maintenance" }.Concat(arguments).ToArray());
        start.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        start.RedirectStandardOutput = true;
        using (var process = Process.Start(start)) {
            string line = process.StandardOutput.ReadToEnd().Trim();
            process.WaitForExit();
            report = line.Length == 0 ? null : new JavaScriptSerializer().Deserialize<Report>(line);
            return process.ExitCode;
        }
    }

    public static Report Survey()
    {
        try {
            Report report;
            if (Run(out report, "survey", DesktopApp.Root) == 0 && report != null) return report;
        } catch { }
        return new Report { path = DesktopApp.Models, problem = "io_error" };
    }

    public Uninstall(Report found)
    {
        this.found = found;
        SuspendLayout();
        Text = "卸载 " + DesktopApp.Title;
        AutoScaleMode = AutoScaleMode.None; // Arrange scales every position itself.
        Font = new Font("Microsoft YaHei UI", 10);
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = MinimizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        Controls.AddRange(new Control[] { what, safe, models, unreachable, path, problem, remove, cancel, progress });
        AcceptButton = remove;
        CancelButton = cancel;
        path.AccessibleName = "模型所在的文件夹";
        remove.Click += async (s, e) => await Remove();
        cancel.Click += (s, e) => Close();
        FormClosing += (s, e) => e.Cancel = busy && e.CloseReason != CloseReason.WindowsShutDown;
        UpdateState();
        ResumeLayout();
        ActiveControl = remove;
    }

    static bool Cuda {
        get {
            string folder = Path.Combine(DesktopApp.Root, "components");
            return Directory.Exists(folder) && Directory.GetDirectories(folder).Any(d => {
                string name = Path.GetFileName(d);
                return name.StartsWith("cuda-") || name.StartsWith("downloads-cuda-");
            });
        }
    }

    void UpdateState()
    {
        what.Text = Cuda ? "会删除程序和 NVIDIA CUDA 组件。" : "会删除程序。";
        models.Text = String.Format("同时删除已下载的模型（{0:N1} MB）", found.bytes / 1000000.0);
        bool deletable = found.problem == null && found.bytes > 0;
        models.Visible = deletable;
        unreachable.Text = found.problem == "location_missing" ? "找不到存放模型的文件夹，里面的模型不会删除：" :
            found.problem == "unsafe_path" ? "存放模型的文件夹是链接，里面的模型不会删除：" : "无法读取存放模型的文件夹，里面的模型不会删除：";
        unreachable.Visible = found.problem != null;
        path.Text = found.path;
        path.Visible = deletable || found.problem != null;
        problem.Visible = problem.Text.Length > 0;
        models.Enabled = remove.Enabled = cancel.Enabled = !busy;
        progress.Visible = busy;
        Arrange(deletable, found.problem != null);
    }

    // Positions in 96 dpi pixels.
    void Arrange(bool deletable, bool kept)
    {
        Func<int, int> u = n => (int)Math.Round(n * DeviceDpi / 96.0);
        const int left = 24, right = 536;
        Action<Control, int, int, int, int> place = (c, x, top, width, height) =>
            c.SetBounds(u(x), u(top), u(width), u(height));
        Func<TextBox, int, int> lines = (box, width) => (int)Math.Ceiling(TextRenderer.MeasureText(box.Text, box.Font,
            new Size(u(width) - 8, 0), TextFormatFlags.TextBoxControl | TextFormatFlags.WordBreak).Height * 96.0 / DeviceDpi) + 2;
        int y = 17;
        place(what, left - 3, y, right - left, 24);
        y += 25;
        place(safe, left - 3, y, right - left, 24);
        y += 41;
        if (deletable || kept) {
            place(models, left, y, right - left, 24);
            place(unreachable, left - 3, y + 1, right - left, 24);
            y += 25;
            int x = deletable ? left + 17 : left, height = lines(path, right - x);
            place(path, x, y + 1, right - x, height);
            y += height + 16;
        }
        if (problem.Text.Length > 0) {
            int height = lines(problem, right - left);
            place(problem, left, y, right - left, height);
            y += height + 10;
        }
        y = Math.Max(y + 6, deletable || kept ? 172 : 0);
        place(remove, 316, y, 104, 37);
        place(cancel, 432, y, 104, 37);
        ClientSize = new Size(u(560), u(y + 58));
    }

    async Task Remove()
    {
        busy = true;
        problem.Text = "";
        UpdateState();
        // Without anything to keep, the service's own settings go as well.
        bool all = found.problem == null && (found.bytes == 0 || models.Checked);
        var before = found;
        Report report = null;
        int code = 2;
        await Task.Run(() => {
            try {
                Programs.Stop();
                code = all ? Run(out report, "uninstall", DesktopApp.Root, "--models")
                    : Run(out report, "uninstall", DesktopApp.Root);
                if (code != 0) found = Survey();
            } catch { }
        });
        busy = false;
        if (code != 0) {
            problem.Text = Failure(report ?? new Report(), all);
            UpdateState();
            return;
        }
        string left = "";
        if (!all) left = "模型还在：\r\n" + before.path;
        else if (report != null && report.kept != null) {
            var there = report.kept.ToLookup(Directory.Exists);
            if (there[true].Any()) left = "模型文件夹里有和模型清单对不上的文件，没有删除：\r\n" + String.Join("\r\n", there[true]);
            if (there[false].Any()) left += (left.Length > 0 ? "\r\n\r\n" : "")
                + "上次移动模型没有完成，找不到这个文件夹，里面的模型没有删除：\r\n" + String.Join("\r\n", there[false]);
        }
        if (Directory.Exists(DesktopApp.Root)) {
            bool files = true;
            try { files = Directory.EnumerateFiles(DesktopApp.Root, "*", SearchOption.AllDirectories).Any(); } catch { }
            left += (left.Length > 0 ? "\r\n\r\n" : "") + (files ? "程序文件夹里还有别的文件，没有删除：" :
                "程序文件夹正在使用，留下了空文件夹：") + "\r\n" + DesktopApp.Root;
        }
        if (!Setup.Unregister()) left += (left.Length > 0 ? "\r\n\r\n" : "") + "快捷方式或「设置 → 应用」里的入口没有删掉。";
        Result = "已卸载。" + (left.Length > 0 ? "\r\n\r\n" + left : "");
        Close();
    }

    string Failure(Report report, bool all)
    {
        string item = String.IsNullOrEmpty(report.path) ? "" : "\r\n" + report.path;
        if (report.detail == "unknown_file")
            return "程序文件夹里有改动过或不认识的文件，请先移走，再点一次「卸载」：" + item;
        if (report.detail == "location_missing") return "找不到存放模型的文件夹，什么都没有删除。";
        string text = report.detail == "in_use" || report.detail == "busy" || report.detail == "service_running" ?
            "有文件正在使用，没有删完。" + item : "没有删完。" + item;
        text += "\r\n还剩程序：" + DesktopApp.Root;
        if (all && found.bytes > 0)
            text += String.Format("\r\n还剩模型（{0:N1} MB）：{1}", found.bytes / 1000000.0, found.path);
        return text + "\r\n再点一次「卸载」会接着删。";
    }

    const string Copy = "MyPhotoMap-AI-uninstall-";

    // Windows starts the program inside the folder it is about to delete, so continue from a temporary copy.
    static void Detach()
    {
        string temp = Path.GetTempPath(), target = Path.Combine(temp, Copy + Guid.NewGuid().ToString("N"));
        string source = DesktopApp.Base.TrimEnd('\\');
        foreach (string file in Directory.GetFiles(source, "*", SearchOption.AllDirectories)) {
            string to = target + file.Substring(source.Length);
            Directory.CreateDirectory(Path.GetDirectoryName(to));
            File.Copy(file, to);
        }
        var start = new ProcessStartInfo(Path.Combine(target, Path.GetFileName(Application.ExecutablePath)), "--uninstall") {
            UseShellExecute = false, WorkingDirectory = temp };
        using (var next = Process.Start(start)) {
            Signal.AllowForeground();
            next.WaitForInputIdle(15000);
        }
    }

    // The inner brackets matter: without them the wait belongs to the if and never runs.
    const string Cleanup = "/d /q /c for /l %n in (1,1,30) do @(rd /s /q \"%MPM_COPY%\" 2>nul & (if not exist \"%MPM_COPY%\\\" exit) & \"%SystemRoot%\\System32\\ping.exe\" -n 2 127.0.0.1 >nul)";

    // A running program cannot delete itself. The command only ever gets the folder that Detach has made.
    static void Discard()
    {
        string folder = DesktopApp.Base.TrimEnd('\\');
        if (!Path.GetFileName(folder).StartsWith(Copy)) return;
        string system = Environment.SystemDirectory;
        var start = new ProcessStartInfo(Path.Combine(system, "cmd.exe"), Cleanup) {
            CreateNoWindow = true, UseShellExecute = false, WorkingDirectory = system };
        start.EnvironmentVariables["MPM_COPY"] = folder;
        Process.Start(start).Dispose();
    }

    public static bool Installed {
        get { return DesktopApp.Base.StartsWith(DesktopApp.Root + "\\", StringComparison.OrdinalIgnoreCase); }
    }

    public static int Start()
    {
        if (Signal.Set("-uninstall")) return 0; // Already open. That window comes to the front.
        if (Installed) {
            try { Detach(); return 0; }
            catch { DesktopApp.Alert("无法打开卸载窗口。请检查临时文件夹是否可用、空间是否足够。"); return 2; }
        }
        try {
            using (var window = new Uninstall(Survey()))
            using (Signal.Listen("-uninstall", () => window.BeginInvoke(new Action(window.Activate)))) {
                Application.Run(window);
                if (window.Result != null) DesktopApp.Alert(window.Result);
            }
        } finally { Discard(); }
        return 0;
    }
}

// The tray, the service and downloads that run from our own folders.
internal static class Programs
{
    static readonly string[] Folders = { "current", "previous" };

    static List<Process> Find(string name = null)
    {
        var list = new List<Process>();
        foreach (var process in Process.GetProcessesByName(DesktopApp.Title).Concat(Process.GetProcessesByName("python"))) {
            string file = null;
            try { file = process.MainModule.FileName; } catch { } // Another user's, or just ended.
            if (file != null && (name == null || process.ProcessName == name) && Folders.Any(f => file.StartsWith(
                Path.Combine(DesktopApp.Root, f) + "\\", StringComparison.OrdinalIgnoreCase))) list.Add(process);
            else process.Dispose();
        }
        return list;
    }

    static bool Gone(int seconds, string name = null)
    {
        for (int n = 0; n < seconds * 5; n++) {
            var left = Find(name);
            left.ForEach(p => p.Dispose());
            if (left.Count == 0) return true;
            Thread.Sleep(200);
        }
        return false;
    }

    static void Kill(string name = null)
    {
        foreach (var process in Find(name)) using (process) {
            try { process.Kill(); process.WaitForExit(5000); } catch { }
        }
    }

    public static void Stop()
    {
        // The tray stops its service first. Versions before this one do not know the signal.
        if (!Signal.Set("-quit") || !Gone(15, DesktopApp.Title)) Kill(DesktopApp.Title);
        // The service ends by itself when the tray is gone. A download would go on, and can be resumed.
        if (!Gone(10)) Kill();
    }
}
