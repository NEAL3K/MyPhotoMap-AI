using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

// The bundled model store owns downloads, resuming and verification. See model_store/CONTRACT.md.
internal static class ModelCli
{
    public static ProcessStartInfo Command(params string[] args)
    {
        return DesktopApp.Python(DesktopApp.Base, new[] {
            "mpm_ai.model_store", "--root", Path.Combine(DesktopApp.Home, "models") }.Concat(args).ToArray());
    }

    // Reports progress lines and returns the exit code with the last other line.
    public static int Run(ProcessStartInfo info, Action<Tray.Progress> report, out string result)
    {
        info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        info.RedirectStandardOutput = true;
        var parser = new JavaScriptSerializer();
        result = null;
        using (var p = Process.Start(info)) {
            string line;
            while ((line = p.StandardOutput.ReadLine()) != null) {
                if (!line.StartsWith("{\"downloadedBytes\"")) { result = line; continue; }
                var item = parser.Deserialize<Tray.Progress>(line);
                if (item.bytes > 0) report(item);
            }
            p.WaitForExit();
            return p.ExitCode;
        }
    }

    public static Tray.Manifest[] List()
    {
        string result;
        if (Run(Command("list"), item => { }, out result) != 0) throw new InvalidOperationException();
        return new JavaScriptSerializer().Deserialize<Tray.Catalog>(result).models;
    }

    public static void Cancel(Tray.Manifest model)
    {
        string result;
        if (Run(Command("cancel", model.task, model.modelName), item => { }, out result) != 0) throw new IOException();
    }
}

// Which models to offer, what is left to download and whether it fits.
internal sealed class ModelPlan
{
    // Scene labels need this search model. MyPhotoMap preselects this text model.
    static readonly string[] Defaults = { "buffalo_l", "embeddinggemma-2-70-fp16", "PP-OCRv6_medium" };
    const long Reserve = 32 * 1024 * 1024;
    public readonly List<Tray.Manifest> Models;
    // Models already installed when the window opens are listed, but not counted.
    public readonly HashSet<Tray.Manifest> Selected;

    public ModelPlan(Tray.Manifest[] states, params string[] names)
    {
        Models = (names.Length > 0 ? names : Defaults)
            .Select(name => states.FirstOrDefault(m => m.modelName == name))
            .Where(m => m != null && (m.downloadable || m.status == "ready")).ToList();
        Selected = new HashSet<Tray.Manifest>(Models.Where(m => m.status != "ready"));
    }

    public bool Missing { get { return Models.Any(m => m.status != "ready"); } }
    public bool Interrupted {
        get { return Models.Any(m => (m.status == "paused" || m.status == "failed") && m.downloadedBytes > 0); }
    }
    public List<Tray.Manifest> Pending {
        get { return Models.Where(m => Selected.Contains(m) && m.status != "ready").ToList(); }
    }
    public long Bytes { get { return Selected.Sum(m => m.bytes); } }
    public long Done { get { return Selected.Sum(m => m.downloadedBytes); } }

    public long Shortage(long free)
    {
        return Pending.Count == 0 ? 0 : Math.Max(0, Bytes - Done + Reserve - free);
    }
}

// The last step of setup. Nothing is requested from the network before the user agrees.
internal sealed class ModelSetup : Form
{
    readonly ModelPlan plan;
    readonly Dictionary<Tray.Manifest, CheckBox> boxes = new Dictionary<Tray.Manifest, CheckBox>();
    readonly Dictionary<Tray.Manifest, Label> sizes = new Dictionary<Tray.Manifest, Label>();
    readonly Dictionary<Tray.Manifest, string> failures = new Dictionary<Tray.Manifest, string>();
    readonly HashSet<Tray.Manifest> accepted = new HashSet<Tray.Manifest>();
    readonly Label total = new Label { TextAlign = ContentAlignment.MiddleRight };
    readonly Label note = new Label { ForeColor = Color.Firebrick };
    readonly Button action = new Button { UseVisualStyleBackColor = true };
    readonly Button later = new Button { Text = "以后再说", UseVisualStyleBackColor = true };
    readonly ProgressBar progress = new ProgressBar { Dock = DockStyle.Bottom, Height = 4, Maximum = 1000 };
    readonly int bottom;
    Func<long> free = FreeSpace;
    Tray.Manifest transferring;
    bool started, pausing, closing;

    // Null when there is nothing to offer. Outside setup, only an interrupted download returns.
    public static ModelPlan Pending(bool setup)
    {
        try {
            string root = Path.Combine(DesktopApp.Home, "models");
            if (!setup && !(Directory.Exists(root) &&
                Directory.GetDirectories(root).Any(d => Directory.Exists(Path.Combine(d, "partial"))))) return null;
            var plan = new ModelPlan(ModelCli.List());
            return (setup ? plan.Missing : plan.Interrupted) ? plan : null;
        } catch { return null; } // The tray reports an unreadable model store.
    }

    static long FreeSpace()
    {
        try { return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(DesktopApp.Home))).AvailableFreeSpace; }
        catch { return long.MaxValue; } // The store checks again before writing.
    }

    void Add(Control control, int x, int y, int width, int height)
    {
        control.SetBounds(x, y, width, height);
        control.TabIndex = Controls.Count;
        Controls.Add(control);
    }

    public ModelSetup(ModelPlan plan)
    {
        this.plan = plan;
        SuspendLayout();
        Text = DesktopApp.Title + "  ·  下载模型";
        AutoScaleDimensions = new SizeF(96, 96);
        Font = new Font("Microsoft YaHei UI", 10);
        AutoScaleMode = AutoScaleMode.Dpi;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        int y = 18;
        foreach (var item in plan.Models) {
            var model = item;
            var box = new CheckBox { Checked = true,
                Text = model.task == "clip" ? "搜图" : model.task == "ocr" ? "照片文字" : "人物" };
            var size = new Label { TextAlign = ContentAlignment.MiddleRight };
            boxes[model] = box;
            sizes[model] = size;
            Add(box, 20, y + 2, 92, 28);
            Add(new Label { Text = model.task == "ocr" ? model.modelName.Replace('_', ' ') : model.modelName,
                TextAlign = ContentAlignment.MiddleLeft }, 112, y, 214, 28);
            Add(size, 326, y, 126, 28);
            y += 28;
            var terms = Regex.Match(model.license ?? "", @"https://\S+\z");
            if (model.requiresAcceptance && terms.Success) {
                var link = new LinkLabel { Text = "仅限非商业研究使用  查看许可", LinkArea = new LinkArea(11, 4) };
                link.LinkClicked += (s, e) => {
                    try { Process.Start(new ProcessStartInfo(terms.Value) { UseShellExecute = true }); }
                    catch { DesktopApp.Alert(terms.Value); }
                };
                Add(link, 112, y, 340, 24);
                y += 24;
            }
            y += 8;
            box.CheckedChanged += (s, e) => {
                if (box.Checked) plan.Selected.Add(model); else plan.Selected.Remove(model);
                failures.Remove(model);
                UpdateState();
            };
        }
        Add(new Label { Text = "合计", TextAlign = ContentAlignment.MiddleLeft }, 20, y, 106, 28);
        Add(total, 126, y, 326, 28);
        y += 44;
        Add(Tray.StartupBox(() => Environment.GetEnvironmentVariable("PHOTOMAP_AI_DEVICE") ?? "cpu"), 20, y, 250, 28);
        y += 44;
        Add(note, 20, y, 432, 66);
        Add(action, 20, y, 132, 39);
        Add(later, 164, y, 132, 39);
        Controls.Add(progress);
        ClientSize = new Size(472, y + 59);
        action.Click += async (s, e) => {
            if (transferring != null) await Pause();
            else if (Finished) Close();
            else await Download();
        };
        later.Click += (s, e) => Close();
        Activated += (s, e) => UpdateState(); // Space may have been freed meanwhile.
        FormClosing += async (s, e) => {
            if (transferring == null || e.CloseReason == CloseReason.WindowsShutDown) return;
            e.Cancel = true;
            if (closing || !DesktopApp.Ask("暂停下载？下次可以继续。")) return;
            closing = true;
            if (transferring == null) Close(); else await Pause();
        };
        ResumeLayout();
        bottom = action.Top;
        UpdateState();
    }

    bool Finished { get { return plan.Selected.Count > 0 && plan.Pending.Count == 0; } }

    static string Amount(long done, long bytes)
    {
        return (done > 0 && done < bytes ? String.Format("{0:N1} / ", done / 1000000.0) : "")
            + String.Format("{0:N1} MB", bytes / 1000000.0);
    }

    void UpdateState()
    {
        bool busy = transferring != null;
        foreach (var model in plan.Models) {
            bool ready = model.status == "ready";
            boxes[model].Enabled = !busy && !ready;
            sizes[model].Text = ready ? "已就绪" :
                model == transferring && model.downloadedBytes >= model.bytes ? "正在校验" :
                Amount(model.downloadedBytes, model.bytes);
        }
        var pending = plan.Pending;
        total.Text = Amount(plan.Done, plan.Bytes);
        progress.Visible = busy || plan.Done > 0 && pending.Count > 0;
        progress.Value = plan.Bytes == 0 ? 0 : (int)Math.Min(1000, 1000.0 * plan.Done / plan.Bytes);
        long shortage = busy ? 0 : plan.Shortage(free());
        var reasons = failures.Values.Distinct().ToList();
        string text = shortage > 0 ? String.Format("空间不足，还差 {0:N1} MB。", Math.Ceiling(shortage / 100000.0) / 10) :
            reasons.Count == 1 ? reasons[0] :
            String.Join("\r\n", failures.Select(f => boxes[f.Key].Text + "：" + f.Value));
        // The window only grows while there is something to say.
        int lines = text.Length == 0 ? 0 : text.Split('\n').Length;
        int height = lines == 0 ? 0 : lines * Font.Height + Font.Height / 2;
        note.Text = text;
        note.Visible = lines > 0;
        note.Height = height;
        int margin = ClientSize.Height - action.Bottom;
        action.Top = later.Top = bottom + height;
        ClientSize = new Size(ClientSize.Width, action.Bottom + margin);
        // Agreement covers the models selected at that moment, not one added later.
        bool agreed = started && pending.All(m => !m.requiresAcceptance || accepted.Contains(m));
        action.Text = busy ? "暂停" : Finished ? "完成" : !agreed ? "同意并下载" :
            failures.Count > 0 ? "重试" : "继续下载";
        action.Enabled = busy ? !pausing : Finished || pending.Count > 0 && shortage == 0;
        later.Visible = !Finished;
    }

    internal static string Failure(string line)
    {
        // Never echo CLI output. Unknown codes get the general text.
        switch (Regex.Match(line ?? "", @"\A\s*\{\s*""detail""\s*:\s*""([a-z_]+)""\s*\}\s*\z").Groups[1].Value) {
            case "download_failed": return "无法连接下载地址，请检查网络。";
            case "unsafe_redirect": return "下载地址已变更，暂时无法下载。";
            case "disk_full": return "磁盘空间不足。";
            case "busy": return "正在另一个窗口下载，请稍后重试。";
            case "invalid_range":
            case "size_mismatch":
            case "checksum_mismatch": return "下载的文件不完整或校验失败，请重试。";
            case "unsafe_path": return "模型文件夹中有链接或未知文件。";
            default: return "下载中断，请检查网络和磁盘后重试。";
        }
    }

    async Task Download()
    {
        var queue = plan.Pending;
        accepted.UnionWith(queue);
        failures.Clear();
        started = true;
        pausing = false;
        foreach (var model in queue) {
            transferring = model;
            UpdateState();
            var args = new List<string> { "download", model.task, model.modelName };
            if (model.requiresAcceptance) args.Add("--accept-license");
            string result = null;
            int code;
            try {
                code = await Task.Run(() => ModelCli.Run(ModelCli.Command(args.ToArray()), item =>
                    Invoke(new Action(() => { model.downloadedBytes = item.downloadedBytes; UpdateState(); })), out result));
            } catch { code = 2; }
            if (IsDisposed) return;
            try {
                var states = await Task.Run(() => ModelCli.List());
                model.UpdateFrom(states.First(m => m.task == model.task && m.modelName == model.modelName));
            } catch {
                model.status = code == 0 ? "ready" : "failed";
            }
            if (IsDisposed) return;
            if (pausing) break;
            if (model.status != "ready") failures[model] = Failure(result);
            if ((result ?? "").Contains("disk_full")) break;
        }
        transferring = null;
        pausing = false;
        if (closing) Close(); else UpdateState();
    }

    async Task Pause()
    {
        if (pausing) return;
        pausing = true;
        UpdateState();
        // A request before the store takes its lock is ignored, so repeat it until the transfer stops.
        while (transferring != null && !IsDisposed) {
            try { await Task.Run(() => ModelCli.Cancel(transferring)); } catch { }
            await Task.Delay(300);
        }
    }
}
