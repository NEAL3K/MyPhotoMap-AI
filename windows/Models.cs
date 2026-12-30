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
        return DesktopApp.Python(DesktopApp.Base, new[] { "mpm_ai.model_store" }.Concat(args).ToArray());
    }

    // Reports progress lines and returns the exit code with the last other line.
    public static int Run(ProcessStartInfo info, Action<Tray.Progress> report, out string result,
        Action<Process> started = null)
    {
        info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        info.RedirectStandardOutput = true;
        var parser = new JavaScriptSerializer();
        result = null;
        using (var p = Process.Start(info)) {
            if (started != null) started(p);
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

    public class Moved {
        public string path { get; set; }
        public string detail { get; set; }
        public string name { get; set; }
        public bool leftover { get; set; }
    }

    // Without report, only checks whether the folder can be used. Closing the process's input
    // cancels the move. It then puts everything back by itself.
    public static Moved Relocate(string folder, Action<Tray.Progress> report = null, Action<Process> started = null)
    {
        var info = Command("relocate", folder, "--avoid", DesktopApp.Root, report == null ? "--check" : "--supervised");
        info.RedirectStandardInput = true;
        string result;
        int code = Run(info, report ?? (item => { }), out result, started);
        var moved = result == null ? new Moved() : new JavaScriptSerializer().Deserialize<Moved>(result);
        if (code != 0 && moved.detail == null) moved.detail = "io_error";
        return moved;
    }
}

// The optional CUDA component. The tray installs the same one. See host.py for the checks.
internal static class Acceleration
{
    public class State {
        public bool card { get; set; }
        public bool driver { get; set; }
        public long bytes { get; set; }
        public long downloadedBytes { get; set; }
        public long unpackedBytes { get; set; }
    }

    static string Name {
        get {
            string names = File.ReadAllText(Path.Combine(DesktopApp.Base, @"runtime\profiles.json"));
            return new JavaScriptSerializer().Deserialize<Dictionary<string, string>>(names)["cuda"];
        }
    }
    public static bool Installed {
        get { return File.Exists(Path.Combine(DesktopApp.Root, "components", Name, "sources.json")); }
    }
    public static bool Interrupted {
        get { return Directory.Exists(Path.Combine(DesktopApp.Root, "components", "downloads-" + Name)); }
    }

    // The CUDA row, or null without an NVIDIA card.
    public static Tray.Manifest Find()
    {
        string result;
        if (ModelCli.Run(DesktopApp.Python(DesktopApp.Base, "host", "status"), item => { }, out result) != 0) return null;
        var state = new JavaScriptSerializer().Deserialize<State>(result);
        if (!state.card) return null;
        bool ready = state.driver && Installed;
        return new Tray.Manifest { task = "cuda", modelName = "NVIDIA CUDA 13", downloadable = state.driver,
            requiresAcceptance = true, bytes = state.bytes, unpackedBytes = state.unpackedBytes,
            downloadedBytes = ready ? state.bytes : state.downloadedBytes, status = ready ? "ready" : "missing" };
    }

    public static ProcessStartInfo Install()
    {
        var info = DesktopApp.Python(DesktopApp.Base, "host", "component", "--accept-license", "--supervised");
        info.EnvironmentVariables["PHOTOMAP_AI_DEVICE"] = "cuda";
        info.RedirectStandardInput = true;
        return info;
    }
}

internal enum ModelSet { High, Light, Custom }

// Which models to offer, which set to start with, what is left to download and whether it fits.
internal sealed class ModelPlan
{
    public class Option {
        public string name, label, note;
        public bool unlicensed;
    }

    // Scene labels need the first search model.
    static readonly Option[] Options = {
        new Option { name = "embeddinggemma-2-70-fp16", label = "EmbeddingGemma 2", note = "中文、英文都准" },
        new Option { name = "embeddinggemma-2-70-q8", label = "EmbeddingGemma 2 Q8",
            note = "一样准，没有显卡也能用，但分析慢；不能筛选场景与物品" },
        new Option { name = "chinese-clip-b16-rgb", label = "Chinese-CLIP", unlicensed = true,
            note = "中文准，英文差；不能筛选场景与物品" },
        new Option { name = "siglip2-b16-224-fp16", label = "SigLIP2 B/16", note = "英文准，中文一般；不能筛选场景与物品" },
        new Option { name = "PP-OCRv6_medium", label = "PP-OCRv6 medium", note = "找到的字更多" },
        new Option { name = "PP-OCRv6_small", label = "PP-OCRv6 small", note = "更快" },
        new Option { name = "PP-OCRv5_server", label = "PP-OCRv5 server", note = "找到的字比 medium 少一些，文件更大" }
    };
    static readonly string[] High = { "embeddinggemma-2-70-fp16", "PP-OCRv6_medium" };
    static readonly string[] Light = { "siglip2-b16-224-fp16", "PP-OCRv6_small" };
    static readonly string[] Tasks = { "clip", "ocr" };
    const long Reserve = 32 * 1024 * 1024;

    readonly Tray.Manifest[] states;
    readonly Tray.Manifest cuda;
    readonly Dictionary<string, Tray.Manifest> picks = new Dictionary<string, Tray.Manifest>();
    readonly HashSet<string> skipped = new HashSet<string>();
    // What the running download started with. Its total stays put while rows turn into installed ones.
    List<Tray.Manifest> batch;
    public ModelSet Set { get; private set; }
    public readonly ModelSet Recommended;

    // cuda is null without an NVIDIA card, and not downloadable while the driver is too old.
    public ModelPlan(Tray.Manifest[] states, Tray.Manifest cuda)
    {
        this.states = states.Where(m => m.downloadable || m.status == "ready").ToArray();
        this.cuda = cuda;
        Recommended = cuda != null && cuda.downloadable ? ModelSet.High : ModelSet.Light;
        Start();
    }

    // After the folder changed. The choice stays, unless the new folder is the first one with models in it.
    public void Refresh(Tray.Manifest[] current)
    {
        bool empty = states.All(m => m.status != "ready");
        foreach (var model in states)
            model.UpdateFrom(current.FirstOrDefault(m => m.task == model.task && m.modelName == model.modelName));
        if (empty && states.Any(m => m.status == "ready")) Start();
    }

    void Start()
    {
        Choose(Recommended);
        // Start from what this computer already has, complete or partly downloaded.
        var existing = Tasks.ToDictionary(task => task, task => {
            var offered = Offered(task);
            var ready = offered.Where(m => m.status == "ready").ToList();
            return ready.Count > 0 ? ready : offered.Where(m => m.downloadedBytes > 0).ToList();
        });
        foreach (var set in new[] { Recommended, Recommended == ModelSet.High ? ModelSet.Light : ModelSet.High }) {
            Choose(set);
            if (Tasks.All(t => existing[t].Count == 0 || existing[t].Contains(Picked(t)))) return;
        }
        Choose(Recommended);
        foreach (string task in Tasks)
            if (existing[task].Count > 0 && !existing[task].Contains(Picked(task))) Pick(existing[task][0]);
    }

    public static Option Describe(Tray.Manifest model)
    {
        return Options.FirstOrDefault(o => o.name == model.modelName) ?? new Option { label = model.modelName };
    }

    public List<Tray.Manifest> Offered(string task)
    {
        return Options.Select(o => states.FirstOrDefault(m => m.modelName == o.name))
            .Where(m => m != null && m.task == task).ToList();
    }

    public Tray.Manifest Picked(string task)
    {
        Tray.Manifest model;
        return picks.TryGetValue(task, out model) ? model : null;
    }

    // High and Light always restore the whole set. Custom keeps the current choice.
    public void Choose(ModelSet set)
    {
        Set = set;
        if (set == ModelSet.Custom) return;
        skipped.Clear();
        foreach (string task in Tasks)
            picks[task] = Offered(task).FirstOrDefault(m => (set == ModelSet.High ? High : Light).Contains(m.modelName));
    }

    public void Pick(Tray.Manifest model)
    {
        if (Picked(model.task) == model) return;
        picks[model.task] = model;
        Set = ModelSet.Custom;
    }

    public void Select(string task, bool on) { if (on) skipped.Remove(task); else skipped.Add(task); }

    public List<Tray.Manifest> Rows {
        get {
            var rows = new List<Tray.Manifest> { states.FirstOrDefault(m => m.modelName == "buffalo_l") };
            rows.AddRange(Tasks.Select(Picked));
            if (Set != ModelSet.Light) rows.Add(cuda);
            return rows.Where(m => m != null).ToList();
        }
    }

    public bool Selected(Tray.Manifest model)
    {
        return model.status == "ready" || model.downloadable && !skipped.Contains(model.task);
    }

    public List<Tray.Manifest> Pending { get { return Rows.Where(m => Selected(m) && m.status != "ready").ToList(); } }
    public bool Interrupted { get { return Pending.Any(m => m.downloadedBytes > 0); } }
    public long Bytes { get { return (batch ?? Pending).Sum(m => m.bytes); } }
    public long Done { get { return (batch ?? Pending).Sum(m => m.downloadedBytes); } }
    public void Begin() { batch = Pending; }
    public void End() { batch = null; }

    // Models and the component may be on different drives. The component needs its unpacked size as well.
    public long Shortage(long models, long programs, bool shared)
    {
        Func<Tray.Manifest, long> need = m => m.bytes - m.downloadedBytes + m.unpackedBytes;
        long component = Pending.Where(m => m == cuda).Sum(need);
        long files = Pending.Where(m => m != cuda).Sum(need);
        if (shared) { files += component; component = 0; }
        return (files > 0 ? Math.Max(0, files + Reserve - models) : 0)
            + (component > 0 ? Math.Max(0, component + Reserve - programs) : 0);
    }
}

// The last step of setup. Nothing is requested from the network before the user agrees.
internal sealed class ModelSetup : Form
{
    class Row {
        public string task;
        public CheckBox box;
        public Control name;
        public Label size;
        public LinkLabel note;
    }

    static readonly Color Muted = Color.FromArgb(90, 90, 90);
    readonly ModelPlan plan;
    readonly List<Row> rows = new List<Row>();
    readonly Dictionary<ModelSet, RadioButton> sets = new Dictionary<ModelSet, RadioButton>();
    readonly Dictionary<ModelSet, Label> about = new Dictionary<ModelSet, Label>();
    readonly Dictionary<Tray.Manifest, string> failures = new Dictionary<Tray.Manifest, string>();
    readonly HashSet<Tray.Manifest> accepted = new HashSet<Tray.Manifest>();
    readonly Label line = new Label { BackColor = Color.FromArgb(208, 208, 208) };
    readonly Label sum = new Label { Text = "合计", TextAlign = ContentAlignment.MiddleLeft };
    readonly Label total = new Label { TextAlign = ContentAlignment.MiddleRight };
    readonly Label problem = new Label { ForeColor = Color.Firebrick };
    readonly CheckBox startup;
    readonly Label place = new Label { Text = "模型存放位置", TextAlign = ContentAlignment.MiddleLeft };
    readonly Label path = new Label { UseMnemonic = false };
    readonly Label space = new Label { ForeColor = Muted };
    readonly LinkLabel change = new LinkLabel { Text = "更改…", TextAlign = ContentAlignment.MiddleRight };
    readonly ToolTip hint = new ToolTip();
    readonly Func<Task<bool>> suspend;
    readonly Func<Task> resume;
    readonly Button action = new Button { UseVisualStyleBackColor = true };
    readonly Button later = new Button { Text = "以后再说", UseVisualStyleBackColor = true };
    readonly ProgressBar progress = new ProgressBar { Dock = DockStyle.Bottom, Height = 4, Maximum = 1000 };
    Func<string, long> free = FreeSpace;
    Tray.Manifest transferring;
    Process component;
    bool pausing, closing, updating;
    bool moving, missing;
    Process mover;
    Tray.Progress moved;
    string notice;
    Color noticeColor;

    // Null when there is nothing to show. Setup always shows this step. Later only an unfinished download does.
    public static ModelPlan Pending(bool setup)
    {
        try {
            string root = DesktopApp.Models;
            if (!setup && DesktopApp.ModelsMissing) return null; // The tray shows that.
            if (!setup && !Acceleration.Interrupted && !(Directory.Exists(root) &&
                Directory.GetDirectories(root).Any(d => Directory.Exists(Path.Combine(d, "partial"))))) return null;
            var plan = new ModelPlan(ModelCli.List(), Acceleration.Find());
            return setup || plan.Interrupted ? plan : null;
        } catch { return null; } // The tray reports an unreadable model store.
    }

    static string Drive(string path) { return Path.GetPathRoot(Path.GetFullPath(path)).ToUpperInvariant(); }

    static long FreeSpace(string path)
    {
        try { return new DriveInfo(Drive(path)).AvailableFreeSpace; }
        catch { return long.MaxValue; } // The store checks again before writing.
    }

    T Add<T>(T control) where T : Control
    {
        control.TabIndex = Controls.Count;
        Controls.Add(control);
        return control;
    }

    static void Open(string url)
    {
        try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
        catch { DesktopApp.Alert(url); }
    }

    // The tray passes how to stop its service before the folder changes, and how to start it again.
    public ModelSetup(ModelPlan plan, Func<Task<bool>> suspend = null, Func<Task> resume = null)
    {
        this.plan = plan;
        this.suspend = suspend;
        this.resume = resume;
        SuspendLayout();
        Text = DesktopApp.Title + "  ·  下载模型";
        AutoScaleMode = AutoScaleMode.None; // Arrange scales every position itself.
        Font = new Font("Microsoft YaHei UI", 10);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        var small = new Font(Font.FontFamily, 8.5f);
        foreach (ModelSet item in Enum.GetValues(typeof(ModelSet))) {
            var set = item;
            string name = set == ModelSet.High ? "高性能" : set == ModelSet.Light ? "轻量" : "自定义";
            var radio = sets[set] = Add(new RadioButton { AutoCheck = false,
                Text = name + (set == plan.Recommended ? "（推荐）" : "") });
            radio.Click += (s, e) => Choose(set);
            if (set == ModelSet.Custom) continue;
            about[set] = Add(new Label { Font = small, ForeColor = Muted, Text = set == ModelSet.High ?
                "用中文找图更准，适合有 NVIDIA 显卡的电脑" : "分析更快，占内存更少，但找图没有那么准，也不能筛选场景与物品" });
            about[set].Click += (s, e) => { if (radio.Enabled) Choose(set); };
        }
        Add(line);
        foreach (string item in new[] { "facial-recognition", "clip", "ocr", "cuda" }) {
            var row = new Row { task = item };
            string use = item == "clip" ? "搜图" : item == "ocr" ? "文本识别" : item == "cuda" ? "显卡加速" : "人物识别";
            row.box = Add(new CheckBox { Text = use });
            row.box.CheckedChanged += (s, e) => {
                if (updating) return;
                plan.Select(row.task, row.box.Checked);
                ClearProblems();
                UpdateState();
            };
            var offered = plan.Offered(item);
            if (offered.Count > 0) {
                var list = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, AccessibleName = use + "用的模型" };
                list.Items.AddRange(offered.Select(m => ModelPlan.Describe(m).label).ToArray());
                list.SelectedIndexChanged += (s, e) => {
                    if (updating || list.SelectedIndex < 0) return;
                    plan.Pick(offered[list.SelectedIndex]);
                    ClearProblems();
                    UpdateState();
                };
                row.name = Add(list);
            }
            else row.name = Add(new Label { TextAlign = ContentAlignment.MiddleLeft });
            row.size = Add(new Label { TextAlign = ContentAlignment.MiddleRight });
            row.note = Add(new LinkLabel { Font = small, ForeColor = Muted, AutoSize = true });
            row.note.LinkClicked += (s, e) => Open((string)e.Link.LinkData);
            rows.Add(row);
        }
        Add(sum);
        Add(total);
        Add(place);
        space.Font = small;
        path.Font = new Font(Font.FontFamily, 8); // Fits the default path.
        Add(path);
        Add(space);
        change.AccessibleName = "更改模型存放位置";
        change.LinkClicked += async (s, e) => await ChangeLocation();
        Add(change);
        startup = Add(Tray.StartupBox(() => DesktopApp.Device));
        Add(problem);
        Add(action);
        Add(later);
        Controls.Add(progress);
        action.Click += async (s, e) => {
            // An earlier component counts as chosen too, unless a device has been picked since.
            if (!moving && transferring == null && !DesktopApp.HasDevice
                && plan.Rows.Any(m => m.task == "cuda" && m.status == "ready")) UseCuda();
            if (moving) StopMoving();
            else if (transferring != null) await Pause();
            else if (Finished) Close();
            else await Download();
        };
        later.Click += (s, e) => Close();
        Activated += async (s, e) => {
            // Space may have been freed or the drive connected meanwhile.
            if (!moving && transferring == null && missing != DesktopApp.ModelsMissing) await Reload();
            if (!IsDisposed) UpdateState();
        };
        FormClosed += (s, e) => hint.Dispose();
        FormClosing += async (s, e) => {
            if (!moving && transferring == null || e.CloseReason == CloseReason.WindowsShutDown) return;
            e.Cancel = true;
            if (moving) {
                if (closing || !DesktopApp.Ask("取消移动？模型会留在原来的位置。")) return;
                if (!moving) { Close(); return; }
                closing = true;
                StopMoving();
                return;
            }
            if (closing || !DesktopApp.Ask("暂停下载？下次可以继续。")) return;
            closing = true;
            if (transferring == null) Close(); else await Pause();
        };
        UpdateState();
        ResumeLayout();
        ActiveControl = action;
    }

    bool Finished { get { return plan.Pending.Count == 0; } }

    void ClearProblems() { failures.Clear(); notice = null; }

    void Choose(ModelSet set)
    {
        plan.Choose(set);
        ClearProblems();
        UpdateState();
    }

    static string Amount(long done, long bytes)
    {
        return (done > 0 && done < bytes ? String.Format("{0:N1} / ", done / 1000000.0) : "")
            + String.Format("{0:N1} MB", bytes / 1000000.0);
    }

    // The license and NVIDIA terms always show. Model notes only help when choosing one by one.
    void Describe(LinkLabel label, Tray.Manifest model)
    {
        string text = "";
        var links = new List<KeyValuePair<string, string>>();
        var option = ModelPlan.Describe(model);
        if (model.status == "ready") { }
        else if (model.task == "cuda") {
            text = model.downloadable ? "NVIDIA 使用条款" : "显卡驱动版本太旧，请先更新";
            if (model.downloadable) {
                links.Add(new KeyValuePair<string, string>("CUDA", "https://docs.nvidia.com/cuda/eula/"));
                links.Add(new KeyValuePair<string, string>("cuDNN", "https://docs.nvidia.com/cudnn/reference/eula/"));
            }
            else links.Add(new KeyValuePair<string, string>("下载驱动", "https://www.nvidia.com/drivers/"));
        }
        else if (model.task == "facial-recognition") {
            text = "仅限非商业研究使用";
            var terms = Regex.Match(model.license ?? "", @"https://\S+\z");
            if (terms.Success) links.Add(new KeyValuePair<string, string>("查看许可", terms.Value));
        }
        else {
            if (plan.Set == ModelSet.Custom) text = option.note ?? "";
            if (option.unlicensed) {
                text += (text.Length > 0 ? "\r\n" : "") + "发布者没有写明模型文件的许可";
                links.Add(new KeyValuePair<string, string>("查看来源", model.source));
            }
        }
        label.Links.Clear();
        var areas = new List<LinkLabel.Link>();
        foreach (var link in links) {
            text += "  ";
            areas.Add(new LinkLabel.Link(text.Length, link.Key.Length, link.Value));
            text += link.Key;
        }
        label.Text = text;
        label.LinkArea = new LinkArea(0, 0);
        foreach (var area in areas) label.Links.Add(area);
        label.Visible = text.Length > 0;
    }

    void UpdateState()
    {
        updating = true;
        SuspendLayout();
        bool busy = transferring != null || moving;
        missing = DesktopApp.ModelsMissing;
        foreach (var item in sets) {
            item.Value.Checked = item.Key == plan.Set;
            item.Value.Enabled = !busy && !missing;
        }
        var shown = plan.Rows;
        foreach (var row in rows) {
            var model = shown.FirstOrDefault(m => m.task == row.task);
            row.box.Visible = row.name.Visible = row.size.Visible = model != null;
            if (model == null) { row.note.Visible = false; continue; }
            bool ready = model.status == "ready";
            row.box.Checked = plan.Selected(model);
            row.box.Enabled = !busy && !missing && !ready && model.downloadable;
            var list = row.name as ComboBox;
            if (list != null) {
                list.SelectedIndex = plan.Offered(row.task).IndexOf(model);
                list.Enabled = !busy && !missing;
            }
            else row.name.Text = model.modelName;
            // Without the folder nobody knows what is installed.
            row.size.Text = ready ? "已安装" : !model.downloadable || missing ? "" :
                model == transferring && model.downloadedBytes >= model.bytes ? (component != null ? "正在安装" : "正在校验") :
                Amount(model.downloadedBytes, model.bytes);
            Describe(row.note, model);
        }
        var pending = plan.Pending;
        total.Text = missing ? "" : Amount(plan.Done, plan.Bytes);
        long done = moving ? (moved == null ? 0 : moved.downloadedBytes) : plan.Done;
        long bytes = moving ? (moved == null ? 0 : moved.bytes) : plan.Bytes;
        progress.Visible = busy || done > 0;
        progress.Style = moving && bytes == 0 ? ProgressBarStyle.Marquee : ProgressBarStyle.Continuous;
        progress.Value = bytes == 0 ? 0 : (int)Math.Min(1000, 1000.0 * done / bytes);
        long shortage = busy || missing ? 0 : plan.Shortage(free(DesktopApp.Models), free(DesktopApp.Root),
            Drive(DesktopApp.Models) == Drive(DesktopApp.Root));
        ShowLocation(done, bytes);
        var reasons = failures.Values.Distinct().ToList();
        problem.ForeColor = !missing && shortage == 0 && notice != null ? noticeColor : Color.Firebrick;
        problem.Text = missing && !moving ? "找不到存放模型的文件夹，请接上硬盘或更改位置。" :
            shortage > 0 ? String.Format("空间不足，还差 {0:N1} MB。", Math.Ceiling(shortage / 100000.0) / 10) :
            notice != null ? notice : reasons.Count == 1 ? reasons[0] :
            String.Join("\r\n", failures.Select(f => rows.First(r => r.task == f.Key.task).box.Text + "：" + f.Value));
        // Agreement covers the models selected at that moment, not one added later.
        action.Text = moving ? "取消" : busy ? "暂停" : Finished ? "完成" : !pending.All(accepted.Contains) ? "同意并下载" :
            failures.Count > 0 ? "重试" : "继续下载";
        action.Enabled = !pausing && (busy || Finished || shortage == 0 && !missing);
        later.Visible = !moving && (!Finished || busy);
        Arrange();
        ResumeLayout();
        updating = false;
    }

    void ShowLocation(long done, long bytes)
    {
        string models = DesktopApp.Models;
        path.Text = DesktopApp.Shorten(models, path.Font, (int)(305 * DeviceDpi / 96.0));
        if (hint.GetToolTip(path) != models) hint.SetToolTip(path, models);
        change.Enabled = !moving && transferring == null;
        long available = missing ? long.MaxValue : free(models);
        space.Text = moving ? (bytes == 0 ? "正在准备…" : done >= bytes ? "正在核对…" : "正在移动 " + Amount(done, bytes)) :
            available == long.MaxValue ? "" :
            String.Format("{0} 盘剩余 {1:N1} GB", Drive(models).Substring(0, 1), available / 1073741824.0);
    }

    // Positions in 96 dpi pixels. Rows without a note stay compact, and the window fits what is shown.
    void Arrange()
    {
        Func<int, int> u = n => (int)Math.Round(n * DeviceDpi / 96.0);
        const int left = 21, text = 125, right = 483;
        Action<Control, int, int, int, int> place = (c, x, top, width, height) =>
            c.SetBounds(u(x), u(top), u(width), u(height));
        int y = 16;
        foreach (var set in sets.Keys) {
            place(sets[set], left, y, 200, 20);
            y += 20;
            if (about.ContainsKey(set)) { place(about[set], left + 16, y, right - left - 16, 18); y += 18; }
            y += 9;
        }
        y += 4;
        place(line, left, y, right - left, 1);
        y += 12;
        foreach (var row in rows.Where(r => plan.Rows.Any(m => m.task == r.task))) {
            place(row.box, left, y + 5, text - left - 4, 24);
            place(row.name, text, y + (row.name is ComboBox ? 1 : 0), 220, 29);
            place(row.size, right - 134, y, 134, 29);
            y += 30;
            if (row.note.Text.Length == 0) continue;
            row.note.MaximumSize = new Size(u(right - text), 0);
            row.note.Location = new Point(u(text), u(y));
            y += (int)Math.Ceiling(row.note.PreferredHeight * 96.0 / DeviceDpi) + 6;
        }
        place(sum, left - 2, y + 4, 100, 28);
        place(total, text, y + 2, right - text, 28);
        y += 35;
        place(this.place, left - 2, y - 2, 100, 24);
        place(path, text, y + 1, right - text - 50, 18);
        place(space, text, y + 18, right - text - 50, 18);
        place(change, right - 50, y - 2, 50, 24);
        y += 45;
        place(startup, left, y, 250, 22);
        y += 36;
        problem.Visible = problem.Text.Length > 0;
        if (problem.Visible) {
            int lines = problem.Text.Split('\n').Length;
            place(problem, left, y - 4, right - left, lines * 19);
            y += lines * 19 + 6;
        }
        place(action, left, y, 139, 37);
        place(later, left + 153, y, 139, 37);
        ClientSize = new Size(u(right + left), u(y + 57));
    }

    internal static string Failure(string line)
    {
        // Never echo CLI output. Unknown codes get the general text.
        switch (Regex.Match(line ?? "", @"\A\s*\{\s*""detail""\s*:\s*""([a-z_]+)""\s*\}\s*\z").Groups[1].Value) {
            case "download_failed": return "无法连接下载地址，请检查网络。";
            case "unsafe_redirect": return "下载地址已变更，暂时无法下载。";
            case "disk_full": return "磁盘空间不足。";
            case "location_missing": return "找不到存放模型的文件夹。";
            case "busy": return "正在另一个窗口下载，请稍后重试。";
            case "invalid_range":
            case "size_mismatch":
            case "checksum_mismatch": return "下载的文件不完整或校验失败，请重试。";
            case "unsafe_path": return "模型文件夹中有链接或未知文件。";
            default: return "下载中断，请检查网络和磁盘后重试。";
        }
    }

    static string MoveFailure(ModelCli.Moved result)
    {
        string name = result.name == null ? "" : "\r\n" + result.name;
        switch (result.detail) {
            case "not_fixed_drive": return "只能放在本机的固定硬盘上，不能用网络盘或 U 盘。";
            case "not_writable": return "所选文件夹不能写入，请换一个。";
            case "program_folder": return "不能放在程序自己的文件夹里，请换一个。";
            case "inside_models": return "不能放在现在的模型文件夹里面，请换一个。";
            case "path_too_long": return "所选文件夹的路径太长，请换一个。";
            case "location_missing": return "找不到所选的文件夹。";
            case "disk_full": return "所选硬盘空间不足，模型仍在原来的位置。";
            case "unsafe_path": return name == "" ? "所选位置经过链接文件夹，请换一个。" : "模型文件夹里有链接，没有移动：" + name;
            case "unknown_file": return "模型文件夹里有不认识的文件，没有移动：" + name;
            case "size_mismatch":
            case "checksum_mismatch": return "有模型没有通过核对，仍在原来的位置。";
            case "busy": return "有模型正在下载，请稍后重试。";
            case "service_running": return "本机服务正在运行，请先停止。";
            default: return "移动没有完成，模型仍在原来的位置。";
        }
    }

    async Task ChangeLocation()
    {
        if (moving || transferring != null) return;
        string folder;
        using (var picker = new FolderBrowserDialog {
            Description = "模型会放进所选文件夹里的 MyPhotoMap-AI\\models。" }) {
            try { picker.SelectedPath = Path.GetDirectoryName(Path.GetDirectoryName(DesktopApp.Models)) ?? ""; } catch { }
            if (picker.ShowDialog(this) != DialogResult.OK) return;
            folder = picker.SelectedPath;
        }
        await Relocate(folder);
    }

    async Task Relocate(string folder)
    {
        if (moving || transferring != null) return;
        string old = DesktopApp.Models;
        moving = true;
        moved = null;
        ClearProblems();
        UpdateState();
        // Refuse an unsuitable folder before the service is stopped for it.
        ModelCli.Moved result = null;
        try { result = await Task.Run(() => ModelCli.Relocate(folder)); }
        catch { result = new ModelCli.Moved { detail = "io_error" }; }
        bool same = result.path == old && !DesktopApp.ModelsMissing;
        if (!pausing && !same && (result.detail != null || suspend == null || await suspend())) {
            if (result.detail == null) {
                try {
                    result = await Task.Run(() => ModelCli.Relocate(folder,
                        item => Invoke(new Action(() => { moved = item; UpdateState(); })),
                        p => Invoke(new Action(() => { mover = p; if (pausing) p.StandardInput.Close(); }))));
                } catch { result = new ModelCli.Moved { detail = "io_error" }; }
            }
            mover = null;
            if (IsDisposed) return;
            noticeColor = result.detail == null ? Muted : Color.Firebrick;
            notice = result.detail == "cancelled" ? null : result.detail != null ? MoveFailure(result) :
                result.leftover ? "原来的文件夹里还有别的文件，没有删除：\r\n"
                    + DesktopApp.Shorten(old, problem.Font, (int)(450 * DeviceDpi / 96.0)) : null;
            await Reload();
            if (resume != null) await resume();
            if (IsDisposed) return;
        }
        moving = false;
        pausing = false;
        if (closing) Close(); else UpdateState();
    }

    void StopMoving()
    {
        pausing = true;
        try { if (mover != null) mover.StandardInput.Close(); } catch { }
        UpdateState();
    }

    async Task Reload()
    {
        try {
            var states = await Task.Run(() => ModelCli.List());
            if (!IsDisposed) plan.Refresh(states);
        } catch { }
    }

    ProcessStartInfo Command(Tray.Manifest model)
    {
        if (model.task == "cuda") return Acceleration.Install();
        var args = new List<string> { "download", model.task, model.modelName };
        if (model.requiresAcceptance) args.Add("--accept-license");
        return ModelCli.Command(args.ToArray());
    }

    async Task Download()
    {
        var queue = plan.Pending;
        accepted.UnionWith(queue);
        ClearProblems();
        plan.Begin();
        foreach (var model in queue) {
            transferring = model;
            UpdateState();
            string result = null;
            int code;
            bool cuda = model.task == "cuda";
            try {
                code = await Task.Run(() => ModelCli.Run(Command(model), item =>
                    Invoke(new Action(() => { model.downloadedBytes = item.downloadedBytes; UpdateState(); })), out result,
                    p => { if (cuda) component = p; }));
            } catch { code = 2; }
            component = null;
            if (IsDisposed) return;
            try {
                var states = await Task.Run(() => cuda ? new[] { Acceleration.Find() } : ModelCli.List());
                model.UpdateFrom(states.First(m => m.task == model.task && m.modelName == model.modelName));
            } catch {
                model.status = code == 0 ? "ready" : "failed";
            }
            if (IsDisposed) return;
            if (cuda && model.status == "ready") { UseCuda(); await Task.Run(() => Registration.UpdateSize()); }
            if (pausing) break;
            bool full = code == 28 || (result ?? "").Contains("disk_full");
            if (model.status != "ready") failures[model] = full ? "磁盘空间不足。" : Failure(result);
            if (full) break;
        }
        transferring = null;
        plan.End();
        if (closing) Close(); else UpdateState();
    }

    static void UseCuda()
    {
        try {
            DesktopApp.Device = "cuda";
            if (Shortcut.Exists(Shortcut.Startup)) Shortcut.CreateStartup("cuda");
        } catch { } // The tray still offers the device.
    }

    async Task Pause()
    {
        if (pausing) return;
        pausing = true;
        UpdateState();
        // A request before the store takes its lock is ignored, so repeat it until the transfer stops.
        while (transferring != null && !IsDisposed) {
            var model = transferring;
            var running = component;
            try {
                if (model.task != "cuda") await Task.Run(() => ModelCli.Cancel(model));
                else if (running != null) running.StandardInput.Close(); // host.py stops and cleans up.
            } catch { }
            await Task.Delay(300);
        }
        // Only now can a new download start. A late request would stop that one too.
        pausing = false;
        if (!IsDisposed) UpdateState();
    }
}
