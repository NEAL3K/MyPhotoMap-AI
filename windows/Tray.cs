using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal sealed class Tray : Form
{
    readonly NotifyIcon tray = new NotifyIcon { Text = DesktopApp.Title, Icon = SystemIcons.Application };
    readonly Label status = new Label { Text = "已停止", TextAlign = ContentAlignment.MiddleLeft };
    readonly ComboBox device = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
    readonly ComboBox models = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
    readonly Button toggle = new Button { Text = "启动" };
    readonly Button manage = new Button { Text = "管理模型 ▾" };
    readonly ProgressBar progress = new ProgressBar { Visible = false, Dock = DockStyle.Bottom, Height = 4 };
    readonly Button setup = new Button { Text = "安装组件…" };
    readonly string[] devices = { "cpu", "directml", "cuda" };
    readonly List<Manifest> specs = new List<Manifest>();
    readonly Timer timer = new Timer { Interval = 1200 };
    readonly ToolTip hint = new ToolTip();
    readonly bool demo;
    readonly bool smoke;
    bool running, busy, quitting;
    bool cancelling;
    Manifest transferring;
    Process server;
    string Device { get { return devices[device.SelectedIndex]; } }
    string Component {
        get {
            string names = File.ReadAllText(Path.Combine(DesktopApp.Base, @"runtime\profiles.json"));
            string name = new JavaScriptSerializer().Deserialize<Dictionary<string,string>>(names)[Device];
            return Path.Combine(DesktopApp.Root, "components", name);
        }
    }

    public class Manifest {
        public string task { get; set; }
        public string modelName { get; set; }
        public string source { get; set; }
        public string license { get; set; }
        public bool requiresAcceptance { get; set; }
        public string status { get; set; }
        public Asset[] files { get; set; }
        // Optional CLI display data. An unfamiliar shape must not break status updates.
        public object sources { get; set; }
        internal void UpdateFrom(Manifest state)
        {
            status = state == null ? null : state.status;
            sources = state == null ? null : state.sources;
        }

        string SourceText()
        {
            // Never display a local path, download URL, credentials or query parameters.
            const string home = @"https://[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*";
            string fallback = Regex.IsMatch(source ?? "", @"\A" + home + @"/?\z")
                && !source.Contains("/resolve/") ? source : "";
            var entries = sources as System.Collections.IList;
            if (entries == null || entries.Count < 2) return fallback;

            // Only show a complete list of repository homes pinned by this installed manifest.
            var homes = new HashSet<string>(StringComparer.Ordinal);
            foreach (var file in files) {
                var match = Regex.Match(file.url ?? "", @"\A(" + home + @")/resolve/[0-9a-f]{40}/");
                if (!match.Success) return fallback;
                homes.Add(match.Groups[1].Value);
            }
            if (homes.Count != entries.Count) return fallback;
            var lines = new List<string>();
            var stages = new HashSet<string>();
            foreach (var entry in entries) {
                var item = entry as IDictionary<string, object>;
                object role, url;
                if (item == null || !item.TryGetValue("role", out role) || !item.TryGetValue("source", out url)
                    || !homes.Remove(url as string)) return fallback;
                var stage = role as string;
                if (stage != "model" && !stages.Add(stage)) return fallback;
                string label;
                switch (stage) {
                    case "detection": label = "检测"; break;
                    case "recognition": label = "识别"; break;
                    case "orientation": label = "方向分类"; break;
                    case "model": label = "模型"; break;
                    default: return fallback;
                }
                lines.Add(label + "  " + url);
            }
            return String.Join("\r\n", lines);
        }

        internal string Confirmation(bool download)
        {
            string prompt = (requiresAcceptance ? "已获授权并同意上述条款，" : "确定")
                + (download ? "下载" : "导入") + "此模型？";
            string size = String.Format("  ·  {0:N1} MB", files.Sum(f => f.size) / 1000000.0);
            string text = SourceText();
            return modelName + size + "\r\n" + (text.Length > 0 ? text + "\r\n" : "") + license + "\r\n\r\n" + prompt;
        }

        public bool Downloadable { get { return files != null && files.Length > 0 && files.All(f => f.url != null); } }
        public string Summary {
            get {
                string state = status == "ready" ? "已就绪" : status == "paused" ? "已暂停" :
                    status == "downloading" ? "下载中" : status == "failed" ? "校验或下载失败" :
                    status == "missing" ? "未下载" : "状态未知";
                return String.Format("{0} · {1:N1} MB", state, files.Sum(f => f.size) / 1000000.0);
            }
        }
        public override string ToString() {
            string use = task == "clip" ? "搜图" : task == "ocr" ? "文字" : "人物";
            string label = task == "ocr" ? modelName.Replace('_', ' ') : modelName;
            return use + " · " + label;
        }
    }
    public class Catalog {
        public Manifest[] models { get; set; }
    }
    public class Asset {
        public string url { get; set; }
        public long size { get; set; }
    }
    public class Progress {
        public long downloadedBytes { get; set; }
        public long bytes { get; set; }
    }

    void Add(Control control, int x, int y, int width, int height = 36)
    {
        control.SetBounds(x, y, width, height);
        control.TabIndex = Controls.Count;
        if (control is Button) ((Button)control).UseVisualStyleBackColor = true;
        Controls.Add(control);
    }

    Tray(bool compact, bool preview, bool test, bool autoStart)
    {
        SuspendLayout();
        demo = preview;
        smoke = test;
        Text = DesktopApp.Title + (demo ? "  ·  交互预览" : "");
        AutoScaleDimensions = new SizeF(96, 96);
        Font = new Font("Microsoft YaHei UI", 10);
        AutoScaleMode = AutoScaleMode.Dpi;
        BackColor = Color.White;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        StartPosition = FormStartPosition.CenterScreen;
        MaximizeBox = false;
        ClientSize = new Size(416, compact ? 118 : 236);
        Controls.Add(progress);
        device.AccessibleName = "运行设备";
        models.AccessibleName = "选择模型";
        models.DropDownWidth = 365;
        status.AutoEllipsis = true;
        if (smoke) { Opacity = 0; ShowInTaskbar = false; }
        status.Font = new Font(Font.FontFamily, 12, FontStyle.Bold);
        Add(status, 20, 14, 250);
        Add(toggle, 286, 14, 110);
        device.Items.AddRange(new[] { "CPU", "DirectML", "NVIDIA CUDA" });
        device.SelectedIndex = Array.IndexOf(devices, Environment.GetEnvironmentVariable("PHOTOMAP_AI_DEVICE") ?? "cpu");
        if (device.SelectedIndex < 0) throw new InvalidOperationException();
        Add(device, 20, 70, compact ? 146 : 250);
        Add(setup, compact ? 174 : 286, 66, 110);
        Add(models, 20, 126, 250);
        Add(manage, 286, 122, 110);
        var config = new Button { Text = "打开配置目录" };
        var exit = new Button { Text = "退出" };
        Add(config, 20, 182, 148);
        Add(exit, 286, 182, 110);
        if (compact) {
            var more = new Button { Text = "更多 ▾" };
            Add(more, 292, 66, 104);
            more.Click += (s, e) => {
                bool expand = ClientSize.Height < exit.Bottom;
                ClientSize = new Size(ClientSize.Width, expand ? exit.Bottom + exit.Top - manage.Bottom : more.Bottom + more.Top - toggle.Bottom);
                more.Text = expand ? "收起 ▴" : "更多 ▾";
            };
        }
        if (demo) {
            specs.Add(new Manifest { task = "ocr", modelName = "PP-OCRv6_medium", status = "missing",
                files = new[] { new Asset { url = "", size = 139324814 } } });
            specs.Add(new Manifest { task = "facial-recognition", modelName = "buffalo_l", status = "missing",
                files = new[] { new Asset { size = 191307687 } } });
        }
        else {
            string folder = Path.Combine(DesktopApp.Base, @"runtime\mpm_ai\adapters\manifests");
            if (Directory.Exists(folder) && Directory.Exists(Path.Combine(DesktopApp.Base, @"runtime\mpm_ai\model_store"))) {
                foreach (string file in Directory.GetFiles(folder, "*.json"))
                    specs.Add(new JavaScriptSerializer().Deserialize<Manifest>(File.ReadAllText(file)));
            }
        }
        foreach (var spec in specs) models.Items.Add(spec);
        if (specs.Count == 0) models.Items.Add("未安装模型插件");
        models.SelectedIndex = Math.Max(0, specs.FindIndex(m => m.Downloadable));
        models.SelectedIndexChanged += (s, e) => ShowModelState();
        device.SelectedIndexChanged += (s, e) => UpdateState();
        toggle.Click += async (s, e) => await Toggle();
        setup.Click += async (s, e) => await InstallComponent();
        var actions = new ContextMenuStrip();
        var summary = actions.Items.Add("");
        summary.Enabled = false;
        var download = actions.Items.Add("下载 / 继续", null, async (s, e) => await InstallModel(true));
        actions.Items.Add("从文件夹导入…", null, async (s, e) => await InstallModel(false));
        manage.Click += async (s, e) => {
            if (transferring != null) { await Pause(); return; }
            manage.Enabled = false;
            await RefreshModels();
            if (IsDisposed || busy) return;
            manage.Enabled = true;
            var model = specs[models.SelectedIndex];
            summary.Text = model.Summary;
            download.Available = model.Downloadable;
            download.Enabled = model.status != "ready" && model.status != "downloading";
            actions.Show(manage, 0, manage.Height);
        };
        config.Click += (s, e) => {
            if (demo) { DesktopApp.Alert("预览不会打开本机目录。"); return; }
            try {
                Directory.CreateDirectory(DesktopApp.Home);
                Process.Start(new ProcessStartInfo(DesktopApp.Home) { UseShellExecute = true, Verb = "open" });
            } catch { DesktopApp.Alert("无法打开配置目录。"); }
        };
        exit.Click += (s, e) => Quit();
        var menu = new ContextMenuStrip();
        menu.Items.Add("打开", null, (s, e) => Restore());
        menu.Items.Add("退出", null, (s, e) => Quit());
        tray.ContextMenuStrip = menu;
        tray.DoubleClick += (s, e) => Restore();
        tray.Visible = !smoke && !demo;
        FormClosing += (s, e) => {
            if (!demo && !quitting && e.CloseReason == CloseReason.UserClosing) { e.Cancel = true; Hide(); }
        };
        FormClosed += (s, e) => { hint.Dispose(); tray.Dispose(); actions.Dispose(); timer.Dispose(); Stop(); };
        timer.Tick += (s, e) => {
            if (!busy && running && server != null && server.HasExited) {
                Stop();
                UpdateState("服务意外停止");
            }
        };
        timer.Start();
        Shown += async (s, e) => {
            await RefreshModels();
            if (IsDisposed) return;
            if ((autoStart || smoke) && !running) await Toggle();
            if (smoke) {
                Environment.ExitCode = running ? 0 : 5;
                if (running) await Toggle();
                Quit();
            }
        };
        UpdateState();
        ResumeLayout();
    }

    void Restore() { Show(); WindowState = FormWindowState.Normal; Activate(); }
    void Quit()
    {
        if (busy) { Restore(); return; }
        if (!smoke && running && !DesktopApp.Ask("停止本机服务并退出？正在执行的任务会中断。")) return;
        quitting = true;
        Close();
    }

    void UpdateState(string message = null)
    {
        bool installed = demo || Device == "cpu" || File.Exists(Path.Combine(Component, "sources.json"));
        status.Text = message ?? (running ? "运行中" : "已停止");
        status.ForeColor = running ? Color.SeaGreen : Color.FromArgb(59, 67, 79);
        tray.Text = DesktopApp.Title + " · " + status.Text;
        toggle.Text = running ? "停止" : "启动";
        toggle.Enabled = !busy && installed;
        device.Enabled = !running && !busy;
        manage.Enabled = models.Enabled = !busy && specs.Count > 0;
        hint.SetToolTip(status, running ? "在 MyPhotoMap 的齿轮菜单中打开识别设置。" : message);
        ShowModelState();
        setup.Text = installed ? (Device == "cpu" ? "内置组件" : "组件已安装") : "安装组件…";
        setup.Enabled = !running && !busy && !installed;
    }

    void ShowModelState()
    {
        if (specs.Count == 0) return;
        var model = specs[models.SelectedIndex];
        manage.Text = transferring != null ? "暂停" :
            model.status == "ready" ? "已就绪 ▾" :
            model.status == "downloading" ? "下载中 ▾" :
            model.status == "paused" ? "继续 ▾" :
            model.Downloadable ? "下载 / 导入 ▾" : "自备导入 ▾";
        hint.SetToolTip(models, model.Summary);
    }

    async Task RefreshModels()
    {
        if (demo || specs.Count == 0) return;
        // A local read via the store avoids exposing a bearer token in this UI.
        var info = Command("mpm_ai.model_store", "--root", Path.Combine(DesktopApp.Home, "models"), "list");
        info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        info.RedirectStandardOutput = true;
        try {
            var states = await Task.Run(() => {
                using (var p = Process.Start(info)) {
                    string output = p.StandardOutput.ReadToEnd();
                    p.WaitForExit();
                    if (p.ExitCode != 0) throw new InvalidOperationException();
                    return new JavaScriptSerializer().Deserialize<Catalog>(output).models;
                }
            });
            if (IsDisposed) return;
            foreach (var model in specs)
                model.UpdateFrom(states.FirstOrDefault(x => x.task == model.task && x.modelName == model.modelName));
        } catch {
            foreach (var model in specs) model.UpdateFrom(null);
        }
        if (!IsDisposed) ShowModelState();
    }

    ProcessStartInfo Command(params string[] args)
    {
        var info = DesktopApp.Python(DesktopApp.Base, args);
        info.EnvironmentVariables["PHOTOMAP_AI_DEVICE"] = Device;
        return info;
    }

    static bool Ping(string url)
    {
        var request = (HttpWebRequest)WebRequest.Create(url.TrimEnd('/') + "/ping");
        request.Proxy = null;
        request.AllowAutoRedirect = false;
        request.Timeout = request.ReadWriteTimeout = 500;
        try {
            using (var response = (HttpWebResponse)request.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
                return response.StatusCode == HttpStatusCode.OK && response.ContentLength == 4 && reader.ReadToEnd() == "pong";
        } catch (WebException) { return false; }
    }

    async Task Toggle()
    {
        if (busy || !toggle.Enabled) return;
        if (demo) { running = !running; UpdateState(); return; }
        if (running && !smoke && !DesktopApp.Ask("停止本机服务？正在执行的任务会中断。")) return;
        busy = true;
        UpdateState(running ? "正在停止…" : "正在启动…");
        string message = null;
        try {
            if (running) await Task.Run(() => Stop());
            else {
                var url = Environment.GetEnvironmentVariable("PHOTOMAP_AI_URL") ?? "http://127.0.0.1:5321";
                if (!Regex.IsMatch(url, @"\Ahttp://127\.0\.0\.1:[0-9]{1,5}/?\z") || new Uri(url).Port < 1)
                    throw new InvalidOperationException();
                // Never count an existing listener's pong as a successful launch.
                var port = new TcpListener(IPAddress.Loopback, new Uri(url).Port);
                try { port.Start(); }
                finally { port.Stop(); }
                var info = Command("host", "serve");
                info.RedirectStandardInput = true;
                server = Process.Start(info);
                for (int n = 0; n < 100 && !server.HasExited; n++) {
                    await Task.Delay(200);
                    if (!server.HasExited && await Task.Run(() => Ping(url))) {
                        await Task.Delay(350);
                        if (!server.HasExited) running = true;
                        break;
                    }
                }
                if (!running) throw new InvalidOperationException();
            }
        } catch (SocketException) {
            Stop();
            message = "端口被占用，请退出其他实例";
        } catch {
            Stop();
            message = Device == "cpu" ? "启动失败，请检查配置或重装" : "请检查驱动或改用 CPU";
        }
        busy = false;
        UpdateState(message);
    }

    void Stop()
    {
        if (server != null) {
            try {
                server.StandardInput.Close();
                if (!server.WaitForExit(8000)) { server.Kill(); server.WaitForExit(); }
            } catch (InvalidOperationException) { }
            finally { server.Dispose(); server = null; }
        }
        running = false;
    }

    internal static string ImportFailure(string line, string fallback)
    {
        // The model CLI ends an operation error with {"detail":"code"}. Never echo its output.
        var detail = Regex.Match(line ?? "", @"\A\s*\{\s*""detail""\s*:\s*""([a-z_]+)""\s*\}\s*\z");
        switch (detail.Groups[1].Value) {
            case "unsafe_path":
                return "文件或文件夹未通过安全检查。请先把模型文件复制到普通本地文件夹再导入，若仍失败，请检查模型缓存中的链接或未知文件。";
            case "source_missing":
                return "所选文件夹缺少模型文件。请核对文件名和子目录，选择包含整套文件的文件夹。";
            case "model_missing":
                return "校验时找不到模型文件。请检查模型缓存是否可用，再重新导入完整文件。";
            case "size_mismatch":
                return "模型文件大小不符。请核对模型版本，确认文件完整后再导入。";
            case "checksum_mismatch":
                return "模型文件校验失败。请从发布方重新获取与所选版本匹配的文件后再导入。";
            case "disk_full":
                return "模型缓存所在磁盘空间不足。请腾出空间后重试。";
            case "busy":
                return "该模型正在处理中。请等当前操作完成后再导入。";
            case "io_error":
                return "无法读取或写入模型文件。请检查源文件夹是否可读、模型缓存是否可写。";
            case "license_required":
                return "导入此模型需要确认授权。请先核对发布方条款，确认有权使用后再导入。";
            case "invalid_manifest":
            case "unknown_model":
                return "无法核对模型清单。请检查服务安装包是否完整，版本是否匹配。";
            case "cancelled":
                return "导入已中断。需要时请重新选择文件夹导入。";
            default:
                return fallback;
        }
    }

    async Task RunOperation(string text, string failure, List<string> args, Manifest model = null, bool importing = false)
    {
        busy = true;
        transferring = model;
        cancelling = false;
        progress.Style = ProgressBarStyle.Marquee;
        progress.Visible = true;
        UpdateState(text);
        int code;
        try {
            var info = Command(args.ToArray());
            info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
            info.RedirectStandardOutput = true;
            var parser = new JavaScriptSerializer();
            code = await Task.Run(() => {
                using (var p = Process.Start(info)) {
                    string line;
                    string result = null;
                    int last = -1;
                    while ((line = p.StandardOutput.ReadLine()) != null) {
                        if (!line.StartsWith("{\"downloadedBytes\"")) {
                            if (importing) result = line;
                            continue;
                        }
                        var item = parser.Deserialize<Progress>(line);
                        if (item.bytes <= 0) continue;
                        int percent = Math.Min(100, (int)(100.0 * item.downloadedBytes / item.bytes));
                        if (percent == last) continue;
                        last = percent;
                        Invoke(new Action(() => {
                            progress.Style = ProgressBarStyle.Continuous;
                            progress.Value = percent;
                            status.Text = text + " " + percent + "%";
                            manage.Enabled = model != null && !cancelling && percent < 100;
                        }));
                    }
                    p.WaitForExit();
                    if (importing && p.ExitCode == 1) failure = ImportFailure(result, failure);
                    return p.ExitCode;
                }
            });
        } catch { code = 2; }
        progress.Visible = false;
        transferring = null;
        if (model != null) await RefreshModels();
        busy = false;
        UpdateState();
        DesktopApp.Alert(code == 0 ? "已完成。" : code == 28 ? "可用空间不足。" :
            cancelling ? "已中断。可重新选择同一模型继续。" : failure);
    }

    async Task InstallComponent()
    {
        string terms = Device == "cuda" ?
            "NVIDIA CUDA 13 与 cuDNN 9\r\nhttps://docs.nvidia.com/cuda/eula/\r\nhttps://docs.nvidia.com/cudnn/reference/eula/" :
            "Microsoft DirectML\r\nhttps://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4/License";
        if (!DesktopApp.Ask(terms + "\r\n\r\n请先核对发布方条款。已获授权并同意在本机安装这些组件？")) return;
        var choice = MessageBox.Show("从 PyPI 下载并校验？选择“否”可导入本地 wheel 文件夹。",
            DesktopApp.Title, MessageBoxButtons.YesNoCancel, MessageBoxIcon.Question);
        if (choice == DialogResult.Cancel) return;
        var args = new List<string> { "host", "component", "--accept-license" };
        if (choice == DialogResult.No) {
            using (var picker = new FolderBrowserDialog()) {
                if (picker.ShowDialog(this) != DialogResult.OK) return;
                args.Add("--source");
                args.Add(picker.SelectedPath);
            }
        }
        await RunOperation("正在安装组件…", "安装失败。请检查网络或文件版本后重试。", args);
    }

    List<string> ModelArgs(string action, Manifest model)
    {
        return new List<string> { "mpm_ai.model_store", "--root", Path.Combine(DesktopApp.Home, "models"),
            action, model.task, model.modelName };
    }

    async Task Pause()
    {
        var model = transferring;
        cancelling = true;
        manage.Enabled = false;
        var info = Command(ModelArgs("cancel", model).ToArray());
        info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        try {
            await Task.Run(() => {
                using (var p = Process.Start(info)) { p.WaitForExit(); if (p.ExitCode != 0) throw new IOException(); }
            });
        } catch {
            if (transferring == model) {
                cancelling = false;
                manage.Enabled = true;
                DesktopApp.Alert("暂时无法暂停，请重试。");
            }
        }
    }

    async Task InstallModel(bool download)
    {
        if (demo) { DesktopApp.Alert("预览不会下载或读取文件。"); return; }
        var model = specs[models.SelectedIndex];
        var args = ModelArgs(download ? "download" : "import", model);
        if (!download) {
            using (var picker = new FolderBrowserDialog()) {
                if (picker.ShowDialog(this) != DialogResult.OK) return;
                args.Add(picker.SelectedPath);
            }
        }
        if (!DesktopApp.Ask(model.Confirmation(download))) return;
        if (model.requiresAcceptance) args.Add("--accept-license");
        await RunOperation(download ? "正在下载…" : "正在导入…",
            download ? "请检查网络和可用空间，重新选择下载可继续。" : "请检查文件夹的版本、完整性与可用空间。",
            args, model, importing: !download);
    }

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        bool demo = Array.IndexOf(args, "--preview") >= 0;
        bool test = Array.IndexOf(args, "--smoke") >= 0;
        try {
            using (var guard = demo ? null : File.Open(Path.Combine(DesktopApp.Root, ".installation"),
                FileMode.Open, FileAccess.Read, FileShare.None))
                Application.Run(new Tray(Array.IndexOf(args, "--compact") >= 0, demo, test,
                    Array.IndexOf(args, "--start") >= 0));
            return Environment.ExitCode;
        } catch {
            if (!test) DesktopApp.Alert("请检查托盘中是否已有实例，或重新运行安装程序。");
            return 2;
        }
    }
}
