using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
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
    readonly Button import = new Button { Text = "导入模型…" };
    readonly Button setup = new Button { Text = "安装组件…" };
    readonly string[] devices = { "cpu", "directml", "cuda" };
    readonly List<Manifest> specs = new List<Manifest>();
    readonly Timer timer = new Timer { Interval = 1200 };
    readonly bool demo;
    readonly bool smoke;
    bool running, busy, quitting;
    Process server;
    string Device { get { return devices[device.SelectedIndex]; } }
    string Component { get { return Path.Combine(DesktopApp.Root, "components", Device); } }

    public class Manifest {
        public string task { get; set; }
        public string modelName { get; set; }
        public string source { get; set; }
        public string license { get; set; }
        public bool requiresAcceptance { get; set; }
        public override string ToString() { return modelName; }
    }

    void Add(Control control, int x, int y, int width, int height = 36)
    {
        control.SetBounds(x, y, width, height);
        if (control is Button) ((Button)control).UseVisualStyleBackColor = true;
        Controls.Add(control);
    }

    Tray(bool compact, bool preview, bool test, bool autoStart)
    {
        demo = preview;
        smoke = test;
        Text = DesktopApp.Title + (demo ? "  ·  交互预览" : "");
        Font = new Font("Microsoft YaHei UI", 10);
        AutoScaleMode = AutoScaleMode.Dpi;
        BackColor = Color.White;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        StartPosition = FormStartPosition.CenterScreen;
        MaximizeBox = false;
        ClientSize = new Size(416, compact ? 118 : 236);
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
        Add(import, 286, 122, 110);
        var config = new Button { Text = "打开配置目录" };
        var exit = new Button { Text = "退出" };
        Add(config, 20, 182, 148);
        Add(exit, 286, 182, 110);
        if (compact) {
            var more = new Button { Text = "更多 ▾" };
            Add(more, 292, 66, 104);
            more.Click += (s, e) => {
                bool expand = ClientSize.Height < exit.Bottom;
                ClientSize = new Size(ClientSize.Width, expand ? exit.Bottom + exit.Top - import.Bottom : more.Bottom + more.Top - toggle.Bottom);
                more.Text = expand ? "收起 ▴" : "更多 ▾";
            };
        }
        if (demo) specs.Add(new Manifest { modelName = "PP-OCRv6 medium" });
        else {
            string folder = Path.Combine(DesktopApp.Base, @"runtime\mpm_ai\adapters\manifests");
            if (Directory.Exists(folder) && Directory.Exists(Path.Combine(DesktopApp.Base, @"runtime\mpm_ai\model_store"))) {
                foreach (string file in Directory.GetFiles(folder, "*.json"))
                    specs.Add(new JavaScriptSerializer().Deserialize<Manifest>(File.ReadAllText(file)));
            }
        }
        foreach (var spec in specs) models.Items.Add(spec);
        if (specs.Count == 0) models.Items.Add("未安装模型插件");
        models.SelectedIndex = 0;
        device.SelectedIndexChanged += (s, e) => UpdateState();
        toggle.Click += async (s, e) => await Toggle();
        setup.Click += async (s, e) => await InstallComponent();
        import.Click += async (s, e) => await ImportModel();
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
        FormClosed += (s, e) => { tray.Dispose(); timer.Dispose(); Stop(); };
        timer.Tick += (s, e) => {
            if (!busy && running && server != null && server.HasExited) {
                Stop();
                UpdateState("服务意外停止");
            }
        };
        timer.Start();
        Shown += async (s, e) => {
            if (autoStart || smoke) await Toggle();
            if (smoke) {
                Environment.ExitCode = running ? 0 : 5;
                if (running) await Toggle();
                Quit();
            }
        };
        UpdateState();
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
        import.Enabled = models.Enabled = !running && !busy && specs.Count > 0;
        setup.Text = installed ? "已安装" : "安装组件…";
        setup.Enabled = !running && !busy && !installed;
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
        } catch {
            Stop();
            message = "启动失败，请检查端口或驱动";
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

    async Task RunOperation(string text, string failure, List<string> args)
    {
        busy = true;
        UpdateState(text);
        int code;
        try {
            var info = Command(args.ToArray());
            info.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
            code = await Task.Run(() => {
                using (var p = Process.Start(info)) { p.WaitForExit(); return p.ExitCode; }
            });
        } catch { code = 2; }
        busy = false;
        UpdateState();
        DesktopApp.Alert(code == 0 ? "已完成。" : code == 28 ? "可用空间不足。" : failure);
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

    async Task ImportModel()
    {
        if (demo) { DesktopApp.Alert("预览不会读取或导入文件。"); return; }
        var model = specs[models.SelectedIndex];
        var args = new List<string> { "mpm_ai.model_store", "--root", Path.Combine(DesktopApp.Home, "models"),
            "import", model.task, model.modelName };
        using (var picker = new FolderBrowserDialog()) {
            if (picker.ShowDialog(this) != DialogResult.OK) return;
            args.Add(picker.SelectedPath);
        }
        string prompt = model.requiresAcceptance ? "已获授权并同意上述条款，导入此模型？" : "导入此模型？";
        if (!DesktopApp.Ask(model.modelName + "\r\n" + model.source + "\r\n" + model.license + "\r\n\r\n" + prompt)) return;
        if (model.requiresAcceptance) args.Add("--accept-license");
        await RunOperation("正在校验模型…", "请检查所选文件夹的版本、完整性与可用空间。", args);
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
