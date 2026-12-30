using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;

internal sealed class Setup : Form
{
    bool busy;
    readonly Label note = new Label { AutoSize = false, Dock = DockStyle.Top, Height = 88 };

    static int Run(string action)
    {
        var start = DesktopApp.Python(Path.Combine(DesktopApp.Base, "files"), "maintenance", action, DesktopApp.Root);
        start.EnvironmentVariables.Remove("PHOTOMAP_AI_TOKEN");
        using (var process = Process.Start(start)) {
            process.WaitForExit();
            return process.ExitCode;
        }
    }

    // Runs on the STA thread once the files are in place. An older version cannot turn
    // automatic start off again, so a rollback always clears it.
    static int Link(string action)
    {
        try {
            if (action == "install") Shortcut.Create(Shortcut.StartMenu);
            else Shortcut.Delete(Shortcut.Startup);
            if (action != "uninstall") Registration.Write();
            else {
                Shortcut.Delete(Shortcut.StartMenu);
                Registration.Delete();
            }
            return 0;
        } catch { return 5; }
    }

    public static bool Unregister() { return Link("uninstall") == 0; }

    async Task Uninstall(Control row)
    {
        row.Enabled = false;
        busy = true;
        var found = await Task.Run(() => global::Uninstall.Survey());
        busy = false;
        using (var window = new Uninstall(found)) {
            window.ShowDialog(this);
            row.Enabled = true;
            if (window.Result == null) return;
            DesktopApp.Alert(window.Result);
        }
        Close();
    }

    Setup()
    {
        SuspendLayout();
        Text = DesktopApp.Title;
        AutoScaleDimensions = new SizeF(96, 96);
        Font = new Font("Microsoft YaHei UI", 10);
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleMode = AutoScaleMode.Dpi;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(472, 188);
        Padding = new Padding(20);
        var row = new FlowLayoutPanel { Dock = DockStyle.Bottom, Height = 48 };
        bool installed = Directory.Exists(Path.Combine(DesktopApp.Root, "current"));
        note.Text = (installed ? "升级和回退前，请先从托盘退出。设置与模型会保留。" : "仅为当前用户安装。")
            + "\r\n\r\n" + DesktopApp.Root;
        Controls.Add(note);
        Controls.Add(row);
        foreach (string action in new[] { "install", "rollback", "uninstall" }) {
            var button = new Button { Width = 132, Height = 39, UseVisualStyleBackColor = true };
            button.Text = action == "install" ? (installed ? "升级 / 重装" : "安装") :
                action == "rollback" ? "回退上一版" : "卸载";
            button.Enabled = action == "install" || (action == "rollback" ?
                Directory.Exists(Path.Combine(DesktopApp.Root, "previous")) :
                File.Exists(Path.Combine(DesktopApp.Root, ".installation")));
            button.Click += async (s, e) => {
                if (action == "uninstall") { await Uninstall(row); return; }
                if (action == "rollback" && !DesktopApp.Ask("确定要" + button.Text + "？设置与模型会保留。")) return;
                row.Enabled = false;
                busy = true;
                note.Text = "正在校验并处理文件…";
                int code;
                try { code = await Task.Run(() => Run(action)); }
                catch { code = 2; }
                if (code == 0) {
                    if (Link(action) != 0) DesktopApp.Alert("快捷方式或「设置 → 应用」里的入口未能更新。");
                    note.Text = "正在打开…";
                    // Keep this window until the next step is on screen.
                    using (var next = Process.Start(DesktopApp.Program, action == "install" ? "--setup" : ""))
                        await Task.Run(() => { try { next.WaitForInputIdle(15000); } catch (InvalidOperationException) { } });
                    busy = false;
                    Close();
                    return;
                }
                busy = false;
                note.Text = code == 28 ? "空间不足。请腾出空间后重试。" :
                    code == 3 ? "自检失败。请检查 x64 Visual C++ 运行库及安装文件。" :
                    code == 4 ? "目录中有未知文件或校验失败。请保留原目录，核对后重试。" :
                    "无法完成操作。请完整解压安装包，从托盘退出后重试。";
                row.Enabled = true;
            };
            row.Controls.Add(button);
        }
        FormClosing += (s, e) => e.Cancel = busy;
        ResumeLayout();
    }

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        // The installed copy only uninstalls. It has no files to install.
        if (global::Uninstall.Installed || args.Length == 1 && args[0] == "--uninstall") return global::Uninstall.Start();
        if (args.Length == 0) Application.Run(new Setup());
        else if (args.Length == 1 &&
            (args[0] == "install" || args[0] == "rollback" || args[0] == "uninstall")) {
            int code = Run(args[0]);
            return code == 0 ? Link(args[0]) : code;
        }
        else return 1;
        return 0;
    }
}
