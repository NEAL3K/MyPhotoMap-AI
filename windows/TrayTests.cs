// Compile with Windows.cs, Tray.cs and Models.cs, /main:TrayTests /codepage:65001 /r:System.Web.Extensions.dll.
// Uses only in-memory manifests and CLI responses. Never starts a transfer or accepts terms.
using System;
using System.Linq;
using System.Web.Script.Serialization;

internal static class TrayTests
{
    const string Det = "https://huggingface.co/example/det";
    const string Rec = "https://huggingface.co/example/rec";
    const string Direction = "https://huggingface.co/example/cls";
    const string Pin = "/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/weights.onnx";

    static void Check(bool value, string name)
    {
        if (!value) throw new Exception(name);
    }

    static Tray.Manifest State(string sources)
    {
        string field = sources == null ? "" : ",\"sources\":" + sources;
        return new JavaScriptSerializer().Deserialize<Tray.Catalog>(
            "{\"models\":[{\"status\":\"paused\",\"downloadable\":true,\"license\":\"ignored\",\"source\":\"ignored\"" + field + "}]}").models[0];
    }

    static void CheckImportFailures()
    {
        const string fallback = "fallback";
        foreach (var expected in new[] {
            new[] { "unsafe_path", "复制到普通本地文件夹" },
            new[] { "source_missing", "文件名和子目录" },
            new[] { "model_missing", "找不到模型文件" },
            new[] { "size_mismatch", "大小不符" },
            new[] { "checksum_mismatch", "校验失败" },
            new[] { "disk_full", "腾出空间" },
            new[] { "busy", "当前操作完成" },
            new[] { "io_error", "可写" },
            new[] { "license_required", "授权" },
            new[] { "invalid_manifest", "模型清单" },
            new[] { "unknown_model", "模型清单" },
            new[] { "cancelled", "中断" }
        }) {
            string line = new JavaScriptSerializer().Serialize(new { detail = expected[0] });
            Check(Tray.ImportFailure(line, fallback).Contains(expected[1]), expected[0]);
        }
        foreach (var line in new[] { null, "not JSON", "{\"detail\":\"unrecognized\"}",
            "{\"detail\":\"unsafe_path: private\"}", "{\"detail\":\"C:\\\\private\"}",
            "{\"detail\":{\"message\":\"private\"}}", "{\"downloadedBytes\":1,\"bytes\":2}" })
            Check(Tray.ImportFailure(line, fallback) == fallback, "untrusted CLI output");
    }

    const long MB = 1000000;

    static Tray.Manifest Entry(string task, string name, long size, long done = 0, string status = "missing")
    {
        return new Tray.Manifest { task = task, modelName = name, bytes = size * MB, downloadedBytes = done * MB,
            status = status, downloadable = true };
    }

    static Tray.Manifest[] States()
    {
        return new[] { Entry("ocr", "PP-OCRv5_server", 173), Entry("ocr", "PP-OCRv6_medium", 139),
            Entry("ocr", "PP-OCRv6_small", 31), Entry("facial-recognition", "buffalo_l", 191),
            Entry("clip", "chinese-clip-b16-rgb", 754), Entry("clip", "embeddinggemma-2-70-fp16", 910),
            Entry("clip", "embeddinggemma-2-70-q8", 541), Entry("clip", "siglip2-b16-224", 1139),
            Entry("clip", "siglip2-b16-224-fp16", 785) };
    }

    static void Ready(Tray.Manifest[] states, string name)
    {
        var model = states.Single(m => m.modelName == name);
        model.status = "ready";
        model.downloadedBytes = model.bytes;
    }

    static string Names(ModelPlan plan) { return String.Join(" ", plan.Rows.Select(m => m.modelName)); }

    static void CheckModelPlan()
    {
        const long reserve = 32 * 1024 * 1024;
        const string high = "buffalo_l embeddinggemma-2-70-fp16 PP-OCRv6_medium";
        const string light = "buffalo_l siglip2-b16-224-fp16 PP-OCRv6_small";
        Func<Tray.Manifest> card = () => {
            var item = Entry("cuda", "cuda", 1287);
            item.unpackedBytes = 1914 * MB;
            return item;
        };

        // Which set to start with.
        var plan = new ModelPlan(States(), card());
        Check(plan.Recommended == ModelSet.High && plan.Set == ModelSet.High && Names(plan) == high + " cuda", "NVIDIA");
        Check(plan.Bytes == 2527 * MB && !plan.Interrupted, "total with CUDA");
        plan = new ModelPlan(States(), null);
        Check(plan.Recommended == ModelSet.Light && plan.Set == ModelSet.Light && Names(plan) == light, "no NVIDIA");
        Check(plan.Bytes == 1007 * MB, "light total");
        plan.Choose(ModelSet.High);
        Check(Names(plan) == high, "no CUDA without a card");
        var old = card();
        old.downloadable = false;
        plan = new ModelPlan(States(), old);
        Check(plan.Set == ModelSet.Light, "old driver");
        plan.Choose(ModelSet.High);
        Check(Names(plan) == high + " cuda" && plan.Bytes == 1240 * MB, "an old driver is shown, not downloaded");

        // What the computer already has comes first.
        var states = States();
        Ready(states, "PP-OCRv6_small");
        Check(new ModelPlan(states, card()).Set == ModelSet.Light, "installed light model");
        Ready(states, "embeddinggemma-2-70-fp16");
        plan = new ModelPlan(states, card());
        Check(plan.Set == ModelSet.Custom && Names(plan) == "buffalo_l embeddinggemma-2-70-fp16 PP-OCRv6_small cuda", "mixed");
        Check(plan.Bytes == 1478 * MB, "installed models are not counted");
        states = States();
        states.Single(m => m.modelName == "siglip2-b16-224-fp16").downloadedBytes = 5 * MB;
        plan = new ModelPlan(states, card());
        Check(plan.Set == ModelSet.Light && plan.Interrupted && plan.Done == 5 * MB, "resume");
        Ready(states, "PP-OCRv6_medium");
        Ready(states, "embeddinggemma-2-70-fp16");
        plan = new ModelPlan(states, null);
        Check(plan.Set == ModelSet.High && !plan.Interrupted, "an abandoned download does not return");

        // Changing one model is custom. The sets restore everything.
        plan = new ModelPlan(States(), card());
        Check(plan.Offered("clip").Count == 4 && plan.Offered("ocr").Count == 3, "import only model is not offered");
        plan.Select("facial-recognition", false);
        plan.Pick(plan.Offered("clip").Single(m => m.modelName == "chinese-clip-b16-rgb"));
        Check(plan.Set == ModelSet.Custom && plan.Bytes == 2180 * MB, "custom");
        plan.Choose(ModelSet.Custom);
        Check(plan.Bytes == 2180 * MB, "custom keeps the choice");
        plan.Choose(ModelSet.High);
        Check(Names(plan) == high + " cuda" && plan.Bytes == 2527 * MB, "restored");

        // Space, on one drive and on two.
        long files = 1240 * MB + reserve, component = (1287 + 1914) * MB;
        Check(plan.Shortage(files + component, 0, true) == 0 && plan.Shortage(files + component - 5, 0, true) == 5, "space");
        Check(plan.Shortage(files - 3, component + reserve - 4, false) == 7, "two drives");

        // The total of a running download does not shrink.
        plan.Begin();
        states = plan.Rows.ToArray();
        foreach (var model in states) Ready(states, model.modelName);
        Check(plan.Bytes == 2527 * MB && plan.Done == plan.Bytes, "running total");
        plan.End();
        Check(plan.Pending.Count == 0 && plan.Bytes == 0 && plan.Shortage(0, 0, true) == 0, "finished");
    }

    static void CheckLocation()
    {
        // A folder that already has models decides what to start with. Otherwise the choice stays.
        var plan = new ModelPlan(States(), null);
        plan.Pick(plan.Offered("clip").Single(m => m.modelName == "chinese-clip-b16-rgb"));
        plan.Refresh(States());
        Check(plan.Set == ModelSet.Custom, "empty folder keeps the choice");
        var states = States();
        Ready(states, "embeddinggemma-2-70-fp16");
        Ready(states, "PP-OCRv6_medium");
        plan.Refresh(states);
        Check(plan.Set == ModelSet.High && plan.Bytes == 191 * MB, "existing models are used");
        plan.Pick(plan.Offered("ocr").Single(m => m.modelName == "PP-OCRv6_small"));
        plan.Refresh(states);
        Check(plan.Set == ModelSet.Custom, "moved models keep the choice");

        using (var font = new System.Drawing.Font("Microsoft YaHei UI", 9)) {
            const string path = @"D:\one\two\three\four\five\six\seven\eight\MyPhotoMap-AI\models";
            string text = DesktopApp.Shorten(path, font, 200);
            Check(text.StartsWith(@"D:\") && text.EndsWith(@"\models") && text.Contains("…"), "shortened path");
            Check(DesktopApp.Shorten(path, font, 2000) == path, "short path");
        }
    }

    static void Main()
    {
        CheckModelPlan();
        CheckLocation();
        CheckImportFailures();
        var model = new Tray.Manifest {
            task = "ocr", modelName = "sample", source = Rec, license = "sample terms", requiresAcceptance = true,
            files = new[] { new Tray.Asset { url = Det + Pin, size = 10 }, new Tray.Asset { url = Rec + Pin, size = 20 },
                new Tray.Asset { url = Direction + Pin, size = 30 } }
        };
        string entries = new JavaScriptSerializer().Serialize(new[] {
            new { role = "detection", source = Det }, new { role = "recognition", source = Rec },
            new { role = "orientation", source = Direction }
        });
        string legacy = model.Confirmation(false);
        Check(legacy.Contains("\r\n" + Rec + "\r\nsample terms\r\n\r\n已获授权并同意上述条款，导入此模型？"), "legacy");
        model.UpdateFrom(State(entries));
        string expected = "检测  " + Det + "\r\n识别  " + Rec + "\r\n方向分类  " + Direction;
        Check(model.Confirmation(false) == legacy.Replace(Rec, expected), "import");
        Check(model.Confirmation(true) == legacy.Replace(Rec, expected).Replace("导入", "下载"), "download");
        Check(model.source == Rec && model.license == "sample terms" && model.requiresAcceptance, "manifest");
        model.UpdateFrom(State(entries.Replace("orientation", "model")));
        Check(model.Confirmation(false).Contains("模型  " + Direction), "model role");
        foreach (string unsupported in new[] { null, "null", "{}", "42", "[]", "[{}]", "[null,1,2]",
            entries.Replace("orientation", "new-role"), entries.Replace("orientation", "recognition"),
            entries.Replace(Direction, Det), entries.Replace(Direction, "https://example.invalid/other"),
            entries.Replace(Direction, Direction + "?private=1"), entries.Replace(Direction, "file:///private") }) {
            model.UpdateFrom(State(entries));
            model.UpdateFrom(State(unsupported));
            Check(model.status == "paused" && model.Confirmation(false) == legacy, "unsupported sources");
        }
        model.UpdateFrom(State(entries));
        model.UpdateFrom(null);
        Check(model.status == null && model.Confirmation(false) == legacy, "failed refresh");
        model.requiresAcceptance = false;
        model.source = Rec + "/tree/" + new string('a', 40);
        Check(model.Confirmation(true).Contains(model.source + "\r\nsample terms\r\n\r\n确定下载此模型？"), "single");
        foreach (string invalid in new[] { null, @"C:\private", "https://private@example.org/repo", Rec + "?private" }) {
            model.source = invalid;
            Check(!model.Confirmation(false).Contains("private") && !model.Confirmation(false).Contains("https:"), "unsafe");
        }
    }
}
