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

    static Tray.Manifest Entry(string name, long bytes, long done = 0, string status = "missing", bool downloadable = true)
    {
        return new Tray.Manifest { modelName = name, bytes = bytes, downloadedBytes = done, status = status,
            downloadable = downloadable };
    }

    static void CheckModelPlan()
    {
        const long MB = 1000000, reserve = 32 * 1024 * 1024;
        var face = Entry("buffalo_l", 191 * MB);
        var search = Entry("embeddinggemma-2-70-fp16", 910 * MB, 10 * MB, "paused");
        var text = Entry("PP-OCRv6_medium", 139 * MB, 139 * MB, "ready");
        var states = new[] { Entry("PP-OCRv6_small", 31 * MB), text, search, face };
        var plan = new ModelPlan(states);
        Check(plan.Models.SequenceEqual(new[] { face, search, text }), "offered models");
        Check(plan.Missing && plan.Interrupted, "offer again");
        Check(plan.Pending.SequenceEqual(new[] { face, search }), "ready models need no download");
        Check(plan.Bytes == 1101 * MB && plan.Done == 10 * MB, "total");
        Check(plan.Shortage(1091 * MB + reserve) == 0 && plan.Shortage(1091 * MB + reserve - 5) == 5, "space");
        plan.Selected.Remove(face);
        Check(plan.Bytes == 910 * MB && plan.Missing, "unselected");
        search.status = "ready";
        search.downloadedBytes = search.bytes;
        Check(plan.Pending.Count == 0 && plan.Done == plan.Bytes && plan.Shortage(0) == 0, "finished");
        face.status = "ready";
        Check(!new ModelPlan(states).Missing, "all ready");
        Check(new ModelPlan(new[] { Entry("buffalo_l", MB, 0, "missing", false) }).Models.Count == 0, "import only");
    }

    static void Main()
    {
        CheckModelPlan();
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
