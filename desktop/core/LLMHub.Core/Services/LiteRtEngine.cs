using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;

namespace LLMHub.Services;

/// <summary>
/// Runs .litertlm models in-process through LiteRT-LM's C API (litert-lm.dll), taken from Google's official
/// litert-lm-api wheel on PyPI on first use. GPU first (DirectX 12 on Windows, Vulkan/OpenCL on Linux), CPU fallback.
/// Windows x64 and Linux x64/ARM64; Google ships no Windows ARM64 build.
/// </summary>
public sealed class LiteRtEngine
{
    /// <summary>
    /// The litert-lm-api release this app is built against. The C API changes between releases (0.19.0 moved to C API
    /// 1.0, where every call returns a status; 0.20.0 is C API 1.1, additions only), so an install of any other version
    /// is replaced on the next load.
    /// </summary>
    public const string Version = "0.20.1";
    private const int ApiMajor = 1;
    private const string WheelIndex = "https://pypi.org/pypi/litert-lm-api/" + Version + "/json";

    private readonly HttpClient _http = new() { Timeout = Timeout.InfiniteTimeSpan };
    private readonly SemaphoreSlim _gate = new(1, 1);
    private Api? _api;
    private IntPtr _engine;
    private IntPtr _conversation;
    private string? _speechPath;

    public static bool IsSupported =>
        OperatingSystem.IsLinux() || (OperatingSystem.IsWindows() && RuntimeInformation.ProcessArchitecture == Architecture.X64);

    private static string LibName => OperatingSystem.IsWindows() ? "litert-lm.dll" : "liblitert-lm.so";

    private static string WheelTag => OperatingSystem.IsWindows() ? "win_amd64.whl"
        : RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "manylinux_2_27_aarch64.whl" : "manylinux_2_27_x86_64.whl";

    public InstalledModel? LoadedModel { get; private set; }
    /// <summary>Whether the loaded engine was created with multi-token prediction (speculative decoding).</summary>
    public bool LoadedWithMtp { get; private set; }
    public string? Backend { get; private set; }

    private static string Root => Path.Combine(AppPaths.Engines, "litert-lm");

    public async Task LoadAsync(InstalledModel model, Action<string> status, CancellationToken ct)
    {
        if (!IsSupported)
            throw new PlatformNotSupportedException(Loc.S("LiteRtNoArm"));
        await _gate.WaitAsync(ct);
        try
        {
            if (LoadedModel?.Id == model.Id && _engine != IntPtr.Zero && LoadedWithMtp == model.MtpEnabled)
                return;
            Unload();
            _api ??= Api.Load(await EnsureInstalledAsync(status, ct));
            status(Loc.F("LoadingModel", model.Name));

            var cacheDir = Directory.CreateDirectory(Path.Combine(model.Folder, "cache")).FullName;
            var maxTokens = Math.Min(Math.Max(model.ContextLength, 4096), AppSettings.Current.ContextLength);
            if (model.Format == "litertlm" && model.HasMtpDrafter is null)
            {
                model.HasMtpDrafter = _api.FileHasMtp(model.PrimaryPath);
                Ioc.Models.Save(model);
                Log.Info($"LiteRT-LM {model.Id}: file {(model.HasMtpDrafter == true ? "has" : "has no")} MTP drafter");
            }
            var fileHasMtp = model.MtpEnabled;
            foreach (var backend in Backends())
            {
                // MTP only helps (and is only supported) on the GPU, as in the mobile apps.
                var mtp = fileHasMtp && backend == "gpu";
                if (backend == "gpu" && !await GpuSurvivesAsync(model, cacheDir, maxTokens, mtp, status, ct))
                    continue;
                var engine = await Task.Run(() => _api.CreateEngine(model.PrimaryPath, backend, cacheDir, maxTokens, mtp), ct);
                if (engine == IntPtr.Zero)
                {
                    Log.Error($"LiteRT-LM could not start {model.Id} on {backend}");
                    continue;
                }
                _engine = engine;
                Backend = backend;
                LoadedModel = model;
                LoadedWithMtp = model.MtpEnabled;
                Log.Info($"LiteRT-LM loaded {model.Id} on {backend}{(mtp ? " with MTP" : "")}");
                return;
            }
            // GPU-only files (labelled "LiteRT GPU") have no CPU section, so a failed GPU leaves nothing to fall back to.
            throw new InvalidOperationException(model.Quant.Contains("GPU", StringComparison.Ordinal) ? Loc.S("LiteRtNeedsGpu") : "LiteRT-LM could not load this model");
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>GPU first, then CPU. LLMHUB_LITERT_BACKEND=cpu|gpu pins one (for testing and for machines whose GPU driver crashes).</summary>
    private static string[] Backends() =>
        Environment.GetEnvironmentVariable("LLMHUB_LITERT_BACKEND") is { Length: > 0 } pinned ? [pinned] : ["gpu", "cpu"];

    /// <summary>
    /// On Linux a broken or missing GPU driver makes LiteRT-LM's GPU backend crash the whole process (seen under WSL)
    /// instead of returning an error. So the first GPU load of each model runs in a throwaway child process
    /// (<see cref="RunProbe"/>) and the result is remembered. Windows drivers report errors normally.
    /// </summary>
    private async Task<bool> GpuSurvivesAsync(InstalledModel model, string cacheDir, int maxTokens, bool mtp, Action<string> status, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux() || Environment.ProcessPath is not { } exe)
            return true;
        var results = Path.Combine(Root, "gpu-probe.txt");
        var key = $"{_api!.LibraryPath}|{model.Id}|{(mtp ? "mtp" : "plain")}=";
        var known = File.Exists(results) ? File.ReadLines(results).LastOrDefault(l => l.StartsWith(key, StringComparison.Ordinal)) : null;
        if (known is not null)
            return known.EndsWith("ok", StringComparison.Ordinal);

        status(Loc.F("LoadingModel", model.Name));
        var info = new System.Diagnostics.ProcessStartInfo(exe) { UseShellExecute = false, RedirectStandardError = true, RedirectStandardOutput = true };
        // Started as "dotnet llmhub.dll" (development) rather than through the app host.
        if (Path.GetFileNameWithoutExtension(exe) == "dotnet" && System.Reflection.Assembly.GetEntryAssembly()?.Location is { Length: > 0 } entry)
            info.ArgumentList.Add(entry);
        foreach (var arg in new[] { "--litert-probe", _api.LibraryPath, model.PrimaryPath, cacheDir, maxTokens.ToString(), mtp ? "1" : "0" })
            info.ArgumentList.Add(arg);
        using var probe = System.Diagnostics.Process.Start(info)!;
        _ = probe.StandardOutput.ReadToEndAsync(ct);
        _ = probe.StandardError.ReadToEndAsync(ct);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromMinutes(5));
        try
        {
            await probe.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            probe.Kill(true);
            ct.ThrowIfCancellationRequested();
        }
        var ok = probe.HasExited && probe.ExitCode == 0;
        Log.Info($"LiteRT-LM GPU probe for {model.Id}: {(ok ? "ok" : probe.HasExited ? $"exit {probe.ExitCode}" : "timed out")}");
        File.AppendAllText(results, key + (ok ? "ok" : "failed") + "\n");
        return ok;
    }

    /// <summary>
    /// Entry point for the GPU probe child process: <c>--litert-probe lib model cacheDir maxTokens mtp</c>.
    /// Exit 0 when the engine starts and streams a few tokens.
    /// </summary>
    public static int RunProbe(string[] args)
    {
        var probe = new LiteRtEngine { _api = Api.Load(args[0]) };
        probe._engine = probe._api.CreateEngine(args[1], "gpu", args[2], int.Parse(args[3]), args[4] == "1");
        if (probe._engine == IntPtr.Zero)
            return 2;
        return Task.Run(async () =>
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromMinutes(3));
            var pieces = 0;
            await foreach (var delta in probe.StreamAsync([new ChatTurn("user", "Say hello.")], cts.Token))
                if (delta.Content is { Length: > 0 } && ++pieces >= 3)
                    break;
            probe.Unload();
            return pieces > 0 ? 0 : 3;
        }).GetAwaiter().GetResult();
    }

    public void Unload()
    {
        if (_api is null)
            return;
        if (_conversation != IntPtr.Zero)
            _api.ConversationDelete(_conversation);
        if (_engine != IntPtr.Zero)
            _api.EngineDelete(_engine);
        _conversation = IntPtr.Zero;
        _engine = IntPtr.Zero;
        _speechPath = null;
        LoadedModel = null;
        Backend = null;
    }

    /// <summary>
    /// Loads a speech recognizer (IBM Granite Speech: a .litertlm with an audio encoder) on its own instance, so the chat
    /// model stays loaded. Audio encoder and language model share a backend, GPU first as on Android. Linux uses the CPU:
    /// a broken GPU driver there crashes the process instead of failing the load.
    /// </summary>
    public async Task LoadSpeechAsync(string path, Action<string> status, CancellationToken ct)
    {
        if (!IsSupported)
            throw new PlatformNotSupportedException(Loc.S("LiteRtNoArm"));
        await _gate.WaitAsync(ct);
        try
        {
            if (_engine != IntPtr.Zero && _speechPath == path)
                return;
            Unload();
            _api ??= Api.Load(await EnsureInstalledAsync(status, ct));
            var cacheDir = Directory.CreateDirectory(Path.Combine(Path.GetDirectoryName(path)!, "cache")).FullName;
            foreach (var backend in OperatingSystem.IsLinux() ? new[] { "cpu" } : Backends())
            {
                var engine = await Task.Run(() => _api.CreateEngine(path, backend, cacheDir, 2048, false, audioBackend: backend), ct);
                if (engine == IntPtr.Zero)
                {
                    Log.Error($"LiteRT-LM could not start {Path.GetFileName(path)} on {backend}");
                    continue;
                }
                _engine = engine;
                _speechPath = path;
                Backend = backend;
                Log.Info($"LiteRT-LM loaded {Path.GetFileName(path)} on {backend}");
                return;
            }
            throw new InvalidOperationException("LiteRT-LM could not load the speech model");
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>One 16 kHz mono WAV to text with the speech model from <see cref="LoadSpeechAsync"/>: the audio, then the instruction.</summary>
    public async Task<string> TranscribeAsync(string wavPath, string instruction, CancellationToken ct)
    {
        await _gate.WaitAsync(ct);
        var conversation = IntPtr.Zero;
        var channel = Channel.CreateUnbounded<(string? Text, string? Error, bool Final)>();
        var handle = GCHandle.Alloc(channel.Writer);
        try
        {
            if (_api is null || _engine == IntPtr.Zero || _speechPath is null)
                throw new InvalidOperationException("No speech model loaded");
            conversation = _api.CreateConversation(_engine, "[]");
            if (conversation == IntPtr.Zero)
                throw new InvalidOperationException("LiteRT-LM could not start a conversation");
            var message = new JsonObject
            {
                ["role"] = "user",
                ["content"] = new JsonArray(new JsonObject { ["type"] = "audio", ["path"] = wavPath }, new JsonObject { ["type"] = "text", ["text"] = instruction }),
            };
            var clock = System.Diagnostics.Stopwatch.StartNew();
            if (_api.SendStream(conversation, message.ToJsonString(), GCHandle.ToIntPtr(handle)) != 0)
                throw new InvalidOperationException("LiteRT-LM send failed");
            var text = new StringBuilder();
            using (ct.Register(() => _api.ConversationCancel(conversation)))
            {
                await foreach (var (chunk, error, final) in channel.Reader.ReadAllAsync(CancellationToken.None))
                {
                    if (error is not null)
                    {
                        if (error.Contains("CANCELLED"))
                            break;
                        throw new InvalidOperationException(error);
                    }
                    text.Append(TextOf(chunk));
                    if (final)
                        break;
                }
            }
            ct.ThrowIfCancellationRequested();
            var (tokens, rate) = _api.LastDecode(conversation);
            Log.Info($"LiteRT-LM transcribed {Path.GetFileName(wavPath)} in {clock.Elapsed.TotalSeconds:F1}s on {Backend}: {tokens} tokens at {rate:F1} tok/s");
            return text.ToString().Trim();
        }
        finally
        {
            handle.Free();
            if (conversation != IntPtr.Zero)
                _api!.ConversationDelete(conversation);
            _gate.Release();
        }
    }

    /// <summary>Streams a reply. History (all turns but the last) seeds a fresh conversation; the last user turn is sent.</summary>
    public async IAsyncEnumerable<ChatDelta> StreamAsync(IReadOnlyList<ChatTurn> turns, [EnumeratorCancellation] CancellationToken ct, ChatOptions? options = null)
    {
        if (_api is null || _engine == IntPtr.Zero)
            throw new InvalidOperationException("No LiteRT-LM model loaded");

        if (_conversation != IntPtr.Zero)
            _api.ConversationDelete(_conversation);
        // Gemma's LiteRT builds think when the system prompt starts with <|think|> (as in the mobile apps).
        if (options?.Thinking == true)
        {
            var system = turns.FirstOrDefault(t => t.Role == "system");
            var rest = turns.Where(t => t != system);
            turns = [new ChatTurn("system", "<|think|>" + (system is null ? "" : "\n" + system.Content)), .. rest];
        }
        var history = new JsonArray(turns.Take(turns.Count - 1).Select(t => (JsonNode)Message(t)).ToArray());
        _conversation = _api.CreateConversation(_engine, history.ToJsonString());
        if (_conversation == IntPtr.Zero)
            throw new InvalidOperationException("LiteRT-LM could not start a conversation");

        var channel = Channel.CreateUnbounded<(string? Text, string? Error, bool Final)>();
        var handle = GCHandle.Alloc(channel.Writer);
        DateTime? firstToken = null;
        var chunks = 0;
        try
        {
            var last = turns[^1];
            var rc = _api.SendStream(_conversation, Message(last).ToJsonString(), GCHandle.ToIntPtr(handle));
            if (rc != 0)
                throw new InvalidOperationException("LiteRT-LM send failed");

            using var registration = ct.Register(() => _api.ConversationCancel(_conversation));
            await foreach (var (text, error, final) in channel.Reader.ReadAllAsync(CancellationToken.None))
            {
                if (error is not null)
                {
                    if (error.Contains("CANCELLED") || error.Contains("Max number of tokens"))
                        break;
                    throw new InvalidOperationException(error);
                }
                if (chunks < 3 && text is not null)
                    Log.Info($"LiteRT-LM chunk: {text[..Math.Min(text.Length, 400)]}");
                if (TextOf(text) is { Length: > 0 } piece)
                {
                    firstToken ??= DateTime.UtcNow;
                    chunks++;
                    yield return new ChatDelta(piece, null);
                }
                if (final)
                    break;
            }
            ct.ThrowIfCancellationRequested();
            // What the user feels: decoded tokens over the wall time from first to last token.
            // (The engine's own decode rate counts steps, and with MTP a step yields several tokens.)
            var wall = firstToken is { } t ? (DateTime.UtcNow - t).TotalSeconds : 0;
            var (tokens, engineRate) = _api.LastDecode(_conversation);
            Log.Info($"LiteRT-LM decode: {tokens} tokens, {chunks} chunks, {wall:F2}s wall, engine rate {engineRate:F1} tok/s");
            // A reply that arrives in one or two chunks has no meaningful wall time; use the engine's figure then.
            int? context = tokens > 0 ? EstimateTokens(turns) + tokens : null;
            if (chunks >= 3 && tokens > 1 && wall > 0)
                yield return new ChatDelta(null, null, (tokens - 1) / wall, context);
            else if (engineRate > 0)
                yield return new ChatDelta(null, null, engineRate, context);
        }
        finally
        {
            handle.Free();
        }
    }

    /// <summary>A LiteRT-LM message: text (with attached documents folded in) plus image parts by file path.</summary>
    private static JsonObject Message(ChatTurn turn)
    {
        var content = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = Attachments.WithDocuments(turn.Content, turn.Attachments) });
        foreach (var image in turn.Attachments?.Where(a => a.IsImage) ?? [])
            content.Add(new JsonObject { ["type"] = "image", ["path"] = image.Path });
        return new JsonObject { ["role"] = turn.Role, ["content"] = content };
    }

    /// <summary>LiteRT-LM reports decode tokens only; the prompt side is estimated at about four characters per token.</summary>
    private static int EstimateTokens(IEnumerable<ChatTurn> turns) => turns.Sum(t => t.Content.Length) / 4;

    /// <summary>Stream chunks are JSON messages; plain text is accepted too.</summary>
    private static string TextOf(string? chunk)
    {
        if (string.IsNullOrEmpty(chunk))
            return "";
        try
        {
            var node = JsonNode.Parse(chunk);
            var content = node?["content"];
            if (content is JsonValue v)
                return v.GetValue<string>();
            return string.Concat((content as JsonArray ?? []).Select(c => c?["text"]?.GetValue<string>() ?? ""));
        }
        catch (JsonException)
        {
            return chunk;
        }
    }

    private async Task<string> EnsureInstalledAsync(Action<string> status, CancellationToken ct)
    {
        var target = Path.Combine(Root, Version);
        var existing = Directory.Exists(target)
            ? Directory.EnumerateFiles(target, LibName, SearchOption.AllDirectories).FirstOrDefault()
            : null;
        RemoveOtherVersions();
        if (existing is not null)
            return existing;

        status(Loc.S("InstallingLiteRt"));
        using var index = JsonDocument.Parse(await _http.GetStringAsync(WheelIndex, ct));
        var wheel = index.RootElement.GetProperty("urls").EnumerateArray()
            .First(u => u.GetProperty("filename").GetString()!.EndsWith(WheelTag, StringComparison.Ordinal));
        Directory.CreateDirectory(target);
        var file = Path.Combine(Root, wheel.GetProperty("filename").GetString()!);
        await using (var input = await _http.GetStreamAsync(wheel.GetProperty("url").GetString(), ct))
        await using (var output = File.Create(file))
            await input.CopyToAsync(output, ct);

        // A wheel is a zip; keep only the native libraries (the engine, plus DirectX shader compilers on Windows).
        using (var zip = ZipFile.OpenRead(file))
        {
            foreach (var entry in zip.Entries.Where(e => e.FullName.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) || e.FullName.Contains(".so")))
            {
                var dest = Path.Combine(target, entry.FullName.Replace('/', Path.DirectorySeparatorChar));
                Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
                entry.ExtractToFile(dest, overwrite: true);
            }
        }
        File.Delete(file);
        Log.Info($"Installed LiteRT-LM {Version}");
        return Directory.EnumerateFiles(target, LibName, SearchOption.AllDirectories).First();
    }

    /// <summary>Best effort: a library still loaded by another LLM Hub process stays until the next load.</summary>
    private static void RemoveOtherVersions()
    {
        if (!Directory.Exists(Root))
            return;
        foreach (var dir in Directory.EnumerateDirectories(Root).Where(d => Path.GetFileName(d) != Version))
        {
            try
            {
                Directory.Delete(dir, recursive: true);
                Log.Info($"Removed LiteRT-LM {Path.GetFileName(dir)}");
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                Log.Info($"LiteRT-LM {Path.GetFileName(dir)} is in use; removing it on the next load");
            }
        }
    }

    /// <summary>
    /// An EmbeddingGemma 2 .litertlm file loaded for embeddings (text, images, audio), configured like Android's media
    /// search: 256 input tokens (1024 for video moments, whose windows mix frames and audio) and 70 vision tokens per
    /// image. GPU first, CPU if the GPU build cannot start.
    /// </summary>
    public async Task<LiteRtEmbedder> OpenEmbedderAsync(InstalledModel model, Action<string> status, CancellationToken ct,
        int maxInputTokens = LiteRtEmbedder.MaxInputTokens)
    {
        if (!IsSupported)
            throw new PlatformNotSupportedException(Loc.S("LiteRtNoArm"));
        _api ??= Api.Load(await EnsureInstalledAsync(status, ct));
        var api = _api;
        var vision = model.Tags.Contains("vision");
        var audio = model.Tags.Contains("audio");
        // On Linux a GPU that LiteRT-LM cannot drive crashes the process, so the first GPU start is tried in a child process.
        var backends = Backends().ToList();
        if (backends.Contains("gpu") && !await GpuEmbedSurvivesAsync(model, vision, audio, maxInputTokens, status, ct))
            backends.Remove("gpu");
        return await Task.Run(() =>
        {
            foreach (var backend in backends)
            {
                var cacheDir = Directory.CreateDirectory(Path.Combine(model.Folder, "cache", EmbedCacheName(backend, maxInputTokens))).FullName;
                var engine = api.CreateEmbeddingEngine(model.PrimaryPath, backend, vision ? backend : null, audio ? "cpu" : null, cacheDir,
                    maxInputTokens, LiteRtEmbedder.VisionTokens);
                if (engine == IntPtr.Zero)
                {
                    Log.Info($"LiteRT-LM embeddings {model.Id}: {backend} failed: {api.LastError()}");
                    continue;
                }
                var embedder = new LiteRtEmbedder(api, engine, model, backend, vision, audio, maxInputTokens);
                // A GPU engine can be created and still fail on the first input: probe it once.
                if (embedder.EmbedText("test", query: true) is { Length: > 0 })
                {
                    Log.Info($"LiteRT-LM embeddings {model.Id} on {backend}, {maxInputTokens} input tokens");
                    return embedder;
                }
                Log.Info($"LiteRT-LM embeddings {model.Id}: {backend} probe failed: {api.LastError()}");
                embedder.Dispose();
            }
            throw new InvalidOperationException(Loc.F("EmbedderFailed", model.Name));
        }, ct);
    }

    /// <summary>Compiled GPU programs depend on the input length, so each length gets its own cache (256 keeps the old name).</summary>
    private static string EmbedCacheName(string backend, int maxInputTokens) =>
        maxInputTokens == LiteRtEmbedder.MaxInputTokens ? "embed-" + backend : $"embed-{backend}-t{maxInputTokens}";

    private async Task<bool> GpuEmbedSurvivesAsync(InstalledModel model, bool vision, bool audio, int maxInputTokens, Action<string> status, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux() || Environment.ProcessPath is not { } exe)
            return true;
        var results = Path.Combine(Root, "gpu-probe.txt");
        var key = $"{_api!.LibraryPath}|{model.Id}|embed{(maxInputTokens == LiteRtEmbedder.MaxInputTokens ? "" : $"-t{maxInputTokens}")}=";
        var known = File.Exists(results) ? File.ReadLines(results).LastOrDefault(l => l.StartsWith(key, StringComparison.Ordinal)) : null;
        if (known is not null)
            return known.EndsWith("ok", StringComparison.Ordinal);
        status(Loc.F("LoadingModel", model.Name));
        var cacheDir = Directory.CreateDirectory(Path.Combine(model.Folder, "cache", EmbedCacheName("gpu", maxInputTokens))).FullName;
        var info = new System.Diagnostics.ProcessStartInfo(exe) { UseShellExecute = false, RedirectStandardError = true, RedirectStandardOutput = true };
        if (Path.GetFileNameWithoutExtension(exe) == "dotnet" && System.Reflection.Assembly.GetEntryAssembly()?.Location is { Length: > 0 } entry)
            info.ArgumentList.Add(entry);
        foreach (var arg in new[] { "--litert-embed-probe", _api.LibraryPath, model.PrimaryPath, cacheDir, vision ? "1" : "0", audio ? "1" : "0", maxInputTokens.ToString() })
            info.ArgumentList.Add(arg);
        using var probe = System.Diagnostics.Process.Start(info)!;
        _ = probe.StandardOutput.ReadToEndAsync(ct);
        _ = probe.StandardError.ReadToEndAsync(ct);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromMinutes(3));
        try
        {
            await probe.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            probe.Kill(true);
            ct.ThrowIfCancellationRequested();
        }
        var ok = probe.HasExited && probe.ExitCode == 0;
        Log.Info($"LiteRT-LM GPU embedding probe for {model.Id}: {(ok ? "ok" : probe.HasExited ? $"exit {probe.ExitCode}" : "timed out")}");
        File.AppendAllText(results, key + (ok ? "ok" : "failed") + "\n");
        return ok;
    }

    /// <summary>
    /// Entry point for the embedding GPU probe child process:
    /// <c>--litert-embed-probe lib model cacheDir vision audio [maxInputTokens]</c>.
    /// Exit 0 when a GPU embedding engine starts and embeds a short text.
    /// </summary>
    public static int RunEmbedProbe(string[] args)
    {
        var api = Api.Load(args[0]);
        var maxInput = args.Length > 5 && int.TryParse(args[5], out var tokens) ? tokens : LiteRtEmbedder.MaxInputTokens;
        var engine = api.CreateEmbeddingEngine(args[1], "gpu", args[3] == "1" ? "gpu" : null, args[4] == "1" ? "cpu" : null, args[2],
            maxInput, LiteRtEmbedder.VisionTokens);
        if (engine == IntPtr.Zero)
            return 2;
        var vector = api.ComputeEmbedding(engine, [(EmbedKind.Text, Encoding.UTF8.GetBytes("task: search result | query: test"))], LiteRtEmbedder.VisionTokens);
        api.EmbeddingEngineDelete(engine);
        return vector is { Length: > 0 } ? 0 : 3;
    }

    /// <summary>One EmbeddingGemma 2 engine. Calls are serialized; vectors come back L2-normalized (dot product = cosine).</summary>
    public sealed class LiteRtEmbedder : IDisposable
    {
        public const int MaxInputTokens = 256;
        /// <summary>Video moment windows interleave timestamps, audio and frames, so they get Android's longer input.</summary>
        public const int VideoMaxInputTokens = 1024;
        public const int VisionTokens = 70;
        private const string QueryPrefix = "task: search result | query: ";
        private const string DocumentPrefix = "title: none | text: ";

        private readonly Api _api;
        private readonly object _lock = new();
        private IntPtr _engine;

        internal LiteRtEmbedder(object api, IntPtr engine, InstalledModel model, string backend, bool vision, bool audio, int maxInput)
        {
            _api = (Api)api;
            _engine = engine;
            Model = model;
            Backend = backend;
            SupportsImages = vision;
            SupportsAudio = audio;
            MaxInput = maxInput;
        }

        public InstalledModel Model { get; }
        public string Backend { get; }
        public bool SupportsImages { get; }
        public bool SupportsAudio { get; }
        /// <summary>The longest input, in tokens, the engine was created for.</summary>
        public int MaxInput { get; }

        /// <summary>A search query or a document, with EmbeddingGemma's task prompts.</summary>
        public float[]? EmbedText(string text, bool query)
        {
            var clean = text.Trim();
            if (clean.Length == 0)
                return null;
            if (clean.Length > 6000)
                clean = clean[..6000];
            return Embed([(EmbedKind.Text, Encoding.UTF8.GetBytes((query ? QueryPrefix : DocumentPrefix) + clean))]);
        }

        /// <summary>JPEG or PNG bytes (ideally no larger than 512 px on the long edge); several frames make one vector.</summary>
        public float[]? EmbedImages(IReadOnlyList<byte[]> images) =>
            SupportsImages && images.Count > 0 ? Embed(images.Select(i => (EmbedKind.Image, i)).ToList()) : null;

        /// <summary>A 16 kHz mono PCM16 WAV.</summary>
        public float[]? EmbedAudio(byte[] wav) => SupportsAudio ? Embed([(EmbedKind.Audio, wav)]) : null;

        public float[]? Embed(IReadOnlyList<(EmbedKind Kind, byte[] Data)> parts)
        {
            lock (_lock)
            {
                if (_engine == IntPtr.Zero)
                    return null;
                var vector = _api.ComputeEmbedding(_engine, parts, VisionTokens);
                if (vector is null)
                    Log.Info($"LiteRT-LM embedding failed ({string.Join(", ", parts.Select(p => p.Kind))}): {_api.LastError()}");
                return vector;
            }
        }

        public void Dispose()
        {
            lock (_lock)
            {
                if (_engine != IntPtr.Zero)
                    _api.EmbeddingEngineDelete(_engine);
                _engine = IntPtr.Zero;
            }
        }
    }

    /// <summary>LiteRtLmInputDataType: what a part of an embedding input is.</summary>
    public enum EmbedKind { Text = 0, Image = 1, Audio = 3 }

    /// <summary>The subset of LiteRT-LM's C API (litert_lm/c/engine.h, c/embedding_engine.h) that LLM Hub uses.</summary>
    private sealed unsafe class Api
    {
        public static Api? Current;

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
        private static void OnChunk(IntPtr userData, IntPtr chunk)
        {
            var writer = (ChannelWriter<(string?, string?, bool)>)GCHandle.FromIntPtr(userData).Target!;
            var api = Current!;
            var error = Marshal.PtrToStringUTF8(api.ChunkError(chunk));
            if (error is not null)
            {
                writer.TryWrite((null, error, true));
                writer.TryComplete();
                return;
            }
            var final = api.ChunkIsFinal(chunk);
            writer.TryWrite((Marshal.PtrToStringUTF8(api.ChunkText(chunk)), null, final));
            if (final)
                writer.TryComplete();
        }

        private const int Ok = 0; // kLiteRtLmStatusOk

        private readonly IntPtr _lib;

        private Api(IntPtr lib, string libraryPath) => (_lib, LibraryPath) = (lib, libraryPath);

        public string LibraryPath { get; }

        public static Api Load(string dllPath)
        {
            // dxcompiler.dll and dxil.dll sit next to litert-lm.dll and are loaded lazily by name.
            if (OperatingSystem.IsWindows())
                SetDllDirectory(Path.GetDirectoryName(dllPath)!);
            var lib = NativeLibrary.Load(dllPath);
            var api = new Api(lib, dllPath);
            int major = 0, minor = 0, patch = 0;
            if (!NativeLibrary.TryGetExport(lib, "litert_lm_get_api_version", out var version)
                || ((delegate* unmanaged[Cdecl]<int*, int*, int*, int>)version)(&major, &minor, &patch) != Ok || major != ApiMajor)
                throw new InvalidOperationException($"LiteRT-LM at {dllPath} has C API {major}.{minor}.{patch}, expected {ApiMajor}.x");
            Current = api;
            ((delegate* unmanaged[Cdecl]<int, int>)api.Fn("litert_lm_set_min_log_level"))(3);
            return api;
        }

        private IntPtr Fn(string name) => NativeLibrary.GetExport(_lib, name);

        public IntPtr CreateEngine(string modelPath, string backend, string cacheDir, int maxTokens, bool speculative, string? audioBackend = null)
        {
            var settings = Call4S("litert_lm_engine_settings_create", modelPath, backend, null, audioBackend);
            if (settings == IntPtr.Zero)
                return IntPtr.Zero;
            try
            {
                CallPS("litert_lm_engine_settings_set_cache_dir", settings, cacheDir);
                ((delegate* unmanaged[Cdecl]<IntPtr, int, int>)Fn("litert_lm_engine_settings_set_max_num_tokens"))(settings, maxTokens);
                if (speculative)
                    ((delegate* unmanaged[Cdecl]<IntPtr, byte, int>)Fn("litert_lm_engine_settings_set_enable_speculative_decoding"))(settings, 1);
                // Real decode tokens/s for the reply footer (stream chunks can hold several tokens, especially with MTP).
                ((delegate* unmanaged[Cdecl]<IntPtr, int>)Fn("litert_lm_engine_settings_enable_benchmark"))(settings);
                IntPtr engine;
                return ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, int>)Fn("litert_lm_engine_create"))(settings, &engine) == Ok ? engine : IntPtr.Zero;
            }
            finally
            {
                ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_engine_settings_delete"))(settings);
            }
        }

        /// <summary>Whether the .litertlm file carries an MTP drafter; without one, speculative decoding does nothing.</summary>
        public bool FileHasMtp(string modelPath)
        {
            var path = Utf8(modelPath);
            try
            {
                IntPtr file;
                if (((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, int>)Fn("litert_lm_loaded_file_create"))(path, &file) != Ok)
                    return false;
                byte has = 0;
                var rc = ((delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)Fn("litert_lm_loaded_file_has_speculative_decoding_support"))(file, &has);
                ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_loaded_file_delete"))(file);
                return rc == Ok && has != 0;
            }
            finally
            {
                Marshal.FreeHGlobal(path);
            }
        }

        public void EngineDelete(IntPtr engine) => ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_engine_delete"))(engine);

        public IntPtr CreateConversation(IntPtr engine, string historyJson)
        {
            IntPtr session = IntPtr.Zero, config = IntPtr.Zero;
            try
            {
                if (((delegate* unmanaged[Cdecl]<IntPtr*, int>)Fn("litert_lm_session_config_create"))(&session) != Ok
                    || ((delegate* unmanaged[Cdecl]<IntPtr*, int>)Fn("litert_lm_conversation_config_create"))(&config) != Ok)
                    return IntPtr.Zero;
                ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)Fn("litert_lm_conversation_config_set_session_config"))(config, session);
                if (historyJson != "[]")
                    CallPS("litert_lm_conversation_config_set_messages", config, historyJson);
                IntPtr conversation;
                return ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr*, int>)Fn("litert_lm_conversation_create"))(engine, config, &conversation) == Ok
                    ? conversation : IntPtr.Zero;
            }
            finally
            {
                if (session != IntPtr.Zero)
                    ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_session_config_delete"))(session);
                if (config != IntPtr.Zero)
                    ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_conversation_config_delete"))(config);
            }
        }

        public void ConversationDelete(IntPtr c) => ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_conversation_delete"))(c);
        public void ConversationCancel(IntPtr c) => ((delegate* unmanaged[Cdecl]<IntPtr, int>)Fn("litert_lm_conversation_cancel_process"))(c);

        public int SendStream(IntPtr conversation, string messageJson, IntPtr userData)
        {
            var message = Utf8(messageJson);
            var context = Utf8("{}");
            try
            {
                var fn = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, IntPtr, delegate* unmanaged[Cdecl]<IntPtr, IntPtr, void>, IntPtr, int>)Fn("litert_lm_conversation_send_message_stream");
                return fn(conversation, message, context, IntPtr.Zero, &OnChunk, userData);
            }
            finally
            {
                Marshal.FreeHGlobal(message);
                Marshal.FreeHGlobal(context);
            }
        }

        public IntPtr ChunkText(IntPtr chunk) => ChunkString("litert_lm_stream_chunk_get_text", chunk);
        public IntPtr ChunkError(IntPtr chunk) => ChunkString("litert_lm_stream_chunk_get_error", chunk);

        private IntPtr ChunkString(string name, IntPtr chunk)
        {
            IntPtr text;
            return ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, int>)Fn(name))(chunk, &text) == Ok ? text : IntPtr.Zero;
        }

        /// <summary>Token count and engine-reported decode rate of the last reply (0 when there is no benchmark data).</summary>
        public (int Tokens, double Rate) LastDecode(IntPtr conversation)
        {
            IntPtr info;
            if (((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, int>)Fn("litert_lm_conversation_get_benchmark_info"))(conversation, &info) != Ok || info == IntPtr.Zero)
                return (0, 0);
            try
            {
                nuint turns = 0, tokens = 0;
                double rate = 0;
                if (((delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)Fn("litert_lm_benchmark_info_get_num_decode_turns"))(info, &turns) != Ok || turns == 0)
                    return (0, 0);
                ((delegate* unmanaged[Cdecl]<IntPtr, nuint, nuint*, int>)Fn("litert_lm_benchmark_info_get_decode_token_count_at"))(info, turns - 1, &tokens);
                ((delegate* unmanaged[Cdecl]<IntPtr, nuint, double*, int>)Fn("litert_lm_benchmark_info_get_decode_tokens_per_sec_at"))(info, turns - 1, &rate);
                return ((int)tokens, rate);
            }
            finally
            {
                ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_benchmark_info_delete"))(info);
            }
        }

        public bool ChunkIsFinal(IntPtr chunk)
        {
            byte final = 0;
            return ((delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)Fn("litert_lm_stream_chunk_is_final"))(chunk, &final) == Ok && final != 0;
        }

        public string LastError() => Marshal.PtrToStringUTF8(((delegate* unmanaged[Cdecl]<IntPtr>)Fn("litert_lm_get_last_error_message"))()) ?? "";

        public IntPtr CreateEmbeddingEngine(string modelPath, string backend, string? visionBackend, string? audioBackend, string cacheDir, int maxInput, int visionTokens)
        {
            var settings = Call4S("litert_lm_embedding_engine_settings_create", modelPath, backend, visionBackend, audioBackend);
            if (settings == IntPtr.Zero)
                return IntPtr.Zero;
            try
            {
                CallPS("litert_lm_embedding_engine_settings_set_cache_dir", settings, cacheDir);
                ((delegate* unmanaged[Cdecl]<IntPtr, int, int>)Fn("litert_lm_embedding_engine_settings_set_max_input_length"))(settings, maxInput);
                ((delegate* unmanaged[Cdecl]<IntPtr, int, int>)Fn("litert_lm_embedding_engine_settings_set_vision_tokens_per_image"))(settings, visionTokens);
                IntPtr engine;
                return ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, int>)Fn("litert_lm_embedding_engine_create"))(settings, &engine) == Ok ? engine : IntPtr.Zero;
            }
            finally
            {
                ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_embedding_engine_settings_delete"))(settings);
            }
        }

        public void EmbeddingEngineDelete(IntPtr engine) => ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_embedding_engine_delete"))(engine);

        public float[]? ComputeEmbedding(IntPtr engine, IReadOnlyList<(EmbedKind Kind, byte[] Data)> parts, int visionTokens)
        {
            var inputs = new IntPtr[parts.Count];
            IntPtr options;
            if (((delegate* unmanaged[Cdecl]<IntPtr*, int>)Fn("litert_lm_embedding_options_create"))(&options) != Ok)
                return null;
            try
            {
                for (var i = 0; i < parts.Count; i++)
                {
                    IntPtr input;
                    fixed (byte* data = parts[i].Data)
                        if (((delegate* unmanaged[Cdecl]<int, byte*, nuint, IntPtr*, int>)Fn("litert_lm_input_data_create"))((int)parts[i].Kind, data, (nuint)parts[i].Data.Length, &input) != Ok)
                            return null;
                    inputs[i] = input;
                }
                ((delegate* unmanaged[Cdecl]<IntPtr, byte, int>)Fn("litert_lm_embedding_options_set_normalize"))(options, 1);
                ((delegate* unmanaged[Cdecl]<IntPtr, int, int>)Fn("litert_lm_embedding_options_set_vision_tokens_per_image"))(options, visionTokens);
                IntPtr response;
                int rc;
                fixed (IntPtr* list = inputs)
                    rc = ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, nuint, IntPtr, IntPtr*, int>)Fn("litert_lm_embedding_engine_compute_embedding"))(engine, list, (nuint)inputs.Length, options, &response);
                if (rc != Ok || response == IntPtr.Zero)
                    return null;
                try
                {
                    nuint size = 0;
                    float* values = null;
                    if (((delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)Fn("litert_lm_embedding_response_get_size"))(response, &size) != Ok
                        || ((delegate* unmanaged[Cdecl]<IntPtr, float**, int>)Fn("litert_lm_embedding_response_get_values"))(response, &values) != Ok)
                        return null;
                    return size > 0 ? new ReadOnlySpan<float>(values, (int)size).ToArray() : null;
                }
                finally
                {
                    ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_embedding_response_delete"))(response);
                }
            }
            finally
            {
                foreach (var input in inputs.Where(p => p != IntPtr.Zero))
                    ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_input_data_delete"))(input);
                ((delegate* unmanaged[Cdecl]<IntPtr, void>)Fn("litert_lm_embedding_options_delete"))(options);
            }
        }

        /// <summary>A settings constructor taking four strings; IntPtr.Zero when it fails.</summary>
        private IntPtr Call4S(string name, string? a, string? b, string? c, string? d)
        {
            IntPtr pa = Utf8(a), pb = Utf8(b), pc = Utf8(c), pd = Utf8(d);
            try
            {
                IntPtr result;
                return ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, IntPtr, IntPtr*, int>)Fn(name))(pa, pb, pc, pd, &result) == Ok ? result : IntPtr.Zero;
            }
            finally
            {
                Marshal.FreeHGlobal(pa);
                Marshal.FreeHGlobal(pb);
                Marshal.FreeHGlobal(pc);
                Marshal.FreeHGlobal(pd);
            }
        }

        private void CallPS(string name, IntPtr p, string s)
        {
            var ps = Utf8(s);
            try
            {
                ((delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)Fn(name))(p, ps);
            }
            finally
            {
                Marshal.FreeHGlobal(ps);
            }
        }

        private static IntPtr Utf8(string? s)
        {
            if (s is null)
                return IntPtr.Zero;
            var bytes = Encoding.UTF8.GetBytes(s + '\0');
            var ptr = Marshal.AllocHGlobal(bytes.Length);
            Marshal.Copy(bytes, 0, ptr, bytes.Length);
            return ptr;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool SetDllDirectory(string path);
    }
}
