using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.Networking;

namespace TernaryUnityAI
{
    /// <summary>
    /// Routing policy controlling how jobs are scheduled across cyberpowerpc (RTX 5070)
    /// and microdesktop (Ryzen AI NPU / DirectML).
    /// </summary>
    public enum RoutingPolicy
    {
        Auto,
        PreferEdge,
        LocalGpu,
        LocalCpu
    }

    /// <summary>
    /// Reconstruction quality preset selecting the Depth Anything V2 model tier.
    /// </summary>
    public enum QualityPreset
    {
        Fast,
        Balanced,
        High
    }

    public static class TernaryApiEnumExtensions
    {
        public static string ToApiString(this RoutingPolicy policy)
        {
            switch (policy)
            {
                case RoutingPolicy.PreferEdge: return "prefer_edge";
                case RoutingPolicy.LocalGpu: return "local_gpu";
                case RoutingPolicy.LocalCpu: return "local_cpu";
                default: return "auto";
            }
        }

        public static string ToApiString(this QualityPreset quality)
        {
            switch (quality)
            {
                case QualityPreset.Fast: return "fast";
                case QualityPreset.High: return "high";
                default: return "balanced";
            }
        }
    }

    [Serializable]
    public class ReconstructOptions
    {
        public QualityPreset Quality = QualityPreset.Balanced;
        public RoutingPolicy RoutingPolicy = RoutingPolicy.Auto;
        public float DepthScale = 1.5f;
        public float FovDeg = 55.0f;
        public int MaxGrid = 256;
        public float DiscontinuityThreshold = 0.08f;
        public int SmoothIters = 2;
        public bool IsolateForeground = false;
        public bool TernaryCompress = true;
        public bool TernaryEcc = false;
    }

    [Serializable]
    public class HealthResponseDto
    {
        [JsonProperty("status")] public string Status = "unknown";
        [JsonProperty("service")] public string Service = "TernaryUnityAI";
        [JsonProperty("version")] public string Version = "";
        [JsonProperty("primary_node")] public string PrimaryNode = "cyberpowerpc";
        [JsonProperty("edge_available")] public bool EdgeAvailable;
        [JsonProperty("zmq_enabled")] public bool ZmqEnabled;
        [JsonProperty("cluster")] public ClusterSnapshotDto Cluster;
    }

    [Serializable]
    public class NodeMetricsDto
    {
        [JsonProperty("hostname")] public string Hostname = "unknown";
        [JsonProperty("platform")] public string Platform = "unknown";
        [JsonProperty("cpu_percent")] public float CpuPercent;
        [JsonProperty("cpu_cores_physical")] public int CpuCoresPhysical;
        [JsonProperty("cpu_cores_logical")] public int CpuCoresLogical;
        [JsonProperty("ram_used_gb")] public float RamUsedGb;
        [JsonProperty("ram_total_gb")] public float RamTotalGb;
        [JsonProperty("ram_percent")] public float RamPercent;
        [JsonProperty("gpu_available")] public bool GpuAvailable;
        [JsonProperty("gpu_name")] public string GpuName;
        [JsonProperty("gpu_vram_used_mb")] public float GpuVramUsedMb;
        [JsonProperty("gpu_vram_total_mb")] public float GpuVramTotalMb;
        [JsonProperty("gpu_utilization_percent")] public float? GpuUtilizationPercent;
        [JsonProperty("gpu_temperature_c")] public float? GpuTemperatureC;
        [JsonProperty("gpu_compute_capability")] public string GpuComputeCapability;
        [JsonProperty("onnx_providers")] public List<string> OnnxProviders = new List<string>();
        [JsonProperty("active_onnx_provider")] public string ActiveOnnxProvider;
        [JsonProperty("uptime_s")] public float UptimeSeconds;
        [JsonProperty("loaded_models")] public List<string> LoadedModels = new List<string>();
        [JsonProperty("collected_at")] public string CollectedAt;
    }

    [Serializable]
    public class NodeStatusDto
    {
        [JsonProperty("node_id")] public string NodeId = "";
        [JsonProperty("name")] public string Name = "";
        [JsonProperty("role")] public string Role = "primary";
        [JsonProperty("hardware_label")] public string HardwareLabel = "";
        [JsonProperty("status")] public string Status = "offline";
        [JsonProperty("circuit_state")] public string CircuitState = "HEALTHY";
        [JsonProperty("active_endpoint")] public string ActiveEndpoint;
        [JsonProperty("endpoints")] public List<string> Endpoints = new List<string>();
        [JsonProperty("rtt_ms")] public float? RttMs;
        [JsonProperty("consecutive_failures")] public int ConsecutiveFailures;
        [JsonProperty("last_checked_at")] public string LastCheckedAt;
        [JsonProperty("last_healthy_at")] public string LastHealthyAt;
        [JsonProperty("last_error")] public string LastError;
        [JsonProperty("jobs_completed")] public int JobsCompleted;
        [JsonProperty("avg_inference_ms")] public float? AvgInferenceMs;
        [JsonProperty("metrics")] public NodeMetricsDto Metrics = new NodeMetricsDto();
    }

    [Serializable]
    public class ClusterSnapshotDto
    {
        [JsonProperty("timestamp")] public string Timestamp;
        [JsonProperty("primary_node_id")] public string PrimaryNodeId = "cyberpowerpc";
        [JsonProperty("routing_policy")] public string RoutingPolicy = "auto";
        [JsonProperty("default_quality")] public string DefaultQuality = "balanced";
        [JsonProperty("edge_available")] public bool EdgeAvailable;
        [JsonProperty("active_jobs")] public int ActiveJobs;
        [JsonProperty("total_jobs_completed")] public int TotalJobsCompleted;
        [JsonProperty("nodes")] public List<NodeStatusDto> Nodes = new List<NodeStatusDto>();
    }

    [Serializable]
    public class StageExecutionDto
    {
        [JsonProperty("stage")] public string Stage = "";
        [JsonProperty("node_id")] public string NodeId = "";
        [JsonProperty("backend")] public string Backend = "";
        [JsonProperty("duration_ms")] public float DurationMs;
        [JsonProperty("detail")] public string Detail;
    }

    [Serializable]
    public class TernaryCodecStatsDto
    {
        [JsonProperty("enabled")] public bool Enabled = true;
        [JsonProperty("ecc_enabled")] public bool EccEnabled;
        [JsonProperty("orig_bytes")] public int OrigBytes;
        [JsonProperty("packed_bytes")] public int PackedBytes;
        [JsonProperty("compression_ratio")] public float CompressionRatio = 1.0f;
        [JsonProperty("psnr_db")] public float PsnrDb;
        [JsonProperty("tile_size")] public int TileSize = 32;
        [JsonProperty("shape")] public List<int> Shape = new List<int>();
        [JsonProperty("transport_used")] public bool TransportUsed;
    }

    [Serializable]
    public class ReconstructResponseDto
    {
        [JsonProperty("job_id")] public string JobId = "";
        [JsonProperty("status")] public string Status = "completed";
        [JsonProperty("created_at")] public string CreatedAt;
        [JsonProperty("completed_at")] public string CompletedAt;
        [JsonProperty("source_name")] public string SourceName = "upload.png";
        [JsonProperty("quality")] public string Quality = "balanced";
        [JsonProperty("routing_policy")] public string RoutingPolicy = "auto";
        [JsonProperty("execution_mode")] public string ExecutionMode = "local";
        [JsonProperty("nodes_used")] public List<string> NodesUsed = new List<string>();
        [JsonProperty("failover_triggered")] public bool FailoverTriggered;
        [JsonProperty("failover_reason")] public string FailoverReason;
        [JsonProperty("total_ms")] public float TotalMs;
        [JsonProperty("stages")] public List<StageExecutionDto> Stages = new List<StageExecutionDto>();
        [JsonProperty("vertex_count")] public int VertexCount;
        [JsonProperty("face_count")] public int FaceCount;
        [JsonProperty("culled_faces")] public int CulledFaces;
        [JsonProperty("depth_backend")] public string DepthBackend = "";
        [JsonProperty("depth_model")] public string DepthModel = "";
        [JsonProperty("segmentation_backend")] public string SegmentationBackend;
        [JsonProperty("ternary_codec")] public TernaryCodecStatsDto TernaryCodec;
        [JsonProperty("files")] public Dictionary<string, string> Files = new Dictionary<string, string>();
        [JsonProperty("urls")] public Dictionary<string, string> Urls = new Dictionary<string, string>();
        [JsonProperty("error")] public string Error;

        public string GetGlbRelativeOrAbsoluteUrl()
        {
            if (Urls != null && Urls.TryGetValue("glb", out string url) && !string.IsNullOrEmpty(url))
            {
                return url;
            }

            return string.IsNullOrEmpty(JobId)
                ? string.Empty
                : $"/api/v1/jobs/{JobId}/files/{JobId}.glb";
        }
    }

    [Serializable]
    public class JobEventDto
    {
        [JsonProperty("event")] public string Event = "";
        [JsonProperty("job_id")] public string JobId;
        [JsonProperty("timestamp")] public string Timestamp;
        [JsonProperty("payload")] public JObject Payload;
    }

    /// <summary>
    /// Async REST + native WebSocket client connecting Unity / Meta Quest 3 to the
    /// TernaryUnityAI v2 distributed backend running on cyberpowerpc.
    /// </summary>
    public class TernaryApiClient : MonoBehaviour
    {
        [Header("Cluster Endpoint")]
        [Tooltip("Primary orchestrator URL on LAN or Tailscale (e.g. http://cyberpowerpc:8080).")]
        [SerializeField] private string serverBaseUrl = "http://cyberpowerpc:8080";

        [Tooltip("Optional fallback URL if the primary hostname is unreachable.")]
        [SerializeField] private string fallbackBaseUrl = "http://127.0.0.1:8080";

        [SerializeField] private int requestTimeoutSeconds = 90;

        [Header("Default Reconstruction Settings")]
        [SerializeField] private RoutingPolicy routingPolicy = RoutingPolicy.Auto;
        [SerializeField] private QualityPreset qualityPreset = QualityPreset.Balanced;
        [SerializeField, Range(0.2f, 5.0f)] private float depthScale = 1.5f;
        [SerializeField, Range(20f, 120f)] private float fovDegrees = 55.0f;
        [SerializeField, Range(64, 512)] private int maxGridResolution = 256;
        [SerializeField, Range(0.005f, 0.5f)] private float discontinuityThreshold = 0.08f;
        [SerializeField, Range(0, 10)] private int smoothIterations = 2;
        [SerializeField] private bool isolateForeground = false;
        [SerializeField] private bool enableTernaryCompression = true;
        [SerializeField] private bool enableTernaryEcc = false;

        [Header("Live Sync & Telemetry")]
        [SerializeField] private bool connectWebSocketOnStart = true;
        [SerializeField] private float wsReconnectDelaySeconds = 4.0f;
        [SerializeField] private float nodePollIntervalSeconds = 5.0f;

        private readonly ConcurrentQueue<Action> _mainThreadQueue = new ConcurrentQueue<Action>();
        private CancellationTokenSource _lifetimeCts;
        private ClientWebSocket _webSocket;
        private string _activeBaseUrl;
        private float _nextPollTime;
        private bool _pollInFlight;

        public string ActiveBaseUrl => string.IsNullOrEmpty(_activeBaseUrl) ? NormalizeUrl(serverBaseUrl) : _activeBaseUrl;
        public bool IsConnected { get; private set; }
        public bool IsWebSocketConnected => _webSocket != null && _webSocket.State == WebSocketState.Open;
        public RoutingPolicy RoutingPolicy { get => routingPolicy; set => routingPolicy = value; }
        public QualityPreset QualityPreset { get => qualityPreset; set => qualityPreset = value; }
        public ClusterSnapshotDto LatestClusterSnapshot { get; private set; }
        public ReconstructResponseDto LatestReconstruction { get; private set; }

        public event Action<ClusterSnapshotDto> OnClusterUpdated;
        public event Action<ReconstructResponseDto> OnReconstructionCompleted;
        public event Action<JobEventDto> OnJobEvent;
        public event Action<string, string> OnMeshReady;
        public event Action<bool> OnWebSocketStateChanged;
        public event Action<string> OnError;

        private void Awake()
        {
            _activeBaseUrl = NormalizeUrl(serverBaseUrl);
            _lifetimeCts = new CancellationTokenSource();
        }

        private void Start()
        {
            _ = InitializeConnectionAsync(_lifetimeCts.Token);
        }

        private void Update()
        {
            while (_mainThreadQueue.TryDequeue(out Action action))
            {
                try
                {
                    action?.Invoke();
                }
                catch (Exception ex)
                {
                    Debug.LogException(ex, this);
                }
            }

            if (nodePollIntervalSeconds > 0f && !_pollInFlight && Time.unscaledTime >= _nextPollTime)
            {
                _nextPollTime = Time.unscaledTime + nodePollIntervalSeconds;
                _ = PollNodesSilentlyAsync(_lifetimeCts.Token);
            }
        }

        private void OnDestroy()
        {
            if (_lifetimeCts != null)
            {
                _lifetimeCts.Cancel();
                _lifetimeCts.Dispose();
                _lifetimeCts = null;
            }

            DisposeWebSocket();
        }

        public void SetServerBaseUrl(string newBaseUrl)
        {
            serverBaseUrl = NormalizeUrl(newBaseUrl);
            _activeBaseUrl = serverBaseUrl;
        }

        public ReconstructOptions BuildDefaultOptions()
        {
            return new ReconstructOptions
            {
                Quality = qualityPreset,
                RoutingPolicy = routingPolicy,
                DepthScale = depthScale,
                FovDeg = fovDegrees,
                MaxGrid = maxGridResolution,
                DiscontinuityThreshold = discontinuityThreshold,
                SmoothIters = smoothIterations,
                IsolateForeground = isolateForeground,
                TernaryCompress = enableTernaryCompression,
                TernaryEcc = enableTernaryEcc
            };
        }

        public string BuildGlbUrl(string jobId)
        {
            return $"{ActiveBaseUrl}/api/v1/jobs/{Uri.EscapeDataString(jobId)}/files/{Uri.EscapeDataString(jobId)}.glb";
        }

        public string ResolveUrl(string relativeOrAbsoluteUrl)
        {
            if (string.IsNullOrWhiteSpace(relativeOrAbsoluteUrl))
            {
                return ActiveBaseUrl;
            }

            if (relativeOrAbsoluteUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                relativeOrAbsoluteUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                return relativeOrAbsoluteUrl;
            }

            string trimmed = relativeOrAbsoluteUrl.StartsWith("/")
                ? relativeOrAbsoluteUrl
                : "/" + relativeOrAbsoluteUrl;
            return ActiveBaseUrl + trimmed;
        }

        /// <summary>
        /// GET /api/v1/health — checks server liveness and switches to fallback URL if needed.
        /// </summary>
        public async Task<HealthResponseDto> GetHealthAsync(CancellationToken ct = default)
        {
            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            {
                string url = $"{ActiveBaseUrl}/api/v1/health";
                string json = await GetStringAsync(url, 8, linked.Token);

                if (json == null && !string.IsNullOrWhiteSpace(fallbackBaseUrl))
                {
                    string fallback = NormalizeUrl(fallbackBaseUrl);
                    if (!string.Equals(fallback, ActiveBaseUrl, StringComparison.OrdinalIgnoreCase))
                    {
                        json = await GetStringAsync($"{fallback}/api/v1/health", 6, linked.Token);
                        if (json != null)
                        {
                            _activeBaseUrl = fallback;
                            Debug.Log($"[TernaryApiClient] Switched active endpoint to fallback: {_activeBaseUrl}", this);
                        }
                    }
                }

                if (string.IsNullOrEmpty(json))
                {
                    IsConnected = false;
                    return null;
                }

                IsConnected = true;
                return JsonConvert.DeserializeObject<HealthResponseDto>(json);
            }
        }

        /// <summary>
        /// GET /api/v1/nodes — retrieves live cyberpowerpc & microdesktop telemetry and circuit states.
        /// </summary>
        public async Task<ClusterSnapshotDto> GetNodesAsync(CancellationToken ct = default)
        {
            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            {
                string json = await GetStringAsync($"{ActiveBaseUrl}/api/v1/nodes", 10, linked.Token);
                if (string.IsNullOrEmpty(json))
                {
                    IsConnected = false;
                    return null;
                }

                ClusterSnapshotDto snapshot = ParseClusterSnapshot(json);
                if (snapshot != null)
                {
                    IsConnected = true;
                    LatestClusterSnapshot = snapshot;
                    OnClusterUpdated?.Invoke(snapshot);
                }

                return snapshot;
            }
        }

        /// <summary>
        /// POST /api/v1/nodes/probe — forces an immediate edge node health check and circuit-breaker probe.
        /// </summary>
        public async Task<ClusterSnapshotDto> ProbeNodesAsync(CancellationToken ct = default)
        {
            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            {
                using (UnityWebRequest req = new UnityWebRequest($"{ActiveBaseUrl}/api/v1/nodes/probe", UnityWebRequest.kHttpVerbPOST))
                {
                    req.uploadHandler = new UploadHandlerRaw(Array.Empty<byte>());
                    req.downloadHandler = new DownloadHandlerBuffer();
                    req.timeout = 15;

                    UnityWebRequest.Result result = await SendWebRequestAsync(req, linked.Token);
                    if (result != UnityWebRequest.Result.Success)
                    {
                        NotifyError($"ProbeNodes failed ({req.responseCode}): {req.error}");
                        return null;
                    }

                    ClusterSnapshotDto snapshot = ParseClusterSnapshot(req.downloadHandler.text);
                    if (snapshot != null)
                    {
                        IsConnected = true;
                        LatestClusterSnapshot = snapshot;
                        OnClusterUpdated?.Invoke(snapshot);
                    }

                    return snapshot;
                }
            }
        }

        /// <summary>
        /// POST /api/v1/reconstruct — uploads an image to the distributed cluster and returns the job result.
        /// </summary>
        public async Task<ReconstructResponseDto> ReconstructImageAsync(
            byte[] imageBytes,
            string fileName = "capture.png",
            ReconstructOptions options = null,
            CancellationToken ct = default)
        {
            if (imageBytes == null || imageBytes.Length == 0)
            {
                NotifyError("ReconstructImageAsync received empty image data.");
                return null;
            }

            ReconstructOptions cfg = options ?? BuildDefaultOptions();
            string contentType = fileName.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                                 fileName.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)
                ? "image/jpeg"
                : "image/png";

            List<IMultipartFormSection> form = new List<IMultipartFormSection>
            {
                new MultipartFormFileSection("file", imageBytes, fileName, contentType),
                new MultipartFormDataSection("quality", cfg.Quality.ToApiString()),
                new MultipartFormDataSection("routing_policy", cfg.RoutingPolicy.ToApiString()),
                new MultipartFormDataSection("depth_scale", cfg.DepthScale.ToString(CultureInfo.InvariantCulture)),
                new MultipartFormDataSection("fov_deg", cfg.FovDeg.ToString(CultureInfo.InvariantCulture)),
                new MultipartFormDataSection("max_grid", cfg.MaxGrid.ToString(CultureInfo.InvariantCulture)),
                new MultipartFormDataSection("discontinuity_threshold", cfg.DiscontinuityThreshold.ToString(CultureInfo.InvariantCulture)),
                new MultipartFormDataSection("smooth_iters", cfg.SmoothIters.ToString(CultureInfo.InvariantCulture)),
                new MultipartFormDataSection("isolate_foreground", cfg.IsolateForeground ? "true" : "false"),
                new MultipartFormDataSection("ternary_compress", cfg.TernaryCompress ? "true" : "false"),
                new MultipartFormDataSection("ternary_ecc", cfg.TernaryEcc ? "true" : "false")
            };

            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            using (UnityWebRequest req = UnityWebRequest.Post($"{ActiveBaseUrl}/api/v1/reconstruct", form))
            {
                req.timeout = requestTimeoutSeconds;
                UnityWebRequest.Result result = await SendWebRequestAsync(req, linked.Token);
                if (result != UnityWebRequest.Result.Success)
                {
                    NotifyError($"Reconstruct failed ({req.responseCode}): {req.error} {req.downloadHandler?.text}");
                    return null;
                }

                ReconstructResponseDto response = JsonConvert.DeserializeObject<ReconstructResponseDto>(req.downloadHandler.text);
                if (response != null)
                {
                    IsConnected = true;
                    HandleCompletedReconstruction(response);
                }

                return response;
            }
        }

        /// <summary>
        /// Convenience overload encoding a readable Texture2D to PNG and posting it to /api/v1/reconstruct.
        /// </summary>
        public Task<ReconstructResponseDto> ReconstructTextureAsync(
            Texture2D sourceTexture,
            string fileName = "unity_capture.png",
            ReconstructOptions options = null,
            CancellationToken ct = default)
        {
            if (sourceTexture == null)
            {
                NotifyError("ReconstructTextureAsync called with null texture.");
                return Task.FromResult<ReconstructResponseDto>(null);
            }

            byte[] pngBytes = sourceTexture.EncodeToPNG();
            return ReconstructImageAsync(pngBytes, fileName, options, ct);
        }

        /// <summary>
        /// POST /api/v1/samples/{sampleName}/reconstruct — triggers reconstruction on a built-in server sample scene.
        /// </summary>
        public async Task<ReconstructResponseDto> ReconstructSampleAsync(
            string sampleName = "studio_sculpture",
            ReconstructOptions options = null,
            CancellationToken ct = default)
        {
            ReconstructOptions cfg = options ?? BuildDefaultOptions();
            var body = new Dictionary<string, object>
            {
                ["quality"] = cfg.Quality.ToApiString(),
                ["routing_policy"] = cfg.RoutingPolicy.ToApiString(),
                ["depth_scale"] = cfg.DepthScale,
                ["fov_deg"] = cfg.FovDeg,
                ["max_grid"] = cfg.MaxGrid,
                ["discontinuity_threshold"] = cfg.DiscontinuityThreshold,
                ["smooth_iters"] = cfg.SmoothIters,
                ["isolate_foreground"] = cfg.IsolateForeground,
                ["ternary_compress"] = cfg.TernaryCompress,
                ["ternary_ecc"] = cfg.TernaryEcc
            };

            string jsonBody = JsonConvert.SerializeObject(body);
            byte[] payloadBytes = Encoding.UTF8.GetBytes(jsonBody);
            string url = $"{ActiveBaseUrl}/api/v1/samples/{Uri.EscapeDataString(sampleName)}/reconstruct";

            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            using (UnityWebRequest req = new UnityWebRequest(url, UnityWebRequest.kHttpVerbPOST))
            {
                req.uploadHandler = new UploadHandlerRaw(payloadBytes);
                req.downloadHandler = new DownloadHandlerBuffer();
                req.SetRequestHeader("Content-Type", "application/json");
                req.timeout = requestTimeoutSeconds;

                UnityWebRequest.Result result = await SendWebRequestAsync(req, linked.Token);
                if (result != UnityWebRequest.Result.Success)
                {
                    NotifyError($"Sample reconstruction failed ({req.responseCode}): {req.error} {req.downloadHandler?.text}");
                    return null;
                }

                ReconstructResponseDto response = JsonConvert.DeserializeObject<ReconstructResponseDto>(req.downloadHandler.text);
                if (response != null)
                {
                    IsConnected = true;
                    HandleCompletedReconstruction(response);
                }

                return response;
            }
        }

        /// <summary>
        /// GET /api/v1/jobs/{jobId}/files/{jobId}.glb — downloads raw binary glTF 2.0 (.glb) bytes.
        /// </summary>
        public async Task<byte[]> DownloadJobGlbAsync(string jobId, string explicitUrl = null, CancellationToken ct = default)
        {
            string url = !string.IsNullOrWhiteSpace(explicitUrl)
                ? ResolveUrl(explicitUrl)
                : BuildGlbUrl(jobId);

            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            using (UnityWebRequest req = UnityWebRequest.Get(url))
            {
                req.timeout = requestTimeoutSeconds;
                UnityWebRequest.Result result = await SendWebRequestAsync(req, linked.Token);
                if (result != UnityWebRequest.Result.Success)
                {
                    NotifyError($"GLB download failed ({req.responseCode}) from {url}: {req.error}");
                    return null;
                }

                return req.downloadHandler.data;
            }
        }

        /// <summary>
        /// Downloads an image artifact (albedo/depth/normal preview) as a Unity Texture2D.
        /// </summary>
        public async Task<Texture2D> DownloadTextureAsync(string relativeOrAbsoluteUrl, CancellationToken ct = default)
        {
            string url = ResolveUrl(relativeOrAbsoluteUrl);
            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            using (UnityWebRequest req = UnityWebRequestTexture.GetTexture(url))
            {
                req.timeout = 30;
                UnityWebRequest.Result result = await SendWebRequestAsync(req, linked.Token);
                if (result != UnityWebRequest.Result.Success)
                {
                    NotifyError($"Texture download failed ({req.responseCode}) from {url}: {req.error}");
                    return null;
                }

                return DownloadHandlerTexture.GetContent(req);
            }
        }

        /// <summary>
        /// Sends a JSON command frame over the /ws/unity WebSocket stream.
        /// </summary>
        public async Task SendWebSocketCommandAsync(string command, object payload = null, CancellationToken ct = default)
        {
            if (!IsWebSocketConnected)
            {
                return;
            }

            var envelope = new Dictionary<string, object>
            {
                ["command"] = command,
                ["payload"] = payload
            };

            string json = JsonConvert.SerializeObject(envelope);
            byte[] bytes = Encoding.UTF8.GetBytes(json);

            using (CancellationTokenSource linked = CreateLinkedCts(ct))
            {
                await _webSocket.SendAsync(
                    new ArraySegment<byte>(bytes),
                    WebSocketMessageType.Text,
                    true,
                    linked.Token);
            }
        }

        private async Task InitializeConnectionAsync(CancellationToken ct)
        {
            await GetHealthAsync(ct);
            await GetNodesAsync(ct);

            if (connectWebSocketOnStart && !ct.IsCancellationRequested)
            {
                _ = Task.Run(() => RunWebSocketLoopAsync(ct), ct);
            }
        }

        private async Task PollNodesSilentlyAsync(CancellationToken ct)
        {
            _pollInFlight = true;
            try
            {
                await GetNodesAsync(ct);
            }
            catch (OperationCanceledException)
            {
                // Expected during shutdown.
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[TernaryApiClient] Node poll warning: {ex.Message}", this);
            }
            finally
            {
                _pollInFlight = false;
            }
        }

        private async Task RunWebSocketLoopAsync(CancellationToken ct)
        {
            byte[] receiveBuffer = new byte[16 * 1024];

            while (!ct.IsCancellationRequested)
            {
                ClientWebSocket socket = null;
                try
                {
                    socket = new ClientWebSocket();
                    socket.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);
                    _webSocket = socket;

                    Uri wsUri = BuildWebSocketUri(ActiveBaseUrl, "/ws/unity");
                    await socket.ConnectAsync(wsUri, ct);

                    EnqueueMainThread(() =>
                    {
                        IsConnected = true;
                        OnWebSocketStateChanged?.Invoke(true);
                    });

                    using (MemoryStream messageBuffer = new MemoryStream())
                    {
                        while (socket.State == WebSocketState.Open && !ct.IsCancellationRequested)
                        {
                            messageBuffer.SetLength(0);
                            WebSocketReceiveResult result;

                            do
                            {
                                result = await socket.ReceiveAsync(new ArraySegment<byte>(receiveBuffer), ct);
                                if (result.MessageType == WebSocketMessageType.Close)
                                {
                                    await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "Closing", ct);
                                    break;
                                }

                                if (result.Count > 0)
                                {
                                    messageBuffer.Write(receiveBuffer, 0, result.Count);
                                }
                            }
                            while (!result.EndOfMessage);

                            if (result.MessageType == WebSocketMessageType.Close)
                            {
                                break;
                            }

                            if (result.MessageType == WebSocketMessageType.Text && messageBuffer.Length > 0)
                            {
                                string text = Encoding.UTF8.GetString(messageBuffer.GetBuffer(), 0, (int)messageBuffer.Length);
                                EnqueueMainThread(() => ProcessWebSocketMessage(text));
                            }
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    string message = ex.Message;
                    EnqueueMainThread(() => Debug.LogWarning($"[TernaryApiClient] WebSocket disconnected: {message}", this));
                }
                finally
                {
                    if (_webSocket == socket)
                    {
                        _webSocket = null;
                    }

                    socket?.Dispose();
                    EnqueueMainThread(() => OnWebSocketStateChanged?.Invoke(false));
                }

                if (!ct.IsCancellationRequested)
                {
                    try
                    {
                        await Task.Delay(TimeSpan.FromSeconds(Mathf.Max(1.0f, wsReconnectDelaySeconds)), ct);
                    }
                    catch (OperationCanceledException)
                    {
                        break;
                    }
                }
            }
        }

        private void ProcessWebSocketMessage(string rawJson)
        {
            if (string.IsNullOrWhiteSpace(rawJson))
            {
                return;
            }

            try
            {
                JObject obj = JObject.Parse(rawJson);

                // Direct ClusterSnapshot or telemetry wrapper
                if (obj["nodes"] != null && obj["event"] == null)
                {
                    ClusterSnapshotDto snapshot = obj.ToObject<ClusterSnapshotDto>();
                    if (snapshot != null)
                    {
                        LatestClusterSnapshot = snapshot;
                        OnClusterUpdated?.Invoke(snapshot);
                    }
                    return;
                }

                string eventName = obj.Value<string>("event") ?? obj.Value<string>("type") ?? string.Empty;
                if (string.IsNullOrEmpty(eventName))
                {
                    return;
                }

                if (string.Equals(eventName, "connected", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(eventName, "telemetry", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(eventName, "cluster_snapshot", StringComparison.OrdinalIgnoreCase))
                {
                    JToken clusterToken = obj["cluster"] ?? obj["payload"] ?? obj["data"];
                    if (clusterToken != null && clusterToken.Type == JTokenType.Object)
                    {
                        ClusterSnapshotDto snapshot = clusterToken.ToObject<ClusterSnapshotDto>();
                        if (snapshot != null)
                        {
                            LatestClusterSnapshot = snapshot;
                            OnClusterUpdated?.Invoke(snapshot);
                        }
                    }
                    return;
                }

                if (string.Equals(eventName, "reconstruct_result", StringComparison.OrdinalIgnoreCase))
                {
                    JToken resultToken = obj["result"] ?? obj["payload"];
                    if (resultToken != null && resultToken.Type == JTokenType.Object)
                    {
                        ReconstructResponseDto reconstructResult = resultToken.ToObject<ReconstructResponseDto>();
                        if (reconstructResult != null && !string.IsNullOrEmpty(reconstructResult.JobId))
                        {
                            HandleCompletedReconstruction(reconstructResult);
                        }
                    }
                    return;
                }

                if (string.Equals(eventName, "node_state_changed", StringComparison.OrdinalIgnoreCase))
                {
                    JToken nodeToken = obj["payload"];
                    if (nodeToken != null && nodeToken.Type == JTokenType.Object && LatestClusterSnapshot != null)
                    {
                        NodeStatusDto updatedNode = nodeToken.ToObject<NodeStatusDto>();
                        if (updatedNode != null && !string.IsNullOrEmpty(updatedNode.NodeId))
                        {
                            bool replaced = false;
                            for (int i = 0; i < LatestClusterSnapshot.Nodes.Count; i++)
                            {
                                if (string.Equals(LatestClusterSnapshot.Nodes[i].NodeId, updatedNode.NodeId, StringComparison.OrdinalIgnoreCase))
                                {
                                    LatestClusterSnapshot.Nodes[i] = updatedNode;
                                    replaced = true;
                                    break;
                                }
                            }
                            if (!replaced)
                            {
                                LatestClusterSnapshot.Nodes.Add(updatedNode);
                            }
                            OnClusterUpdated?.Invoke(LatestClusterSnapshot);
                        }
                    }
                }

                JobEventDto jobEvent = new JobEventDto
                {
                    Event = eventName,
                    JobId = obj.Value<string>("job_id"),
                    Timestamp = obj.Value<string>("timestamp"),
                    Payload = obj["payload"] as JObject
                };

                OnJobEvent?.Invoke(jobEvent);

                if (string.Equals(eventName, "job_completed", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(eventName, "mesh_ready", StringComparison.OrdinalIgnoreCase))
                {
                    ReconstructResponseDto reconstruct = jobEvent.Payload != null
                        ? jobEvent.Payload.ToObject<ReconstructResponseDto>()
                        : null;

                    if (reconstruct != null && !string.IsNullOrEmpty(reconstruct.JobId))
                    {
                        HandleCompletedReconstruction(reconstruct);
                    }
                    else if (!string.IsNullOrEmpty(jobEvent.JobId))
                    {
                        string glbUrl = jobEvent.Payload?.Value<string>("glb_url")
                            ?? jobEvent.Payload?["urls"]?.Value<string>("glb");
                        string resolved = string.IsNullOrEmpty(glbUrl) ? BuildGlbUrl(jobEvent.JobId) : ResolveUrl(glbUrl);
                        OnMeshReady?.Invoke(jobEvent.JobId, resolved);
                    }
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[TernaryApiClient] Failed to parse WebSocket frame: {ex.Message}", this);
            }
        }

        private void HandleCompletedReconstruction(ReconstructResponseDto response)
        {
            LatestReconstruction = response;
            OnReconstructionCompleted?.Invoke(response);

            if (!string.IsNullOrEmpty(response.JobId) &&
                string.Equals(response.Status, "completed", StringComparison.OrdinalIgnoreCase))
            {
                string glbUrl = ResolveUrl(response.GetGlbRelativeOrAbsoluteUrl());
                OnMeshReady?.Invoke(response.JobId, glbUrl);
            }
        }

        private static ClusterSnapshotDto ParseClusterSnapshot(string json)
        {
            string trimmed = json.TrimStart();
            if (trimmed.StartsWith("["))
            {
                List<NodeStatusDto> nodes = JsonConvert.DeserializeObject<List<NodeStatusDto>>(json);
                return new ClusterSnapshotDto
                {
                    Nodes = nodes ?? new List<NodeStatusDto>()
                };
            }

            return JsonConvert.DeserializeObject<ClusterSnapshotDto>(json);
        }

        private async Task<string> GetStringAsync(string url, int timeoutSeconds, CancellationToken ct)
        {
            using (UnityWebRequest req = UnityWebRequest.Get(url))
            {
                req.timeout = timeoutSeconds;
                UnityWebRequest.Result result = await SendWebRequestAsync(req, ct);
                if (result != UnityWebRequest.Result.Success)
                {
                    return null;
                }

                return req.downloadHandler.text;
            }
        }

        private static Task<UnityWebRequest.Result> SendWebRequestAsync(UnityWebRequest request, CancellationToken ct)
        {
            var tcs = new TaskCompletionSource<UnityWebRequest.Result>(TaskCreationOptions.RunContinuationsAsynchronously);
            UnityWebRequestAsyncOperation operation = request.SendWebRequest();

            CancellationTokenRegistration registration = default;
            if (ct.CanBeCanceled)
            {
                registration = ct.Register(() =>
                {
                    if (!operation.isDone)
                    {
                        request.Abort();
                    }
                    tcs.TrySetCanceled(ct);
                });
            }

            operation.completed += _ =>
            {
                registration.Dispose();
                if (!tcs.Task.IsCompleted)
                {
                    tcs.TrySetResult(request.result);
                }
            };

            return tcs.Task;
        }

        private void EnqueueMainThread(Action action)
        {
            if (action != null)
            {
                _mainThreadQueue.Enqueue(action);
            }
        }

        private void NotifyError(string message)
        {
            Debug.LogError($"[TernaryApiClient] {message}", this);
            OnError?.Invoke(message);
        }

        private CancellationTokenSource CreateLinkedCts(CancellationToken external)
        {
            if (_lifetimeCts == null)
            {
                return CancellationTokenSource.CreateLinkedTokenSource(external);
            }

            return external.CanBeCanceled
                ? CancellationTokenSource.CreateLinkedTokenSource(_lifetimeCts.Token, external)
                : CancellationTokenSource.CreateLinkedTokenSource(_lifetimeCts.Token);
        }

        private static string NormalizeUrl(string url)
        {
            if (string.IsNullOrWhiteSpace(url))
            {
                return "http://cyberpowerpc:8080";
            }

            return url.Trim().TrimEnd('/');
        }

        private static Uri BuildWebSocketUri(string httpBaseUrl, string path)
        {
            string normalized = NormalizeUrl(httpBaseUrl);
            if (normalized.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                normalized = "wss://" + normalized.Substring("https://".Length);
            }
            else if (normalized.StartsWith("http://", StringComparison.OrdinalIgnoreCase))
            {
                normalized = "ws://" + normalized.Substring("http://".Length);
            }
            else if (!normalized.StartsWith("ws://", StringComparison.OrdinalIgnoreCase) &&
                     !normalized.StartsWith("wss://", StringComparison.OrdinalIgnoreCase))
            {
                normalized = "ws://" + normalized;
            }

            return new Uri(normalized + path);
        }

        private void DisposeWebSocket()
        {
            if (_webSocket == null)
            {
                return;
            }

            try
            {
                _webSocket.Abort();
                _webSocket.Dispose();
            }
            catch (Exception)
            {
                // Ignore teardown races on exit.
            }
            finally
            {
                _webSocket = null;
            }
        }
    }
}
