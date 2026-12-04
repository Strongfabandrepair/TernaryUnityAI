using System;
using System.Text;
using TMPro;
using UnityEngine;

namespace TernaryUnityAI
{
    /// <summary>
    /// VR-comfortable World-Space HUD displaying live cyberpowerpc (RTX 5070) + microdesktop (Ryzen AI NPU)
    /// telemetry, inference latency breakdown, and balanced-ternary 5-trit/byte compression metrics.
    /// Allocates zero heap memory per frame by reusing StringBuilder and TMP_Text.SetText(StringBuilder).
    /// </summary>
    public class ClusterHudOverlay : MonoBehaviour
    {
        [Header("Data Sources")]
        [SerializeField] private TernaryApiClient apiClient;
        [SerializeField] private DistributedMeshLoader meshLoader;

        [Header("TextMeshPro Labels")]
        [SerializeField] private TMP_Text headerStatusText;
        [SerializeField] private TMP_Text primaryNodeText;
        [SerializeField] private TMP_Text edgeNodeText;
        [SerializeField] private TMP_Text inferenceTimingText;
        [SerializeField] private TMP_Text ternaryCompressionText;

        [Header("VR World-Space Comfort Follow")]
        [SerializeField] private bool enableLazyHeadFollow = true;
        [SerializeField] private Transform headCamera;
        [SerializeField, Range(0.8f, 2.5f)] private float hudDistanceMeters = 1.35f;
        [SerializeField] private float hudVerticalOffsetMeters = -0.18f;
        [SerializeField, Range(10f, 50f)] private float followDeadzoneDegrees = 22f;
        [SerializeField, Range(1f, 12f)] private float followLerpSpeed = 4.5f;

        [Header("Status Colors")]
        [SerializeField] private Color onlineColor = new Color(0.13f, 0.83f, 0.93f, 1f);     // Ternary Cyan (-1)
        [SerializeField] private Color edgeHealthyColor = new Color(0.20f, 0.83f, 0.60f, 1f); // Ternary Emerald (+1)
        [SerializeField] private Color warningColor = new Color(0.98f, 0.75f, 0.14f, 1f);     // Amber
        [SerializeField] private Color offlineColor = new Color(0.96f, 0.25f, 0.37f, 1f);     // Rose

        private readonly StringBuilder _sb = new StringBuilder(256);
        private ClusterSnapshotDto _snapshot;
        private ReconstructResponseDto _latestJob;
        private MeshShaderMode _shaderMode = MeshShaderMode.PBR;
        private bool _wsConnected;
        private bool _isDirty = true;

        private void Awake()
        {
            if (headCamera == null && Camera.main != null)
            {
                headCamera = Camera.main.transform;
            }
        }

        private void OnEnable()
        {
            if (apiClient != null)
            {
                apiClient.OnClusterUpdated += HandleClusterUpdated;
                apiClient.OnReconstructionCompleted += HandleReconstructionCompleted;
                apiClient.OnWebSocketStateChanged += HandleWebSocketStateChanged;

                _snapshot = apiClient.LatestClusterSnapshot;
                _latestJob = apiClient.LatestReconstruction;
                _wsConnected = apiClient.IsWebSocketConnected;
            }

            if (meshLoader != null)
            {
                meshLoader.OnShaderModeChanged += HandleShaderModeChanged;
                _shaderMode = meshLoader.ActiveShaderMode;
            }

            _isDirty = true;
        }

        private void OnDisable()
        {
            if (apiClient != null)
            {
                apiClient.OnClusterUpdated -= HandleClusterUpdated;
                apiClient.OnReconstructionCompleted -= HandleReconstructionCompleted;
                apiClient.OnWebSocketStateChanged -= HandleWebSocketStateChanged;
            }

            if (meshLoader != null)
            {
                meshLoader.OnShaderModeChanged -= HandleShaderModeChanged;
            }
        }

        private void Update()
        {
            if (_isDirty)
            {
                _isDirty = false;
                RefreshAllLabels();
            }

            if (enableLazyHeadFollow)
            {
                UpdateLazyWorldSpaceFollow();
            }
        }

        public void ForceRefresh()
        {
            _isDirty = true;
        }

        private void HandleClusterUpdated(ClusterSnapshotDto snapshot)
        {
            _snapshot = snapshot;
            _isDirty = true;
        }

        private void HandleReconstructionCompleted(ReconstructResponseDto result)
        {
            _latestJob = result;
            _isDirty = true;
        }

        private void HandleWebSocketStateChanged(bool connected)
        {
            _wsConnected = connected;
            _isDirty = true;
        }

        private void HandleShaderModeChanged(MeshShaderMode mode)
        {
            _shaderMode = mode;
            _isDirty = true;
        }

        private void RefreshAllLabels()
        {
            RenderHeader();
            RenderNodes();
            RenderInferenceTimings();
            RenderTernaryStats();
        }

        private void RenderHeader()
        {
            if (headerStatusText == null)
            {
                return;
            }

            _sb.Clear();
            _sb.Append("TERNARY UNITY AI v2  |  ");
            _sb.Append(_wsConnected ? "LIVE WS" : (apiClient != null && apiClient.IsConnected ? "HTTP" : "OFFLINE"));
            _sb.Append("  |  SHADER: ");
            _sb.Append(_shaderMode.ToString().ToUpperInvariant());

            if (apiClient != null)
            {
                _sb.Append("  |  POLICY: ");
                _sb.Append(apiClient.RoutingPolicy.ToApiString().ToUpperInvariant());
            }

            headerStatusText.SetText(_sb);
            headerStatusText.color = _wsConnected ? onlineColor : warningColor;
        }

        private void RenderNodes()
        {
            NodeStatusDto primary = FindNodeByRoleOrId("primary", "cyberpowerpc");
            NodeStatusDto edge = FindNodeByRoleOrId("edge", "microdesktop");

            if (primaryNodeText != null)
            {
                _sb.Clear();
                if (primary == null)
                {
                    _sb.Append("PRIMARY: cyberpowerpc — Waiting for telemetry...");
                    primaryNodeText.color = warningColor;
                }
                else
                {
                    NodeMetricsDto m = primary.Metrics;
                    _sb.Append("PRIMARY: ");
                    _sb.Append(string.IsNullOrEmpty(primary.Name) ? primary.NodeId : primary.Name);
                    _sb.Append(" [");
                    _sb.Append(primary.Status.ToUpperInvariant());
                    _sb.Append("]\n");

                    if (m != null && m.GpuAvailable)
                    {
                        _sb.Append(string.IsNullOrEmpty(m.GpuName) ? "RTX 5070" : m.GpuName);
                        _sb.Append("  VRAM ");
                        _sb.Append(Mathf.RoundToInt(m.GpuVramUsedMb));
                        _sb.Append("/");
                        _sb.Append(Mathf.RoundToInt(m.GpuVramTotalMb));
                        _sb.Append(" MB");
                        if (m.GpuTemperatureC.HasValue)
                        {
                            _sb.Append("  ");
                            _sb.Append(Mathf.RoundToInt(m.GpuTemperatureC.Value));
                            _sb.Append("C");
                        }
                    }
                    else if (m != null)
                    {
                        _sb.Append("CPU ");
                        _sb.Append(Mathf.RoundToInt(m.CpuPercent));
                        _sb.Append("%  RAM ");
                        _sb.Append(m.RamUsedGb.ToString("F1"));
                        _sb.Append("/");
                        _sb.Append(m.RamTotalGb.ToString("F1"));
                        _sb.Append(" GB");
                    }

                    primaryNodeText.color = GetNodeStatusColor(primary.Status, primary.CircuitState, isEdge: false);
                }

                primaryNodeText.SetText(_sb);
            }

            if (edgeNodeText != null)
            {
                _sb.Clear();
                if (edge == null)
                {
                    _sb.Append("EDGE: microdesktop NPU — Not detected (auto-failover active)");
                    edgeNodeText.color = warningColor;
                }
                else
                {
                    NodeMetricsDto m = edge.Metrics;
                    _sb.Append("EDGE: ");
                    _sb.Append(string.IsNullOrEmpty(edge.Name) ? edge.NodeId : edge.Name);
                    _sb.Append(" [");
                    _sb.Append(edge.Status.ToUpperInvariant());
                    _sb.Append(" / ");
                    _sb.Append(edge.CircuitState);
                    _sb.Append("]\n");

                    string provider = m != null && !string.IsNullOrEmpty(m.ActiveOnnxProvider)
                        ? m.ActiveOnnxProvider
                        : "NPU/DirectML";
                    _sb.Append(provider);

                    if (edge.RttMs.HasValue)
                    {
                        _sb.Append("  RTT ");
                        _sb.Append(edge.RttMs.Value.ToString("F1"));
                        _sb.Append(" ms");
                    }

                    edgeNodeText.color = GetNodeStatusColor(edge.Status, edge.CircuitState, isEdge: true);
                }

                edgeNodeText.SetText(_sb);
            }
        }

        private void RenderInferenceTimings()
        {
            if (inferenceTimingText == null)
            {
                return;
            }

            _sb.Clear();
            if (_latestJob == null)
            {
                _sb.Append("PIPELINE: Idle — Trigger reconstruct to stream .glb");
                inferenceTimingText.SetText(_sb);
                return;
            }

            _sb.Append("JOB ");
            _sb.Append(_latestJob.JobId);
            _sb.Append("  |  TOTAL ");
            _sb.Append(_latestJob.TotalMs.ToString("F0"));
            _sb.Append(" ms  (");
            _sb.Append(_latestJob.ExecutionMode);
            _sb.Append(")\n");

            if (_latestJob.Stages != null && _latestJob.Stages.Count > 0)
            {
                for (int i = 0; i < _latestJob.Stages.Count; i++)
                {
                    StageExecutionDto stage = _latestJob.Stages[i];
                    if (i > 0) _sb.Append("  •  ");
                    _sb.Append(stage.Stage);
                    _sb.Append(": ");
                    _sb.Append(stage.DurationMs.ToString("F0"));
                    _sb.Append("ms (");
                    _sb.Append(stage.NodeId);
                    _sb.Append(")");
                }
                _sb.Append("\n");
            }

            _sb.Append("MESH: ");
            _sb.Append(_latestJob.VertexCount);
            _sb.Append(" verts  /  ");
            _sb.Append(_latestJob.FaceCount);
            _sb.Append(" tris  (culled ");
            _sb.Append(_latestJob.CulledFaces);
            _sb.Append(")");

            if (_latestJob.FailoverTriggered)
            {
                _sb.Append("  [FAILOVER]");
            }

            inferenceTimingText.SetText(_sb);
        }

        private void RenderTernaryStats()
        {
            if (ternaryCompressionText == null)
            {
                return;
            }

            _sb.Clear();
            TernaryCodecStatsDto codec = _latestJob?.TernaryCodec;
            if (codec == null || !codec.Enabled)
            {
                _sb.Append("TERNARY CODEC: 5-trit/byte balanced {-1, 0, +1} ready");
                ternaryCompressionText.SetText(_sb);
                return;
            }

            _sb.Append("TERNARY 5-TRIT/BYTE: ");
            _sb.Append(codec.CompressionRatio.ToString("F1"));
            _sb.Append("x  (");
            _sb.Append(codec.PackedBytes / 1024f < 1f ? codec.PackedBytes : Mathf.RoundToInt(codec.PackedBytes / 1024f));
            _sb.Append(codec.PackedBytes / 1024f < 1f ? " B" : " KB");
            _sb.Append(" vs ");
            _sb.Append(Mathf.RoundToInt(codec.OrigBytes / 1024f));
            _sb.Append(" KB)  |  PSNR ");
            _sb.Append(codec.PsnrDb.ToString("F1"));
            _sb.Append(" dB");

            if (codec.EccEnabled)
            {
                _sb.Append("  |  SECDED ECC");
            }

            ternaryCompressionText.SetText(_sb);
            ternaryCompressionText.color = onlineColor;
        }

        private NodeStatusDto FindNodeByRoleOrId(string role, string nodeId)
        {
            if (_snapshot == null || _snapshot.Nodes == null)
            {
                return null;
            }

            for (int i = 0; i < _snapshot.Nodes.Count; i++)
            {
                NodeStatusDto node = _snapshot.Nodes[i];
                if (string.Equals(node.NodeId, nodeId, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(node.Role, role, StringComparison.OrdinalIgnoreCase))
                {
                    return node;
                }
            }

            return null;
        }

        private Color GetNodeStatusColor(string status, string circuitState, bool isEdge)
        {
            if (string.Equals(status, "offline", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(circuitState, "OPEN", StringComparison.OrdinalIgnoreCase))
            {
                return offlineColor;
            }

            if (string.Equals(status, "degraded", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(circuitState, "HALF_OPEN", StringComparison.OrdinalIgnoreCase))
            {
                return warningColor;
            }

            return isEdge ? edgeHealthyColor : onlineColor;
        }

        private void UpdateLazyWorldSpaceFollow()
        {
            if (headCamera == null)
            {
                return;
            }

            Vector3 flatForward = headCamera.forward;
            flatForward.y = 0f;
            if (flatForward.sqrMagnitude < 1e-4f)
            {
                return;
            }
            flatForward.Normalize();

            Vector3 toHud = transform.position - headCamera.position;
            toHud.y = 0f;
            float angle = toHud.sqrMagnitude > 1e-4f
                ? Vector3.Angle(flatForward, toHud.normalized)
                : 180f;

            if (angle > followDeadzoneDegrees)
            {
                Vector3 targetPos = headCamera.position
                    + flatForward * hudDistanceMeters
                    + Vector3.up * hudVerticalOffsetMeters;
                transform.position = Vector3.Lerp(transform.position, targetPos, Time.unscaledDeltaTime * followLerpSpeed);
            }

            Vector3 lookDir = transform.position - headCamera.position;
            lookDir.y = 0f;
            if (lookDir.sqrMagnitude > 1e-4f)
            {
                Quaternion targetRot = Quaternion.LookRotation(lookDir.normalized, Vector3.up);
                transform.rotation = Quaternion.Slerp(transform.rotation, targetRot, Time.unscaledDeltaTime * followLerpSpeed);
            }
        }
    }
}
