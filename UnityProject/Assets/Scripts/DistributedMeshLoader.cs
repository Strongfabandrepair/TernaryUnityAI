using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;
#if !TERNARY_NO_GLTFAST
using GLTFast;
#endif

namespace TernaryUnityAI
{
    /// <summary>
    /// Material visualization modes supported on reconstructed 3D meshes.
    /// </summary>
    public enum MeshShaderMode
    {
        PBR,
        Holographic,
        Toon
    }

    /// <summary>
    /// Loads reconstructed .glb meshes asynchronously from the distributed backend using
    /// Unity glTFast (with a procedural depth-discontinuity mesh fallback), applies
    /// VR-comfortable auto-centering/scaling, and switches between PBR, HolographicURP, and ToonURP.
    /// </summary>
    public class DistributedMeshLoader : MonoBehaviour
    {
        [Header("Cluster Integration")]
        [SerializeField] private TernaryApiClient apiClient;
        [SerializeField] private bool autoLoadOnMeshReady = true;

        [Header("Stage & VR Comfort Sizing")]
        [SerializeField] private Transform meshContainer;
        [Tooltip("Maximum bounding-box extent in meters for comfortable Meta Quest 3 inspection.")]
        [SerializeField, Range(0.2f, 2.5f)] private float targetMaxExtentMeters = 0.85f;
        [SerializeField] private Vector3 stageLocalOffset = Vector3.zero;
        [SerializeField] private bool addBoxColliderForXRGrab = true;

        [Header("Stylized URP Shader Materials")]
        [SerializeField] private MeshShaderMode activeShaderMode = MeshShaderMode.PBR;
        [SerializeField] private Material holographicMaterialTemplate;
        [SerializeField] private Material toonMaterialTemplate;

        [Header("Procedural Fallback Defaults")]
        [SerializeField, Range(32, 256)] private int fallbackGridResolution = 128;
        [SerializeField, Range(0.2f, 3.0f)] private float fallbackDepthScale = 1.15f;
        [SerializeField, Range(0.01f, 0.4f)] private float fallbackDiscontinuityThreshold = 0.08f;

        private static readonly int BaseMapId = Shader.PropertyToID("_BaseMap");
        private static readonly int MainTexId = Shader.PropertyToID("_MainTex");

        private readonly Dictionary<Renderer, Material[]> _originalPbrMaterials = new Dictionary<Renderer, Material[]>();
        private readonly List<Material> _runtimeMaterials = new List<Material>();
        private CancellationTokenSource _loadCts;
        private GameObject _currentMeshRoot;
        private Mesh _proceduralMesh;
#if !TERNARY_NO_GLTFAST
        private GltfImport _activeGltfImport;
#endif

        public GameObject CurrentMeshRoot => _currentMeshRoot;
        public MeshShaderMode ActiveShaderMode => activeShaderMode;
        public bool IsLoading { get; private set; }
        public string LastLoadedJobId { get; private set; }

        public event Action<GameObject, string> OnMeshLoaded;
        public event Action<MeshShaderMode> OnShaderModeChanged;
        public event Action<string> OnLoadFailed;

        private void Awake()
        {
            if (meshContainer == null)
            {
                meshContainer = transform;
            }
        }

        private void OnEnable()
        {
            if (apiClient != null)
            {
                apiClient.OnMeshReady += HandleApiMeshReady;
            }
        }

        private void OnDisable()
        {
            if (apiClient != null)
            {
                apiClient.OnMeshReady -= HandleApiMeshReady;
            }
        }

        private void OnDestroy()
        {
            CancelActiveLoad();
            ClearCurrentMesh();
        }

        /// <summary>
        /// Downloads and instantiates a .glb asset from the distributed cluster by job ID or explicit URL.
        /// </summary>
        public async Task<bool> LoadGlbFromServerAsync(string jobId, string explicitUrl = null)
        {
            if (apiClient == null)
            {
                NotifyFailure("TernaryApiClient reference is missing on DistributedMeshLoader.");
                return false;
            }

            CancelActiveLoad();
            _loadCts = new CancellationTokenSource();
            CancellationToken ct = _loadCts.Token;
            IsLoading = true;

            try
            {
                string resolvedUrl = !string.IsNullOrWhiteSpace(explicitUrl)
                    ? apiClient.ResolveUrl(explicitUrl)
                    : apiClient.BuildGlbUrl(jobId);

                byte[] glbBytes = await apiClient.DownloadJobGlbAsync(jobId, resolvedUrl, ct);
                if (ct.IsCancellationRequested)
                {
                    return false;
                }

                if (glbBytes == null || glbBytes.Length == 0)
                {
                    NotifyFailure($"Downloaded empty .glb payload for job '{jobId}'.");
                    return false;
                }

                bool instantiated = await LoadGlbBytesAsync(glbBytes, resolvedUrl, jobId, ct);
                if (!instantiated)
                {
                    // Automatic graceful fallback: attempt depth + albedo procedural mesh from server artifacts
                    bool fallbackOk = await TryLoadProceduralFallbackFromJobAsync(jobId, ct);
                    if (!fallbackOk)
                    {
                        NotifyFailure($"Failed to instantiate .glb and procedural fallback for job '{jobId}'.");
                        return false;
                    }
                }

                return true;
            }
            catch (OperationCanceledException)
            {
                return false;
            }
            catch (Exception ex)
            {
                NotifyFailure($"Exception loading job '{jobId}': {ex.Message}");
                return false;
            }
            finally
            {
                IsLoading = false;
            }
        }

        /// <summary>
        /// Instantiates a glTF 2.0 binary (.glb) buffer directly into the VR inspection stage.
        /// </summary>
        public async Task<bool> LoadGlbBytesAsync(
            byte[] glbBytes,
            string sourceUri = "http://localhost/model.glb",
            string jobId = "local",
            CancellationToken ct = default)
        {
            if (glbBytes == null || glbBytes.Length < 12)
            {
                return false;
            }

#if !TERNARY_NO_GLTFAST
            GltfImport gltf = new GltfImport();
            Uri parsedUri = Uri.TryCreate(sourceUri, UriKind.Absolute, out Uri validUri) ? validUri : null;

            bool loaded = await gltf.LoadGltfBinary(glbBytes, parsedUri, cancellationToken: ct);
            if (!loaded || ct.IsCancellationRequested)
            {
                gltf.Dispose();
                return false;
            }

            ClearCurrentMesh();

            GameObject root = new GameObject($"ReconstructedMesh_{jobId}");
            root.transform.SetParent(meshContainer, false);

            bool instantiated = await gltf.InstantiateMainSceneAsync(root.transform, ct);
            if (!instantiated || ct.IsCancellationRequested)
            {
                Destroy(root);
                gltf.Dispose();
                return false;
            }

            _activeGltfImport = gltf;
            FinalizeLoadedMesh(root, jobId);
            return true;
#else
            await Task.Yield();
            Debug.LogWarning("[DistributedMeshLoader] TERNARY_NO_GLTFAST is defined; skipping glTFast binary import.", this);
            return false;
#endif
        }

        /// <summary>
        /// Procedural fallback mesh generator from paired albedo + depth Texture2D maps.
        /// Applies balanced-ternary depth-cliff triangle culling to avoid stretched background silhouettes.
        /// </summary>
        public GameObject BuildProceduralDepthMesh(
            Texture2D albedoTexture,
            Texture2D depthTexture,
            string jobId = "procedural",
            float? depthScaleOverride = null,
            int? gridResolutionOverride = null,
            float? discontinuityOverride = null)
        {
            if (depthTexture == null)
            {
                NotifyFailure("BuildProceduralDepthMesh requires a non-null depthTexture.");
                return null;
            }

            float scale = depthScaleOverride ?? fallbackDepthScale;
            int grid = Mathf.Clamp(gridResolutionOverride ?? fallbackGridResolution, 16, 256);
            float threshold = discontinuityOverride ?? fallbackDiscontinuityThreshold;

            int cols = grid;
            float aspect = (float)depthTexture.width / Mathf.Max(1, depthTexture.height);
            int rows = Mathf.Clamp(Mathf.RoundToInt(grid / Mathf.Max(0.25f, aspect)), 16, 256);

            int vertexCount = cols * rows;
            Vector3[] vertices = new Vector3[vertexCount];
            Vector2[] uvs = new Vector2[vertexCount];
            Color32[] colors = new Color32[vertexCount];
            float[] depthSamples = new float[vertexCount];

            for (int y = 0; y < rows; y++)
            {
                float v = (float)y / (rows - 1);
                for (int x = 0; x < cols; x++)
                {
                    float u = (float)x / (cols - 1);
                    int idx = y * cols + x;

                    float depth = depthTexture.GetPixelBilinear(u, v).grayscale;
                    depthSamples[idx] = depth;

                    float px = (u - 0.5f) * aspect;
                    float py = v - 0.5f;
                    float pz = (0.5f - depth) * scale;

                    vertices[idx] = new Vector3(px, py, pz);
                    uvs[idx] = new Vector2(u, v);
                    colors[idx] = albedoTexture != null
                        ? (Color32)albedoTexture.GetPixelBilinear(u, v)
                        : new Color32(230, 240, 255, 255);
                }
            }

            List<int> triangles = new List<int>((cols - 1) * (rows - 1) * 6);
            for (int y = 0; y < rows - 1; y++)
            {
                for (int x = 0; x < cols - 1; x++)
                {
                    int bl = y * cols + x;
                    int br = bl + 1;
                    int tl = bl + cols;
                    int tr = tl + 1;

                    float dBL = depthSamples[bl];
                    float dBR = depthSamples[br];
                    float dTL = depthSamples[tl];
                    float dTR = depthSamples[tr];

                    // Balanced-ternary depth discontinuity edge culling (skip stretched depth cliffs)
                    if (Mathf.Abs(dBL - dTL) <= threshold &&
                        Mathf.Abs(dTL - dTR) <= threshold &&
                        Mathf.Abs(dBL - dTR) <= threshold)
                    {
                        triangles.Add(bl);
                        triangles.Add(tl);
                        triangles.Add(tr);
                    }

                    if (Mathf.Abs(dBL - dTR) <= threshold &&
                        Mathf.Abs(dTR - dBR) <= threshold &&
                        Mathf.Abs(dBL - dBR) <= threshold)
                    {
                        triangles.Add(bl);
                        triangles.Add(tr);
                        triangles.Add(br);
                    }
                }
            }

            ClearCurrentMesh();

            Mesh mesh = new Mesh
            {
                name = $"TernaryDepthMesh_{jobId}",
                indexFormat = vertexCount > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16
            };
            mesh.SetVertices(vertices);
            mesh.SetUVs(0, uvs);
            mesh.SetColors(colors);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            _proceduralMesh = mesh;

            GameObject root = new GameObject($"ProceduralMesh_{jobId}");
            root.transform.SetParent(meshContainer, false);

            MeshFilter filter = root.AddComponent<MeshFilter>();
            filter.sharedMesh = mesh;

            MeshRenderer renderer = root.AddComponent<MeshRenderer>();
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
            Material pbrMat = new Material(urpLit) { name = $"TernaryFallbackPBR_{jobId}" };
            if (albedoTexture != null)
            {
                if (pbrMat.HasProperty(BaseMapId)) pbrMat.SetTexture(BaseMapId, albedoTexture);
                if (pbrMat.HasProperty(MainTexId)) pbrMat.SetTexture(MainTexId, albedoTexture);
            }
            _runtimeMaterials.Add(pbrMat);
            renderer.sharedMaterial = pbrMat;

            FinalizeLoadedMesh(root, jobId);
            return root;
        }

        /// <summary>
        /// Cycles visualization between PBR -> HolographicURP -> ToonURP.
        /// </summary>
        public MeshShaderMode CycleShaderMode()
        {
            MeshShaderMode next = (MeshShaderMode)(((int)activeShaderMode + 1) % 3);
            SetShaderMode(next);
            return next;
        }

        /// <summary>
        /// Applies PBR, HolographicURP, or ToonURP material overrides while preserving albedo textures.
        /// </summary>
        public void SetShaderMode(MeshShaderMode mode)
        {
            activeShaderMode = mode;

            if (_currentMeshRoot != null)
            {
                ApplyShaderModeToCurrentMesh(mode);
            }

            OnShaderModeChanged?.Invoke(mode);
        }

        /// <summary>
        /// Re-centers and normalizes the current mesh to fit within targetMaxExtentMeters for VR comfort.
        /// </summary>
        public void CenterAndNormalizeForVR(GameObject root)
        {
            if (root == null)
            {
                return;
            }

            Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
            if (renderers.Length == 0)
            {
                return;
            }

            root.transform.localPosition = Vector3.zero;
            root.transform.localRotation = Quaternion.identity;
            root.transform.localScale = Vector3.one;

            Bounds combined = renderers[0].bounds;
            for (int i = 1; i < renderers.Length; i++)
            {
                combined.Encapsulate(renderers[i].bounds);
            }

            float maxDim = Mathf.Max(combined.size.x, Mathf.Max(combined.size.y, combined.size.z));
            float uniformScale = maxDim > 1e-4f ? targetMaxExtentMeters / maxDim : 1.0f;

            root.transform.localScale = Vector3.one * uniformScale;

            // Recompute local offset from scaled world bounds center
            Bounds scaledBounds = renderers[0].bounds;
            for (int i = 1; i < renderers.Length; i++)
            {
                scaledBounds.Encapsulate(renderers[i].bounds);
            }

            Vector3 containerWorldOrigin = meshContainer != null ? meshContainer.TransformPoint(stageLocalOffset) : stageLocalOffset;
            Vector3 worldDelta = containerWorldOrigin - scaledBounds.center;
            root.transform.position += worldDelta;

            if (addBoxColliderForXRGrab)
            {
                BoxCollider collider = root.GetComponent<BoxCollider>();
                if (collider == null)
                {
                    collider = root.AddComponent<BoxCollider>();
                }

                Bounds finalBounds = renderers[0].bounds;
                for (int i = 1; i < renderers.Length; i++)
                {
                    finalBounds.Encapsulate(renderers[i].bounds);
                }

                collider.center = root.transform.InverseTransformPoint(finalBounds.center);
                Vector3 localSize = new Vector3(
                    finalBounds.size.x / Mathf.Max(1e-4f, root.transform.lossyScale.x),
                    finalBounds.size.y / Mathf.Max(1e-4f, root.transform.lossyScale.y),
                    finalBounds.size.z / Mathf.Max(1e-4f, root.transform.lossyScale.z));
                collider.size = localSize;
            }
        }

        private void HandleApiMeshReady(string jobId, string glbUrl)
        {
            if (autoLoadOnMeshReady)
            {
                _ = LoadGlbFromServerAsync(jobId, glbUrl);
            }
        }

        private async Task<bool> TryLoadProceduralFallbackFromJobAsync(string jobId, CancellationToken ct)
        {
            if (apiClient == null || string.IsNullOrEmpty(jobId))
            {
                return false;
            }

            Texture2D albedo = await apiClient.DownloadTextureAsync($"/api/v1/jobs/{jobId}/files/albedo.png", ct);
            Texture2D depth = await apiClient.DownloadTextureAsync($"/api/v1/jobs/{jobId}/files/depth_colormap.png", ct);
            if (depth == null)
            {
                return false;
            }

            return BuildProceduralDepthMesh(albedo, depth, jobId) != null;
        }

        private void FinalizeLoadedMesh(GameObject root, string jobId)
        {
            _currentMeshRoot = root;
            LastLoadedJobId = jobId;

            CacheOriginalPbrMaterials(root);
            CenterAndNormalizeForVR(root);
            ApplyShaderModeToCurrentMesh(activeShaderMode);

            OnMeshLoaded?.Invoke(root, jobId);
        }

        private void CacheOriginalPbrMaterials(GameObject root)
        {
            _originalPbrMaterials.Clear();
            Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
            for (int i = 0; i < renderers.Length; i++)
            {
                Renderer r = renderers[i];
                _originalPbrMaterials[r] = r.sharedMaterials;
            }
        }

        private void ApplyShaderModeToCurrentMesh(MeshShaderMode mode)
        {
            if (_currentMeshRoot == null)
            {
                return;
            }

            if (mode == MeshShaderMode.PBR)
            {
                foreach (KeyValuePair<Renderer, Material[]> kvp in _originalPbrMaterials)
                {
                    if (kvp.Key != null)
                    {
                        kvp.Key.sharedMaterials = kvp.Value;
                    }
                }
                return;
            }

            Material template = mode == MeshShaderMode.Holographic
                ? holographicMaterialTemplate
                : toonMaterialTemplate;

            string shaderName = mode == MeshShaderMode.Holographic
                ? "TernaryUnityAI/HolographicURP"
                : "TernaryUnityAI/ToonURP";

            Shader fallbackShader = template == null ? Shader.Find(shaderName) : null;
            if (template == null && fallbackShader == null)
            {
                Debug.LogWarning($"[DistributedMeshLoader] Could not find shader '{shaderName}' or material template.", this);
                return;
            }

            foreach (KeyValuePair<Renderer, Material[]> kvp in _originalPbrMaterials)
            {
                Renderer renderer = kvp.Key;
                Material[] originals = kvp.Value;
                if (renderer == null || originals == null)
                {
                    continue;
                }

                Material[] overrides = new Material[originals.Length];
                for (int i = 0; i < originals.Length; i++)
                {
                    Material mat = template != null
                        ? new Material(template)
                        : new Material(fallbackShader);
                    mat.name = $"{shaderName}_Runtime_{i}";

                    Texture albedoTex = ExtractAlbedoTexture(originals[i]);
                    if (albedoTex != null && mat.HasProperty(BaseMapId))
                    {
                        mat.SetTexture(BaseMapId, albedoTex);
                    }

                    _runtimeMaterials.Add(mat);
                    overrides[i] = mat;
                }

                renderer.sharedMaterials = overrides;
            }
        }

        private static Texture ExtractAlbedoTexture(Material source)
        {
            if (source == null)
            {
                return null;
            }

            if (source.HasProperty(BaseMapId))
            {
                Texture tex = source.GetTexture(BaseMapId);
                if (tex != null) return tex;
            }

            if (source.HasProperty(MainTexId))
            {
                return source.GetTexture(MainTexId);
            }

            return null;
        }

        private void ClearCurrentMesh()
        {
            _originalPbrMaterials.Clear();

            for (int i = 0; i < _runtimeMaterials.Count; i++)
            {
                if (_runtimeMaterials[i] != null)
                {
                    Destroy(_runtimeMaterials[i]);
                }
            }
            _runtimeMaterials.Clear();

            if (_currentMeshRoot != null)
            {
                Destroy(_currentMeshRoot);
                _currentMeshRoot = null;
            }

            if (_proceduralMesh != null)
            {
                Destroy(_proceduralMesh);
                _proceduralMesh = null;
            }

#if !TERNARY_NO_GLTFAST
            if (_activeGltfImport != null)
            {
                _activeGltfImport.Dispose();
                _activeGltfImport = null;
            }
#endif
        }

        private void CancelActiveLoad()
        {
            if (_loadCts != null)
            {
                _loadCts.Cancel();
                _loadCts.Dispose();
                _loadCts = null;
            }
        }

        private void NotifyFailure(string message)
        {
            Debug.LogError($"[DistributedMeshLoader] {message}", this);
            OnLoadFailed?.Invoke(message);
        }
    }
}
