using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.XR;

namespace TernaryUnityAI
{
    /// <summary>
    /// Procedural cinematic animation modes for desktop showcases and VR-comfortable object inspection.
    /// </summary>
    public enum DepthAnimationMode
    {
        None,
        Orbit,
        ParallaxBreathing,
        DollyZoomVertigo,
        CombinedShowcase,
        TimelineDriven
    }

    /// <summary>
    /// Procedural cinematic camera & 3D mesh animator supporting smooth orbit, Hitchcock Vertigo
    /// dolly-zoom, gentle parallax breathing, and Unity Timeline (PlayableDirector) playback hooks.
    /// Automatically respects VR comfort rules by animating the stage object rather than overriding
    /// the XR HMD camera when a headset is active.
    /// </summary>
    public class DepthAnimator : MonoBehaviour
    {
        [Header("Targets")]
        [SerializeField] private Transform targetObject;
        [SerializeField] private Camera cinematicCamera;
        [SerializeField] private PlayableDirector timelineDirector;

        [Header("Mode & VR Safety")]
        [SerializeField] private DepthAnimationMode mode = DepthAnimationMode.ParallaxBreathing;
        [Tooltip("Prevents camera transforms/FOV manipulation while an XR headset is active.")]
        [SerializeField] private bool vrComfortSafeMode = true;
        [SerializeField] private bool isPaused = false;

        [Header("Orbit Settings")]
        [SerializeField, Range(-90f, 90f)] private float orbitDegreesPerSecond = 18.0f;
        [SerializeField] private float cameraOrbitRadius = 1.85f;
        [SerializeField] private float cameraOrbitElevation = 0.25f;

        [Header("Parallax Breathing Settings")]
        [SerializeField, Range(0f, 0.35f)] private float breathingAmplitudeXY = 0.045f;
        [SerializeField, Range(0f, 0.2f)] private float breathingAmplitudeZ = 0.03f;
        [SerializeField, Range(0f, 15f)] private float breathingYawDegrees = 6.5f;
        [SerializeField, Range(0.05f, 2.0f)] private float breathingFrequencyHz = 0.22f;

        [Header("Dolly Zoom (Vertigo) Settings")]
        [SerializeField, Range(0.6f, 4.0f)] private float dollyMinDistance = 1.15f;
        [SerializeField, Range(1.0f, 6.0f)] private float dollyMaxDistance = 3.10f;
        [SerializeField, Range(0.05f, 1.0f)] private float dollyFrequencyHz = 0.16f;
        [SerializeField, Range(18f, 95f)] private float minFovDegrees = 22f;
        [SerializeField, Range(30f, 110f)] private float maxFovDegrees = 82f;

        private Vector3 _baseTargetPosition;
        private Quaternion _baseTargetRotation;
        private Vector3 _baseCameraOffset;
        private float _baseCameraFov = 55f;
        private float _frustumHeightAtTarget = 1.5f;
        private float _phaseTime;
        private bool _initialized;

        public DepthAnimationMode Mode => mode;
        public bool IsPaused => isPaused;

        private void Awake()
        {
            if (targetObject == null)
            {
                targetObject = transform;
            }

            if (cinematicCamera == null)
            {
                cinematicCamera = Camera.main;
            }

            CaptureBaselinePose();
        }

        private void OnEnable()
        {
            if (timelineDirector != null)
            {
                timelineDirector.stopped += HandleTimelineStopped;
            }
        }

        private void OnDisable()
        {
            if (timelineDirector != null)
            {
                timelineDirector.stopped -= HandleTimelineStopped;
            }
        }

        private void Update()
        {
            if (isPaused || mode == DepthAnimationMode.None || mode == DepthAnimationMode.TimelineDriven)
            {
                return;
            }

            if (targetObject == null)
            {
                return;
            }

            if (!_initialized)
            {
                CaptureBaselinePose();
            }

            _phaseTime += Time.deltaTime;
            bool allowCameraMotion = CanAnimateCamera();

            switch (mode)
            {
                case DepthAnimationMode.Orbit:
                    ApplyOrbit(allowCameraMotion);
                    break;
                case DepthAnimationMode.ParallaxBreathing:
                    ApplyParallaxBreathing(allowCameraMotion);
                    break;
                case DepthAnimationMode.DollyZoomVertigo:
                    ApplyDollyZoom(allowCameraMotion);
                    break;
                case DepthAnimationMode.CombinedShowcase:
                    ApplyCombinedShowcase(allowCameraMotion);
                    break;
            }
        }

        /// <summary>
        /// Captures the current target and camera transforms as the neutral animation anchor.
        /// Call this after manually repositioning the mesh in XR.
        /// </summary>
        public void CaptureBaselinePose()
        {
            if (targetObject == null)
            {
                return;
            }

            _baseTargetPosition = targetObject.localPosition;
            _baseTargetRotation = targetObject.localRotation;

            if (cinematicCamera != null)
            {
                _baseCameraFov = Mathf.Clamp(cinematicCamera.fieldOfView, minFovDegrees, maxFovDegrees);
                _baseCameraOffset = cinematicCamera.transform.position - targetObject.position;
                float dist = _baseCameraOffset.magnitude;
                if (dist < 0.25f)
                {
                    _baseCameraOffset = new Vector3(0f, cameraOrbitElevation, -cameraOrbitRadius);
                    dist = _baseCameraOffset.magnitude;
                }

                _frustumHeightAtTarget = 2.0f * dist * Mathf.Tan(_baseCameraFov * 0.5f * Mathf.Deg2Rad);
            }

            _initialized = true;
        }

        public void SetMode(DepthAnimationMode newMode)
        {
            mode = newMode;
            if (newMode == DepthAnimationMode.TimelineDriven)
            {
                PlayTimeline();
            }
            else if (timelineDirector != null && timelineDirector.state == PlayState.Playing)
            {
                timelineDirector.Pause();
            }
        }

        public DepthAnimationMode CycleMode()
        {
            int nextIndex = ((int)mode + 1) % 5; // Cycles procedural modes (None..CombinedShowcase)
            SetMode((DepthAnimationMode)nextIndex);
            return mode;
        }

        public void SetPaused(bool paused)
        {
            isPaused = paused;
            if (mode == DepthAnimationMode.TimelineDriven && timelineDirector != null)
            {
                if (paused)
                {
                    timelineDirector.Pause();
                }
                else
                {
                    timelineDirector.Resume();
                }
            }
        }

        public void PlayTimeline()
        {
            if (timelineDirector == null)
            {
                return;
            }

            mode = DepthAnimationMode.TimelineDriven;
            isPaused = false;
            timelineDirector.Play();
        }

        public void StopTimelineAndResumeProcedural(DepthAnimationMode fallbackMode = DepthAnimationMode.ParallaxBreathing)
        {
            if (timelineDirector != null)
            {
                timelineDirector.Stop();
            }

            mode = fallbackMode;
            isPaused = false;
        }

        public void ScrubTimelineNormalized(float normalizedTime)
        {
            if (timelineDirector == null || timelineDirector.duration <= 0.0)
            {
                return;
            }

            double clamped = Mathf.Clamp01(normalizedTime) * timelineDirector.duration;
            timelineDirector.time = clamped;
            timelineDirector.Evaluate();
        }

        private bool CanAnimateCamera()
        {
            if (cinematicCamera == null)
            {
                return false;
            }

            if (vrComfortSafeMode && XRSettings.isDeviceActive)
            {
                return false;
            }

            return true;
        }

        private void ApplyOrbit(bool allowCameraMotion)
        {
            float angleDeg = _phaseTime * orbitDegreesPerSecond;

            if (!allowCameraMotion)
            {
                // VR-safe turntable rotation of the inspected 3D stage
                targetObject.localRotation = _baseTargetRotation * Quaternion.Euler(0f, angleDeg, 0f);
                return;
            }

            float rad = angleDeg * Mathf.Deg2Rad;
            Vector3 offset = new Vector3(
                Mathf.Sin(rad) * cameraOrbitRadius,
                cameraOrbitElevation,
                -Mathf.Cos(rad) * cameraOrbitRadius);

            cinematicCamera.transform.position = targetObject.position + offset;
            cinematicCamera.transform.LookAt(targetObject.position, Vector3.up);
        }

        private void ApplyParallaxBreathing(bool allowCameraMotion)
        {
            float w = _phaseTime * breathingFrequencyHz * Mathf.PI * 2.0f;
            float swayX = Mathf.Sin(w) * breathingAmplitudeXY;
            float swayY = Mathf.Sin(w * 2.0f) * (breathingAmplitudeXY * 0.45f);
            float swayZ = Mathf.Cos(w) * breathingAmplitudeZ;
            float yaw = Mathf.Sin(w) * breathingYawDegrees;

            if (!allowCameraMotion)
            {
                targetObject.localPosition = _baseTargetPosition + new Vector3(swayX, swayY, swayZ);
                targetObject.localRotation = _baseTargetRotation * Quaternion.Euler(swayY * 25f, yaw, 0f);
                return;
            }

            Vector3 camOffset = _baseCameraOffset + new Vector3(swayX * 2.2f, swayY * 1.8f, swayZ * 1.5f);
            cinematicCamera.transform.position = targetObject.position + camOffset;
            cinematicCamera.transform.LookAt(targetObject.position, Vector3.up);
        }

        private void ApplyDollyZoom(bool allowCameraMotion)
        {
            float t = 0.5f + 0.5f * Mathf.Sin(_phaseTime * dollyFrequencyHz * Mathf.PI * 2.0f);

            if (!allowCameraMotion)
            {
                // In XR headsets, simulate subtle depth breathing on the mesh scale/position instead of FOV warp
                float gentleZ = Mathf.Lerp(-0.08f, 0.08f, t);
                targetObject.localPosition = _baseTargetPosition + new Vector3(0f, 0f, gentleZ);
                return;
            }

            float distance = Mathf.Lerp(dollyMinDistance, dollyMaxDistance, t);
            Vector3 dir = _baseCameraOffset.sqrMagnitude > 1e-4f
                ? _baseCameraOffset.normalized
                : Vector3.back;

            cinematicCamera.transform.position = targetObject.position + dir * distance;
            cinematicCamera.transform.LookAt(targetObject.position, Vector3.up);

            float computedFov = 2.0f * Mathf.Atan(_frustumHeightAtTarget * 0.5f / Mathf.Max(0.1f, distance)) * Mathf.Rad2Deg;
            cinematicCamera.fieldOfView = Mathf.Clamp(computedFov, minFovDegrees, maxFovDegrees);
        }

        private void ApplyCombinedShowcase(bool allowCameraMotion)
        {
            float w = _phaseTime * breathingFrequencyHz * Mathf.PI * 2.0f;
            float floatY = Mathf.Sin(w) * (breathingAmplitudeXY * 0.6f);

            targetObject.localPosition = _baseTargetPosition + new Vector3(0f, floatY, 0f);
            targetObject.localRotation = _baseTargetRotation * Quaternion.Euler(0f, _phaseTime * orbitDegreesPerSecond * 0.65f, 0f);

            if (allowCameraMotion)
            {
                ApplyDollyZoom(true);
            }
        }

        private void HandleTimelineStopped(PlayableDirector director)
        {
            if (mode == DepthAnimationMode.TimelineDriven)
            {
                mode = DepthAnimationMode.ParallaxBreathing;
                CaptureBaselinePose();
            }
        }
    }
}
