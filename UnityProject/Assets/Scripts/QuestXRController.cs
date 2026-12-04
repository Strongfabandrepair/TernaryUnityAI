using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Events;
using UnityEngine.XR;
using UnityEngine.XR.Hands;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace TernaryUnityAI
{
    /// <summary>
    /// Meta Quest 3 OpenXR & XR Hands interaction controller.
    /// Supports hand-tracking pinch-to-rotate, two-hand pinch-to-scale, proximity grab-to-reposition,
    /// Touch controller grip/trigger actions, snap-turn comfort defaults, and comfort vignette control.
    /// Designed for zero per-frame GC allocations in Update().
    /// </summary>
    public class QuestXRController : MonoBehaviour
    {
        [Header("Scene References")]
        [SerializeField] private Transform xrOrigin;
        [SerializeField] private Transform headCamera;
        [SerializeField] private Transform targetObject;
        [SerializeField] private DistributedMeshLoader meshLoader;
        [SerializeField] private TernaryApiClient apiClient;
        [SerializeField] private DepthAnimator depthAnimator;

        [Header("Hand Tracking (XR Hands)")]
        [SerializeField] private bool enableHandTracking = true;
        [SerializeField, Range(0.012f, 0.045f)] private float pinchEnterMeters = 0.022f;
        [SerializeField, Range(0.020f, 0.060f)] private float pinchExitMeters = 0.034f;
        [SerializeField, Range(0.15f, 1.5f)] private float grabProximityMeters = 0.55f;
        [SerializeField] private float handRotateSensitivity = 220f;

        [Header("Manipulation Limits")]
        [SerializeField, Range(0.1f, 1.0f)] private float minScale = 0.25f;
        [SerializeField, Range(1.0f, 5.0f)] private float maxScale = 3.0f;
        [SerializeField, Range(4f, 30f)] private float followSmoothing = 14f;
        [SerializeField] private float thumbstickRotateSpeed = 95f;
        [SerializeField] private float thumbstickScaleSpeed = 0.85f;

        [Header("VR Comfort Defaults")]
        [SerializeField] private bool snapTurnEnabled = true;
        [SerializeField, Range(15f, 60f)] private float snapTurnAngleDegrees = 30f;
        [SerializeField, Range(0.4f, 0.9f)] private float snapTurnDeadzone = 0.65f;
        [SerializeField, Range(0.15f, 0.8f)] private float snapTurnCooldownSeconds = 0.35f;

        [Header("Comfort Vignette (Optional)")]
        [SerializeField] private bool comfortVignetteEnabled = true;
        [SerializeField] private CanvasGroup comfortVignetteCanvasGroup;
        [SerializeField] private Material comfortVignetteMaterial;
        [SerializeField, Range(0f, 1f)] private float maxVignetteIntensity = 0.55f;
        [SerializeField] private float vignetteFadeSpeed = 7.5f;

        [Header("Trigger Actions")]
        [SerializeField] private string defaultSampleScene = "studio_sculpture";
        [SerializeField] private UnityEvent onPrimaryReconstructRequested;
        [SerializeField] private UnityEvent onShaderCycled;

        private static readonly int VignetteIntensityId = Shader.PropertyToID("_VignetteIntensity");

        private readonly List<XRHandSubsystem> _handSubsystems = new List<XRHandSubsystem>(2);
        private XRHandSubsystem _handSubsystem;
        private InputDevice _leftController;
        private InputDevice _rightController;

        // Hand pinch state
        private bool _leftPinching;
        private bool _rightPinching;
        private bool _wasTwoHandPinching;
        private bool _isHandGrabbing;
        private Vector3 _prevSinglePinchPos;
        private Vector3 _grabOffsetLocal;
        private float _twoHandInitialDistance;
        private Vector3 _twoHandInitialScale;
        private float _twoHandPrevAngle;

        // Controller state
        private bool _isControllerGrabbing;
        private XRNode _grabbingHandNode;
        private Vector3 _controllerGrabPosOffset;
        private Quaternion _controllerGrabRotOffset;
        private bool _prevLeftTrigger;
        private bool _prevRightTrigger;
        private bool _prevSecondaryButton;
        private float _nextSnapTurnTime;

        // Comfort vignette state
        private float _currentVignette;
        private float _targetVignette;

        // Neutral reset pose
        private Vector3 _defaultTargetPos;
        private Quaternion _defaultTargetRot;
        private Vector3 _defaultTargetScale;

        private void Awake()
        {
            if (headCamera == null && Camera.main != null)
            {
                headCamera = Camera.main.transform;
            }

            if (targetObject == null)
            {
                targetObject = transform;
            }

            _defaultTargetPos = targetObject.position;
            _defaultTargetRot = targetObject.rotation;
            _defaultTargetScale = targetObject.localScale;
        }

        private void OnEnable()
        {
            RefreshDevicesAndSubsystems();
            InputDevices.deviceConnected += HandleDeviceChanged;
            InputDevices.deviceDisconnected += HandleDeviceChanged;
        }

        private void OnDisable()
        {
            InputDevices.deviceConnected -= HandleDeviceChanged;
            InputDevices.deviceDisconnected -= HandleDeviceChanged;
        }

        private void Update()
        {
            _targetVignette = 0f;

            if (enableHandTracking)
            {
                UpdateHandTrackingInteraction();
            }

            UpdateControllerInteraction();
            UpdateDesktopFallbackInput();
            UpdateComfortVignette();
        }

        /// <summary>
        /// Resets the inspected 3D mesh back to its comfortable neutral position, orientation, and scale.
        /// </summary>
        public void ResetStagePose()
        {
            if (targetObject == null)
            {
                return;
            }

            if (headCamera != null && XRSettings.isDeviceActive)
            {
                Vector3 flatForward = headCamera.forward;
                flatForward.y = 0f;
                if (flatForward.sqrMagnitude < 1e-4f)
                {
                    flatForward = Vector3.forward;
                }
                flatForward.Normalize();

                targetObject.position = headCamera.position + flatForward * 1.35f + Vector3.down * 0.1f;
                targetObject.rotation = Quaternion.LookRotation(-flatForward, Vector3.up);
            }
            else
            {
                targetObject.position = _defaultTargetPos;
                targetObject.rotation = _defaultTargetRot;
            }

            targetObject.localScale = _defaultTargetScale;
            if (depthAnimator != null)
            {
                depthAnimator.CaptureBaselinePose();
            }
        }

        /// <summary>
        /// Cycles URP visualization shader (PBR -> HolographicURP -> ToonURP).
        /// </summary>
        public void TriggerCycleShader()
        {
            if (meshLoader != null)
            {
                meshLoader.CycleShaderMode();
            }

            onShaderCycled?.Invoke();
        }

        /// <summary>
        /// Requests a new distributed reconstruction job from cyberpowerpc / microdesktop.
        /// </summary>
        public void TriggerReconstruct()
        {
            if (apiClient != null)
            {
                _ = apiClient.ReconstructSampleAsync(defaultSampleScene);
            }

            onPrimaryReconstructRequested?.Invoke();
        }

        private void HandleDeviceChanged(InputDevice _)
        {
            RefreshDevicesAndSubsystems();
        }

        private void RefreshDevicesAndSubsystems()
        {
            _leftController = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
            _rightController = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);

            _handSubsystems.Clear();
            SubsystemManager.GetSubsystems(_handSubsystems);
            _handSubsystem = _handSubsystems.Count > 0 ? _handSubsystems[0] : null;
        }

        private void UpdateHandTrackingInteraction()
        {
            if (targetObject == null)
            {
                return;
            }

            if (_handSubsystem == null || !_handSubsystem.running)
            {
                _handSubsystems.Clear();
                SubsystemManager.GetSubsystems(_handSubsystems);
                if (_handSubsystems.Count > 0 && _handSubsystems[0].running)
                {
                    _handSubsystem = _handSubsystems[0];
                }
                else
                {
                    _leftPinching = false;
                    _rightPinching = false;
                    _wasTwoHandPinching = false;
                    _isHandGrabbing = false;
                    return;
                }
            }

            bool leftValid = TryEvaluatePinch(_handSubsystem.leftHand, ref _leftPinching, out Vector3 leftPinchWorld);
            bool rightValid = TryEvaluatePinch(_handSubsystem.rightHand, ref _rightPinching, out Vector3 rightPinchWorld);

            if (leftValid && rightValid && _leftPinching && _rightPinching)
            {
                _isHandGrabbing = false;
                float currentDist = Vector3.Distance(leftPinchWorld, rightPinchWorld);
                Vector3 span = rightPinchWorld - leftPinchWorld;
                float currentAngle = Mathf.Atan2(span.z, span.x) * Mathf.Rad2Deg;

                if (!_wasTwoHandPinching)
                {
                    _wasTwoHandPinching = true;
                    _twoHandInitialDistance = Mathf.Max(0.05f, currentDist);
                    _twoHandInitialScale = targetObject.localScale;
                    _twoHandPrevAngle = currentAngle;
                    PauseDepthAnimatorForManipulation(true);
                }
                else
                {
                    float scaleRatio = currentDist / Mathf.Max(0.05f, _twoHandInitialDistance);
                    float targetUniform = Mathf.Clamp(_twoHandInitialScale.x * scaleRatio, minScale, maxScale);
                    targetObject.localScale = Vector3.Lerp(
                        targetObject.localScale,
                        Vector3.one * targetUniform,
                        Time.deltaTime * followSmoothing);

                    float deltaAngle = Mathf.DeltaAngle(_twoHandPrevAngle, currentAngle);
                    targetObject.Rotate(Vector3.up, -deltaAngle, Space.World);
                    _twoHandPrevAngle = currentAngle;
                }

                return;
            }

            if (_wasTwoHandPinching)
            {
                _wasTwoHandPinching = false;
                PauseDepthAnimatorForManipulation(false);
            }

            bool singlePinch = (leftValid && _leftPinching) ^ (rightValid && _rightPinching);
            if (!singlePinch)
            {
                if (_isHandGrabbing)
                {
                    _isHandGrabbing = false;
                    PauseDepthAnimatorForManipulation(false);
                }
                return;
            }

            Vector3 pinchPos = (rightValid && _rightPinching) ? rightPinchWorld : leftPinchWorld;

            if (!_isHandGrabbing)
            {
                _isHandGrabbing = true;
                _prevSinglePinchPos = pinchPos;
                _grabOffsetLocal = targetObject.position - pinchPos;
                PauseDepthAnimatorForManipulation(true);
                return;
            }

            float distToTarget = Vector3.Distance(pinchPos, targetObject.position);
            if (distToTarget <= grabProximityMeters)
            {
                // Close proximity pinch grabs & repositions the reconstructed 3D object smoothly
                Vector3 desiredPos = pinchPos + _grabOffsetLocal;
                targetObject.position = Vector3.Lerp(targetObject.position, desiredPos, Time.deltaTime * followSmoothing);
            }
            else
            {
                // Distant pinch orbits/rotates the object smoothly like a virtual trackball
                Vector3 delta = pinchPos - _prevSinglePinchPos;
                targetObject.Rotate(Vector3.up, -delta.x * handRotateSensitivity, Space.World);
                targetObject.Rotate(Vector3.right, delta.y * handRotateSensitivity * 0.65f, Space.World);
            }

            _prevSinglePinchPos = pinchPos;
        }

        private bool TryEvaluatePinch(XRHand hand, ref bool isPinching, out Vector3 pinchWorldPos)
        {
            pinchWorldPos = Vector3.zero;
            if (!hand.isTracked)
            {
                isPinching = false;
                return false;
            }

            XRHandJoint thumb = hand.GetJoint(XRHandJointID.ThumbTip);
            XRHandJoint index = hand.GetJoint(XRHandJointID.IndexTip);
            if (!thumb.TryGetPose(out Pose thumbPose) || !index.TryGetPose(out Pose indexPose))
            {
                isPinching = false;
                return false;
            }

            float dist = Vector3.Distance(thumbPose.position, indexPose.position);
            if (!isPinching && dist <= pinchEnterMeters)
            {
                isPinching = true;
            }
            else if (isPinching && dist >= pinchExitMeters)
            {
                isPinching = false;
            }

            Vector3 midLocal = (thumbPose.position + indexPose.position) * 0.5f;
            pinchWorldPos = xrOrigin != null ? xrOrigin.TransformPoint(midLocal) : midLocal;
            return true;
        }

        private void UpdateControllerInteraction()
        {
            if (!_leftController.isValid)
            {
                _leftController = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
            }

            if (!_rightController.isValid)
            {
                _rightController = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
            }

            // Left trigger cycles URP shaders (PBR -> Holographic -> Toon)
            bool leftTrigger = _leftController.isValid &&
                               _leftController.TryGetFeatureValue(CommonUsages.triggerButton, out bool lt) && lt;
            if (leftTrigger && !_prevLeftTrigger)
            {
                TriggerCycleShader();
            }
            _prevLeftTrigger = leftTrigger;

            // Right trigger initiates a distributed reconstruction job
            bool rightTrigger = _rightController.isValid &&
                                _rightController.TryGetFeatureValue(CommonUsages.triggerButton, out bool rt) && rt;
            if (rightTrigger && !_prevRightTrigger)
            {
                TriggerReconstruct();
            }
            _prevRightTrigger = rightTrigger;

            // Secondary button (B/Y) resets stage pose
            bool secondaryPressed = (_rightController.isValid &&
                                     _rightController.TryGetFeatureValue(CommonUsages.secondaryButton, out bool rb) && rb) ||
                                    (_leftController.isValid &&
                                     _leftController.TryGetFeatureValue(CommonUsages.secondaryButton, out bool lb) && lb);
            if (secondaryPressed && !_prevSecondaryButton)
            {
                ResetStagePose();
            }
            _prevSecondaryButton = secondaryPressed;

            // Grip grab-to-reposition
            HandleControllerGrab();

            // Left thumbstick rotates and scales the reconstructed 3D mesh
            if (targetObject != null &&
                _leftController.isValid &&
                _leftController.TryGetFeatureValue(CommonUsages.primary2DAxis, out Vector2 leftStick))
            {
                if (Mathf.Abs(leftStick.x) > 0.15f)
                {
                    targetObject.Rotate(Vector3.up, -leftStick.x * thumbstickRotateSpeed * Time.deltaTime, Space.World);
                }

                if (Mathf.Abs(leftStick.y) > 0.15f)
                {
                    float nextScale = Mathf.Clamp(
                        targetObject.localScale.x + leftStick.y * thumbstickScaleSpeed * Time.deltaTime,
                        minScale,
                        maxScale);
                    targetObject.localScale = Vector3.one * nextScale;
                }
            }

            // Right thumbstick snap-turn for VR comfort
            if (snapTurnEnabled &&
                xrOrigin != null &&
                _rightController.isValid &&
                _rightController.TryGetFeatureValue(CommonUsages.primary2DAxis, out Vector2 rightStick))
            {
                if (Mathf.Abs(rightStick.x) >= snapTurnDeadzone && Time.unscaledTime >= _nextSnapTurnTime)
                {
                    float direction = Mathf.Sign(rightStick.x);
                    Vector3 pivot = headCamera != null ? headCamera.position : xrOrigin.position;
                    xrOrigin.RotateAround(pivot, Vector3.up, direction * snapTurnAngleDegrees);
                    _nextSnapTurnTime = Time.unscaledTime + snapTurnCooldownSeconds;
                    _targetVignette = maxVignetteIntensity;
                }
            }
        }

        private void HandleControllerGrab()
        {
            if (targetObject == null)
            {
                return;
            }

            bool rightGrip = _rightController.isValid &&
                             _rightController.TryGetFeatureValue(CommonUsages.gripButton, out bool rg) && rg;
            bool leftGrip = _leftController.isValid &&
                            _leftController.TryGetFeatureValue(CommonUsages.gripButton, out bool lg) && lg;

            if (!_isControllerGrabbing)
            {
                if (rightGrip && TryGetControllerWorldPose(_rightController, out Vector3 rPos, out Quaternion rRot))
                {
                    BeginControllerGrab(XRNode.RightHand, rPos, rRot);
                }
                else if (leftGrip && TryGetControllerWorldPose(_leftController, out Vector3 lPos, out Quaternion lRot))
                {
                    BeginControllerGrab(XRNode.LeftHand, lPos, lRot);
                }
                return;
            }

            bool stillHeld = _grabbingHandNode == XRNode.RightHand ? rightGrip : leftGrip;
            InputDevice activeDevice = _grabbingHandNode == XRNode.RightHand ? _rightController : _leftController;

            if (!stillHeld || !TryGetControllerWorldPose(activeDevice, out Vector3 handPos, out Quaternion handRot))
            {
                _isControllerGrabbing = false;
                PauseDepthAnimatorForManipulation(false);
                return;
            }

            Vector3 desiredPos = handPos + handRot * _controllerGrabPosOffset;
            Quaternion desiredRot = handRot * _controllerGrabRotOffset;

            targetObject.position = Vector3.Lerp(targetObject.position, desiredPos, Time.deltaTime * followSmoothing);
            targetObject.rotation = Quaternion.Slerp(targetObject.rotation, desiredRot, Time.deltaTime * followSmoothing);
            _targetVignette = Mathf.Max(_targetVignette, maxVignetteIntensity * 0.35f);
        }

        private void BeginControllerGrab(XRNode node, Vector3 handPos, Quaternion handRot)
        {
            _isControllerGrabbing = true;
            _grabbingHandNode = node;
            Quaternion invHand = Quaternion.Inverse(handRot);
            _controllerGrabPosOffset = invHand * (targetObject.position - handPos);
            _controllerGrabRotOffset = invHand * targetObject.rotation;
            PauseDepthAnimatorForManipulation(true);
        }

        private bool TryGetControllerWorldPose(InputDevice device, out Vector3 worldPos, out Quaternion worldRot)
        {
            worldPos = Vector3.zero;
            worldRot = Quaternion.identity;

            if (!device.TryGetFeatureValue(CommonUsages.devicePosition, out Vector3 localPos) ||
                !device.TryGetFeatureValue(CommonUsages.deviceRotation, out Quaternion localRot))
            {
                return false;
            }

            if (xrOrigin != null)
            {
                worldPos = xrOrigin.TransformPoint(localPos);
                worldRot = xrOrigin.rotation * localRot;
            }
            else
            {
                worldPos = localPos;
                worldRot = localRot;
            }

            return true;
        }

        private void UpdateDesktopFallbackInput()
        {
#if ENABLE_INPUT_SYSTEM
            Keyboard kb = Keyboard.current;
            if (kb == null)
            {
                return;
            }

            if (kb.cKey.wasPressedThisFrame)
            {
                TriggerCycleShader();
            }

            if (kb.rKey.wasPressedThisFrame)
            {
                TriggerReconstruct();
            }

            if (kb.spaceKey.wasPressedThisFrame)
            {
                ResetStagePose();
            }
#endif
        }

        private void UpdateComfortVignette()
        {
            if (!comfortVignetteEnabled)
            {
                _currentVignette = 0f;
                ApplyVignetteValue(0f);
                return;
            }

            _currentVignette = Mathf.MoveTowards(_currentVignette, _targetVignette, Time.unscaledDeltaTime * vignetteFadeSpeed);
            ApplyVignetteValue(_currentVignette);
        }

        private void ApplyVignetteValue(float intensity)
        {
            if (comfortVignetteCanvasGroup != null)
            {
                comfortVignetteCanvasGroup.alpha = intensity;
            }

            if (comfortVignetteMaterial != null && comfortVignetteMaterial.HasProperty(VignetteIntensityId))
            {
                comfortVignetteMaterial.SetFloat(VignetteIntensityId, intensity);
            }
        }

        private void PauseDepthAnimatorForManipulation(bool manipulating)
        {
            if (depthAnimator == null)
            {
                return;
            }

            if (manipulating)
            {
                depthAnimator.SetPaused(true);
            }
            else
            {
                depthAnimator.CaptureBaselinePose();
                depthAnimator.SetPaused(false);
            }
        }
    }
}
