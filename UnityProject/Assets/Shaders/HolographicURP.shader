Shader "TernaryUnityAI/HolographicURP"
{
    Properties
    {
        [MainTexture] _BaseMap ("Albedo Texture", 2D) = "white" {}
        [MainColor] _BaseColor ("Main Hologram Color", Color) = (0.14, 0.86, 1.0, 0.78)
        _RimColor ("Fresnel Rim Color", Color) = (0.56, 0.36, 1.0, 1.0)
        _RimPower ("Rim Power", Range(0.5, 8.0)) = 2.8
        _FresnelPower ("Fresnel Alpha Power", Range(0.5, 6.0)) = 2.0
        _ScanLineDensity ("Scanline Density", Range(5.0, 120.0)) = 42.0
        _ScanLineSpeed ("Scanline Speed", Range(0.0, 10.0)) = 2.2
        _ScanLineIntensity ("Scanline Intensity", Range(0.0, 1.0)) = 0.28
        _ChromaticShift ("Chromatic Pulse Amount", Range(0.0, 0.5)) = 0.14
        _ChromaticSpeed ("Chromatic Pulse Speed", Range(0.0, 6.0)) = 1.6
        _DepthFadeDistance ("Depth Fade Distance", Range(0.01, 5.0)) = 0.45
        _AlbedoBlend ("Albedo Texture Blend", Range(0.0, 1.0)) = 0.35
        _Alpha ("Global Alpha", Range(0.0, 1.0)) = 0.80
    }

    SubShader
    {
        Tags
        {
            "RenderType" = "Transparent"
            "Queue" = "Transparent"
            "RenderPipeline" = "UniversalPipeline"
            "IgnoreProjector" = "True"
        }

        LOD 200

        Pass
        {
            Name "HolographicForward"
            Tags { "LightMode" = "UniversalForward" }

            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            Cull Back

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                half4  _BaseColor;
                half4  _RimColor;
                half   _RimPower;
                half   _FresnelPower;
                float  _ScanLineDensity;
                float  _ScanLineSpeed;
                half   _ScanLineIntensity;
                half   _ChromaticShift;
                float  _ChromaticSpeed;
                float  _DepthFadeDistance;
                half   _AlbedoBlend;
                half   _Alpha;
            CBUFFER_END

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                float3 normalWS   : TEXCOORD2;
                float4 screenPos  : TEXCOORD3;
                float  fogFactor  : TEXCOORD4;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                VertexPositionInputs posInputs = GetVertexPositionInputs(input.positionOS.xyz);
                VertexNormalInputs normInputs = GetVertexNormalInputs(input.normalOS);

                output.positionCS = posInputs.positionCS;
                output.positionWS = posInputs.positionWS;
                output.normalWS   = normInputs.normalWS;
                output.uv         = TRANSFORM_TEX(input.uv, _BaseMap);
                output.screenPos  = ComputeScreenPos(posInputs.positionCS);
                output.fogFactor  = ComputeFogFactor(posInputs.positionCS.z);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                half3 normalWS  = normalize(input.normalWS);
                half3 viewDirWS = GetWorldSpaceNormalizeViewDir(input.positionWS);
                half  NdotV     = saturate(dot(normalWS, viewDirWS));
                half  invNdotV  = saturate(1.0h - NdotV);

                // Safe Fresnel and rim glow (clamped base prevents NaN in pow)
                half fresnel = pow(max(invNdotV, 1e-4h), _FresnelPower);
                half rim     = pow(max(invNdotV, 1e-4h), _RimPower);

                // Animated horizontal world-space scanlines
                float scanPhase = input.positionWS.y * _ScanLineDensity - _Time.y * _ScanLineSpeed * 6.2831853;
                half  scanLine  = (half)smoothstep(0.25, 0.85, sin(scanPhase) * 0.5 + 0.5);

                // Tri-phase chromatic pulse (balanced ternary accent)
                float chromaPhase = _Time.y * _ChromaticSpeed + input.positionWS.y * 2.4;
                half3 chromaPulse = half3(
                    0.5h + 0.5h * (half)sin(chromaPhase),
                    0.5h + 0.5h * (half)sin(chromaPhase + 2.0943951),
                    0.5h + 0.5h * (half)sin(chromaPhase + 4.1887902)
                );

                // Soft scene depth-fade (stereo-aware via SampleSceneDepth; degrades cleanly if Depth Texture is off)
                float2 screenUV = input.screenPos.xy / max(input.screenPos.w, 1e-5);
                float  rawSceneDepth = SampleSceneDepth(screenUV);
                half   depthFade = 1.0h;
                if (rawSceneDepth > 0.0001 && rawSceneDepth < 0.9999)
                {
                    float sceneEyeDepth = LinearEyeDepth(rawSceneDepth, _ZBufferParams);
                    float surfaceEyeDepth = input.screenPos.w;
                    depthFade = (half)saturate((sceneEyeDepth - surfaceEyeDepth) / max(_DepthFadeDistance, 0.001));
                }

                // Albedo texture tinting
                half4 texSample = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv);
                half3 baseRgb   = lerp(_BaseColor.rgb, texSample.rgb * _BaseColor.rgb, _AlbedoBlend);

                // Composite holographic emission
                half3 holoRgb = baseRgb
                    + _RimColor.rgb * (rim * 1.35h)
                    + chromaPulse * (_ChromaticShift * (0.35h + 0.65h * rim))
                    + scanLine * _ScanLineIntensity * (_BaseColor.rgb + _RimColor.rgb) * 0.5h;

                holoRgb = MixFog(holoRgb, input.fogFactor);

                half alpha = saturate(_Alpha * _BaseColor.a * (0.28h + 0.72h * fresnel + scanLine * 0.14h) * depthFade);
                return half4(holoRgb, alpha);
            }
            ENDHLSL
        }
    }

    FallBack "Hidden/Universal Render Pipeline/FallbackError"
}
