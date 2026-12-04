Shader "TernaryUnityAI/ToonURP"
{
    Properties
    {
        [MainTexture] _BaseMap ("Base Texture", 2D) = "white" {}
        [MainColor] _BaseColor ("Base Color", Color) = (1.0, 1.0, 1.0, 1.0)
        _ShadowColor ("Shadow Tint", Color) = (0.20, 0.24, 0.36, 1.0)
        _ColorLevels ("Cel Shading Bands", Range(2, 8)) = 4
        _BandSoftness ("Band Edge Softness", Range(0.001, 0.25)) = 0.04
        _SpecularColor ("Specular Color", Color) = (1.0, 1.0, 1.0, 1.0)
        _SpecularSize ("Specular Size", Range(0.0, 1.0)) = 0.18
        _SpecularSmoothness ("Specular Smoothness", Range(0.005, 0.5)) = 0.06
        _RimColor ("Rim Highlight Color", Color) = (0.35, 0.85, 1.0, 0.75)
        _RimPower ("Rim Power", Range(0.5, 8.0)) = 3.5
        _RimThreshold ("Rim Threshold", Range(0.0, 1.0)) = 0.45
        _OutlineColor ("Ink Outline Color", Color) = (0.04, 0.05, 0.09, 1.0)
        _OutlineWidth ("Ink Outline Width", Range(0.0, 0.05)) = 0.008
        _AmbientStrength ("Ambient SH Strength", Range(0.0, 1.0)) = 0.50
    }

    SubShader
    {
        Tags
        {
            "RenderType" = "Opaque"
            "Queue" = "Geometry"
            "RenderPipeline" = "UniversalPipeline"
        }

        LOD 200

        // Shared SRP Batcher-compatible material CBUFFER across all passes
        HLSLINCLUDE
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                half4  _BaseColor;
                half4  _ShadowColor;
                half   _ColorLevels;
                half   _BandSoftness;
                half4  _SpecularColor;
                half   _SpecularSize;
                half   _SpecularSmoothness;
                half4  _RimColor;
                half   _RimPower;
                half   _RimThreshold;
                half4  _OutlineColor;
                float  _OutlineWidth;
                half   _AmbientStrength;
            CBUFFER_END
        ENDHLSL

        // Pass 1: Main URP Forward Cel-Shading Pass
        Pass
        {
            Name "ToonForward"
            Tags { "LightMode" = "UniversalForward" }

            Cull Back
            ZWrite On
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _SHADOWS_SOFT
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS  : SV_POSITION;
                float2 uv          : TEXCOORD0;
                float3 positionWS  : TEXCOORD1;
                float3 normalWS    : TEXCOORD2;
                float4 shadowCoord : TEXCOORD3;
                float  fogFactor   : TEXCOORD4;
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

                output.positionCS  = posInputs.positionCS;
                output.positionWS  = posInputs.positionWS;
                output.normalWS    = normInputs.normalWS;
                output.uv          = TRANSFORM_TEX(input.uv, _BaseMap);
                output.shadowCoord = GetShadowCoord(posInputs);
                output.fogFactor   = ComputeFogFactor(posInputs.positionCS.z);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                half4 albedo = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv) * _BaseColor;

                half3 normalWS  = normalize(input.normalWS);
                half3 viewDirWS = GetWorldSpaceNormalizeViewDir(input.positionWS);

                // URP main directional light + shadows
                Light mainLight = GetMainLight(input.shadowCoord);
                half  NdotL     = dot(normalWS, mainLight.direction);
                half  attenuatedNdotL = saturate(NdotL) * mainLight.shadowAttenuation * mainLight.distanceAttenuation;

                // Smoothly quantized cel-shading bands
                half levels   = max(_ColorLevels, 2.0h);
                half scaled   = attenuatedNdotL * levels;
                half bandBase = floor(scaled);
                half bandStep = smoothstep(0.5h - _BandSoftness, 0.5h + _BandSoftness, frac(scaled));
                half celTerm  = saturate((bandBase + bandStep) / levels);

                // Spherical Harmonics ambient light ensures shadowed regions are never pitch black
                half3 shAmbient    = SampleSH(normalWS) * _AmbientStrength;
                half3 shadowFloor  = max(_ShadowColor.rgb * 0.6h, shAmbient);
                half3 diffuseLight = lerp(shadowFloor, mainLight.color + shAmbient * 0.25h, celTerm);

                // Stylized Blinn-Phong specular with safe saturate() before pow() and active _SpecularSmoothness
                half3 halfDir    = normalize(mainLight.direction + viewDirWS);
                half  NdotH      = saturate(dot(normalWS, halfDir));
                half  specExp    = lerp(12.0h, 128.0h, 1.0h - saturate(_SpecularSmoothness * 2.0h));
                half  specPower  = pow(max(NdotH, 1e-4h), specExp);
                half  specCutoff = 1.0h - saturate(_SpecularSize);
                half  specEdge   = max(_SpecularSmoothness * 0.25h, 0.002h);
                half  specMask   = smoothstep(specCutoff - specEdge, specCutoff + specEdge, specPower)
                                 * step(0.05h, celTerm);
                half3 specular   = _SpecularColor.rgb * mainLight.color * specMask;

                // Stylized Fresnel rim highlight weighted by light side
                half  invNdotV = saturate(1.0h - saturate(dot(normalWS, viewDirWS)));
                half  rimPow   = pow(max(invNdotV, 1e-4h), _RimPower);
                half  rimMask  = smoothstep(_RimThreshold - 0.05h, _RimThreshold + 0.05h, rimPow * saturate(NdotL + 0.40h));
                half3 rimGlow  = _RimColor.rgb * (rimMask * _RimColor.a);

                half3 finalRgb = albedo.rgb * diffuseLight + specular + rimGlow;
                finalRgb = MixFog(finalRgb, input.fogFactor);

                return half4(finalRgb, 1.0h);
            }
            ENDHLSL
        }

        // Pass 2: URP-Compatible Inverted-Hull Ink Outline Pass (executed automatically via SRPDefaultUnlit)
        Pass
        {
            Name "ToonOutline"
            Tags { "LightMode" = "SRPDefaultUnlit" }

            Cull Front
            ZWrite On
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vertOutline
            #pragma fragment fragOutline
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            struct OutlineAttributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct OutlineVaryings
            {
                float4 positionCS : SV_POSITION;
                float  fogFactor  : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            OutlineVaryings vertOutline(OutlineAttributes input)
            {
                OutlineVaryings output = (OutlineVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                float3 extrudedOS = input.positionOS.xyz + normalize(input.normalOS) * _OutlineWidth;
                VertexPositionInputs posInputs = GetVertexPositionInputs(extrudedOS);

                output.positionCS = posInputs.positionCS;
                output.fogFactor  = ComputeFogFactor(posInputs.positionCS.z);
                return output;
            }

            half4 fragOutline(OutlineVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                clip(_OutlineWidth - 0.0001);
                half3 color = MixFog(_OutlineColor.rgb, input.fogFactor);
                return half4(color, 1.0h);
            }
            ENDHLSL
        }

        // Pass 3: URP ShadowCaster Pass (VR stereo-safe)
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }

            ZWrite On
            ZTest LEqual
            ColorMask 0
            Cull Back

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vertShadow
            #pragma fragment fragShadow
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"

            float3 _LightDirection;

            struct ShadowAttributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct ShadowVaryings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            ShadowVaryings vertShadow(ShadowAttributes input)
            {
                ShadowVaryings output = (ShadowVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                float3 normalWS   = TransformObjectToWorldNormal(input.normalOS);
                float4 positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, _LightDirection));

                #if UNITY_REVERSED_Z
                    positionCS.z = min(positionCS.z, UNITY_NEAR_CLIP_VALUE);
                #else
                    positionCS.z = max(positionCS.z, UNITY_NEAR_CLIP_VALUE);
                #endif

                output.positionCS = positionCS;
                return output;
            }

            half4 fragShadow(ShadowVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                return 0;
            }
            ENDHLSL
        }

        // Pass 4: URP DepthOnly Pass (enables scene depth texture for HolographicURP depth-fade & SSAO)
        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }

            ZWrite On
            ColorMask R
            Cull Back

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vertDepth
            #pragma fragment fragDepth
            #pragma multi_compile_instancing

            struct DepthAttributes
            {
                float4 positionOS : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct DepthVaryings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            DepthVaryings vertDepth(DepthAttributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                return output;
            }

            half4 fragDepth(DepthVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                return 0;
            }
            ENDHLSL
        }
    }

    FallBack "Hidden/Universal Render Pipeline/FallbackError"
}
