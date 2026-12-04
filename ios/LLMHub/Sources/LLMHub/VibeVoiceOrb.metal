#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>
using namespace metal;

// VibeVoice's orb: one seamless sphere of flowing colour. The same shader as Android's VoiceOrb
// (AGSL), so both apps draw the same orb. Used as a SwiftUI fill (ShaderLibrary.vibeVoiceOrb).
[[ stitchable ]] half4 vibeVoiceOrb(float2 position, float2 size,
                                    float time, float flow, float swirl, float energy, float pause,
                                    float4 deep, float4 mid, float4 light4, float4 glow) {
    float2 uv = (position - 0.5 * size) / (0.5 * min(size.x, size.y));
    float d = length(uv);
    float ang = atan2(uv.y, uv.x);
    float e = energy;

    // Radius: a slow breath plus the voice level, with a soft low-frequency wobble of the outline.
    float R = 0.82 * (1.0 + 0.012 * sin(time * 1.05)) * (1.0 + 0.11 * e) * (1.0 - 0.05 * pause);
    float wob = (0.006 + 0.03 * e) * (0.6 * sin(ang * 3.0 + flow * 2.3) + 0.4 * sin(ang * 2.0 - flow * 3.1 + 1.7));
    float edge = R * (1.0 + wob);
    float inside = 1.0 - smoothstep(edge - 0.010, edge + 0.010, d);
    if (inside <= 0.0) { return half4(0.0); }

    // Sphere mapping gives the interior depth.
    float2 p = uv / edge;
    float z = sqrt(max(0.0, 1.0 - dot(p, p)));
    float2 q = p * (1.0 + 0.4 * (1.0 - z)) * 1.55;
    float cs = cos(swirl);
    float sn = sin(swirl);
    q = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);

    // Sine domain warp: continuous, liquid flow with no grid or seams.
    float amp = 0.34 + 0.32 * e;
    for (int i = 1; i < 5; i++) {
        float fi = float(i);
        q += (amp / fi) * sin(q.yx * (1.15 * fi) + flow * (0.9 + 0.35 * fi) + fi * 1.7);
    }
    float n1 = 0.5 + 0.5 * sin(q.x * 1.1 + flow * 0.7);
    float n2 = 0.5 + 0.5 * sin(q.y * 1.3 - flow * 0.55 + 1.3);

    float3 col = mix(deep.rgb, mid.rgb, n1);
    col = mix(col, light4.rgb, n2 * 0.7);
    float hl = smoothstep(0.5, 1.0, n1 * n2 + 0.3 * e);
    col = mix(col, glow.rgb, hl * 0.55);

    // Soft light from the top left, a faint specular sheen and a glassy brightening at the rim.
    float3 nrm = normalize(float3(p, z + 0.0001));
    float lit = clamp(dot(nrm, normalize(float3(-0.42, -0.55, 0.72))), 0.0, 1.0);
    col *= 0.70 + 0.40 * lit;
    col += pow(lit, 22.0) * 0.30;
    float fres = pow(1.0 - z, 3.0);
    col = mix(col, light4.rgb, fres * 0.30);

    return half4(half3(col * inside), half(inside));
}
