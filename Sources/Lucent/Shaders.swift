// Metal shaders, compiled at launch (keeps the package free of a separate .metal build step).
let shaderSource = #"""
#include <metal_stdlib>
using namespace metal;

struct YUVParams { uint fullRange; uint bt601; };

// NV12 (Y plane + interleaved CbCr plane) → gamma-encoded RGB.
kernel void yuv_to_rgb(texture2d<float, access::read>   yTex   [[texture(0)]],
                       texture2d<float, access::sample> uvTex  [[texture(1)]],
                       texture2d<float, access::write>  outTex [[texture(2)]],
                       constant YUVParams &p [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint w = outTex.get_width(), h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float y = yTex.read(gid).r;
    float2 c = uvTex.sample(s, (float2(gid) + 0.5) / float2(w, h)).rg - (128.0 / 255.0);
    if (p.fullRange == 0) { y = (y - 16.0 / 255.0) * (255.0 / 219.0); c *= 255.0 / 224.0; }
    float3 rgb = p.bt601
        ? float3(y + 1.4020 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.7720 * c.x)
        : float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
    outTex.write(float4(saturate(rgb), 1.0), gid);
}

struct PresentParams {
    float2 rectOrigin;   // fitted picture rect inside the drawable, pixels
    float2 rectSize;
    float  sharpness;    // 0…1
    float  splitX;       // compare divider in drawable pixels, < 0 = off
    float  shadows;      // 0…1 shadow detail lift (black level stays black, mid-tones and highlights unchanged)
    float4 marker;       // frame marker colour (top block), alpha 0 = off
    float4 markerKind;   // generated/real colour (bottom block)
};

// Final pass, straight into the drawable: letterbox + contrast-adaptive sharpening + compare split.
kernel void present(texture2d<float, access::sample> enhanced [[texture(0)]],
                    texture2d<float, access::sample> original [[texture(1)]],
                    texture2d<float, access::write>  outTex   [[texture(2)]],
                    constant PresentParams &p [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
    float2 pos = float2(gid) + 0.5;
    if (p.marker.a > 0.5) {
        // Frame markers: two blocks at the top-left of the picture (see Renderer.showMarkers).
        float b = max(24.0, p.rectSize.y * 0.06);
        float2 m = pos - p.rectOrigin;
        if (m.x >= 0.0 && m.x < b && m.y >= 0.0 && m.y < 2.0 * b) {
            outTex.write(m.y < b ? p.marker : p.markerKind, gid);
            return;
        }
    }
    float2 uv = (pos - p.rectOrigin) / p.rectSize;
    if (any(uv < 0.0) || any(uv > 1.0)) { outTex.write(float4(0, 0, 0, 1), gid); return; }

    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    bool compare = p.splitX >= 0.0;
    if (compare && abs(pos.x - p.splitX) < 1.0) { outTex.write(float4(1, 1, 1, 1), gid); return; }
    if (compare && pos.x < p.splitX) { outTex.write(float4(original.sample(s, uv).rgb, 1), gid); return; }

    float3 c = enhanced.sample(s, uv).rgb;
    if (p.sharpness > 0.0) {
        float2 d = 1.0 / p.rectSize;
        float3 n = enhanced.sample(s, uv + float2(0, -d.y)).rgb;
        float3 so = enhanced.sample(s, uv + float2(0,  d.y)).rgb;
        float3 e = enhanced.sample(s, uv + float2( d.x, 0)).rgb;
        float3 w = enhanced.sample(s, uv + float2(-d.x, 0)).rgb;
        float3 mn = min(c, min(min(n, so), min(e, w)));
        float3 mx = max(c, max(max(n, so), max(e, w)));
        // Sharpen less where local contrast is already high, so edges don't ring.
        float3 amount = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
        float3 wgt = -amount * mix(0.05, 0.2, p.sharpness);
        c = clamp((c + wgt * (n + so + e + w)) / (1.0 + 4.0 * wgt), mn, mx);
    }
    if (p.shadows > 0.0) {
        // Like a monitor's "black equalizer": raise near-black detail so dark scenes and calibration
        // symbols stay visible on bright, deep-black screens. Fades out by 40% brightness.
        float3 lifted = pow(max(c, 0.0), float3(1.0 / (1.0 + 2.0 * p.shadows)));
        c = mix(c, lifted, 1.0 - smoothstep(0.0, 0.4, c));
    }
    outTex.write(float4(c, 1), gid);
}
"""#
