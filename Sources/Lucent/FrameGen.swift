import Metal

/// Shaders for duplicate detection and frame generation.
let frameGenShaderSource = #"""
#include <metal_stdlib>
using namespace metal;

constexpr sampler pxs(coord::pixel, filter::linear, address::clamp_to_edge);
constexpr sampler nrm(coord::normalized, filter::linear, address::clamp_to_edge);

// Copies a BGRA capture into our own RGBA frame texture.
kernel void copy_rgb(texture2d<float, access::read>  src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    dst.write(float4(src.read(gid).rgb, 1), gid);
}

// Counts 2×2 blocks whose brightness changed between two frames. Averaging the block hides the capture
// card's ±1-code noise, so the bar can sit low enough to see a dark scene move by a few codes (a game's
// brightness slider moves near-black by ~3 codes per step). The PS5 repeats each frame of a 30 fps game
// on its 60 Hz signal; repeats count ~0.
kernel void frame_diff(texture2d<float, access::read> a [[texture(0)]],
                       texture2d<float, access::read> b [[texture(1)]],
                       device atomic_uint *changed [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint2 p = gid * 2;
    if (p.x + 1 >= a.get_width() || p.y + 1 >= a.get_height()) return;
    float3 sa = a.read(p).rgb + a.read(p + uint2(1, 0)).rgb + a.read(p + uint2(0, 1)).rgb + a.read(p + uint2(1, 1)).rgb;
    float3 sb = b.read(p).rgb + b.read(p + uint2(1, 0)).rgb + b.read(p + uint2(0, 1)).rgb + b.read(p + uint2(1, 1)).rgb;
    // changed[0]: sharp changes (one pixel moved > 10 codes): UI, digits, moving objects. Low noise.
    float3 d1 = abs(a.read(p).rgb - b.read(p).rgb);
    if (max(d1.r, max(d1.g, d1.b)) > 10.0 / 255.0) atomic_fetch_add_explicit(&changed[0], 1, memory_order_relaxed);
    // changed[1]: faint changes (block average moved > 2.9 codes): a dark area brightening by a step.
    float3 d = abs(sa - sb) * 0.25;
    if (max(d.r, max(d.g, d.b)) > 2.9 / 255.0) atomic_fetch_add_explicit(&changed[1], 1, memory_order_relaxed);
}

// Luma at half resolution (bilinear tap at a 2×2 block centre = box average).
kernel void luma_half(texture2d<float, access::sample> src [[texture(0)]],
                      texture2d<half, access::write>   dst [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    float3 c = src.sample(pxs, float2(gid) * 2.0 + 1.0).rgb;
    dst.write(half4(half(dot(c, float3(0.2126, 0.7152, 0.0722)))), gid);
}

kernel void downsample(texture2d<half, access::sample> src [[texture(0)]],
                       texture2d<half, access::write>  dst [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    dst.write(half4(src.sample(pxs, float2(gid) * 2.0 + 1.0).r), gid);
}

// Symmetric matching cost for motion v at point p of the in-between frame:
// how well A(p - v/2) matches B(p + v/2) over a 5×5 footprint (9 taps).
inline float patch_cost(texture2d<half, access::sample> A, texture2d<half, access::sample> B, float2 p, float2 v)
{
    float2 h = v * 0.5;
    float c = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            float2 o = float2(x, y) * 2.0;
            c += abs(float(A.sample(pxs, p + o - h).r) - float(B.sample(pxs, p + o + h).r));
        }
    return c;
}

struct FlowParams { uint hasCoarse; float2 ratio; };

// One pyramid level of block matching: seeds from the coarser level (and its neighbours),
// then a ±2 px local search. Slight preference for zero motion keeps HUDs and subtitles still.
kernel void flow_search(texture2d<half, access::sample> A      [[texture(0)]],
                        texture2d<half, access::sample> B      [[texture(1)]],
                        texture2d<half, access::sample> coarse [[texture(2)]],
                        texture2d<half, access::write>  flow   [[texture(3)]],
                        constant FlowParams &fp [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]])
{
    float2 size = float2(flow.get_width(), flow.get_height());
    if (gid.x >= flow.get_width() || gid.y >= flow.get_height()) return;
    float2 p = float2(gid) + 0.5;
    const float lambda = 0.004;   // smoothness: cost per pixel away from the predicted motion

    float2 pred = 0;
    float2 bestV = 0;
    float best = patch_cost(A, B, p, 0) - 0.03;
    if (fp.hasCoarse) {
        pred = float2(coarse.sample(nrm, p / size).rg) * fp.ratio;
        const float2 offs[5] = { float2(0), float2(4, 0), float2(-4, 0), float2(0, 4), float2(0, -4) };
        for (int i = 0; i < 5; i++) {
            float2 v = float2(coarse.sample(nrm, (p + offs[i]) / size).rg) * fp.ratio;
            float c = patch_cost(A, B, p, v) + lambda * length(v - pred);
            if (c < best) { best = c; bestV = v; }
        }
    }
    int r = fp.hasCoarse ? 2 : 3;
    float2 centre = bestV;
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) continue;
            float2 v = centre + float2(dx, dy);
            float c = patch_cost(A, B, p, v) + lambda * length(v - pred);
            if (c < best) { best = c; bestV = v; }
        }
    flow.write(half4(half2(bestV), 0, 0), gid);
}

inline half median9(thread half *v)
{
    for (int i = 1; i < 9; i++) { half k = v[i]; int j = i - 1; while (j >= 0 && v[j] > k) { v[j + 1] = v[j]; j--; } v[j + 1] = k; }
    return v[4];
}

// 3×3 median per component: removes isolated wrong vectors without blurring motion edges.
kernel void flow_median(texture2d<half, access::read>  src [[texture(0)]],
                        texture2d<half, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint w = dst.get_width(), h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    half xs[9], ys[9];
    int n = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            uint2 q = uint2(clamp(int(gid.x) + x, 0, int(w) - 1), clamp(int(gid.y) + y, 0, int(h) - 1));
            half2 v = src.read(q).rg;
            xs[n] = v.x; ys[n] = v.y; n++;
        }
    dst.write(half4(median9(xs), median9(ys), 0, 0), gid);
}

// The generated in-between frame: each pixel is fetched half-way back along its motion from A
// and half-way forward into B. Where "no motion" matches better (HUD, subtitles, occlusions), it wins.
kernel void interpolate(texture2d<float, access::sample> A    [[texture(0)]],
                        texture2d<float, access::sample> B    [[texture(1)]],
                        texture2d<half, access::sample>  flow [[texture(2)]],
                        texture2d<float, access::write>  out  [[texture(3)]],
                        constant float3 &ip [[buffer(0)]],     // flow scale (xy), time between A and B (z)
                        uint2 gid [[thread_position_in_grid]])
{
    float2 size = float2(out.get_width(), out.get_height());
    if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
    float2 p = float2(gid) + 0.5;
    float2 v = float2(flow.sample(nrm, p / size).rg) * ip.xy;
    float t = ip.z;
    float3 ca = A.sample(pxs, p - v * t).rgb;
    float3 cb = B.sample(pxs, p + v * (1.0 - t)).rgb;
    float3 a0 = A.read(gid).rgb, b0 = B.read(gid).rgb;
    float errMotion = dot(abs(ca - cb), float3(1.0 / 3.0));
    float errStill  = dot(abs(a0 - b0), float3(1.0 / 3.0));
    float still = saturate((errMotion - errStill) * 12.0 + 0.5);
    out.write(float4(mix(mix(ca, cb, t), mix(a0, b0, t), still), 1), gid);
}
"""#

private struct FlowParams { var hasCoarse: UInt32; var ratio: SIMD2<Float> }

/// Generates in-between frames from two real frames using GPU optical flow (block matching).
final class FrameInterpolator {
    private let device: MTLDevice
    private let lumaHalf, downsample, flowSearch, flowMedian, interpolate: MTLComputePipelineState
    private var lumaA: [MTLTexture] = [], lumaB: [MTLTexture] = []
    private var rawFlow: [MTLTexture] = [], flow: [MTLTexture] = []
    private var size = (0, 0)

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        }
        lumaHalf = try pipeline("luma_half")
        downsample = try pipeline("downsample")
        flowSearch = try pipeline("flow_search")
        flowMedian = try pipeline("flow_median")
        interpolate = try pipeline("interpolate")
    }

    private func makeTexture(_ w: Int, _ h: Int, _ format: MTLPixelFormat) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)!
    }

    /// Pyramid from half resolution down to ~30 px tall (6 levels at 1080p: covers ~250 px of motion per frame pair).
    private func ensurePyramids(width: Int, height: Int) {
        guard size != (width, height) else { return }
        size = (width, height)
        lumaA = []; lumaB = []; rawFlow = []; flow = []
        var w = (width + 1) / 2, h = (height + 1) / 2
        while lumaA.count < 6 && min(w, h) >= 16 {
            lumaA.append(makeTexture(w, h, .r16Float)); lumaB.append(makeTexture(w, h, .r16Float))
            rawFlow.append(makeTexture(w, h, .rg16Float)); flow.append(makeTexture(w, h, .rg16Float))
            w = (w + 1) / 2; h = (h + 1) / 2
        }
    }

    /// Writes the frame at time `t` (0 = a, 1 = b). `reuseMotion`: same pair as the last call, skip the search.
    func encode(_ commandBuffer: MTLCommandBuffer, from a: MTLTexture, to b: MTLTexture, into out: MTLTexture,
                t: Float = 0.5, reuseMotion: Bool = false) {
        ensurePyramids(width: a.width, height: a.height)
        guard let enc = commandBuffer.makeComputeCommandEncoder(), !lumaA.isEmpty else { return }
        if !reuseMotion {

        for (src, pyr) in [(a, lumaA), (b, lumaB)] {
            run(enc, lumaHalf, [src, pyr[0]], pyr[0])
            for l in 1..<pyr.count { run(enc, downsample, [pyr[l - 1], pyr[l]], pyr[l]) }
        }
        for l in stride(from: lumaA.count - 1, through: 0, by: -1) {
            let hasCoarse = l + 1 < lumaA.count
            let coarse = hasCoarse ? flow[l + 1] : lumaA[l]
            var params = FlowParams(hasCoarse: hasCoarse ? 1 : 0,
                                    ratio: SIMD2(Float(flow[l].width) / Float(coarse.width), Float(flow[l].height) / Float(coarse.height)))
            enc.setBytes(&params, length: MemoryLayout<FlowParams>.stride, index: 0)
            run(enc, flowSearch, [lumaA[l], lumaB[l], coarse, rawFlow[l]], rawFlow[l])
            run(enc, flowMedian, [rawFlow[l], flow[l]], flow[l])
        }
        }
        var ip = SIMD3(Float(out.width) / Float(flow[0].width), Float(out.height) / Float(flow[0].height), t)
        enc.setBytes(&ip, length: MemoryLayout<SIMD3<Float>>.stride, index: 0)
        run(enc, interpolate, [a, b, flow[0], out], out)
        enc.endEncoding()
    }

    private func run(_ enc: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ textures: [MTLTexture], _ grid: MTLTexture) {
        enc.setComputePipelineState(pipeline)
        enc.setTextures(textures, range: 0..<textures.count)
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        enc.dispatchThreads(MTLSize(width: grid.width, height: grid.height, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }
}
