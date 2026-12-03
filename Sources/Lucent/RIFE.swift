import CoreML
import CoreVideo
import Metal
import QuartzCore

/// Metal side of AI frame generation: pack frames for the model, then warp + blend at full resolution.
let rifeShaderSource = #"""
#include <metal_stdlib>
using namespace metal;

constexpr sampler rpx(coord::pixel, filter::linear, address::clamp_to_edge);
constexpr sampler rnm(coord::normalized, filter::linear, address::clamp_to_edge);

// Frame → model input: downscaled RGB in planar layout (R rows, then G rows, then B rows), zero padded.
kernel void rife_pack(texture2d<float, access::sample> src [[texture(0)]],
                      texture2d<half, access::write>   dst [[texture(1)]],
                      constant uint2 &content [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint planeH = dst.get_height() / 3;
    if (gid.x >= dst.get_width() || gid.y >= planeH) return;
    half3 c = 0;
    if (gid.x < content.x && gid.y < content.y) c = half3(src.sample(rnm, (float2(gid) + 0.5) / float2(content)).rgb);
    dst.write(half4(c.r), gid);
    dst.write(half4(c.g), uint2(gid.x, gid.y + planeH));
    dst.write(half4(c.b), uint2(gid.x, gid.y + 2 * planeH));
}

struct BlendParams { float2 content; float planeH; float t; };

// RIFE's motion (two flows) + blend mask, applied to the full-resolution frames.
kernel void rife_blend(texture2d<float, access::sample> A    [[texture(0)]],
                       texture2d<float, access::sample> B    [[texture(1)]],
                       texture2d<half, access::sample>  flow [[texture(2)]],
                       texture2d<half, access::sample>  mask [[texture(3)]],
                       texture2d<float, access::write>  out  [[texture(4)]],
                       constant BlendParams &p [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]])
{
    float2 size = float2(out.get_width(), out.get_height());
    if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
    float2 pos = float2(gid) + 0.5;
    float2 m = clamp(pos / size * p.content, float2(0.5), p.content - 0.5);   // model pixel coords
    float2 scale = size / p.content;
    // Motion is estimated for the halfway frame; other times scale it (linear motion between the frames).
    float2 f0 = float2(flow.sample(rpx, m).r, flow.sample(rpx, m + float2(0, p.planeH)).r) * scale * (2.0 * p.t);
    float2 f1 = float2(flow.sample(rpx, m + float2(0, 2 * p.planeH)).r, flow.sample(rpx, m + float2(0, 3 * p.planeH)).r) * scale * (2.0 * (1.0 - p.t));
    float k0 = mask.sample(rpx, m).r;
    float w0 = k0 * (1.0 - p.t), w1 = (1.0 - k0) * p.t;         // lean towards the nearer real frame
    float k = w0 / max(w0 + w1, 1e-4);
    float3 a = A.sample(rpx, pos + f0).rgb;
    float3 b = B.sample(rpx, pos + f1).rgb;
    float3 c = a * k + b * (1.0 - k);
    // HUD protection: where both real frames are identical here, keep the still pixel.
    float3 a0 = A.read(gid).rgb, b0 = B.read(gid).rgb;
    float errStill = dot(abs(a0 - b0), float3(1.0 / 3.0));
    float still = (1.0 - smoothstep(0.01, 0.03, errStill)) * smoothstep(0.02, 0.06, dot(abs(a - b), float3(1.0 / 3.0)));
    // Text on see-through HUD boxes: the box's background moves, but the text's fine detail sits at the
    // same pixels in both real frames. Keep that detail (and 2 px around it) in place.
    if (still < 0.99) {
        float keep = 0;
        for (int dy = -2; dy <= 2; dy += 2) for (int dx = -2; dx <= 2; dx += 2) {
            float2 q = pos + float2(dx, dy);
            float da = 0, db = 0;
            for (int ny = -2; ny <= 2; ny += 2) for (int nx = -2; nx <= 2; nx += 2) {
                float w = (nx == 0 && ny == 0) ? 1.0 : -0.125;   // pixel minus mean of 8 samples at ±2 px
                da += w * dot(A.sample(rpx, q + float2(nx, ny)).rgb, float3(1.0 / 3.0));
                db += w * dot(B.sample(rpx, q + float2(nx, ny)).rgb, float3(1.0 / 3.0));
            }
            float same = 1.0 - smoothstep(0.02, 0.06, abs(da - db));
            float strong = smoothstep(0.06, 0.15, min(abs(da), abs(db)));
            keep = max(keep, same * strong);
        }
        still = max(still, keep);
    }
    out.write(float4(mix(c, mix(a0, b0, p.t), still), 1), gid);
}
"""#

/// AI frame generation with RIFE 4.25 lite (Core ML, GPU). Motion is estimated at the model size
/// (768×512 for 60 fps output, 640×384 for 120 fps, which needs 3 frames per game frame);
/// warping and blending happen at full resolution in Metal. Buffers are shared, never copied.
final class RIFEGenerator {
    let modelWidth: Int, modelHeight: Int
    private let timeInput: MLMultiArray?

    private let model: MLModel
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache!
    private let packPipeline, blendPipeline: MTLComputePipelineState
    private var buffers: [(pixel: CVPixelBuffer, texture: MTLTexture, array: MLMultiArray, ref: CVMetalTexture)] = []
    private let options = MLPredictionOptions()
    private let input: MLDictionaryFeatureProvider

    init?(device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary, name: String) {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            NSLog("Lucent: \(name) model not in app bundle; using fast frame generation")
            return nil
        }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndGPU     // measured: GPU ~9 ms, Neural Engine ~37 ms for this model
            model = try MLModel(contentsOf: url, configuration: config)
            packPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "rife_pack")!)
            blendPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "rife_blend")!)
        } catch {
            NSLog("Lucent: couldn't load RIFE: \(error)")
            return nil
        }
        guard let shape = model.modelDescription.inputDescriptionsByName["img0"]?.multiArrayConstraint?.shape, shape.count == 4 else { return nil }
        modelHeight = shape[2].intValue; modelWidth = shape[3].intValue
        timeInput = model.modelDescription.inputDescriptionsByName["t"] != nil
            ? try? MLMultiArray(shape: [1, 1, 1, 1], dataType: .float16) : nil
        self.device = device
        self.queue = queue
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
        let w = modelWidth, h = modelHeight
        for (planes, _) in [(3, "img0"), (3, "img1"), (4, "flow"), (1, "mask")] {
            guard let b = Self.makeBuffer(width: w, height: planes * h, shape: [1, planes, h, w], cache: cache) else { return nil }
            buffers.append(b)
        }
        var features: [String: Any] = ["img0": buffers[0].array, "img1": buffers[1].array]
        if let timeInput { timeInput[0] = 0.5; features["t"] = timeInput }
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: features) else { return nil }
        input = provider
        options.outputBackings = ["flow": buffers[2].array, "mask": buffers[3].array]
    }

    private static func makeBuffer(width: Int, height: Int, shape: [Int], cache: CVMetalTextureCache)
        -> (pixel: CVPixelBuffer, texture: MTLTexture, array: MLMultiArray, ref: CVMetalTexture)? {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:], kCVPixelBufferMetalCompatibilityKey as String: true]
        guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { return nil }
        var ref: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, pb, nil, .r16Float, width, height, 0, &ref) == kCVReturnSuccess,
              let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (pb, tex, MLMultiArray(pixelBuffer: pb, shape: shape.map { NSNumber(value: $0) }), ref)
    }

    /// Model-space size of the picture (aspect kept, rest of the 768×512 input is padding).
    private func contentSize(width: Int, height: Int) -> (Int, Int) {
        let w = modelWidth, h = modelHeight
        let ch = Int((Double(w) * Double(height) / Double(width)).rounded())
        return ch <= h ? (w, ch) : (Int((Double(h) * Double(width) / Double(height)).rounded()), h)
    }

    /// Runs the model on two real frames for time `t` (blocks ~7–12 ms). Returns false on failure.
    /// `reuseInputs`: same pair as the last call, skip packing the frames again.
    func estimate(from a: MTLTexture, to b: MTLTexture, t: Float = 0.5, reuseInputs: Bool = false) -> Bool {
        if timeInput == nil, t != 0.5 { return false }
        timeInput?[0] = NSNumber(value: t)
        if !reuseInputs, !pack(a, b) { return false }
        do {
            _ = try model.prediction(from: input, options: options)
            return true
        } catch {
            NSLog("Lucent: RIFE prediction failed: \(error)")
            return false
        }
    }

    private func pack(_ a: MTLTexture, _ b: MTLTexture) -> Bool {
        var content = SIMD2<UInt32>(UInt32(contentSize(width: a.width, height: a.height).0), UInt32(contentSize(width: a.width, height: a.height).1))
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return false }
        enc.setComputePipelineState(packPipeline)
        enc.setBytes(&content, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 0)
        for (src, dst) in [(a, buffers[0].texture), (b, buffers[1].texture)] {
            enc.setTextures([src, dst], range: 0..<2)
            dispatch(enc, packPipeline, modelWidth, modelHeight)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return true
    }

    /// Writes the in-between frame using the last estimate. `t` ≠ 0.5 with a halfway estimate scales the
    /// motion (one AI run for several frames); `estimatedT` is the time the estimate was made for.
    func encodeBlend(_ commandBuffer: MTLCommandBuffer, from a: MTLTexture, to b: MTLTexture, into out: MTLTexture,
                     t: Float = 0.5, estimatedT: Float = 0.5) {
        let (cw, ch) = contentSize(width: a.width, height: a.height)
        struct BlendParams { var content: SIMD2<Float>; var planeH: Float; var t: Float }
        // Shader scales flow by 2t / 2(1−t), which is exact (×1) when t is the estimated time.
        let scaleT = estimatedT == 0.5 ? t : 0.5
        var params = BlendParams(content: SIMD2(Float(cw), Float(ch)), planeH: Float(modelHeight), t: scaleT)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(blendPipeline)
        enc.setTextures([a, b, buffers[2].texture, buffers[3].texture, out], range: 0..<5)
        enc.setBytes(&params, length: MemoryLayout<BlendParams>.stride, index: 0)
        dispatch(enc, blendPipeline, out.width, out.height)
        enc.endEncoding()
        _ = buffers  // keep IOSurfaces alive
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ w: Int, _ h: Int) {
        let tw = p.threadExecutionWidth, th = max(1, p.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }
}
