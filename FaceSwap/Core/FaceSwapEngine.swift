import Foundation
import UIKit

struct SwapTimings {
    var detectSourceMs: Double = 0
    var embedMs: Double = 0
    var detectTargetMs: Double = 0
    var swapMs: Double = 0
    var totalMs: Double = 0
    var facesSwapped: Int = 0
}

enum EngineError: LocalizedError {
    case modelMissing(String)
    case noFace(String)
    case alignFailed
    var errorDescription: String? {
        switch self {
        case .modelMissing(let name): return "模型未就绪: \(name)"
        case .noFace(let which): return "\(which)里没检测到人脸，换一张正脸清晰的图试试"
        case .alignFailed: return "人脸对齐失败"
        }
    }
}

/// Image face-swap pipeline (phase 1 prototype):
///   retinaface_10g (SCRFD decode) -> 5pt similarity align
///   -> arcface_w600k_r50 embedding -> latent = normalize(emb @ emap)
///   -> inswapper_128_fp16 -> oval-mask paste back.
/// Channel orders / normalization match the reference implementations:
/// detector BGR (x-127.5)/128; recognizer RGB x/127.5-1; swapper RGB x/255,
/// output RGB 0...1. Latent normalization follows InsightFace INSwapper
/// (renormalize after emap); FaceFusion scales slightly differently, see
/// README "已知风险".
final class FaceSwapEngine {
    private let detector: ORTSessionWrapper
    private let recognizer: ORTSessionWrapper
    private let swapper: ORTSessionWrapper
    private let emap: [Float]
    let providerSummary: String

    @MainActor
    init(modelStore: ModelStore) throws {
        guard let detPath = modelStore.path(for: "detector"),
              let recPath = modelStore.path(for: "recognizer"),
              let swapPath = modelStore.path(for: "swapper")
        else { throw EngineError.modelMissing("manifest") }
        let cacheDir = modelStore.modelsDirectory
            .appendingPathComponent("coreml-cache", isDirectory: true).path
        detector = try ORTSessionWrapper(modelPath: detPath, cacheDirectory: cacheDir + "/det")
        recognizer = try ORTSessionWrapper(modelPath: recPath, cacheDirectory: cacheDir + "/rec")
        swapper = try ORTSessionWrapper(modelPath: swapPath, cacheDirectory: cacheDir + "/swap")
        emap = try EmapExtractor.extract(fromModelAt: swapPath)
        providerSummary = "检测 \(detector.providerUsed) / 识别 \(recognizer.providerUsed) / 换脸 \(swapper.providerUsed)"
    }

    // MARK: - stages

    func detectFaces(in image: RGBImage, scoreThreshold: Float = 0.5) throws -> [DetectedFace] {
        let size = 640
        let scale = min(Double(size) / Double(image.width), Double(size) / Double(image.height))
        let resizedW = max(1, Int((Double(image.width) * scale).rounded()))
        let resizedH = max(1, Int((Double(image.height) * scale).rounded()))
        let resized = image.resized(width: resizedW, height: resizedH)
        var canvas = RGBImage(width: size, height: size)
        for y in 0..<resizedH {
            for x in 0..<resizedW {
                let src = (y * resizedW + x) * 3
                let dst = (y * size + x) * 3
                canvas.pixels[dst] = resized.pixels[src]
                canvas.pixels[dst + 1] = resized.pixels[src + 1]
                canvas.pixels[dst + 2] = resized.pixels[src + 2]
            }
        }
        let input = canvas.tensor(channelOrder: [2, 1, 0], mean: 127.5, std: 128)
        let tensor = ORTTensor(floats: input, count: UInt(input.count), shape: [1, 3, size, size] as [NSNumber])
        let outputNames = (0..<9).map { String($0) }
        let outputs = try detector.run(withInputs: ["input": tensor], outputNames: outputNames)
        let arrays: [[Float]] = outputNames.map { name in
            guard let t = outputs[name] else { return [] }
            return t.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let faces = decodeSCRFD(outputs: arrays, inputSize: size, scoreThreshold: scoreThreshold)
        // Back to original image coordinates.
        let invScale = CGFloat(1.0 / scale)
        return faces.map { face in
            DetectedFace(
                box: CGRect(x: face.box.minX * invScale, y: face.box.minY * invScale,
                            width: face.box.width * invScale, height: face.box.height * invScale),
                score: face.score,
                landmarks: face.landmarks.map { CGPoint(x: $0.x * invScale, y: $0.y * invScale) })
        }
    }

    func embedding(of image: RGBImage, face: DetectedFace) throws -> [Float] {
        let size = 112
        guard let matrix = similarityTransform(
            src: face.landmarks,
            dst: FaceTemplate.scaled(FaceTemplate.arcface112v2, size: size))
        else { throw EngineError.alignFailed }
        let crop = image.warped(matrix: matrix, outWidth: size, outHeight: size)
        let input = crop.tensor(channelOrder: [0, 1, 2], mean: 127.5, std: 127.5)
        let tensor = ORTTensor(floats: input, count: UInt(input.count), shape: [1, 3, size, size] as [NSNumber])
        let outputs = try recognizer.run(withInputs: ["input": tensor], outputNames: ["output"])
        guard let out = outputs["output"] else { throw EngineError.alignFailed }
        var emb = out.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let norm = sqrt(emb.reduce(0) { $0 + $1 * $1 })
        guard norm > 0 else { throw EngineError.alignFailed }
        for i in emb.indices { emb[i] /= norm }
        return emb
    }

    func latent(fromEmbedding emb: [Float]) -> [Float] {
        // latent = normalize(emb @ emap), emap row-major [512][512]:
        // out[j] = sum_i emb[i] * emap[i*512 + j]
        var out = [Float](repeating: 0, count: 512)
        for i in 0..<512 where emb[i] != 0 {
            let base = i * 512
            let e = emb[i]
            for j in 0..<512 { out[j] += e * emap[base + j] }
        }
        let norm = sqrt(out.reduce(0) { $0 + $1 * $1 })
        if norm > 0 { for j in out.indices { out[j] /= norm } }
        return out
    }

    func swapOne(target: RGBImage, face: DetectedFace, latent: [Float]) throws -> RGBImage {
        let size = 128
        guard let matrix = similarityTransform(
            src: face.landmarks,
            dst: FaceTemplate.scaled(FaceTemplate.arcface128, size: size))
        else { throw EngineError.alignFailed }
        let crop = target.warped(matrix: matrix, outWidth: size, outHeight: size)
        let input = crop.tensor(channelOrder: [0, 1, 2], mean: 0, std: 255)
        let targetTensor = ORTTensor(floats: input, count: UInt(input.count),
                                     shape: [1, 3, size, size] as [NSNumber])
        let sourceTensor = ORTTensor(floats: latent, count: UInt(latent.count),
                                     shape: [1, 512] as [NSNumber])
        let outputs = try swapper.run(withInputs: ["target": targetTensor, "source": sourceTensor],
                                      outputNames: ["output"])
        guard let out = outputs["output"] else { throw EngineError.alignFailed }
        let data = out.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let swappedCrop = RGBImage.fromTensor01(data, width: size, height: size)
        return pasteBack(base: target, crop: swappedCrop, mask: ovalMask(size: size),
                         alignMatrix: matrix)
    }

    /// Full image swap: source face (largest) onto every face in target.
    func swap(source: RGBImage, target: RGBImage) throws -> (RGBImage, SwapTimings) {
        var timings = SwapTimings()
        let t0 = Date()

        var t = Date()
        let sourceFaces = try detectFaces(in: source)
        timings.detectSourceMs = Date().timeIntervalSince(t) * 1000
        guard let sourceFace = sourceFaces.max(by: {
            $0.box.width * $0.box.height < $1.box.width * $1.box.height
        }) else { throw EngineError.noFace("源脸图") }

        t = Date()
        let emb = try embedding(of: source, face: sourceFace)
        let latent = latent(fromEmbedding: emb)
        timings.embedMs = Date().timeIntervalSince(t) * 1000

        t = Date()
        let targetFaces = try detectFaces(in: target)
        timings.detectTargetMs = Date().timeIntervalSince(t) * 1000
        guard !targetFaces.isEmpty else { throw EngineError.noFace("目标图") }

        t = Date()
        var result = target
        for face in targetFaces {
            result = try swapOne(target: result, face: face, latent: latent)
        }
        timings.swapMs = Date().timeIntervalSince(t) * 1000
        timings.facesSwapped = targetFaces.count
        timings.totalMs = Date().timeIntervalSince(t0) * 1000
        return (result, timings)
    }
}
