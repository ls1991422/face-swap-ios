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

/// Face-swap pipeline:
///   retinaface_10g (SCRFD decode) -> 5pt similarity align
///   -> arcface_w600k_r50 embedding -> hyperswap_1a_256
///   -> oval-mask paste back.
/// Channel orders / normalization match the reference implementations:
/// detector BGR (x-127.5)/128; recognizer RGB x/127.5-1; swapper RGB x/255,
/// output RGB 0...1. hyperswap consumes the L2-normalized embedding directly.
final class FaceSwapEngine {
    private let detector: ORTSessionWrapper
    private let recognizer: ORTSessionWrapper
    private let swapper: ORTSessionWrapper
    let providerSummary: String

    /// Not main-actor isolated on purpose: creating three ORT/CoreML sessions
    /// compiles/loads hundreds of MB of models and must never block the UI.
    init(detectorPath: String, recognizerPath: String, swapperPath: String,
         cacheDirectory: String) throws {
        detector = try ORTSessionWrapper(modelPath: detectorPath, cacheDirectory: cacheDirectory + "/det")
        recognizer = try ORTSessionWrapper(modelPath: recognizerPath, cacheDirectory: cacheDirectory + "/rec")
        swapper = try ORTSessionWrapper(modelPath: swapperPath, cacheDirectory: cacheDirectory + "/swap")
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
        // hyperswap takes the L2-normalized ArcFace embedding directly.
        emb
    }

    func swapOne(target: RGBImage, face: DetectedFace, latent: [Float], pixelBoost: Bool = true) throws -> RGBImage {
        // Pixel boost 512: warp at 512, split into 4 polyphase 256 tiles,
        // swap each tile, interleave back. Same trick as FaceFusion; much
        // sharper than a single 256 pass on a large face.
        let size = pixelBoost ? 512 : 256, tile = 256, boost = size / tile
        guard let matrix = similarityTransform(
            src: face.landmarks,
            dst: FaceTemplate.scaled(FaceTemplate.arcface128, size: size))
        else { throw EngineError.alignFailed }
        let crop = target.warped(matrix: matrix, outWidth: size, outHeight: size)
        let sourceTensor = ORTTensor(floats: latent, count: UInt(latent.count),
                                     shape: [1, 512] as [NSNumber])
        let tileCount = boost * boost
        // Pixel boost needs four 256 tiles for the same 512 output. Running
        // them sequentially made video ~4x slower, so run them concurrently
        // again. `tileConcurrency` caps how many hit the ANE/CPU at once and
        // is lowered by the thermal guard: output pixels stay identical.
        let gate = DispatchSemaphore(value: max(1, min(tileCount, tileConcurrency)))
        var tiles = [RGBImage?](repeating: nil, count: tileCount)
        var tileError: Error?
        let tileLock = NSLock()
        DispatchQueue.concurrentPerform(iterations: tileCount) { index in
            autoreleasepool {
                gate.wait()
                defer { gate.signal() }
                let dy = index / boost, dx = index % boost
                do {
                    var sub = RGBImage(width: tile, height: tile)
                    let xStep = boost * 3
                    crop.pixels.withUnsafeBufferPointer { src in
                        sub.pixels.withUnsafeMutableBufferPointer { dst in
                            let s = src.baseAddress!, d = dst.baseAddress!
                            for y in 0..<tile {
                                var si = ((y * boost + dy) * size + dx) * 3
                                var di = y * tile * 3
                                for _ in 0..<tile {
                                    d[di] = s[si]
                                    d[di + 1] = s[si + 1]
                                    d[di + 2] = s[si + 2]
                                    si += xStep; di += 3
                                }
                            }
                        }
                    }
                    let input = sub.tensor(channelOrder: [0, 1, 2], mean: 127.5, std: 127.5)
                    let targetTensor = ORTTensor(floats: input, count: UInt(input.count),
                                                 shape: [1, 3, tile, tile] as [NSNumber])
                    let outputs = try swapper.run(withInputs: ["target": targetTensor, "source": sourceTensor],
                                                  outputNames: ["output"])
                    guard let out = outputs["output"] else { throw EngineError.alignFailed }
                    let data = out.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    let swappedTile = RGBImage.fromTensor01(data, width: tile, height: tile, scale: 0.5, offset: 0.5)
                    tileLock.lock(); tiles[index] = swappedTile; tileLock.unlock()
                } catch {
                    tileLock.lock(); tileError = error; tileLock.unlock()
                }
            }
        }
        if let tileError { throw tileError }
        var swapped = RGBImage(width: size, height: size)
        for dy in 0..<boost {
            for dx in 0..<boost {
                guard let t = tiles[dy * boost + dx] else { continue }
                let xStep = boost * 3
                t.pixels.withUnsafeBufferPointer { src in
                    swapped.pixels.withUnsafeMutableBufferPointer { dst in
                        let s = src.baseAddress!, d = dst.baseAddress!
                        for y in 0..<tile {
                            var si = y * tile * 3
                            var di = ((y * boost + dy) * size + dx) * 3
                            for _ in 0..<tile {
                                d[di] = s[si]
                                d[di + 1] = s[si + 1]
                                d[di + 2] = s[si + 2]
                                si += 3; di += xStep
                            }
                        }
                    }
                }
            }
        }
        return pasteBack(base: target, crop: swapped, mask: cachedMask(size: size),
                         alignMatrix: matrix)
    }

    func latentForSource(_ source: RGBImage) throws -> [Float] {
        let faces = try detectFaces(in: source)
        guard let face = faces.max(by: { $0.box.width * $0.box.height < $1.box.width * $1.box.height })
        else { throw EngineError.noFace("源脸图") }
        return latent(fromEmbedding: try embedding(of: source, face: face))
    }

    private var cachedFaces: [DetectedFace] = []
    private var frameCounter = 0
    private var maskCache: [Int: [Float]] = [:]
    var videoPixelBoost = false
    var videoDetectionInterval = 3
    /// Max number of pixel-boost tiles running at once. 4 = original speed.
    var tileConcurrency = 4

    private func cachedMask(size: Int) -> [Float] {
        if let mask = maskCache[size] { return mask }
        let mask = ovalMask(size: size)
        maskCache[size] = mask
        return mask
    }

    /// Swap every face in one video frame; no face = frame unchanged.
    /// Detection runs every `videoDetectionInterval` frames, landmarks reused
    /// in between.
    func swapFrame(_ frame: RGBImage, latent: [Float]) throws -> RGBImage {
        frameCounter += 1
        let interval = max(1, videoDetectionInterval)
        if frameCounter % interval == 1 || cachedFaces.isEmpty {
            cachedFaces = try detectFaces(in: frame)
        }
        var result = frame
        for face in cachedFaces {
            result = try swapOne(target: result, face: face, latent: latent,
                                 pixelBoost: videoPixelBoost)
        }
        return result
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
