import AVFoundation
import CoreVideo
import Foundation

enum VideoError: LocalizedError {
    case noVideoTrack
    case readerFailed(String)
    case writerFailed(String)
    var errorDescription: String? {
        switch self {
        case .noVideoTrack: return "视频里没有视频轨"
        case .readerFailed(let m): return "读取视频失败: \(m)"
        case .writerFailed(let m): return "写入视频失败: \(m)"
        }
    }
}

/// Frame-by-frame video face swap. Decodes upright (preferredTransform
/// applied via video composition), swaps every detected face per frame at
/// 512 with pixel boost by default, re-encodes H.264 and copies audio
/// (decoded to AAC). Longest side defaults to the original 1280; the optional
/// 省电 preset lowers it, but the default output stays exactly as before.
final class VideoSwapper {
    private let engine: FaceSwapEngine
    private let latent: [Float]
    var onProgress: ((Int, Int) -> Void)?
    var onThermalThrottle: ((Bool) -> Void)?
    var isCancelled = false
    private var thermalThrottled = false

    init(engine: FaceSwapEngine, latent: [Float]) {
        self.engine = engine
        self.latent = latent
    }

    func process(inputURL: URL, maxDimension: Int = 1280) throws -> URL {
        let asset = AVURLAsset(url: inputURL)
        guard let videoTrack = asset.tracks(withMediaType: .video).first else {
            throw VideoError.noVideoTrack
        }
        let natural = videoTrack.naturalSize.applying(videoTrack.preferredTransform)
        var width = Int(abs(natural.width).rounded())
        var height = Int(abs(natural.height).rounded())
        let cap = Double(max(2, maxDimension))
        let scale = min(1, cap / Double(max(width, height)))
        width = max(2, Int(Double(width) * scale) / 2 * 2)
        height = max(2, Int(Double(height) * scale) / 2 * 2)
        let fps = max(1, Double(videoTrack.nominalFrameRate))
        let totalFrames = max(1, Int(asset.duration.seconds * fps))

        let composition = AVMutableVideoComposition()
        composition.renderSize = CGSize(width: width, height: height)
        composition.frameDuration = CMTime(value: 1, timescale: CMTimeScale(fps.rounded()))
        let instruction = AVMutableVideoCompositionInstruction()
        instruction.timeRange = CMTimeRange(start: .zero, duration: asset.duration)
        let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: videoTrack)
        let renderScale = CGFloat(width) / abs(natural.width)
        layer.setTransform(videoTrack.preferredTransform
            .concatenating(CGAffineTransform(scaleX: renderScale, y: renderScale)), at: .zero)
        instruction.layerInstructions = [layer]
        composition.instructions = [instruction]

        let reader = try AVAssetReader(asset: asset)
        let videoOutput = AVAssetReaderVideoCompositionOutput(
            videoTracks: [videoTrack],
            videoSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        videoOutput.videoComposition = composition
        videoOutput.alwaysCopiesSampleData = false
        reader.add(videoOutput)

        var audioOutput: AVAssetReaderTrackOutput?
        if let audioTrack = asset.tracks(withMediaType: .audio).first {
            let out = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: 44100,
                AVNumberOfChannelsKey: 2,
            ])
            out.alwaysCopiesSampleData = false
            if reader.canAdd(out) {
                reader.add(out)
                audioOutput = out
            }
        }

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("faceswap-\(UUID().uuidString).mp4")
        let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
        let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: width * height * 4,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ])
        videoInput.expectsMediaDataInRealTime = false
        writer.add(videoInput)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ])

        var audioInput: AVAssetWriterInput?
        if audioOutput != nil {
            let input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 44100,
                AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 128000,
            ])
            input.expectsMediaDataInRealTime = false
            if writer.canAdd(input) {
                writer.add(input)
                audioInput = input
            }
        }

        guard reader.startReading() else {
            throw VideoError.readerFailed(reader.error?.localizedDescription ?? "未知")
        }
        guard writer.startWriting() else {
            throw VideoError.writerFailed(writer.error?.localizedDescription ?? "未知")
        }
        writer.startSession(atSourceTime: .zero)

        let group = DispatchGroup()
        var failure: Error?

        if let audioOutput, let audioInput {
            group.enter()
            DispatchQueue(label: "faceswap.audio").async {
                while true {
                    let done: Bool = autoreleasepool {
                        guard let sample = audioOutput.copyNextSampleBuffer() else { return true }
                        while !audioInput.isReadyForMoreMediaData {
                            Thread.sleep(forTimeInterval: 0.005)
                        }
                        return !audioInput.append(sample)
                    }
                    if done { break }
                }
                audioInput.markAsFinished()
                group.leave()
            }
        }

        var frameIndex = 0
        // autoreleasepool per frame: without it, sample buffers / pixel
        // buffers / ORT tensors accumulate for the whole video and iOS
        // jetsam-kills the app partway through (seen at ~1/3 on device).
        while !isCancelled {
            let done: Bool = autoreleasepool {
                guard let sample = videoOutput.copyNextSampleBuffer() else { return true }
                guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else { return false }
                let time = CMSampleBufferGetPresentationTimeStamp(sample)
                // Thermal guard: if the phone gets hot, reduce tile parallelism
                // and slow the frame loop so it can cool. Never lower
                // resolution, pixel boost or detection quality: output clarity
                // must stay unchanged.
                if frameIndex % 30 == 0 {
                    let state = ProcessInfo.processInfo.thermalState
                    if state == .serious || state == .critical {
                        if !thermalThrottled {
                            thermalThrottled = true
                            onThermalThrottle?(true)
                        }
                        engine.tileConcurrency = state == .critical ? 1 : 2
                        Thread.sleep(forTimeInterval: state == .critical ? 0.05 : 0.015)
                    } else if thermalThrottled {
                        // Cooled down: back to full original speed.
                        thermalThrottled = false
                        engine.tileConcurrency = 4
                        onThermalThrottle?(false)
                    }
                }
                let frame = RGBImage(pixelBuffer: pixelBuffer)
                let swapped = (try? engine.swapFrame(frame, latent: latent)) ?? frame
                while !videoInput.isReadyForMoreMediaData {
                    Thread.sleep(forTimeInterval: 0.005)
                }
                if let outBuffer = swapped.pixelBuffer(width: width, height: height) {
                    if !adaptor.append(outBuffer, withPresentationTime: time) {
                        failure = VideoError.writerFailed(writer.error?.localizedDescription ?? "追加帧失败")
                        return true
                    }
                }
                frameIndex += 1
                if frameIndex % 5 == 0 { onProgress?(frameIndex, totalFrames) }
                return false
            }
            if done { break }
        }
        videoInput.markAsFinished()
        group.wait()
        if isCancelled {
            writer.cancelWriting()
            throw VideoError.writerFailed("已取消")
        }

        if let failure { throw failure }
        if reader.status == .failed {
            throw VideoError.readerFailed(reader.error?.localizedDescription ?? "未知")
        }
        let semaphore = DispatchSemaphore(value: 0)
        writer.finishWriting { semaphore.signal() }
        semaphore.wait()
        guard writer.status == .completed else {
            throw VideoError.writerFailed(writer.error?.localizedDescription ?? "未知")
        }
        onProgress?(totalFrames, totalFrames)
        return outURL
    }
}

extension RGBImage {
    init(pixelBuffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let base = CVPixelBufferGetBaseAddress(pixelBuffer)!.assumingMemoryBound(to: UInt8.self)
        var px = [UInt8](repeating: 0, count: w * h * 3)
        px.withUnsafeMutableBufferPointer { dst in
            let d = dst.baseAddress!
            for y in 0..<h {
                let row = base + y * rowBytes
                var di = y * w * 3
                for x in 0..<w {
                    let si = x * 4
                    d[di] = row[si + 2]
                    d[di + 1] = row[si + 1]
                    d[di + 2] = row[si]
                    di += 3
                }
            }
        }
        self.width = w
        self.height = h
        self.pixels = px
    }

    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        var buffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: true,
                     kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                  kCVPixelFormatType_32BGRA, attrs, &buffer) == kCVReturnSuccess,
              let buffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let copyW = min(width, self.width), copyH = min(height, self.height), srcStride = self.width
        pixels.withUnsafeBufferPointer { src in
            let s = src.baseAddress!
            for y in 0..<copyH {
                let row = base + y * rowBytes
                var si = y * srcStride * 3
                for x in 0..<copyW {
                    let di = x * 4
                    row[di] = s[si + 2]
                    row[di + 1] = s[si + 1]
                    row[di + 2] = s[si]
                    row[di + 3] = 255
                    si += 3
                }
            }
        }
        return buffer
    }
}
