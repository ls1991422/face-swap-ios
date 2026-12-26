import Foundation
import CryptoKit

struct ModelSpec: Decodable, Identifiable {
    var id: String
    var fileName: String
    var url: String
    var sizeBytes: Int64
    var sha256: String
}

private struct ModelManifest: Decodable {
    var version: Int
    var models: [ModelSpec]
}

/// Downloads the three ONNX models on first launch from the official
/// FaceFusion asset release (see models.json), verifies SHA256, and stores
/// them in Application Support. Models are never bundled or committed:
/// non-commercial model license, public repo.
@MainActor
final class ModelStore: NSObject, ObservableObject {
    enum State: Equatable {
        case checking
        case missing(downloadedBytes: Int64, totalBytes: Int64)
        case downloading(fileName: String, fraction: Double, overallFraction: Double)
        case verifying(fileName: String)
        case ready
        case failed(String)
    }

    @Published private(set) var state: State = .checking
    private(set) var specs: [ModelSpec] = []

    private var session: URLSession!
    private var currentTask: URLSessionDownloadTask?
    private var currentSpec: ModelSpec?
    private var queue: [ModelSpec] = []
    private var completedBytes: Int64 = 0

    var totalBytes: Int64 { specs.reduce(0) { $0 + $1.sizeBytes } }

    var modelsDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("Models", isDirectory: true)
    }

    func path(for id: String) -> String? {
        guard let spec = specs.first(where: { $0.id == id }) else { return nil }
        return modelsDirectory.appendingPathComponent(spec.fileName).path
    }

    override init() {
        super.init()
        session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        loadManifest()
        refreshState()
    }

    private func loadManifest() {
        guard let url = Bundle.main.url(forResource: "models", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let manifest = try? JSONDecoder().decode(ModelManifest.self, from: data)
        else {
            state = .failed("models.json 读取失败")
            return
        }
        specs = manifest.models
    }

    private func isDownloaded(_ spec: ModelSpec) -> Bool {
        let url = modelsDirectory.appendingPathComponent(spec.fileName)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64 else { return false }
        return size == spec.sizeBytes
    }

    func refreshState() {
        let done = specs.filter { isDownloaded($0) }
        if done.count == specs.count, !specs.isEmpty {
            state = .ready
        } else {
            state = .missing(downloadedBytes: done.reduce(0) { $0 + $1.sizeBytes },
                             totalBytes: totalBytes)
        }
    }

    func downloadAll() {
        queue = specs.filter { !isDownloaded($0) }
        completedBytes = specs.filter { isDownloaded($0) }.reduce(0) { $0 + $1.sizeBytes }
        try? FileManager.default.createDirectory(at: modelsDirectory,
                                                 withIntermediateDirectories: true)
        downloadNext()
    }

    private func downloadNext() {
        guard let spec = queue.first else {
            refreshState()
            return
        }
        currentSpec = spec
        state = .downloading(fileName: spec.fileName, fraction: 0,
                             overallFraction: Double(completedBytes) / Double(max(1, totalBytes)))
        guard let url = URL(string: spec.url) else {
            state = .failed("模型地址无效: \(spec.url)")
            return
        }
        currentTask = session.downloadTask(with: url)
        currentTask?.resume()
    }

    private func verifyAndStore(tempURL: URL, spec: ModelSpec) {
        state = .verifying(fileName: spec.fileName)
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let data = try Data(contentsOf: tempURL, options: [.mappedIfSafe])
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                guard digest == spec.sha256 else {
                    await MainActor.run {
                        self.state = .failed("\(spec.fileName) SHA256 不匹配，已丢弃。请重试下载。")
                    }
                    return
                }
                let dest = await self.modelsDirectory.appendingPathComponent(spec.fileName)
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.moveItem(at: tempURL, to: dest)
                await MainActor.run {
                    self.completedBytes += spec.sizeBytes
                    self.queue.removeFirst()
                    self.downloadNext()
                }
            } catch {
                await MainActor.run {
                    self.state = .failed("保存 \(spec.fileName) 失败: \(error.localizedDescription)")
                }
            }
        }
    }
}

extension ModelStore: URLSessionDownloadDelegate {
    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                                didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                                totalBytesExpectedToWrite: Int64) {
        Task { @MainActor in
            guard let spec = currentSpec else { return }
            let fraction = totalBytesExpectedToWrite > 0
                ? Double(totalBytesWritten) / Double(totalBytesExpectedToWrite) : 0
            let overall = Double(completedBytes + totalBytesWritten) / Double(max(1, totalBytes))
            state = .downloading(fileName: spec.fileName, fraction: fraction,
                                 overallFraction: min(1, overall))
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                                didFinishDownloadingTo location: URL) {
        // File at `location` is deleted when this returns; move it aside first.
        let stash = FileManager.default.temporaryDirectory
            .appendingPathComponent("model-\(UUID().uuidString).onnx")
        try? FileManager.default.moveItem(at: location, to: stash)
        Task { @MainActor in
            guard let spec = currentSpec else { return }
            verifyAndStore(tempURL: stash, spec: spec)
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask,
                                didCompleteWithError error: Error?) {
        guard let error else { return }
        Task { @MainActor in
            state = .failed("下载失败: \(error.localizedDescription)")
        }
    }
}
