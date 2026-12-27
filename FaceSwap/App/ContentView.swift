import SwiftUI
import PhotosUI
import UniformTypeIdentifiers
import Photos

@MainActor
final class AppModel: ObservableObject {
    @Published var sourceImage: UIImage?
    @Published var targetImage: UIImage?
    @Published var resultImage: UIImage?
    @Published var statusText: String = ""
    @Published var isWorking = false
    @Published var savedMessage: String?
    @Published var videoURL: URL?
    @Published var videoProgress: Double?
    @Published var resultVideoURL: URL?
    @Published var isVideoWorking = false
    @Published var videoETA: String = ""
    @Published var videoBoost512 = true
    @Published var saveAlert: String?
    private var activeSwapper: VideoSwapper?

    let modelStore = ModelStore()
    private var engine: FaceSwapEngine?

    func runSwap() {
        guard let sourceImage, let targetImage else { return }
        isWorking = true
        statusText = "处理中…（首次运行要编译 CoreML 模型，可能等一两分钟）"
        savedMessage = nil
        let store = modelStore
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let engine: FaceSwapEngine
                if let existing = await self.engine {
                    engine = existing
                } else {
                    engine = try await MainActor.run { try FaceSwapEngine(modelStore: store) }
                    await MainActor.run { self.engine = engine }
                }
                guard let source = RGBImage(uiImage: sourceImage),
                      let target = RGBImage(uiImage: targetImage)
                else { throw EngineError.alignFailed }
                let (result, timings) = try engine.swap(source: source, target: target)
                let ui = result.uiImage()
                await MainActor.run {
                    self.resultImage = ui
                    self.isWorking = false
                    self.statusText = String(
                        format: "完成：换了 %d 张脸，总 %.0f ms（检测源 %.0f / 特征 %.0f / 检测目标 %.0f / 换脸 %.0f）\n%@",
                        timings.facesSwapped, timings.totalMs, timings.detectSourceMs,
                        timings.embedMs, timings.detectTargetMs, timings.swapMs,
                        engine.providerSummary)
                }
            } catch {
                await MainActor.run {
                    self.isWorking = false
                    self.statusText = "失败：\(error.localizedDescription)"
                }
            }
        }
    }

    func runVideoSwap() {
        guard let sourceImage, let videoURL else { return }
        isVideoWorking = true
        videoProgress = 0
        resultVideoURL = nil
        statusText = "视频处理中…逐帧换脸，别锁屏切走"
        let store = modelStore
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let engine: FaceSwapEngine
                if let existing = await self.engine {
                    engine = existing
                } else {
                    engine = try await MainActor.run { try FaceSwapEngine(modelStore: store) }
                    await MainActor.run { self.engine = engine }
                }
                guard let source = RGBImage(uiImage: sourceImage) else {
                    throw EngineError.alignFailed
                }
                engine.videoPixelBoost = await self.videoBoost512
                let latent = try engine.latentForSource(source)
                let swapper = VideoSwapper(engine: engine, latent: latent)
                await MainActor.run {
                    self.activeSwapper = swapper
                    UIApplication.shared.isIdleTimerDisabled = true
                }
                let start = Date()
                swapper.onProgress = { done, total in
                    let elapsed = Date().timeIntervalSince(start)
                    let eta = done > 0 ? elapsed / Double(done) * Double(total - done) : 0
                    Task { @MainActor in
                        self.videoProgress = Double(done) / Double(max(1, total))
                        self.videoETA = "已处理 \(done)/\(total) 帧，约剩 \(Int(eta / 60)) 分钟"
                    }
                }
                let out = try swapper.process(inputURL: videoURL)
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.activeSwapper = nil
                    self.resultVideoURL = out
                    self.isVideoWorking = false
                    self.videoProgress = nil
                    self.statusText = "视频完成，点下面保存到相册"
                }
            } catch {
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.activeSwapper = nil
                    self.isVideoWorking = false
                    self.videoProgress = nil
                    self.statusText = "视频失败：\(error.localizedDescription)"
                }
            }
        }
    }

    func cancelVideoSwap() { activeSwapper?.isCancelled = true }

    func saveResultVideo() {
        guard let resultVideoURL else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self?.savedMessage = "没有相册写入权限" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: resultVideoURL)
            } completionHandler: { success, error in
                Task { @MainActor in
                    self?.savedMessage = success ? "视频已保存到相册"
                        : "保存失败：\(error?.localizedDescription ?? "未知错误")"
                }
            }
        }
    }

    func saveResult() {
        guard let resultImage else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self?.savedMessage = "没有相册写入权限" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAsset(from: resultImage)
            } completionHandler: { success, error in
                Task { @MainActor in
                    self?.savedMessage = success ? "已保存到相册"
                        : "保存失败：\(error?.localizedDescription ?? "未知错误")"
                }
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var model = AppModel()
    // ModelStore is a separate ObservableObject; without observing it here,
    // download progress/state changes never re-render the UI.
    @ObservedObject private var modelStore: ModelStore

    init() {
        let model = AppModel()
        _model = StateObject(wrappedValue: model)
        _modelStore = ObservedObject(wrappedValue: model.modelStore)
    }
    @State private var activePicker: PickerKind?
    enum PickerKind: Identifiable {
        case source, target, video
        var id: Int { hashValue }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    modelSection
                    HStack(spacing: 12) {
                        pickerCard(title: "源脸（一张正脸）", image: model.sourceImage) {
                            activePicker = .source
                        }
                        pickerCard(title: "目标图", image: model.targetImage) {
                            activePicker = .target
                        }
                    }
                    Button {
                        model.runSwap()
                    } label: {
                        if model.isWorking {
                            ProgressView().frame(maxWidth: .infinity)
                        } else {
                            Text("开始换脸").frame(maxWidth: .infinity)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isWorking || model.sourceImage == nil
                              || model.targetImage == nil || !modelsReady)

                    if let result = model.resultImage {
                        Image(uiImage: result)
                            .resizable().scaledToFit()
                            .cornerRadius(12)
                        Button("保存到相册") { model.saveResult() }
                            .buttonStyle(.bordered)
                        if let saved = model.savedMessage {
                            Text(saved).font(.footnote).foregroundStyle(.secondary)
                        }
                    }
                    Divider()
                    Button {
                        activePicker = .video
                    } label: {
                        Label(model.videoURL == nil ? "选目标视频" : "已选视频（点按更换）",
                              systemImage: "video.badge.plus")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    Picker("视频清晰度", selection: $model.videoBoost512) {
                        Text("快速 256").tag(false)
                        Text("高清 512").tag(true)
                    }
                    .pickerStyle(.segmented)
                    Button {
                        model.runVideoSwap()
                    } label: {
                        if model.isVideoWorking {
                            ProgressView(value: model.videoProgress ?? 0)
                                .frame(maxWidth: .infinity)
                        } else {
                            Text("开始视频换脸").frame(maxWidth: .infinity)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isVideoWorking || model.sourceImage == nil
                              || model.videoURL == nil || !modelsReady)
                    if model.isVideoWorking {
                        Text(model.videoETA).font(.footnote).foregroundStyle(.secondary)
                        Button("取消处理", role: .destructive) { model.cancelVideoSwap() }
                            .buttonStyle(.bordered)
                    }
                    if model.resultVideoURL != nil {
                        Button("保存视频到相册") { model.saveResultVideo() }
                            .buttonStyle(.bordered)
                    }
                    if !model.statusText.isEmpty {
                        Text(model.statusText)
                            .font(.footnote)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    Text("自用原型：模型首次启动从 FaceFusion 官方资产下载（约 594MB），全程本机处理，不上传图片。只用自己有权使用的素材。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                .padding()
                .frame(maxWidth: 760)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("换脸原型")
            .sheet(item: $activePicker) { kind in
                MediaPicker(isVideo: kind == .video) { image, url in
                    switch kind {
                    case .source: model.sourceImage = image
                    case .target: model.targetImage = image
                    case .video:
                        model.videoURL = url
                        model.resultVideoURL = nil
                    }
                }
            }
        }
    }

    private var modelsReady: Bool {
        if case .ready = modelStore.state { return true }
        return false
    }

    @ViewBuilder
    private var modelSection: some View {
        switch modelStore.state {
        case .checking:
            ProgressView("检查模型…")
        case .missing(let done, let total):
            VStack(spacing: 8) {
                Text("模型未下载（\(done / 1_000_000) / \(total / 1_000_000) MB）")
                Button("下载模型（约 594MB，建议 Wi-Fi）") { modelStore.downloadAll() }
                    .buttonStyle(.borderedProminent)
            }
        case .downloading(let fileName, _, let overall):
            VStack(spacing: 8) {
                ProgressView(value: overall)
                Text("下载 \(fileName) … \(Int(overall * 100))%").font(.footnote)
            }
        case .verifying(let fileName):
            ProgressView("校验 \(fileName) …")
        case .ready:
            Label("模型就绪", systemImage: "checkmark.circle")
                .font(.footnote).foregroundStyle(.green)
        case .failed(let message):
            VStack(spacing: 8) {
                Text(message).font(.footnote).foregroundStyle(.red)
                Button("重试") {
                    modelStore.refreshState()
                    modelStore.downloadAll()
                }.buttonStyle(.bordered)
            }
        }
    }

    private func pickerCard(title: String, image: UIImage?,
                            action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 8) {
                if let image {
                    Image(uiImage: image)
                        .resizable().scaledToFill()
                        .frame(height: 160).clipped().cornerRadius(12)
                } else {
                    RoundedRectangle(cornerRadius: 12)
                        .fill(Color.secondary.opacity(0.15))
                        .frame(height: 160)
                        .overlay { Image(systemName: "photo.badge.plus").font(.title) }
                }
                Text(title).font(.footnote)
            }
        }
        .buttonStyle(.plain)
    }
}


/// UIKit PHPicker (iOS 14+) instead of SwiftUI PhotosPicker, whose
/// PHPickerFilter.images Swift symbol is missing on iOS 16.3 (launch crash).
struct MediaPicker: UIViewControllerRepresentable {
    let isVideo: Bool
    let onPick: (UIImage?, URL?) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration()
        config.filter = isVideo ? .videos : .images
        config.selectionLimit = 1
        let picker = PHPickerViewController(configuration: config)
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ vc: PHPickerViewController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(self) }

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        let parent: MediaPicker
        init(_ parent: MediaPicker) { self.parent = parent }

        func picker(_ picker: PHPickerViewController,
                    didFinishPicking results: [PHPickerResult]) {
            parent.dismiss()
            guard let provider = results.first?.itemProvider else { return }
            if parent.isVideo {
                provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) { url, _ in
                    guard let url else { return }
                    let dest = FileManager.default.temporaryDirectory
                        .appendingPathComponent("input-\(UUID().uuidString).\(url.pathExtension)")
                    try? FileManager.default.removeItem(at: dest)
                    try? FileManager.default.copyItem(at: url, to: dest)
                    DispatchQueue.main.async { self.parent.onPick(nil, dest) }
                }
            } else {
                provider.loadObject(ofClass: UIImage.self) { object, _ in
                    DispatchQueue.main.async {
                        self.parent.onPick(object as? UIImage, nil)
                    }
                }
            }
        }
    }
}
