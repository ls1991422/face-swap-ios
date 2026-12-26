import SwiftUI
import PhotosUI
import Photos

@MainActor
final class AppModel: ObservableObject {
    @Published var sourceImage: UIImage?
    @Published var targetImage: UIImage?
    @Published var resultImage: UIImage?
    @Published var statusText: String = ""
    @Published var isWorking = false
    @Published var savedMessage: String?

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
    @State private var sourceItem: PhotosPickerItem?
    @State private var targetItem: PhotosPickerItem?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    modelSection
                    HStack(spacing: 12) {
                        pickerCard(title: "源脸（一张正脸）", image: model.sourceImage,
                                   selection: $sourceItem)
                        pickerCard(title: "目标图", image: model.targetImage,
                                   selection: $targetItem)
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
                    if !model.statusText.isEmpty {
                        Text(model.statusText)
                            .font(.footnote)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    Text("自用原型：模型首次启动从 FaceFusion 官方资产下载（约 594MB），全程本机处理，不上传图片。只用自己有权使用的素材。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("换脸原型")
            .onChange(of: sourceItem) { _, item in load(item, into: \.sourceImage) }
            .onChange(of: targetItem) { _, item in load(item, into: \.targetImage) }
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
                            selection: Binding<PhotosPickerItem?>) -> some View {
        PhotosPicker(selection: selection, matching: .images) {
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

    private func load(_ item: PhotosPickerItem?, into keyPath: ReferenceWritableKeyPath<AppModel, UIImage?>) {
        guard let item else { return }
        Task {
            if let data = try? await item.loadTransferable(type: Data.self),
               let image = UIImage(data: data) {
                model[keyPath: keyPath] = image
            }
        }
    }
}
