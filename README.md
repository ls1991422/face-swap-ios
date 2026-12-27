# face-swap-ios（自用原型）

给现成图片/视频换脸的 iOS 自用 App：选一张源脸图，本机完成图片换脸或视频逐帧换脸（AVFoundation 解码/编码 + 保留音轨），再保存到相册。

不上架、不考虑签名：GitHub Actions 编**未签名 IPA**，签名安装由使用者自行处理。

## 架构

FaceFusion / Deep-Live-Cam 是桌面 Python 程序，不能直接编译成 IPA。本项目用 Swift 重写精简管线，代码全部自写（管线原理参考 InsightFace / FaceFusion 的公开实现，未复制其代码）：

```
源脸图 ─► retinaface_10g 检测 ─► 5 点对齐 (arcface_112_v2, 112²)
       ─► arcface_w600k_r50 ─► 512 维 embedding（L2 归一化）
       ─► latent = normalize(embedding @ emap)        emap 运行时从模型提取
目标图 ─► retinaface_10g 检测（每张脸）─► 5 点对齐 (arcface_128, 128²)
       ─► inswapper_128_fp16 ─► 椭圆羽化 mask 贴回
```

通道顺序/归一化（与参考实现一致，写错就偏色或掉点）：
检测 BGR、`(x-127.5)/128`；识别 RGB、`x/127.5-1`；换脸 RGB、`x/255`，输出 RGB 0..1。

### ONNX Runtime 接入（为什么自己编）

微软官方 Swift 包仓库 `microsoft/onnxruntime-swift-package-manager` 自 2026-11-18 起 404，2026-12-26 实测仍未恢复（主仓库 `microsoft/onnxruntime` 已恢复）。因此不用官方 SPM、不用来历不明的镜像：

- CI 从官方源码 `microsoft/onnxruntime` **v1.32.0** 用其自带脚本 `tools/ci_build/github/apple/build_apple_framework.py` 编 `onnxruntime.xcframework`（含 CoreML EP），只编 iphoneos/arm64 一片（`ci/ort_ios_build_settings.json`，由官方 `default_full_ios_framework_build_settings.json` 裁剪），产物走 Actions cache，key 含版本+设置哈希。
- App 侧是自写的 ObjC++ 薄封装 `FaceSwap/ORT/ORTWrapper.{h,mm}`，走 ORT 稳定 C API；Swift 只看这个封装。会话创建依次尝试：CoreML EP（MLProgram + 全部计算单元 + 磁盘模型缓存）→ CoreML 旧 flags API → CPU，界面上会显示实际用的是哪条。

### 模型（运行时下载，不进仓库、不进安装包）

首次启动从 FaceFusion 官方资产 release 下载，SHA256 校验后存 Application Support。清单在 `FaceSwap/Resources/models.json`：

| 模型 | 用途 | 大小 | 来源 |
|---|---|---|---|
| retinaface_10g.onnx | 人脸检测+5 点 | 16.9 MB | facefusion/facefusion-assets `models-3.0.0` |
| arcface_w600k_r50.onnx | 身份特征 | 174.4 MB | 同上 |
| inswapper_128_fp16.onnx | 换脸 | 277.7 MB | 同上 |

合计约 469 MB。三个模型的 SHA256 已于 2026-12-26 本地计算，并与官方同名 `.hash` 文件（CRC32）逐一对上。模型为 InsightFace 非商用许可，**仅自用**；公开仓库里不放模型、不放任何密钥。emap 矩阵（512×512）是模型权重的一部分，同样不进仓库：App 运行时用极简 protobuf 解析从已下载的 inswapper 模型最后一个 initializer 提取（`FaceSwap/Core/EmapExtractor.swift`，与 `scripts/extract_emap.py` 同逻辑，已验证与 onnx 库提取逐元素一致）。

## 构建（GitHub Actions，公开仓库）

仓库建**公开**：macOS runner 额度免费。代价是代码、workflow 日志、产物（未签名 IPA）公开可见——所以模型与密钥绝不进仓库（已由 `.gitignore` + workflow 里“安装包内不得有 .onnx”的检查兜底）。若改私有，macOS 分钟按 10 倍扣费，ORT 编译那步会很快吃掉免费额度，只能靠缓存。

`.github/workflows/ios.yml` 流程：恢复/构建 ORT xcframework → XcodeGen 按 `project.yml` 生成工程（避免手写 pbxproj）→ `xcodebuild` iphoneos 未签名编译（`CODE_SIGNING_ALLOWED=NO` 等）→ 打包 `Payload/` 成 `FaceSwap-unsigned.ipa` → upload-artifact（保留 14 天）。

本地 Mac 编译（可选）：先按 workflow 里 ORT 那步把 `Vendor/` 备好，再 `brew install xcodegen && xcodegen generate`，用 Xcode 打开工程即可。

## 用户需手动做的事

1. GitHub 建公开仓库，建议名 `face-swap-ios`（账号 ls1991422）。
2. 把本目录内容推上去（或授权 Muse 的 GitHub App 访问该仓库后由 Muse 推）。
3. Actions 跑完后下载 artifact 里的未签名 IPA，自行签名安装。
4. 首次打开 App 下载模型（约 469MB，建议 Wi-Fi），选源脸图+目标图验证。

## 性能 / 发热（0.2.1）

- **默认视频清晰度不变**：`原画` 仍是长边 1280、512 pixel boost、每 3 帧检测，与旧版输出一致。
- 引擎创建（3 个 ORT/CoreML session）改到后台线程，不再阻塞主线程导致界面卡顿。
- 0.2.0 曾把 512 的 4 个 tile 改成顺序跑、ORT 线程降到 2，实测体感明显变慢；0.2.1 恢复 4 路并发（保持原画质）和 4 线程，tile 拷贝改用 unsafe buffer 提升速度。
- BGRA↔RGB、RGB↔tensor、UIImage↔RGB 等逐像素转换改用 unsafe buffer；椭圆 mask 按尺寸缓存，避免每帧重复计算。
- 手机温度达到 serious/critical 时把 tile 并行数从 4 降到 2（critical 降到 1）并短暂停顿降温，温度回落后恢复 4；不降分辨率、不关 pixel boost、不降检测频率。
- 新增可选 `省电` 档（长边 960、256、每 4 帧检测），会明显降低清晰度，需手动选择；默认不启用。

## 验证情况

已验证（2026-12-26，`scripts/verify_pipeline.py`，结果 `docs/verify-results.txt`）：
相似变换数学、SCRFD 解码（合成植入检测）、latent 归一化、椭圆 mask、三个模型大小/SHA256、emap 原始解析与 onnx 库提取一致、三个模型输入输出名与形状。

未验证 / 已知风险：
- **未做端到端数值验证**：没用真实人脸图跑过推理（本机 Linux、无 ORT iOS 环境），换脸效果、偏色、贴合度要真机看。界面会显示各阶段耗时与实际 EP，先看这两个数。
- **真机性能未知**：iPhone 18 Pro Max 上单图耗时、发热、内存均未测；首次运行 CoreML 编译三个模型可能等一两分钟（已开磁盘缓存，之后应快）。
- **CoreML EP 算子覆盖**：inswapper 图含 AdaIN 式 ReduceMean/Sqrt/Div、Resize、Pad 等，CoreML 可能只接管子图、其余落 CPU；若会话创建失败会自动降级 CPU（慢但能跑）。fp16 模型在 CoreML 上的数值精度未测。
- **latent 归一化分歧**：InsightFace 原版是 `normalize(normed_emb @ emap)`（本项目采用）；FaceFusion 是 `emb @ emap / ||emb||`（不做第二次归一化），两者 latent 模长不同，效果差异未实测。若换脸身份感太弱/太强，这是第一个要调的旋钮。
- **贴回融合是椭圆羽化**，没有遮挡 mask（头发、手、眼镜遮脸时会穿帮），也没有人脸修复（GFPGAN）和颜色匹配；128² 换脸贴到大图上会偏糊。这些是第二阶段的事。
- 检测阈值 0.5、目标图所有脸都换、源脸取最大一张；图片最长边压到 2048。
- ORT 从源码编译耗时未实测（官方 CI 给 iOS xcframework 的超时是 300 分钟量级，本项目只编一片且走缓存，首次 workflow 可能很久；若超时/失败，先改回官方未裁剪 settings 或拆分构建）。
- XcodeGen 生成的工程与 Swift 代码未经 Xcode 编译验证（本机无 Xcode），首次 CI 大概率要修几轮编译错误。

## 许可说明

本仓库代码为自用，未附开源许可证（默认保留所有权利）。第三方组件见 `NOTICE.md`。模型非商用、仅自用；只用自己有权使用的素材。
