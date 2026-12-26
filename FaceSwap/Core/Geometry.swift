import Foundation
import CoreGraphics

/// 2x3 affine matrix: [a b tx; c d ty]
struct Affine: Equatable {
    var a: Double, b: Double, tx: Double
    var c: Double, d: Double, ty: Double

    func apply(_ p: CGPoint) -> CGPoint {
        CGPoint(x: a * Double(p.x) + b * Double(p.y) + tx,
                y: c * Double(p.x) + d * Double(p.y) + ty)
    }

    func inverted() -> Affine? {
        let det = a * d - b * c
        guard abs(det) > 1e-12 else { return nil }
        let ia = d / det, ib = -b / det, ic = -c / det, id = a / det
        return Affine(a: ia, b: ib, tx: -(ia * tx + ib * ty),
                      c: ic, d: id, ty: -(ic * tx + id * ty))
    }
}

/// Least-squares similarity transform (uniform scale + rotation + translation,
/// no reflection) mapping `src` points onto `dst` points. Umeyama without
/// reflection correction, which is what face alignment wants.
func similarityTransform(src: [CGPoint], dst: [CGPoint]) -> Affine? {
    guard src.count == dst.count, src.count >= 2 else { return nil }
    let n = Double(src.count)
    let msx = src.reduce(0.0) { $0 + Double($1.x) } / n
    let msy = src.reduce(0.0) { $0 + Double($1.y) } / n
    let mdx = dst.reduce(0.0) { $0 + Double($1.x) } / n
    let mdy = dst.reduce(0.0) { $0 + Double($1.y) } / n
    var sxx = 0.0, sxy = 0.0, syx = 0.0, syy = 0.0, varSrc = 0.0
    for i in src.indices {
        let x = Double(src[i].x) - msx, y = Double(src[i].y) - msy
        let u = Double(dst[i].x) - mdx, v = Double(dst[i].y) - mdy
        sxx += x * u; sxy += x * v; syx += y * u; syy += y * v
        varSrc += x * x + y * y
    }
    guard varSrc > 1e-9 else { return nil }
    // For similarity [a -b; b a] (in x,y -> u,v form):
    let a = (sxx + syy) / varSrc
    let b = (sxy - syx) / varSrc
    // Affine rows: u = a*x - b*y + tx ; v = b*x + a*y + ty
    let tx = mdx - (a * msx - b * msy)
    let ty = mdy - (b * msx + a * msy)
    return Affine(a: a, b: -b, tx: tx, c: b, d: a, ty: ty)
}

struct DetectedFace {
    var box: CGRect          // in original image pixels
    var score: Float
    var landmarks: [CGPoint] // 5 points, original image pixels
}

private func iou(_ r1: CGRect, _ r2: CGRect) -> Double {
    let inter = r1.intersection(r2)
    guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
    let interArea = Double(inter.width * inter.height)
    let union = Double(r1.width * r1.height + r2.width * r2.height) - interArea
    return union > 0 ? interArea / union : 0
}

func nonMaxSuppression(_ faces: [DetectedFace], iouThreshold: Double = 0.4) -> [DetectedFace] {
    var kept: [DetectedFace] = []
    for face in faces.sorted(by: { $0.score > $1.score }) {
        if kept.allSatisfy({ iou($0.box, face.box) < iouThreshold }) {
            kept.append(face)
        }
    }
    return kept
}

/// Decode SCRFD/RetinaFace-10G outputs.
/// Model outputs (verified from the ONNX graph): 9 tensors, for strides
/// 8/16/32: scores [N,1], bbox distances [N,4], landmark distances [N,10],
/// N = (size/stride)^2 * 2 anchors. Distances are in stride units.
/// Coordinates come back in detector-input pixels; caller rescales.
func decodeSCRFD(outputs: [[Float]], inputSize: Int, scoreThreshold: Float) -> [DetectedFace] {
    let strides = [8, 16, 32]
    var faces: [DetectedFace] = []
    guard outputs.count == 9 else { return faces }
    for (level, stride) in strides.enumerated() {
        let scores = outputs[level]
        let boxes = outputs[level + 3]
        let kps = outputs[level + 6]
        let grid = inputSize / stride
        let count = grid * grid * 2
        guard scores.count >= count, boxes.count >= count * 4, kps.count >= count * 10 else { continue }
        for i in 0..<count {
            let score = scores[i]
            guard score >= scoreThreshold else { continue }
            let cell = i / 2
            let ax = Double(cell % grid) * Double(stride)
            let ay = Double(cell / grid) * Double(stride)
            let s = Double(stride)
            let x1 = ax - Double(boxes[i * 4 + 0]) * s
            let y1 = ay - Double(boxes[i * 4 + 1]) * s
            let x2 = ax + Double(boxes[i * 4 + 2]) * s
            let y2 = ay + Double(boxes[i * 4 + 3]) * s
            var landmarks: [CGPoint] = []
            for k in 0..<5 {
                landmarks.append(CGPoint(
                    x: ax + Double(kps[i * 10 + k * 2 + 0]) * s,
                    y: ay + Double(kps[i * 10 + k * 2 + 1]) * s))
            }
            faces.append(DetectedFace(
                box: CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1),
                score: score, landmarks: landmarks))
        }
    }
    return nonMaxSuppression(faces)
}

/// 5-point alignment templates, normalized to crop size.
/// arcface_112_v2: recognizer crop. arcface_128: inswapper target crop.
/// (Standard ArcFace template points used by InsightFace/FaceFusion.)
enum FaceTemplate {
    static let arcface112v2: [CGPoint] = [
        CGPoint(x: 0.34191607, y: 0.46157411),
        CGPoint(x: 0.65653393, y: 0.45983393),
        CGPoint(x: 0.50022500, y: 0.64050536),
        CGPoint(x: 0.37097589, y: 0.82469196),
        CGPoint(x: 0.63151696, y: 0.82325089),
    ]
    static let arcface128: [CGPoint] = [
        CGPoint(x: 0.36167656, y: 0.40387734),
        CGPoint(x: 0.63696719, y: 0.40235469),
        CGPoint(x: 0.50019687, y: 0.56044219),
        CGPoint(x: 0.38710391, y: 0.72160547),
        CGPoint(x: 0.61507734, y: 0.72034453),
    ]
    static func scaled(_ template: [CGPoint], size: Int) -> [CGPoint] {
        template.map { CGPoint(x: $0.x * CGFloat(size), y: $0.y * CGFloat(size)) }
    }
}
