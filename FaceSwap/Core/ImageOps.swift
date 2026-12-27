import Foundation
import UIKit

/// Plain RGB888 image buffer. All pipeline math works on this so channel
/// order is explicit (models differ: detector wants BGR, the rest RGB).
struct RGBImage {
    var width: Int
    var height: Int
    var pixels: [UInt8] // RGB, row-major, 3 bytes per pixel

    init(width: Int, height: Int, fill: UInt8 = 0) {
        self.width = width
        self.height = height
        self.pixels = [UInt8](repeating: fill, count: width * height * 3)
    }

    init?(uiImage: UIImage) {
        // Normalize orientation by drawing, cap longest side at 2048 for the
        // prototype (memory + speed); coordinates stay in this space.
        let maxSide: CGFloat = 2048
        let scale = min(1, maxSide / max(uiImage.size.width, uiImage.size.height))
        let w = max(1, Int((uiImage.size.width * scale).rounded()))
        let h = max(1, Int((uiImage.size.height * scale).rounded()))
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        guard let ctx = CGContext(data: &rgba, width: w, height: h,
                                  bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        // Raw CGContext origin is bottom-left; UIKit drawing expects a
        // flipped context, otherwise the image lands upside down.
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)
        UIGraphicsPushContext(ctx)
        uiImage.draw(in: CGRect(x: 0, y: 0, width: w, height: h))
        UIGraphicsPopContext()
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        rgba.withUnsafeBufferPointer { src in
            rgb.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                var si = 0, di = 0
                for _ in 0..<(w * h) {
                    d[di] = s[si]
                    d[di + 1] = s[si + 1]
                    d[di + 2] = s[si + 2]
                    si += 4; di += 3
                }
            }
        }
        self.width = w
        self.height = h
        self.pixels = rgb
    }

    func uiImage() -> UIImage? {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        pixels.withUnsafeBufferPointer { src in
            rgba.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                var si = 0, di = 0
                for _ in 0..<(width * height) {
                    d[di] = s[si]
                    d[di + 1] = s[si + 1]
                    d[di + 2] = s[si + 2]
                    d[di + 3] = 255
                    si += 3; di += 4
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8,
                               bitsPerPixel: 32, bytesPerRow: width * 4,
                               space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                               provider: provider, decode: nil,
                               shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return UIImage(cgImage: cg)
    }

    /// Bilinear sample at fractional coords; black outside.
    func sample(x: Double, y: Double) -> (Double, Double, Double) {
        guard x >= -0.5, y >= -0.5, x <= Double(width) - 0.5, y <= Double(height) - 0.5 else {
            return (0, 0, 0)
        }
        let x0 = Int(floor(x)), y0 = Int(floor(y))
        let fx = x - Double(x0), fy = y - Double(y0)
        func px(_ xx: Int, _ yy: Int, _ c: Int) -> Double {
            let cx = min(max(xx, 0), width - 1), cy = min(max(yy, 0), height - 1)
            return Double(pixels[(cy * width + cx) * 3 + c])
        }
        var out = (0.0, 0.0, 0.0)
        let w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy)
        let w01 = (1 - fx) * fy, w11 = fx * fy
        out.0 = px(x0, y0, 0) * w00 + px(x0 + 1, y0, 0) * w10 + px(x0, y0 + 1, 0) * w01 + px(x0 + 1, y0 + 1, 0) * w11
        out.1 = px(x0, y0, 1) * w00 + px(x0 + 1, y0, 1) * w10 + px(x0, y0 + 1, 1) * w01 + px(x0 + 1, y0 + 1, 1) * w11
        out.2 = px(x0, y0, 2) * w00 + px(x0 + 1, y0, 2) * w10 + px(x0, y0 + 1, 2) * w01 + px(x0 + 1, y0 + 1, 2) * w11
        return out
    }

    func resized(width newW: Int, height newH: Int) -> RGBImage {
        var out = RGBImage(width: newW, height: newH)
        let sx = Double(width) / Double(newW), sy = Double(height) / Double(newH)
        for y in 0..<newH {
            for x in 0..<newW {
                let (r, g, b) = sample(x: (Double(x) + 0.5) * sx - 0.5,
                                       y: (Double(y) + 0.5) * sy - 0.5)
                let i = (y * newW + x) * 3
                out.pixels[i] = UInt8(min(255, max(0, r.rounded())))
                out.pixels[i + 1] = UInt8(min(255, max(0, g.rounded())))
                out.pixels[i + 2] = UInt8(min(255, max(0, b.rounded())))
            }
        }
        return out
    }

    /// Warp by affine (src -> dst coords): for each dst pixel, sample src at
    /// inverse-mapped position. `matrix` maps src image coords to output coords.
    func warped(matrix: Affine, outWidth: Int, outHeight: Int) -> RGBImage {
        guard let inv = matrix.inverted() else { return RGBImage(width: outWidth, height: outHeight) }
        var out = RGBImage(width: outWidth, height: outHeight)
        for y in 0..<outHeight {
            for x in 0..<outWidth {
                let p = inv.apply(CGPoint(x: x, y: y))
                let (r, g, b) = sample(x: Double(p.x), y: Double(p.y))
                let i = (y * outWidth + x) * 3
                out.pixels[i] = UInt8(min(255, max(0, r.rounded())))
                out.pixels[i + 1] = UInt8(min(255, max(0, g.rounded())))
                out.pixels[i + 2] = UInt8(min(255, max(0, b.rounded())))
            }
        }
        return out
    }

    /// NCHW float tensor. channelOrder: [0,1,2]=RGB, [2,1,0]=BGR.
    /// value = (pixel - mean) / std, applied per channel after reordering.
    func tensor(channelOrder: [Int], mean: Float, std: Float) -> [Float] {
        let plane = width * height
        var out = [Float](repeating: 0, count: 3 * plane)
        let c0 = channelOrder[0], c1 = channelOrder[1], c2 = channelOrder[2]
        pixels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                for i in 0..<plane {
                    let p = i * 3
                    d[i] = (Float(s[p + c0]) - mean) / std
                    d[plane + i] = (Float(s[p + c1]) - mean) / std
                    d[2 * plane + i] = (Float(s[p + c2]) - mean) / std
                }
            }
        }
        return out
    }

    /// Build from NCHW float tensor in 0...1 RGB.
    static func fromTensor01(_ data: [Float], width: Int, height: Int, scale: Float = 1, offset: Float = 0) -> RGBImage {
        var img = RGBImage(width: width, height: height)
        let plane = width * height
        data.withUnsafeBufferPointer { src in
            img.pixels.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                for i in 0..<plane {
                    let p = i * 3
                    d[p] = UInt8((min(1, max(0, s[i] * scale + offset)) * 255).rounded())
                    d[p + 1] = UInt8((min(1, max(0, s[plane + i] * scale + offset)) * 255).rounded())
                    d[p + 2] = UInt8((min(1, max(0, s[2 * plane + i] * scale + offset)) * 255).rounded())
                }
            }
        }
        return img
    }
}

/// Feathered oval mask in crop space (0...1), size x size.
/// Ellipse slightly taller than wide, soft edge via smoothstep on normalized
/// radius. This is the prototype blend; a learned occluder mask is phase 2+.
func ovalMask(size: Int) -> [Float] {
    var mask = [Float](repeating: 0, count: size * size)
    let cx = Double(size) / 2, cy = Double(size) / 2
    let rx = Double(size) * 0.46, ry = Double(size) * 0.50
    for y in 0..<size {
        for x in 0..<size {
            let dx = (Double(x) - cx) / rx
            let dy = (Double(y) - cy) / ry
            let r = sqrt(dx * dx + dy * dy)
            // 1 inside r<0.78, 0 outside r>1.0, smooth between.
            let t = min(1, max(0, (1.0 - r) / 0.16))
            mask[y * size + x] = Float(t * t * (3 - 2 * t))
        }
    }
    return mask
}

/// Paste `crop` (size x size) back into `base` using inverse of the
/// alignment matrix (base coords -> crop coords), blending with oval mask.
func pasteBack(base: RGBImage, crop: RGBImage, mask: [Float], alignMatrix: Affine) -> RGBImage {
    guard let inv = alignMatrix.inverted() else { return base }
    var out = base
    let size = crop.width
    // Bounding box of crop corners in base space.
    let corners = [CGPoint(x: 0, y: 0), CGPoint(x: size, y: 0),
                   CGPoint(x: 0, y: size), CGPoint(x: size, y: size)].map { inv.apply($0) }
    let minX = max(0, Int(floor(corners.map(\.x).min() ?? 0)))
    let maxX = min(base.width - 1, Int(ceil(corners.map(\.x).max() ?? 0)))
    let minY = max(0, Int(floor(corners.map(\.y).min() ?? 0)))
    let maxY = min(base.height - 1, Int(ceil(corners.map(\.y).max() ?? 0)))
    guard maxX >= minX, maxY >= minY else { return base }
    for y in minY...maxY {
        for x in minX...maxX {
            let p = alignMatrix.apply(CGPoint(x: x, y: y))
            guard p.x >= 0, p.y >= 0, p.x < CGFloat(size), p.y < CGFloat(size) else { continue }
            // Bilinear mask sample.
            let mx = min(size - 1, max(0, Int(p.x))), my = min(size - 1, max(0, Int(p.y)))
            let m = Double(mask[my * size + mx])
            guard m > 0.001 else { continue }
            let (r, g, b) = crop.sample(x: Double(p.x), y: Double(p.y))
            let i = (y * base.width + x) * 3
            out.pixels[i] = UInt8(min(255, max(0, (r * m + Double(base.pixels[i]) * (1 - m)).rounded())))
            out.pixels[i + 1] = UInt8(min(255, max(0, (g * m + Double(base.pixels[i + 1]) * (1 - m)).rounded())))
            out.pixels[i + 2] = UInt8(min(255, max(0, (b * m + Double(base.pixels[i + 2]) * (1 - m)).rounded())))
        }
    }
    return out
}
