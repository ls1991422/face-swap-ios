import Foundation

/// Extracts the emap matrix (512x512 float32) from inswapper_128_fp16.onnx
/// at runtime, so no derived model weights are committed to the public repo
/// or bundled in the IPA. The matrix is the last graph initializer
/// (verified 2026-12-26: name "initializer", dims [512,512], float32,
/// raw_data 1,048,576 bytes).
///
/// Minimal protobuf wire-format reader for just the fields we need:
///   ModelProto.graph = field 7
///   GraphProto.initializer = field 5 (repeated TensorProto)
///   TensorProto.dims = field 1 (packed varint), data_type = field 2,
///               raw_data = field 9 (bytes)
enum EmapExtractor {
    static func extract(fromModelAt path: String) throws -> [Float] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path), options: [.mappedIfSafe])
        let bytes = [UInt8](data)
        guard let graph = field(bytes, number: 7, wireType: 2) else {
            throw err("graph field not found")
        }
        let initializers = fields(graph, number: 5, wireType: 2)
        guard let last = initializers.last else { throw err("no initializers") }
        // dims is repeated int64: packed (wire 2) or one varint each (wire 0).
        var dims = fields(last, number: 1, wireType: 2).flatMap { packedVarints($0) }
        if dims.isEmpty { dims = varintFields(last, number: 1).map { Int($0) } }
        let dataType = varintField(last, number: 2) ?? 0
        guard dims == [512, 512], dataType == 1 else {
            throw err("last initializer is dims=\(dims) type=\(dataType), expected [512,512] float32")
        }
        guard let raw = field(last, number: 9, wireType: 2), raw.count == 512 * 512 * 4 else {
            throw err("emap raw_data missing or wrong size")
        }
        // Unaligned-safe little-endian float32 decode.
        var floats = [Float](repeating: 0, count: 512 * 512)
        for i in floats.indices {
            let bits = UInt32(raw[i * 4]) | UInt32(raw[i * 4 + 1]) << 8
                | UInt32(raw[i * 4 + 2]) << 16 | UInt32(raw[i * 4 + 3]) << 24
            floats[i] = Float(bitPattern: bits)
        }
        return floats
    }

    private static func err(_ msg: String) -> NSError {
        NSError(domain: "EmapExtractor", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
    }

    // MARK: - protobuf wire helpers

    private static func readVarint(_ bytes: [UInt8], _ pos: inout Int) -> UInt64? {
        var result: UInt64 = 0
        var shift: UInt64 = 0
        while pos < bytes.count {
            let byte = bytes[pos]; pos += 1
            result |= UInt64(byte & 0x7F) << shift
            if byte & 0x80 == 0 { return result }
            shift += 7
            if shift >= 64 { return nil }
        }
        return nil
    }

    /// All length-delimited payloads for `number`.
    private static func fields(_ bytes: [UInt8], number: Int, wireType: Int) -> [[UInt8]] {
        var out: [[UInt8]] = []
        var pos = 0
        while pos < bytes.count {
            guard let tag = readVarint(bytes, &pos) else { break }
            let fieldNumber = Int(tag >> 3), wt = Int(tag & 7)
            switch wt {
            case 0:
                _ = readVarint(bytes, &pos)
            case 2:
                guard let len = readVarint(bytes, &pos), pos + Int(len) <= bytes.count else { return out }
                if fieldNumber == number && wt == wireType {
                    out.append(Array(bytes[pos..<(pos + Int(len))]))
                }
                pos += Int(len)
            case 5:
                pos += 4
            case 1:
                pos += 8
            default:
                return out
            }
        }
        return out
    }

    private static func field(_ bytes: [UInt8], number: Int, wireType: Int) -> [UInt8]? {
        fields(bytes, number: number, wireType: wireType).first
    }

    private static func varintField(_ bytes: [UInt8], number: Int) -> UInt64? {
        var pos = 0
        while pos < bytes.count {
            guard let tag = readVarint(bytes, &pos) else { return nil }
            let fieldNumber = Int(tag >> 3), wt = Int(tag & 7)
            switch wt {
            case 0:
                let value = readVarint(bytes, &pos)
                if fieldNumber == number { return value }
            case 2:
                guard let len = readVarint(bytes, &pos) else { return nil }
                pos += Int(len)
            case 5: pos += 4
            case 1: pos += 8
            default: return nil
            }
        }
        return nil
    }

    /// All varint (wire type 0) values for `number`.
    private static func varintFields(_ bytes: [UInt8], number: Int) -> [UInt64] {
        var out: [UInt64] = []
        var pos = 0
        while pos < bytes.count {
            guard let tag = readVarint(bytes, &pos) else { break }
            let fieldNumber = Int(tag >> 3), wt = Int(tag & 7)
            switch wt {
            case 0:
                let value = readVarint(bytes, &pos)
                if fieldNumber == number, let value { out.append(value) }
            case 2:
                guard let len = readVarint(bytes, &pos) else { return out }
                pos += Int(len)
            case 5: pos += 4
            case 1: pos += 8
            default: return out
            }
        }
        return out
    }

    private static func packedVarints(_ bytes: [UInt8]) -> [Int] {
        var out: [Int] = []
        var pos = 0
        while pos < bytes.count {
            guard let v = readVarint(bytes, &pos) else { break }
            out.append(Int(v))
        }
        return out
    }
}
