// ORTWrapper.h
// Minimal Objective-C++ wrapper around the ONNX Runtime C API.
//
// Why not the official Swift package? As of 2026-12-26 the
// microsoft/onnxruntime-swift-package-manager repository returns 404
// (gone since 2026-11-18), so CI builds onnxruntime.xcframework from the
// official microsoft/onnxruntime source (v1.32.0, CoreML EP enabled) and
// this wrapper talks to it through the stable C API. No third-party code.
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// One float32 tensor: flat data + shape.
@interface ORTTensor : NSObject
@property (nonatomic, strong) NSData *data;          // float32, row-major
@property (nonatomic, strong) NSArray<NSNumber *> *shape;
- (instancetype)initWithFloats:(const float *)floats
                         count:(NSUInteger)count
                         shape:(NSArray<NSNumber *> *)shape;
@end

/// One ONNX Runtime session for one model file.
/// Tries CoreML EP first (MLProgram, all compute units, on-disk model cache),
/// falls back to the legacy CoreML flags API, then to CPU. `providerUsed`
/// reports which path actually created the session.
@interface ORTSessionWrapper : NSObject
@property (nonatomic, readonly, copy) NSString *providerUsed;
- (nullable instancetype)initWithModelPath:(NSString *)modelPath
                           cacheDirectory:(nullable NSString *)cacheDirectory
                                    error:(NSError **)error;
/// Run with named inputs; returns named outputs (float32 tensors).
- (nullable NSDictionary<NSString *, ORTTensor *> *)runWithInputs:(NSDictionary<NSString *, ORTTensor *> *)inputs
                                                     outputNames:(NSArray<NSString *> *)outputNames
                                                           error:(NSError **)error;
@end

NS_ASSUME_NONNULL_END
