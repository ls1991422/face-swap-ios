// ORTWrapper.mm — see ORTWrapper.h for why this exists.
#import "ORTWrapper.h"
// coreml_provider_factory.h includes onnxruntime_c_api.h itself; the C
// header has no include guard, so including both breaks the build
// (noexcept typedef redeclaration errors).
#include "coreml_provider_factory.h"
#include <cstring>
#include <vector>

static const OrtApi *ORTAPI(void) {
    static const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    return api;
}

static NSError *ORTError(OrtStatus *status) {
    const OrtApi *api = ORTAPI();
    NSString *msg = status ? [NSString stringWithUTF8String:api->GetErrorMessage(status)]
                           : @"unknown ONNX Runtime error";
    if (status) api->ReleaseStatus(status);
    return [NSError errorWithDomain:@"ORTWrapper" code:1
                           userInfo:@{NSLocalizedDescriptionKey: msg}];
}

@implementation ORTTensor
- (instancetype)initWithFloats:(const float *)floats
                         count:(NSUInteger)count
                         shape:(NSArray<NSNumber *> *)shape {
    self = [super init];
    if (self) {
        _data = [NSData dataWithBytes:floats length:count * sizeof(float)];
        _shape = [shape copy];
    }
    return self;
}
@end

@implementation ORTSessionWrapper {
    OrtEnv *_env;
    OrtSession *_session;
    OrtMemoryInfo *_memoryInfo;
}

- (void)dealloc {
    const OrtApi *api = ORTAPI();
    if (_session) api->ReleaseSession(_session);
    if (_memoryInfo) api->ReleaseMemoryInfo(_memoryInfo);
    if (_env) api->ReleaseEnv(_env);
}

// Build session options for one provider attempt. attempt: 0=CoreML(V2 options),
// 1=CoreML(legacy flags), 2=CPU. Returns NULL and sets error on failure.
- (OrtSessionOptions *)optionsForAttempt:(int)attempt
                          cacheDirectory:(NSString *)cacheDirectory
                                   error:(NSError **)error {
    const OrtApi *api = ORTAPI();
    OrtSessionOptions *options = NULL;
    OrtStatus *status = api->CreateSessionOptions(&options);
    if (status) { if (error) *error = ORTError(status); return NULL; }
    // Restored to 4: 2 threads measurably slowed the CPU subgraphs and video.
    // Heat is handled by thermal-aware tile concurrency instead of starving
    // every run (the thermal guard lowers parallel tiles when the phone is hot).
    api->SetIntraOpNumThreads(options, 4);
    api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL);

    if (attempt == 0) {
        // Provider-options API: MLProgram + all compute units + persistent
        // CoreML model cache so repeat launches skip recompilation.
        const char *keys[] = {"ModelFormat", "MLComputeUnits", "EnableOnSubgraphs", "ModelCacheDirectory"};
        const char *values[] = {"MLProgram", "ALL", "1",
                                cacheDirectory ? cacheDirectory.UTF8String : ""};
        int numKeys = cacheDirectory ? 4 : 3;
        status = api->SessionOptionsAppendExecutionProvider(options, "CoreML", keys, values, numKeys);
    } else if (attempt == 1) {
        uint32_t flags = COREML_FLAG_CREATE_MLPROGRAM | COREML_FLAG_ENABLE_ON_SUBGRAPH;
        status = OrtSessionOptionsAppendExecutionProvider_CoreML(options, flags);
    }
    if (status) {
        api->ReleaseSessionOptions(options);
        if (error) *error = ORTError(status);
        return NULL;
    }
    return options;
}

- (instancetype)initWithModelPath:(NSString *)modelPath
                   cacheDirectory:(NSString *)cacheDirectory
                            error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    const OrtApi *api = ORTAPI();

    OrtStatus *status = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "FaceSwap", &_env);
    if (status) { if (error) *error = ORTError(status); return nil; }
    status = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &_memoryInfo);
    if (status) { if (error) *error = ORTError(status); return nil; }

    if (cacheDirectory) {
        [[NSFileManager defaultManager] createDirectoryAtPath:cacheDirectory
                                  withIntermediateDirectories:YES attributes:nil error:nil];
    }

    NSArray<NSString *> *names = @[@"CoreML (MLProgram, cached)", @"CoreML (legacy flags)", @"CPU"];
    NSError *lastError = nil;
    for (int attempt = 0; attempt < 3; attempt++) {
        NSError *attemptError = nil;
        OrtSessionOptions *options = [self optionsForAttempt:attempt
                                              cacheDirectory:cacheDirectory
                                                       error:&attemptError];
        if (!options) { lastError = attemptError; continue; }
        OrtSession *session = NULL;
        status = api->CreateSession(_env, modelPath.UTF8String, options, &session);
        api->ReleaseSessionOptions(options);
        if (!status && session) {
            _session = session;
            _providerUsed = names[attempt];
            return self;
        }
        lastError = ORTError(status);
    }
    if (error) *error = lastError;
    return nil;
}

- (NSDictionary<NSString *, ORTTensor *> *)runWithInputs:(NSDictionary<NSString *, ORTTensor *> *)inputs
                                             outputNames:(NSArray<NSString *> *)outputNames
                                                   error:(NSError **)error {
    const OrtApi *api = ORTAPI();
    std::vector<const char *> inputNames;
    std::vector<OrtValue *> inputValues;
    // Keep shape storage alive for the duration of the call.
    std::vector<std::vector<int64_t>> shapes;

    for (NSString *name in inputs) {
        ORTTensor *tensor = inputs[name];
        std::vector<int64_t> shape;
        for (NSNumber *dim in tensor.shape) shape.push_back(dim.longLongValue);
        shapes.push_back(shape);
        OrtValue *value = NULL;
        OrtStatus *status = api->CreateTensorWithDataAsOrtValue(
            _memoryInfo, (void *)tensor.data.bytes, tensor.data.length,
            shapes.back().data(), shapes.back().size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value);
        if (status) {
            for (OrtValue *v : inputValues) api->ReleaseValue(v);
            if (error) *error = ORTError(status);
            return nil;
        }
        inputNames.push_back(name.UTF8String);
        inputValues.push_back(value);
    }

    std::vector<const char *> outNames;
    for (NSString *name in outputNames) outNames.push_back(name.UTF8String);
    std::vector<OrtValue *> outputValues(outputNames.count, NULL);

    OrtStatus *status = api->Run(_session, NULL,
                                 inputNames.data(), inputValues.data(), inputNames.size(),
                                 outNames.data(), outNames.size(), outputValues.data());
    for (OrtValue *v : inputValues) api->ReleaseValue(v);
    if (status) {
        for (OrtValue *v : outputValues) if (v) api->ReleaseValue(v);
        if (error) *error = ORTError(status);
        return nil;
    }

    NSMutableDictionary<NSString *, ORTTensor *> *result = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0; i < outputNames.count; i++) {
        OrtValue *value = outputValues[i];
        OrtTensorTypeAndShapeInfo *info = NULL;
        status = api->GetTensorTypeAndShape(value, &info);
        if (status) {
            for (OrtValue *v : outputValues) if (v) api->ReleaseValue(v);
            if (error) *error = ORTError(status);
            return nil;
        }
        size_t dimCount = 0;
        api->GetDimensionsCount(info, &dimCount);
        std::vector<int64_t> dims(dimCount);
        api->GetDimensions(info, dims.data(), dimCount);
        api->ReleaseTensorTypeAndShapeInfo(info);

        float *data = NULL;
        status = api->GetTensorMutableData(value, (void **)&data);
        if (status) {
            for (OrtValue *v : outputValues) if (v) api->ReleaseValue(v);
            if (error) *error = ORTError(status);
            return nil;
        }
        NSUInteger count = 1;
        NSMutableArray<NSNumber *> *shape = [NSMutableArray array];
        for (int64_t d : dims) { count *= (NSUInteger)d; [shape addObject:@(d)]; }
        result[outputNames[i]] = [[ORTTensor alloc] initWithFloats:data count:count shape:shape];
    }
    for (OrtValue *v : outputValues) if (v) api->ReleaseValue(v);
    return result;
}
@end
