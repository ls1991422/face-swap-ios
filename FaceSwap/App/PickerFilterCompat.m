#import "PickerFilterCompat.h"
#import <PhotosUI/PhotosUI.h>

API_AVAILABLE(ios(14.0))
@interface FSPickerDelegate () <PHPickerViewControllerDelegate>
@property (nonatomic, assign, readonly) BOOL isVideo;
@property (nonatomic, copy, readonly) FSPickerCompletion completion;
@end

@implementation FSPickerDelegate

- (instancetype)initWithVideo:(BOOL)isVideo completion:(FSPickerCompletion)completion {
    self = [super init];
    if (self) {
        _isVideo = isVideo;
        _completion = [completion copy];
    }
    return self;
}

- (UIViewController *)makePickerViewController {
    PHPickerConfiguration *config = [[PHPickerConfiguration alloc] init];
    // Objective-C spelling of PHPickerFilter.images / .videos. Calling the
    // Swift static getters here would recreate the iOS 16 launch crash.
    config.filter = self.isVideo ? [PHPickerFilter videosFilter] : [PHPickerFilter imagesFilter];
    config.selectionLimit = 1;
    PHPickerViewController *picker = [[PHPickerViewController alloc] initWithConfiguration:config];
    picker.delegate = self;
    return picker;
}

- (void)picker:(PHPickerViewController *)picker
    didFinishPicking:(NSArray<PHPickerResult *> *)results {
    [picker dismissViewControllerAnimated:YES completion:nil];
    NSItemProvider *provider = results.firstObject.itemProvider;
    if (provider == nil) { return; }

    FSPickerCompletion completion = self.completion;
    if (self.isVideo) {
        // UTTypeMovie.identifier (UniformTypeIdentifiers) == "public.movie".
        [provider loadFileRepresentationForTypeIdentifier:@"public.movie"
                                        completionHandler:^(NSURL *_Nullable url, NSError *_Nullable error) {
            if (url == nil) { return; }
            // The URL is only valid inside this handler: copy it to our own
            // temp file before hopping to the main queue.
            NSString *name = [NSString stringWithFormat:@"input-%@.%@", [[NSUUID UUID] UUIDString], url.pathExtension];
            NSURL *dest = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];
            NSFileManager *fm = [NSFileManager defaultManager];
            [fm removeItemAtURL:dest error:NULL];
            NSError *copyError = nil;
            if (![fm copyItemAtURL:url toURL:dest error:&copyError]) { return; }
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(nil, dest);
            });
        }];
    } else {
        [provider loadObjectOfClass:UIImage.class
                  completionHandler:^(id<NSItemProviderReading> _Nullable object, NSError *_Nullable error) {
            UIImage *image = [object isKindOfClass:UIImage.class] ? (UIImage *)object : nil;
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(image, nil);
            });
        }];
    }
}

@end
