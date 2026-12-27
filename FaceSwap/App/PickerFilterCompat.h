#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN

typedef void (^FSPickerCompletion)(UIImage *_Nullable image, NSURL *_Nullable videoURL);

/// Objective-C wrapper around PHPickerViewController.
///
/// The Swift PhotosUI overlay is not ABI-stable across OS releases: with the
/// Xcode 16 (iOS 18.5) SDK, `PHPickerFilter.images` / `.videos` written in
/// Swift emit references to Swift static-let symbols that are missing from
/// the overlay shipped with iOS 16.3.1, so dyld aborts at launch with
/// "Symbol not found: _$s8PhotosUI14PHPickerFilterV6imagesACvgZ".
/// The underlying Objective-C API (PHPickerConfiguration / PHPickerFilter
/// class properties, available since iOS 14) does not have that problem, so
/// the picker is built and driven here in Objective-C. Swift only sees this
/// header (no PhotosUI types) - do not move this code back into Swift.
API_AVAILABLE(ios(14.0))
@interface FSPickerDelegate : NSObject

- (instancetype)initWithVideo:(BOOL)isVideo
                   completion:(FSPickerCompletion)completion NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/// Returns a configured PHPickerViewController (typed as UIViewController so
/// Swift does not have to name any PhotosUI type). The delegate is `self`;
/// the caller must keep this object alive until picking finishes.
- (UIViewController *)makePickerViewController;

@end

NS_ASSUME_NONNULL_END
