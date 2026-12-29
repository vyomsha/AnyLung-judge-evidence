import io
import cv2
import numpy as np
from PIL import Image


def pil_to_rgb_array(image):
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        return np.array(image)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return image.astype(np.uint8)
    raise TypeError("Input must be PIL Image or numpy array.")


def array_to_pil(array):
    array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def rotate(image, angle=10):
    arr = pil_to_rgb_array(image)
    h, w = arr.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        arr,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return array_to_pil(rotated)


def gaussian_blur(image, kernel_size=9):
    arr = pil_to_rgb_array(image)
    if kernel_size % 2 == 0:
        kernel_size += 1
    blurred = cv2.GaussianBlur(arr, (kernel_size, kernel_size), 0)
    return array_to_pil(blurred)


def motion_blur(image, kernel_size=15):
    arr = pil_to_rgb_array(image)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    kernel /= kernel_size
    blurred = cv2.filter2D(arr, -1, kernel)
    return array_to_pil(blurred)


def underexpose(image, factor=0.55, noise_sigma=8):
    arr = pil_to_rgb_array(image).astype(np.float32)
    arr = arr * factor
    noise = np.random.normal(0, noise_sigma, arr.shape)
    arr = arr + noise
    return array_to_pil(arr)


def overexpose(image, factor=1.45):
    arr = pil_to_rgb_array(image).astype(np.float32)
    arr = arr * factor
    arr = np.clip(arr, 0, 255)
    return array_to_pil(arr)


def add_noise(image, sigma=25):
    arr = pil_to_rgb_array(image).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    arr = arr + noise
    return array_to_pil(arr)


def low_contrast_haze(image, contrast_factor=0.55, haze_strength=35):
    arr = pil_to_rgb_array(image).astype(np.float32)

    mean = np.mean(arr, axis=(0, 1), keepdims=True)
    arr = mean + contrast_factor * (arr - mean)

    h, w = arr.shape[:2]
    y = np.linspace(-1, 1, h).reshape(h, 1)
    x = np.linspace(-1, 1, w).reshape(1, w)
    haze = np.exp(-(x**2 + y**2) / 1.5)
    haze = haze[..., None] * haze_strength

    arr = arr + haze
    return array_to_pil(arr)


def crop_edges(image, crop_fraction=0.08):
    arr = pil_to_rgb_array(image)
    h, w = arr.shape[:2]

    top = int(h * crop_fraction)
    bottom = int(h * crop_fraction)
    left = int(w * crop_fraction)
    right = int(w * crop_fraction)

    cropped = arr[top:h-bottom, left:w-right]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return array_to_pil(resized)


def jpeg_compression(image, quality=25):
    img = image.convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def resolution_loss(image, small_size=112):
    img = image.convert("RGB")
    original_size = img.size
    small = img.resize((small_size, small_size), Image.BILINEAR)
    restored = small.resize(original_size, Image.BILINEAR)
    return restored


DEGRADATIONS = {
    "rotation_10deg": lambda img: rotate(img, angle=10),
    "gaussian_blur": lambda img: gaussian_blur(img, kernel_size=9),
    "motion_blur": lambda img: motion_blur(img, kernel_size=15),
    "underexposure": lambda img: underexpose(img, factor=0.55, noise_sigma=8),
    "overexposure": lambda img: overexpose(img, factor=1.45),
    "noise": lambda img: add_noise(img, sigma=25),
    "low_contrast_haze": lambda img: low_contrast_haze(img, contrast_factor=0.55, haze_strength=35),
    "crop_edges": lambda img: crop_edges(img, crop_fraction=0.08),
    "jpeg_compression": lambda img: jpeg_compression(img, quality=25),
    "resolution_loss": lambda img: resolution_loss(img, small_size=112),
}
