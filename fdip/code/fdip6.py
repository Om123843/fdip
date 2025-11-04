import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_gaussian_noise(image, mean=0, var=0.001):
    sigma = var ** 0.5
    gauss = np.random.normal(mean, sigma, image.shape)
    noisy = image + gauss
    return np.clip(noisy, 0, 1)

def gaussian_blur_kernel(size=9, sigma=2):
    k = cv2.getGaussianKernel(size, sigma)
    kernel = k @ k.T
    return kernel

def pad_kernel(kernel, shape):
    pad = np.zeros(shape)
    kh, kw = kernel.shape
    pad[:kh, :kw] = kernel
    pad = np.fft.ifftshift(pad)
    return pad

def inverse_filtering(degraded, H, eps=1e-5):
    G = np.fft.fft2(degraded)
    H = np.where(np.abs(H) < eps, eps, H)  
    F_hat = G / H
    f_hat = np.fft.ifft2(F_hat)
    return np.abs(f_hat)

def wiener_filter(degraded, H, K=0.01):
    G = np.fft.fft2(degraded)
    H_conj = np.conj(H)
    denominator = (np.abs(H) ** 2) + K
    F_hat = (H_conj / denominator) * G
    f_hat = np.fft.ifft2(F_hat)
    return np.abs(f_hat)

image_path = r"C:\Users\DELL\OneDrive\Desktop\hanuman.jpg"  
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError(f"Image not found at {image_path}")
image = image.astype(np.float32) / 255.0

noisy = add_gaussian_noise(image, var=0.001)

kernel = gaussian_blur_kernel(size=9, sigma=2)
H = pad_kernel(kernel, image.shape)
H = np.fft.fft2(H)

restored_inverse = inverse_filtering(noisy, H)
restored_inverse = np.clip(restored_inverse, 0, 1)

restored_wiener = wiener_filter(noisy, H, K=0.01)
restored_wiener = np.clip(restored_wiener, 0, 1)

plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.title("Original")
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.title("Noisy (Blur + Noise)")
plt.imshow(noisy, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.title("Inverse Filter")
plt.imshow(restored_inverse, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.title("Wiener Filter")
plt.imshow(restored_wiener, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()