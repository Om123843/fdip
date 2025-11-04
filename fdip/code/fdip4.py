import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_gaussian_noise(image, mean=0, var=0.01):
    sigma = var**0.5
    gauss = np.random.normal(mean, sigma, image.shape)
    noisy = image/255 + gauss
    noisy = np.clip(noisy, 0, 1)
    return np.uint8(noisy * 255)

def add_salt_pepper_noise(image, salt_prob=0.01, pepper_prob=0.01):
    noisy = image.copy()
    total_pixels = image.size
    num_salt = int(salt_prob * total_pixels)
    num_pepper = int(pepper_prob * total_pixels)
    coords_salt = [np.random.randint(0, i - 1, num_salt) for i in image.shape]
    coords_pepper = [np.random.randint(0, i - 1, num_pepper) for i in image.shape]
    noisy[coords_salt[0], coords_salt[1]] = 255
    noisy[coords_pepper[0], coords_pepper[1]] = 0
    return noisy

def add_impulse_noise(image, prob=0.02):
    noisy = image.copy()
    threshold = 1 - prob
    rnd = np.random.rand(*image.shape)
    noisy[rnd < prob/2] = 0
    noisy[rnd > threshold + prob/2] = 255
    return noisy

def plot_image_and_histogram(image, title):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.subplot(1,2,2)
    plt.hist(image.ravel(), bins=256, range=(0,255))
    plt.title(f"Histogram of {title}")
    plt.tight_layout()
    plt.show()

img_path = r"C:\Users\DELL\OneDrive\Desktop\hanuman.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image file not found. Check the path.")

gauss_img = add_gaussian_noise(img)
sp_img = add_salt_pepper_noise(img)
impulse_img = add_impulse_noise(img)

plot_image_and_histogram(img, "Original Image")
plot_image_and_histogram(gauss_img, "Gaussian Noise")
plot_image_and_histogram(sp_img, "Salt & Pepper Noise")
plot_image_and_histogram(impulse_img, "Impulse Noise")
