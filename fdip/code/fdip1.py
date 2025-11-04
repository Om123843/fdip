import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread(r"C:\Users\DELL\OneDrive\Desktop\hanuman.jpg" , cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Image file not found. Please check the file path.")

def increase_brightness(image, value=50):
    bright_image = cv2.add(image, value)
    return bright_image

def decrease_brightness(image, value=50):
    dark_image = cv2.subtract(image, value)
    return dark_image

def thresholding(image, threshold=128):
    _, thresh_image = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return thresh_image

def negative(image):
    neg_image = 255 - image
    return neg_image

def log_transform(image):
    c = 255 / (np.log(1 + np.max(image)))
    log_image = c * np.log(1 + image.astype(np.float32))
    log_image = np.array(log_image, dtype=np.uint8)
    return log_image

def power_law_transform(image, gamma=0.5):
    normalized_img = image / 255.0
    gamma_corrected = np.power(normalized_img, gamma)
    gamma_image = np.uint8(gamma_corrected * 255)
    return gamma_image

bright_img = increase_brightness(img, 50)
dark_img = decrease_brightness(img, 50)
thresh_img = thresholding(img, 128)
neg_img = negative(img)
log_img = log_transform(img)
power_img = power_law_transform(img, gamma=0.5)

titles = ['Original', 'Brightness +50', 'Brightness -50', 'Thresholding',
          'Negative', 'Log Transform', 'Power Law (Gamma=0.5)']

images = [img, bright_img, dark_img, thresh_img, neg_img, log_img, power_img]

plt.figure(figsize=(16, 9))
for i, image in enumerate(images):
    plt.subplot(2, 4, i+1)
    plt.imshow(image, cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
