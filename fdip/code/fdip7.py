import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import heapq

class Node:
    def __init__(self, symbol, freq):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None
    
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(freq_map):
    heap = [Node(sym, freq) for sym, freq in freq_map.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = Node(None, left.freq + right.freq)
        merged.left = left
        merged.right = right
        heapq.heappush(heap, merged)
    return heap[0]

def build_codes(node, prefix="", code_map=None):
    if code_map is None:
        code_map = {}
    if node.symbol is not None:
        code_map[node.symbol] = prefix
    else:
        build_codes(node.left, prefix + "0", code_map)
        build_codes(node.right, prefix + "1", code_map)
    return code_map

def huffman_encode(data, code_map):
    return ''.join(code_map[symbol] for symbol in data)

def huffman_decode(encoded_str, root):
    decoded = []
    node = root
    for bit in encoded_str:
        node = node.left if bit == '0' else node.right
        if node.symbol is not None:
            decoded.append(node.symbol)
            node = root
    return decoded

BLOCK_SIZE = 8

def dct_2d(block):
    return cv2.dct(block.astype(np.float32))

def idct_2d(block):
    return cv2.idct(block.astype(np.float32))

def quantize(block, q_matrix):
    return np.round(block / q_matrix).astype(np.int32)

def dequantize(block, q_matrix):
    return (block * q_matrix).astype(np.float32)

Q_MATRIX = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99]
])

def process_image_dct(image):
    h, w = image.shape
    h_pad = (BLOCK_SIZE - h % BLOCK_SIZE) % BLOCK_SIZE
    w_pad = (BLOCK_SIZE - w % BLOCK_SIZE) % BLOCK_SIZE
    padded = np.pad(image, ((0,h_pad),(0,w_pad)), mode='constant', constant_values=0)
    h_p, w_p = padded.shape

    dct_blocks = []
    for i in range(0, h_p, BLOCK_SIZE):
        for j in range(0, w_p, BLOCK_SIZE):
            block = padded[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
            dct_block = dct_2d(block)
            quant_block = quantize(dct_block, Q_MATRIX)
            dct_blocks.append(quant_block.flatten())

    data = np.concatenate(dct_blocks)
    return data, h, w, h_pad, w_pad

def reconstruct_image_dct(data, h, w, h_pad, w_pad):
    total_blocks = ((h + h_pad) // BLOCK_SIZE) * ((w + w_pad) // BLOCK_SIZE)
    data = data.astype(np.int32)
    blocks = np.split(data, total_blocks)
    img_recon = np.zeros((h + h_pad, w + w_pad), dtype=np.float32)

    idx = 0
    for i in range(0, h + h_pad, BLOCK_SIZE):
        for j in range(0, w + w_pad, BLOCK_SIZE):
            quant_block = blocks[idx].reshape((BLOCK_SIZE, BLOCK_SIZE))
            dequant_block = dequantize(quant_block, Q_MATRIX)
            idct_block = idct_2d(dequant_block)
            img_recon[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = idct_block
            idx += 1

    img_recon = img_recon[:h, :w]
    img_recon = np.clip(img_recon, 0, 255).astype(np.uint8)
    return img_recon

def psnr(original, compressed):
    mse = np.mean((original - compressed) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

img_path = r"C:\Users\DELL\OneDrive\Desktop\hanuman.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image file not found. Check the path.")

dct_data, h, w, h_pad, w_pad = process_image_dct(img)

freq_map = Counter(dct_data)
huff_tree = build_huffman_tree(freq_map)
code_map = build_codes(huff_tree)
encoded_str = huffman_encode(dct_data, code_map)

decoded_data = huffman_decode(encoded_str, huff_tree)
decoded_data = np.array(decoded_data)

reconstructed_img = reconstruct_image_dct(decoded_data, h, w, h_pad, w_pad)

original_size_bits = img.size * 8
compressed_size_bits = len(encoded_str)
compression_ratio = original_size_bits / compressed_size_bits

print(f"Original size (bits): {original_size_bits}")
print(f"Compressed size (bits): {compressed_size_bits}")
print(f"Compression Ratio: {compression_ratio:.2f}")
print(f"PSNR between original and reconstructed image: {psnr(img, reconstructed_img):.2f} dB")

plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(reconstructed_img, cmap='gray')
plt.title("Reconstructed Image after DCT+Huffman")
plt.axis('off')

plt.show()
