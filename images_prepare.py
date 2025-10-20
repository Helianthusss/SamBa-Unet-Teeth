import os
import numpy as np
from PIL import Image
from natsort import natsorted

def convert_one_channel(img):
    # Một số ảnh grayscale vẫn có 3 kênh → lấy kênh đầu tiên
    if len(img.shape) > 2:
        img = img[:, :, 0]
    return img

def pre_images(resize_shape, path):
    dirs = [f for f in natsorted(os.listdir(path)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    sizes = np.zeros((len(dirs), 2))

    img = Image.open(os.path.join(path, dirs[0]))
    sizes[0] = img.size
    images = convert_one_channel(np.asarray(img.resize(resize_shape, Image.Resampling.LANCZOS)))

    for i in range(1, len(dirs)):
        img = Image.open(os.path.join(path, dirs[i]))
        sizes[i] = img.size
        img = convert_one_channel(np.asarray(img.resize(resize_shape, Image.Resampling.LANCZOS)))
        images = np.concatenate((images, img))

    return images.reshape(len(dirs), resize_shape[0], resize_shape[1], 1), sizes