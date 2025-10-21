import os
import sys
import numpy as np
from PIL import Image
from zipfile import ZipFile
from natsort import natsorted

script_dir = os.path.abspath(os.path.dirname(sys.argv[0]))
default_path = script_dir + '/Original_Masks/'

def convert_one_channel(img):
    # some images have 3 channels, although they are grayscale
    if len(img.shape) > 2:
        img = img[:, :, 0]
    return img

def pre_masks(resize_shape=(256, 256), path=default_path):
    ZipFile(path + "/Orig_Masks.zip").extractall(path + '/Masks/')
    path = path + '/Masks/'
    dirs = natsorted(os.listdir(path))

    # đọc mask đầu tiên
    masks = Image.open(path + dirs[0])
    masks = masks.resize(resize_shape, Image.Resampling.LANCZOS)
    masks = convert_one_channel(np.asarray(masks))

    # đọc các mask còn lại
    for i in range(1, len(dirs)):
        img = Image.open(path + dirs[i])
        img = img.resize(resize_shape, Image.Resampling.LANCZOS)
        img = convert_one_channel(np.asarray(img))
        masks = np.concatenate((masks, img))

    masks = np.reshape(masks, (len(dirs), resize_shape[0], resize_shape[1], 1))
    return masks

# Custom Masks 256x256
default_path = script_dir + '/Custom_Masks/'

def pre_splitted_masks(resize_shape=(256, 256), path=default_path):
    ZipFile(path + "/splitted_masks.zip").extractall(path + '/Masks/')
    path = path + '/Masks/'
    dirs = natsorted(os.listdir(path))

    masks = Image.open(path + dirs[0])
    masks = masks.resize(resize_shape, Image.Resampling.LANCZOS)
    masks = convert_one_channel(np.asarray(masks))

    for i in range(1, len(dirs)):
        img = Image.open(path + dirs[i])
        img = img.resize(resize_shape, Image.Resampling.LANCZOS)
        img = convert_one_channel(np.asarray(img))
        masks = np.concatenate((masks, img))

    masks = np.reshape(masks, (len(dirs), resize_shape[0], resize_shape[1], 1))
    return masks