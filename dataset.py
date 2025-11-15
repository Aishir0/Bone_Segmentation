from torch.utils.data import Dataset
import numpy as np
import cv2


def read_xray(path):
    xray = cv2.imread(path, cv2.IMREAD_GRAYSCALE) # H.W
    xray = xray.astype(np.float32) / 255.0
    xray = xray.reshape((1, xray.shape[0], xray.shape[1])) # 1.H.W
    return xray


def read_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE) # H.W
    mask = mask.astype(np.float32) / 255.0
    mask = mask.reshape((1, mask.shape[0], mask.shape[1])) # 1.H.W
    return mask


class Knee_dataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        image = read_xray(self.df['xrays'].iloc[index])
        mask = read_mask(self.df['masks'].iloc[index])

        res = {
            'image': image,
            'mask': mask
        }

        return res
