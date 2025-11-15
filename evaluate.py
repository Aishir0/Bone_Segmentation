import os
import torch
from torch.utils.data import DataLoader
import pandas as pd
from dataset import Knee_dataset, read_xray
from model import UNetLext
import cv2
import numpy as np
from args import get_args

def overlay_mask_on_image(image, mask, alpha=0.5):
    img_rgb = cv2.cvtColor((image*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    mask_rgb = np.zeros_like(img_rgb)
    mask_rgb[:,:,2] = (mask*255).astype(np.uint8)
    overlay = cv2.addWeighted(img_rgb, 1.0, mask_rgb, alpha, 0)
    return overlay

class TestDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        image_path = self.df['xrays'].iloc[index]
        image = read_xray(image_path)
        return {'image': image, 'name': os.path.basename(image_path)}

def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_set = pd.read_csv(os.path.join(args.csv_dir, 'test.csv'))
    test_dataset = TestDataset(test_set)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = UNetLext(input_channels=1, output_channels=1)
    weights_path = 'best_model/best_model.pth'
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    pred_dir = os.path.join(args.out_dir, 'predictions')
    overlay_dir = os.path.join(args.out_dir, 'predictions_overlay')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    with torch.no_grad():
        for idx, batch in enumerate(test_loader):
            image_tensor = batch['image'].to(device=device)  # batch size 1
            outputs = model(image_tensor)
            probs = torch.sigmoid(outputs)
            pred_mask = (probs > 0.5).cpu().numpy()[0,0]  # 0-1

            image_np = image_tensor.cpu().numpy()[0,0]  # 0-1 float

            base_name = batch['name'][0]
            mask_path = os.path.join(pred_dir, base_name)
            cv2.imwrite(mask_path, (pred_mask * 255).astype(np.uint8))

            overlay = overlay_mask_on_image(image_np, pred_mask, alpha=0.5)
            overlay_path = os.path.join(overlay_dir, base_name)
            cv2.imwrite(overlay_path, overlay)

            if idx < 5:
                print(f"Saved mask and overlay for {base_name}")

if __name__ == "__main__":
    main()
