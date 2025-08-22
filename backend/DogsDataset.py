import os
from typing import Callable, Optional, Tuple, List, Dict
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class DogsDataset(Dataset):
    def __init__(self, images_dir: str, csv_path: str, transform: Optional[Callable] = None):
        self.images_dir = images_dir
        self.csv = pd.read_csv(csv_path)

        if 'Unnamed: 0' in self.csv.columns:
            self.csv = self.csv.drop(columns=['Unnamed: 0'])

        required = {'id', 'breed'}
        if not required.issubset(set(self.csv.columns)):
            raise ValueError(f"CSV must have columns {required}, found {set(self.csv.columns)}")

        self.transform = transform

        breeds = sorted(self.csv['breed'].unique().tolist())
        self.breed_to_idx: Dict[str, int] = {b: i for i, b in enumerate(breeds)}
        self.idx_to_breed: List[str] = breeds

        keep_rows = []
        for _, row in self.csv.iterrows():
            img_path = os.path.join(self.images_dir, f"{row['id']}.jpg")
            if os.path.isfile(img_path):
                keep_rows.append(row)

        self.csv = pd.DataFrame(keep_rows).reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.csv)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.csv.iloc[idx]
        img_path = os.path.join(self.images_dir, f"{row['id']}.jpg")
        image = Image.open(img_path).convert('RGB')
        label = self.breed_to_idx[row['breed']]

        if self.transform is not None:
            image = self.transform(image)

        return image, label
