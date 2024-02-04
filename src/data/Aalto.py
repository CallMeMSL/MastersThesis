import random
from enum import Enum
from pathlib import Path

import polars as pl
import binascii
import numpy as np
import torch
from aalto_pq_dataset.aalto_pq_dataset import AaltoRustDataset, AaltoRustDataLoader
from pytorch_lightning import LightningDataModule
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import httpx
import asyncio


def hex_string_to_array(hex_string: str, num_features: int) -> np.ndarray:
    return np.frombuffer(binascii.unhexlify(hex_string)).reshape(-1, num_features)


def get_random_slice(t: Tensor, s: int) -> Tensor:
    start_max = t.shape[0] - s
    start = int(random.random() * start_max)
    return t[start:start + s]


def get_deterministic_slice(t: Tensor, s: int) -> Tensor:
    return t[:s]


class AaltoParquetDataset(Dataset):

    def __init__(self, pq_file: Path, sequence_len: int, num_features: int, train: bool, random_slice=True):
        self.sequence_len = sequence_len
        self.train = train
        self.tensors = []
        self.random_slice = random_slice
        self.slicer = get_random_slice if random_slice else get_deterministic_slice
        print(f"loading dataframe from {pq_file} with feature size {num_features} and seq-len {sequence_len}")
        self.df = pl \
            .scan_parquet(pq_file) \
            .filter(pl.col("sequence_len") >= sequence_len) \
            .select(["user", "test", "features"]) \
            .with_row_count("index") \
            .collect()

        self.part_ds = self.df.drop("features").partition_by(by="user", as_dict=True)
        for key in self.part_ds.keys():  # partition_by(..., include_key=False) throws exception, this does the same manually
            self.part_ds[key] = self.part_ds[key].drop("user")

        desc = "processing data"
        idx = self.df.find_idx_by_name("features")
        with torch.device("cuda" if torch.cuda.is_available() else "cpu"):
            for entry in tqdm(self.df.iter_rows(), desc=desc, total=self.df.shape[0]):
                array = hex_string_to_array(entry[idx], num_features)
                tensor = torch.tensor(array, dtype=torch.float32)
                self.tensors.append(tensor)
        self.df = self.df.drop(["index", "features"])

        # store indexes: improves training performance by about 10-20% compared to using string names, but still robust
        some_user_id = self.df["user"][0]
        self.part_ds_index_test = self.part_ds[some_user_id].find_idx_by_name("test")
        self.part_ds_index_index = self.part_ds[some_user_id].find_idx_by_name("index")
        self.df_index_user = self.df.find_idx_by_name("user")

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, anchor_index):
        if self.train:
            anchor_user, anchor_test = self.df.row(anchor_index)  # this will yield exactly one row

            positive_index = None
            while positive_index is None:  # looping is faster than allocating a temp df
                temp_df = self.part_ds[anchor_user]
                tmp_idx = int(random.random() * temp_df.shape[0])
                if temp_df.row(tmp_idx)[self.part_ds_index_test] != anchor_test:
                    positive_index = temp_df.row(tmp_idx)[self.part_ds_index_index]
            negative_index = None
            while negative_index is None:
                tmp_idx = int(random.random() * self.df.shape[0])
                if self.df.row(tmp_idx)[self.df_index_user] != anchor_user:
                    negative_index = tmp_idx

            apn_tensors = [self.tensors[index] for index in (anchor_index, positive_index, negative_index)]
            apn_slices = [self.slicer(t, self.sequence_len) for t in apn_tensors]
            return apn_slices
        else:
            return self.slicer(self.tensors[anchor_index], self.sequence_len)


default_dataset_location = Path("~/datasets/aalto").expanduser()


class AaltoDatasetVariant(Enum):
    PYTHON = AaltoParquetDataset
    RUST = AaltoRustDataset

    def load_dataset(self, pq_file: Path, sequence_len: int, num_features: int, train: bool, random_slice=True):
        return self.value(pq_file, sequence_len, num_features, train, random_slice)


class AaltoDataLoaderVariant(Enum):
    PYTORCH = DataLoader
    RUST = AaltoRustDataLoader

    def load_data_loader(self, dataset: AaltoParquetDataset | AaltoRustDataset, batch_size: int, num_workers: int,
                         shuffle: bool, prefetch_factor: int):
        if isinstance(dataset, AaltoParquetDataset):
            prefetch_factor = None
            if num_workers > 0:
                print("WARNING: num_workers > 0 is not supported for AaltoParquetDataset, setting num_workers to 0")
                num_workers = 0
            if self == AaltoDataLoaderVariant.RUST:
                raise ValueError("AaltoRustDataloader only supports the AaltoRustDataset.")
        if isinstance(dataset, AaltoRustDataset) and num_workers == 0:
            print("WARNING: num_workers == 0 is not supported for AaltoRustDataset, setting num_workers to 1")
            num_workers = 1

        return self.value(dataset, batch_size, num_workers=num_workers, shuffle=shuffle,
                          prefetch_factor=prefetch_factor)


class AaltoDataModule(LightningDataModule):

    def __init__(self, batch_size: int, seq_len: int, path: str | None = None, num_features: int = 5,
                 num_workers=0, prefetch_factor=3, dataset_variant: None | AaltoDatasetVariant | str = None,
                 dataloader_variant: None | AaltoDataLoaderVariant | str = None, **kwargs):
        super().__init__()

        self.train_df = None
        self.val_df = None
        self.test_df = None
        self.path = Path(path) if path is not None else default_dataset_location
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.num_features = num_features
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor

        if dataset_variant is None:
            self.dataset_variant = AaltoDatasetVariant.PYTHON
        elif isinstance(dataset_variant, AaltoDatasetVariant):
            self.dataset_variant = dataset_variant
        elif isinstance(dataset_variant, str):
            self.dataset_variant = AaltoDatasetVariant[dataset_variant]
        else:
            raise ValueError("dataset_variant must be either AaltoDatasetVariant or str")

        if dataloader_variant is None:
            self.dataloader_variant = AaltoDataLoaderVariant.PYTORCH
        elif isinstance(dataloader_variant, AaltoDataLoaderVariant):
            self.dataloader_variant = dataloader_variant
        elif isinstance(dataloader_variant, str):
            self.dataloader_variant = AaltoDataLoaderVariant[dataloader_variant]
        else:
            raise ValueError("dataloader_variant must be either AaltoDataLoaderVariant or str")

    def prepare_data(self) -> None:
        if self.path == default_dataset_location and not self.path.exists():
            self.path.mkdir(parents=True)
            asyncio.run(download_dataset(self.path))

    def setup(self, stage: str) -> None:
        match stage:
            case "fit":
                self.train_df = self.dataset_variant.load_dataset(self.path / "train.pq", self.seq_len,
                                                                  self.num_features, True, True)
                self.val_df = self.dataset_variant.load_dataset(self.path / "val.pq", self.seq_len,
                                                                self.num_features, True, False)
            case "test":
                self.test_df = self.dataset_variant.load_dataset(self.path / "test.pq", self.seq_len,
                                                                 self.num_features, False, False)
            case "validate":
                if self.val_df is None:
                    self.val_df = self.dataset_variant.load_dataset(self.path / "val.pq", self.seq_len,
                                                                    self.num_features, True, False)
            case "predict":
                pass
            case _:
                raise IndexError("Invalid setup stage")

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return self.dataloader_variant.load_data_loader(self.train_df, self.batch_size, self.num_workers, True,
                                                        self.prefetch_factor)

    def val_dataloader(self) -> EVAL_DATALOADERS:
        return self.dataloader_variant.load_data_loader(self.val_df, self.batch_size, self.num_workers, False,
                                                        self.prefetch_factor)

    def test_dataloader(self) -> EVAL_DATALOADERS:
        return self.dataloader_variant.load_data_loader(self.test_df, self.batch_size, self.num_workers, False,
                                                        self.prefetch_factor)


async def download_dataset(target_dir: Path):
    print(f"downloading dataset to {target_dir.absolute()}")
    await asyncio.gather(
        download_split(
            "https://deepsign-my.sharepoint.com/:u:/g/personal/david_schwab_deepsign_de/EXn1q6TT8SVOmM1oor7mYAgB2f0o_OmbOKoXgtXgdbBn-A?download=1",
            target_dir / "train.pq"),
        download_split(
            "https://deepsign-my.sharepoint.com/:u:/g/personal/david_schwab_deepsign_de/EWmQXiLH7OdOo9_2fB-7t5sB8rdYBlz4Jna4i94LjQVLaw?download=1",
            target_dir / "test.pq"),
        download_split(
            "https://deepsign-my.sharepoint.com/:u:/g/personal/david_schwab_deepsign_de/Ef9nFDCEUERDsOqDzZkZUK4BWjiHdZDruUKL-2w730xNnQ?download=1",
            target_dir / "val.pq"),
    )


async def download_split(url: str, targe_file: Path):
    async with httpx.AsyncClient(follow_redirects=True) as client:
        resp = await client.get(url)
    assert resp.status_code == 200
    with open(targe_file, "wb") as f:
        f.write(resp.content)


if __name__ == '__main__':
    data = AaltoDataModule(64, 30)
    data.prepare_data()
