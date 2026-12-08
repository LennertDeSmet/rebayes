import os
import subprocess
import zipfile

import einops as E
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

MNIST_DIM = 28


def get_data_url(grid_size):
    return f"https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01/ViSudo-PC_dimension::{grid_size}_datasets::mnist_strategy::simple.zip"


def get_zipfile_name(grid_size):
    return f"ViSudo-PC_dimension::{grid_size}_datasets::mnist_strategy::simple"


def get_unzipped_dir(grid_size, unzip_root):
    zipfile_name = get_zipfile_name(grid_size)
    return unzip_root + "/tmp" + "/ViSudo-PC/" + zipfile_name


def download_and_unzip(grid_size, output_dir):
    data_url = get_data_url(grid_size)
    zipfile_name = get_zipfile_name(grid_size)

    unzipped_dir = get_unzipped_dir(grid_size, output_dir)

    if not os.path.exists(output_dir + f"/{zipfile_name}.zip"):
        download_with_wget(data_url, output_dir)
    if not os.path.isdir(unzipped_dir):
        unzip_file(output_dir + f"/{zipfile_name}.zip", output_dir)


def download_with_wget(url, output_dir):
    try:
        subprocess.run(["wget", url, "-P", output_dir], check=True)
        print("Download successful!")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading file: {e}")


def unzip_file(zip_file, output_dir):
    try:
        with zipfile.ZipFile(zip_file, "r") as zip_ref:
            zip_ref.extractall(output_dir)
        print("Unzipped successfully!")
    except Exception as e:
        print(f"Error unzipping file: {e}")


def load_visudo(
    grid_size: int,
    partition: str,
    num_train: str,
    overlap: str,
    split: int,
    use_negative: bool,
):
    spl = str(split)
    if split < 10:
        spl = "0" + spl

    unzip_dir = get_unzipped_dir(grid_size, "examples/visudo/data")
    data_dir = (
        unzip_dir
        + f"/dimension::{grid_size}"
        + "/datasets::mnist/strategy::simple"
        + "/strategy::simple"
        + f"/numTrain::{num_train}"
        + "/numTest::00100"
        + "/numValid::00100"
        + "/corruptChance::0.50"
        + f"/overlap::{overlap}"
        + f"/split::{spl}"
    )

    grids_file = data_dir + f"/{partition}_puzzle_pixels.txt"
    labels_file = data_dir + f"/{partition}_puzzle_labels.txt"

    labels = np.loadtxt(labels_file, delimiter="\t", dtype=int)
    labels = labels[:, 0]

    grids = np.loadtxt(grids_file, delimiter="\t", dtype=float)

    if not use_negative:
        indices = np.where(labels == 1)[0]
        grids = grids[indices]
        labels = labels[indices]

    grids = E.rearrange(
        grids,
        "b (gs1 gs2 md1 md2) -> b gs1 gs2 md1 md2",
        gs1=grid_size,
        gs2=grid_size,
        md1=MNIST_DIM,
        md2=MNIST_DIM,
    )

    return grids, labels


def create_loader(
    grid_size: int,
    batch_size: int = 10,
    test_batch_size: int = 50,
    num_train: str = "00100",
    overlap: str = "0.00",
    split: int = 11,
    use_negative: bool = False,
):
    download_and_unzip(grid_size, "examples/visudo/data")

    train_data = load_visudo(
        grid_size, "train", num_train, overlap, split, use_negative
    )
    val_data = load_visudo(grid_size, "valid", num_train, overlap, split, True)
    test_data = load_visudo(grid_size, "test", num_train, overlap, split, True)

    train_data = (
        torch.tensor(train_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(train_data[1], dtype=torch.get_default_dtype()),
    )
    train_data = TensorDataset(*train_data)
    train_data = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    val_data = (
        torch.tensor(val_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(val_data[1], dtype=torch.get_default_dtype()),
    )
    val_data = TensorDataset(*val_data)
    val_data = DataLoader(val_data, batch_size=batch_size, shuffle=True)

    test_data = (
        torch.tensor(test_data[0], dtype=torch.get_default_dtype()),
        torch.tensor(test_data[1], dtype=torch.get_default_dtype()),
    )
    test_data = TensorDataset(*test_data)
    test_data = DataLoader(test_data, batch_size=test_batch_size, shuffle=True)
    return train_data, val_data, test_data
