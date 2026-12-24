"""Data preparation helpers for the CSIRO Image2Biomass project."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Columns of train.csv that describe a single (image, target) pair.
# Every other column is metadata that belongs to the image itself.
PAIR_COLUMNS = ["sample_id", "target_name", "target"]


def image_table(data: pd.DataFrame) -> pd.DataFrame:
    """Reshape the raw long table into one row per image and one column per target.

    The raw CSV stores five different measurements in a single `target` column,
    so it is not tidy. `pivot` fails if an (image, target) pair appears twice,
    which doubles as a duplicate check.
    """
    return data.pivot(index="image_path", columns="target_name", values="target")


def metadata_table(data: pd.DataFrame) -> pd.DataFrame:
    """Return one row per image with the columns that are not targets (date, state, ...)."""
    metadata = data.drop(columns=PAIR_COLUMNS).groupby("image_path")

    # Each image must carry the same metadata in all of its rows.
    if (metadata.nunique(dropna=False) > 1).any().any():
        raise ValueError("Some images have conflicting metadata across their rows.")
    return metadata.first()


def biomass_differences(images: pd.DataFrame) -> pd.DataFrame:
    """Check the two sums the labels should satisfy and return the absolute gaps in grams.

    Green dry matter (GDM) = green + clover, and total = GDM + dead material.
    """
    return pd.DataFrame({
        "Green + clover difference (g)":
            (images["Dry_Green_g"] + images["Dry_Clover_g"] - images["GDM_g"]).abs(),
        "Total biomass difference (g)":
            (images["GDM_g"] + images["Dry_Dead_g"] - images["Dry_Total_g"]).abs(),
    })


def image_features(data_dir, image_paths):
    """Open every image and return its mean red, green and blue value.

    Returns (features, missing, unreadable): a DataFrame indexed by image path,
    plus the paths of files that do not exist or cannot be decoded.
    """
    rows, missing, unreadable = {}, [], []
    for path in image_paths:
        file = Path(data_dir) / path
        if not file.is_file():
            missing.append(path)
            continue
        try:
            with Image.open(file) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        except Exception:
            unreadable.append(path)
            continue
        rows[path] = pixels.mean(axis=(0, 1))

    features = pd.DataFrame.from_dict(rows, orient="index", columns=["Red", "Green", "Blue"])
    features.index.name = "image_path"
    return features, missing, unreadable

def pixel_groups(pixels: np.ndarray) -> dict:
    """Sort the pixels of an RGB image (values 0 to 1) into dark, green and yellow-brown.

    A pixel belongs to one group at most. Returns one True/False mask per group.
    """
    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    brightness = pixels.mean(axis=2)
    excess_green = (2 * green - red - blue) / (red + green + blue + 1e-6)

    dark = brightness < 0.20
    is_green = ~dark & (excess_green > 0.10)
    yellow = ~dark & ~is_green & (red - blue > 0.10)
    return {"Dark": dark, "Green": is_green, "Yellow": yellow}


def color_texture_features(data_dir, image_paths):
    """Describe every image with 12 colour and texture numbers.

    Mean and standard deviation of each channel, excess green (mean and standard
    deviation), the share of dark, green and yellow-brown pixels, and edge strength.
    Returns (features, missing, unreadable), the same format as `image_features`.
    """
    rows, missing, unreadable = {}, [], []
    for path in image_paths:
        file = Path(data_dir) / path
        if not file.is_file():
            missing.append(path)
            continue
        try:
            with Image.open(file) as image:
                small = image.convert("RGB").resize((1000, 500))
        except Exception:
            unreadable.append(path)
            continue

        pixels = np.asarray(small, dtype=np.float32) / 255
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        excess_green = (2 * green - red - blue) / (red + green + blue + 1e-6)
        brightness = pixels.mean(axis=2)
        shares = {name: mask.mean() for name, mask in pixel_groups(pixels).items()}

        rows[path] = {
            "Red_mean": red.mean(), "Green_mean": green.mean(), "Blue_mean": blue.mean(),
            "Red_std": red.std(), "Green_std": green.std(), "Blue_std": blue.std(),
            "ExG_mean": excess_green.mean(), "ExG_std": excess_green.std(),
            "Dark_share": shares["Dark"], "Green_share": shares["Green"],
            "Yellow_share": shares["Yellow"],
            "Edge_strength": (np.abs(np.diff(brightness, axis=0)).mean()
                              + np.abs(np.diff(brightness, axis=1)).mean()) / 2,
        }

    features = pd.DataFrame.from_dict(rows, orient="index")
    features.index.name = "image_path"
    return features, missing, unreadable

    
def image_sizes(data_dir, image_paths) -> pd.DataFrame:
    """Return the width and height of each image (reads only the file header)."""
    sizes = {}
    for path in image_paths:
        with Image.open(Path(data_dir) / path) as image:
            sizes[path] = image.size
    return pd.DataFrame.from_dict(sizes, orient="index", columns=["Width", "Height"])


def load_image(data_dir, image_path, max_side: int = 600) -> Image.Image:
    """Load an image for display, shrunk so its longer side is at most `max_side` pixels."""
    image = Image.open(Path(data_dir) / image_path).convert("RGB")
    image.thumbnail((max_side, max_side))
    return image




def split_squares(image):
    """Split a 2:1 image into its left and right square halves."""
    width, height = image.size
    left = image.crop((0, 0, width // 2, height))
    right = image.crop((width // 2, 0, width, height))
    return [left, right]


def image_embeddings(data_dir, image_paths, weights_path=None):
    """Turn every image into 2048 features with a frozen, ImageNet-trained ResNet50.

    Each image is split into two squares and their two feature vectors are averaged.
    Without `weights_path` the weights are downloaded (Colab); with it they are read
    from a file (Kaggle, no internet).

    Returns (features, missing, unreadable), the same format as `image_features`.
    """
    # Imported here so that the Assignment 1 notebook does not need PyTorch.
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V1
    if weights_path is None:
        model = resnet50(weights=weights)
    else:
        model = resnet50(weights=None)
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.fc = torch.nn.Identity()  # drop the 1000-class layer, keep its 2048 inputs
    model = model.to(device).eval()  # eval(): fixed BatchNorm, so results are repeatable
    preprocess = weights.transforms(resize_size=224)  # whole square to 224x224, no cropping

    rows, missing, unreadable = {}, [], []
    for path in image_paths:
        file = Path(data_dir) / path
        if not file.is_file():
            missing.append(path)
            continue
        try:
            with Image.open(file) as image:
                squares = split_squares(image.convert("RGB"))
        except Exception:
            unreadable.append(path)
            continue
        batch = torch.stack([preprocess(square) for square in squares]).to(device)
        with torch.no_grad():  # we only predict, no training
            rows[path] = model(batch).mean(dim=0).cpu().numpy()

    columns = [f"cnn_{i}" for i in range(2048)]
    features = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    features.index.name = "image_path"
    return features, missing, unreadable
