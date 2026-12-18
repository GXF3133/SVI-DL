

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Build the independent test set")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing train_data.npy and train_labels.npy")
    parser.add_argument("--output_dir", type=str, default="",
                        help="Output directory; defaults to <data_dir>/splits")
    parser.add_argument("--train_end", type=int, default=10224)
    parser.add_argument("--val_end", type=int, default=11824)
    args = parser.parse_args()

    data_path = os.path.join(args.data_dir, "train_data.npy")
    label_path = os.path.join(args.data_dir, "train_labels.npy")
    data = np.load(data_path, mmap_mode="r")
    labels = np.load(label_path, mmap_mode="r")

    out_dir = args.output_dir or os.path.join(args.data_dir, "splits")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.abspath(out_dir) == os.path.abspath(args.data_dir):
        raise SystemExit("The output directory must not be the same as the source directory; otherwise the original files would be overwritten")

    slices = {
        "train": (0, args.train_end),
        "val_select": (args.train_end, args.val_end),
        "test": (args.val_end, len(data)),
    }
    for name, (start, end) in slices.items():
        if end > len(data):
            raise SystemExit(f"{name} split exceeds the data length {len(data)}")
        np.save(os.path.join(out_dir, f"{name}_data.npy"),
                np.ascontiguousarray(data[start:end]))
        np.save(os.path.join(out_dir, f"{name}_labels.npy"),
                np.ascontiguousarray(labels[start:end]))
        print(f"{name}: {end - start} ")

    print(f"已写入 {out_dir}")


if __name__ == "__main__":
    main()