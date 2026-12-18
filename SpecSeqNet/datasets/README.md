# Dataset Description

## 1. Task and Data Format

Single-station three-component P-wave first-arrival picking. The input is a three-component waveform with 6000 samples; the output is a binary probability at each sample (First arrival/ background).

Item	Value
Samples per trace	6000
Channels	3 (E / N / Z)
Training samples	13,024
Validation samples	3,200

## 2. Directory Contents

The data ships together with the project, about 1.27 GB in total:

datasets/
├── README.md
├── npy/                        Full dataset (1.21 GB)
│   ├── train_data.npy          (13024, 3, 6000, 1)  float32  894.29 MB
│   ├── train_labels.npy        (13024, 6000)         uint8     74.52 MB
│   ├── train_names.npy         (13024,)              <U9       0.45 MB
│   ├── val_data.npy            (3200, 3, 6000, 1)    float32  219.73 MB
│   ├── val_labels.npy          (3200, 6000)          uint8     18.31 MB
│   └── val_names.npy           (3200,)               <U9       0.11 MB
└── splits/                     Independent test set (89 MB)
    ├── test_data.npy           (1200, 3, 6000, 1)    float32   82.40 MB
    ├── test_labels.npy         (1200, 6000)          uint8      6.87 MB
    └── test_names.npy          (1200,)               <U9       0.04 MB

The 1,200 records in splits/ never took part in training and correspond to the weights `checkpoints/punet_1.3m_independent.pt`。

## 3. Checksums

npy/train_data.npy     25383c77455bef47f9834786d83af3ac
npy/train_labels.npy   b93a48429596887c7cb0644366664a7d
npy/train_names.npy    837171a88d5191d04e64c4e598657b85
npy/val_data.npy       86cc6b184e1e35bce3cf16616db3d171
npy/val_labels.npy     5e882be23a74a64b83d253fc04f366f3
npy/val_names.npy      e178c7c0bfa037e52c7800ce1aa13155
splits/test_data.npy   e56cdadd863763da67361dac606fb96e
splits/test_labels.npy 99ef956b65bc93a24a786990f6194986
splits/test_names.npy  50a5a7f409e6c634aab91709edf8b28e

## 4. Label Definition

A label consists of 50 consecutive 1s centered on the P-wave first arrival, and 0 elsewhere. The first-arrival position is computed from the label as:

pick = index of the first 1 + 26

The midpoint of the 50 ones is offset by 26 from the first 1.



