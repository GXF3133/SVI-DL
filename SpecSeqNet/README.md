# First-Arrival Picking

A first arrival picking model for single-station three-component waveforms.
It adds a hybrid spectral filter and a selective state-space module to a U-Net backbone, and uses depthwise separable convolutions to keep the parameter count down.

Metric	Value
Hit rate hit@±25 (original definition)	96.58% (3 random seeds, validation set)
Parameters	1.30 M
Training time	30 epochs, about 13 minutes (single GPU)


Results on the independent test set (1,200 traces, never used in training) are consistent with those on the validation set.

## Directory Structure

SpecSeqNet/
├── common.py                       Data loading, pick decoding, evaluation metrics
├── requirements.txt
├── models/
│   ├── blocks.py                   Convolution blocks and up/downsampling
│   ├── mosf.py                     Hybrid spectral filter
│   ├── ssm.py                      Selective state space
│   ├── punet.py                    Main model
│   └── baselines/                  Comparison methods
├── train_code/
│   ├── option.py                   Training options
│   └── train.py                    Training entry point
├── test_code/
│   ├── option.py                   Evaluation options
│   └── evaluate.py                 Evaluation entry point
├── scripts/
│   ├── prepare_split.py            Build the independent test split
│   ├── convert_legacy_weights.py   Legacy weight migration
│   ├── train_final.bat
│   └── evaluate.bat
├── datasets/                       Dataset and documentation
│   ├── README.md                   Format, labels, splits, checksums
│   ├── npy/                        Full dataset (1.21 GB)
│   └── splits/                     Independent test set, 1200 traces (89 MB)
├── results/                        Archived results
│   ├── README.md
│   ├── main_model.csv              Main model, three seeds
│   ├── baselines.csv               Comparison methods
│   ├── ablation.csv                Ablations and architecture selection
│   ├── independent_test.csv        Independent test set
│   ├── weights_manifest.csv        Weights-to-metrics mapping
│   └── predictions/                Per-sample results for 28 weight files (CSV)
├── checkpoints/                    Trained weights
├── figure/                         Result figures

## Environment

```
pip install -r requirements.txt
```

Requires PyTorch 2.1 or later and NumPy; SegPhase additionally requires einops. For models that contain the state-space module, 
fp32 is recommended for both training and inference: the cumulative products in the chunked scan underflow at low precision.

## Data

Provided with the project, under datasets/:
datasets/npy/: full dataset, 1.21 GB — 13024 training traces and 3200 validation traces, three components × 6000 samples;
datasets/splits/: independent test set of 1200 traces (89 MB), taken from the training set and never used in training.


## Results

Full numerical results are archived in [results/]


## Training

```
python train_code/train.py --data_dir /path/to/npy \
    --save_dir checkpoints --exp_name final \
    --epochs 30 --batch_size 32 --lr 6e-4 --amp 0
```

The default configuration is the 1.30 M model in the table above; weights and logs are written under --save_dir. 
Do not point that directory at a system temporary directory (%TEMP% on Windows) — Storage Sense periodically cleans files there.

## Evaluation

```
python test_code/evaluate.py --data_dir /path/to/npy \
    --checkpoint checkpoints/final_best.pt --split val
```

Outputs the hit rate, mean absolute error, median error, and 95th-percentile error. To evaluate on the independent test set,
first run scripts/prepare_split.py (results are written to <data_dir>/splits/, leaving the original files untouched), then point --data_dir at that subdirectory and set --split to test.


## Result Figures

`figure/` 

