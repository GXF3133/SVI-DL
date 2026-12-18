"""
ex
    python test_code/evaluate.py --data_dir /path/to/npy \
        --checkpoint checkpoints/punet_1.3m_seed0.pt --split val

    python test_code/evaluate.py --data_dir /path/to/npy \
        --checkpoint checkpoints/baselines/eqtransformer_s0_best.pt \
        --model eqtransformer --split val
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (count_parameters, decode_picks, hit_rate, load_split,
                    predict_probability)
from models import PUNet
from models.baselines import available as available_baselines
from models.baselines import build_baseline
from option import build_parser, parse_fdam_stages


def build_model(args):

    if args.model == "punet":
        return PUNet(
            base_width=args.base_width,
            bottleneck_width=args.bottleneck_width,
            depthwise_from=args.depthwise_from,
            fdam_stages=parse_fdam_stages(args.fdam_stages),
            fdam_decoder=bool(args.fdam_decoder),
            use_ssm=bool(args.use_ssm),
            ssm_dim=args.ssm_dim,
            mosf_block=bool(args.mosf_block),
            freq_scale=bool(args.freq_scale),
        )
    if args.model.startswith("swinir_"):

        return build_baseline("swinir", mixer=args.model.split("_", 1)[1])
    if args.model in available_baselines():
        return build_baseline(args.model)
    raise ValueError(f"Unknown model {args.model}, choose punet or {', '.join(available_baselines())}")


def dump_csv(path, data_dir, split, picks, centers, errors, tolerance):

    import csv

    names = None
    name_path = os.path.join(data_dir, f"{split}_names.npy")
    if os.path.exists(name_path):
        names = np.load(name_path, allow_pickle=True)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "name", "true_pick", "pred_pick", "error", "abs_error",
                         "hit"])
        for i in range(len(picks)):
            err = int(errors[i])
            writer.writerow([
                i,
                str(names[i]) if names is not None else "",
                int(centers[i]),
                int(picks[i]),
                err,
                abs(err),
                1 if abs(err) <= tolerance else 0,
            ])
    print(f"Per-sample results written to {path}")


def main():
    args = build_parser().parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(args).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    waveforms, _, centers = load_split(args.data_dir, args.split)
    probability = predict_probability(model, waveforms, batch_size=args.batch_size,
                                      device=device, amp=bool(args.amp_eval))
    picks = decode_picks(probability)
    errors = picks - centers
    absolute = np.abs(errors)

    result = {
        "model": args.model,
        "split": args.split,
        "num_samples": int(len(picks)),
        "params_million": round(count_parameters(model) / 1e6, 3),
        f"hit@{args.tolerance}": round(hit_rate(picks, centers, args.tolerance) * 100, 2),
        "mae": round(float(absolute.mean()), 2),
        "median_error": float(np.median(absolute)),
        "p95_error": float(np.percentile(absolute, 95)),
    }

    for key, value in result.items():
        print(f"{key}: {value}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)

    if args.dump_csv:
        dump_csv(args.dump_csv, args.data_dir, args.split, picks, centers, errors,
                 args.tolerance)


if __name__ == "__main__":
    main()
