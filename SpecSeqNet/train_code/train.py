"""
ex
    python train_code/train.py --data_dir /path/to/npy --exp_name final \
        --base_width 32 --bottleneck_width 256 --depthwise_from 4

    python train_code/train.py --data_dir /path/to/npy --model phasenet \
        --exp_name phasenet_s0 --amp 0
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (count_parameters, decode_picks, hit_rate, load_split,
                    predict_probability, set_seed)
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
    raise ValueError(f"Unknown model {args.model}; choose punet or {', '.join(available_baselines())}")


def guard_graphics_memory(mem_fraction, free_guard_gb):

    if not torch.cuda.is_available():
        return
    free_bytes, _ = torch.cuda.mem_get_info()
    free_gb = free_bytes / 1024 ** 3
    if free_gb < free_guard_gb:
        raise RuntimeError(f"Only {free_gb:.1f} GB of GPU memory free, below the {free_guard_gb} GB threshold")
    torch.cuda.set_per_process_memory_fraction(mem_fraction)
    print(f"Free GPU memory: {free_gb:.1f} GB; per-process cap: {mem_fraction:.0%}")


def main():
    args = build_parser().parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)
    guard_graphics_memory(args.mem_fraction, args.free_guard_gb)

    waveforms, labels, centers = load_split(args.data_dir, args.train_split)
    if args.select_split:
        x_hold, _, c_hold = load_split(args.data_dir, args.select_split)
        x_train, y_train = waveforms, labels
    else:
        n_train = len(waveforms) - args.holdout
        x_train, y_train = waveforms[:n_train], labels[:n_train]
        x_hold, c_hold = waveforms[n_train:], centers[n_train:]
    print(f"Training samples {len(x_train)}, selection set {len(x_hold)} ({args.select_split or 'held out from training set'})")

    model = build_model(args).to(device)
    print(f"Model {args.model}, parameters {count_parameters(model) / 1e6:.3f} M")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp))

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{args.exp_name}_best.pt")
    log_path = os.path.join(args.save_dir, f"{args.exp_name}.log")

    best_hit, best_epoch = -1.0, -1
    log = open(log_path, "w", encoding="utf-8")
    log.write(f"exp={args.exp_name} model={args.model} "
              f"params={count_parameters(model) / 1e6:.3f}M\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(x_train))
        total_loss, start_time = 0.0, time.time()

        for start in range(0, len(order), args.batch_size):
            index = order[start:start + args.batch_size]
            batch_x = torch.from_numpy(x_train[index]).to(device).unsqueeze(-1)
            batch_y = torch.from_numpy(y_train[index]).to(device).long()

            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
                logits = model(batch_x)
                loss = criterion(logits.reshape(-1, 2), batch_y.reshape(-1))

            optimizer.zero_grad()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            if torch.isfinite(loss):
                total_loss += loss.item()

        scheduler.step()

        probability = predict_probability(model, x_hold, device=device,
                                          amp=bool(args.amp_eval))
        picks = decode_picks(probability)
        hit = hit_rate(picks, c_hold)
        elapsed = time.time() - start_time
        record = (f"epoch {epoch:02d} loss {total_loss / max(1, len(order) // args.batch_size):.4f} "
                  f"holdout_hit {hit * 100:.2f}% ({elapsed:.0f}s)")
        print(record, flush=True)
        log.write(record + "\n")
        log.flush()

        if hit > best_hit:
            best_hit, best_epoch = hit, epoch
            torch.save(model.state_dict(), ckpt_path)

    summary = f"best_epoch {best_epoch} holdout_hit {best_hit * 100:.2f}%"
    print(summary, flush=True)
    log.write(summary + "\n")
    log.close()


if __name__ == "__main__":
    main()