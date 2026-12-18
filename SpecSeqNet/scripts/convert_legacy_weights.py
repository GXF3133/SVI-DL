"""
ex
    python scripts/convert_legacy_weights.py --input old.pt --output new.pt
"""

import argparse

import torch

CONV_SUB = {
    "c1": "conv1", "c2": "conv2", "b1": "bn1", "b2": "bn2",
    "dw1": "dw1", "pw1": "pw1", "dw2": "dw2", "pw2": "pw2",
}
DOWN_SUB = {"c": "conv", "b": "bn", "dw": "conv", "pw": "point"}
SSM_SUB = {"x_proj": "param_proj", "c_proj": "out_gate"}
FDAM_SUB = {"complex_weights": "bank", "reweight": "router"}


def convert_key(key):
    parts = key.split(".")
    top, rest = parts[0], parts[1:]

    if top in {"c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"}:
        if rest[0] in CONV_SUB:
            rest[0] = CONV_SUB[rest[0]]
    elif top in {"d1", "d2", "d3", "d4"}:
        if rest[0] in DOWN_SUB:
            rest[0] = DOWN_SUB[rest[0]]
    elif top in {"u1", "u2", "u3", "u4"}:
        if rest[0] == "c":
            rest[0] = "project"
    elif top in {"f3", "f4", "f5"}:
        top = "fdam" + top[1:]
        if rest[0] in FDAM_SUB:
            rest[0] = FDAM_SUB[rest[0]]
    elif top == "m5":
        top = "ssm"
        if rest[0] in {"ctx", "drop"}:
            rest[0] = {"ctx": "context", "drop": "dropout"}[rest[0]]
        elif rest[0] == "ssm":
            inner = rest[1]
            if inner in SSM_SUB:
                rest[1] = SSM_SUB[inner]
            elif inner == "A_log":
                rest[1] = "log_decay"
            elif inner == "D":
                rest[1] = "skip"
    return ".".join([top] + rest)


def main():
    parser = argparse.ArgumentParser(description="转换早期权重文件")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    state = torch.load(args.input, map_location="cpu")
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    converted = {convert_key(key): value for key, value in state.items()}
    torch.save(converted, args.output)
    print(f"Converted {len(converted)} tensors: {args.input} -> {args.output}")


if __name__ == "__main__":
    main()