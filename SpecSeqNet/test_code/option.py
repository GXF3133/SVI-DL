

import argparse


def build_parser():
    parser = argparse.ArgumentParser(description="First Arrival Picking Model Evaluation")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--amp_eval", type=int, default=0)
    parser.add_argument("--tolerance", type=int, default=25)
    parser.add_argument("--output", type=str, default="", help="Path to the JSON file where results are written")
    parser.add_argument("--dump_csv", type=str, default="",
                        help="CSV path for the per-sample results; if left empty, no export is written")

    parser.add_argument("--model", type=str, default="punet",
                        help="punet or the name of a comparison method")
    parser.add_argument("--base_width", type=int, default=32)
    parser.add_argument("--bottleneck_width", type=int, default=256)
    parser.add_argument("--depthwise_from", type=int, default=4)
    parser.add_argument("--fdam_stages", type=str, default="3,4,5")
    parser.add_argument("--fdam_decoder", type=int, default=0)
    parser.add_argument("--use_ssm", type=int, default=1)
    parser.add_argument("--mosf_block", type=int, default=0)
    parser.add_argument("--freq_scale", type=int, default=0)
    parser.add_argument("--ssm_dim", type=int, default=128)
    return parser


def parse_fdam_stages(text):

    if not text:
        return ()
    return tuple(int(item) for item in text.split(",") if item.strip())