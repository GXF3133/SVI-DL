
import argparse


def build_parser():
    parser = argparse.ArgumentParser(description="First Arrival Picking Model Training")


    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing {split}_data.npy and {split}_labels.npy")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                        help="Directory for saving weights and logs; do not point it at the system temporary directory")
    parser.add_argument("--exp_name", type=str, default="run",
                        help="Name of this experiment, used to name the output files")


    parser.add_argument("--model", type=str, default="punet",
                        help="punet selects the model proposed in this paper; phasenet or eqtransformer may also be used、"
                             "seist、segphase、xiaonet、dtpp、swinir")
    parser.add_argument("--base_width", type=int, default=32)
    parser.add_argument("--bottleneck_width", type=int, default=256)
    parser.add_argument("--depthwise_from", type=int, default=4,
                        help="Stage from which depthwise separable convolutions are used; 4 means deep layers only, 99 means disabled")
    parser.add_argument("--fdam_stages", type=str, default="3,4,5",
                        help="Encoder levels at which the frequency-domain filter is applied, comma-separated; 5 denotes the bottleneck")
    parser.add_argument("--fdam_decoder", type=int, default=0)
    parser.add_argument("--use_ssm", type=int, default=1)
    parser.add_argument("--mosf_block", type=int, default=0,
                        help="When set to 1, MoSF is wrapped into a complete block of LayerNorm + MoSF + FFN")
    parser.add_argument("--freq_scale", type=int, default=0,
                        help="When set to 1, adds a learnable per-frequency-bin gain on top of the spectral filtering")
    parser.add_argument("--ssm_dim", type=int, default=128)


    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", type=int, default=1,
                        help="1 enables mixed-precision training; set to 0 for models containing state-space or recurrent structures")
    parser.add_argument("--amp_eval", type=int, default=1)


    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")
    parser.add_argument("--select_split", type=str, default="",
                        help="Which split to use for model selection; if left empty, holdout traces are held out from the tail of the training set")
    parser.add_argument("--holdout", type=int, default=1200,
                        help="Number of traces held out from the tail of the training set when select_split is not specified")


    parser.add_argument("--mem_fraction", type=float, default=0.35,
                        help="Upper limit on the fraction of GPU memory a single process may use")
    parser.add_argument("--free_guard_gb", type=float, default=6.0,
                        help="Exit immediately if free GPU memory falls below this value, to avoid affecting other jobs")
    return parser


def parse_fdam_stages(text):

    if not text:
        return ()
    return tuple(int(item) for item in text.split(",") if item.strip())