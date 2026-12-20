# =============================================================================
# wgan_repeat.py  --  WGAN@12 baseline, generator only, for repeat runs
# =============================================================================
#
# WHY THIS EXISTS
#   The WGAN baseline k-mer value (0.5731) is a SINGLE measurement. The two
#   diffusion@12 runs gave 0.5180 and 0.4368 -- a spread of 0.081, which is
#   LARGER than the 0.055 gap that "at equal budget the WGAN wins" rests on.
#   That claim cannot stand unless the WGAN's own spread is known too.
#
#   GPro's design.py would give this, but it also trains a CNN predictor for
#   200 epochs and runs two optimizers -- none of which affects the k-mer value,
#   because k-mer compares GENERATED sequences against NATURAL ones and never
#   touches the predictor. This script runs only the generator half.
#
#   Identical to design.py's Step 1 in every respect that matters:
#       WGAN_language(length=50, num_epochs=12, print_epoch=12, save_epoch=12)
#   so its output is directly comparable with the 0.5731 baseline.
#
# NOTE: design.py never calls generator.generate(). The sample file
#   ./checkpoints/wgan/samples/sample_ep12_s0_num_1000.txt is written by
#   train() itself at the save epoch. This script relies on the same behaviour
#   and globs for whatever train() produced.
#
# HOW TO RUN  (from the diffusion_run folder, or any folder holding data/seq.txt)
#   conda activate mygpro
#   python wgan_repeat.py -seq ./data/seq.txt -length 50 -tag run2
#   python wgan_repeat.py -seq ./data/seq.txt -length 50 -tag run3
#
#   -tag gives each run its own output folder (wgan_<tag>/), so repeats do not
#   overwrite each other and no stale checkpoint can be silently reused --
#   the failure mode that invalidated a diffusion run earlier.
#
# WHAT TO RECORD: the printed "Model Pearson Correlation" from each run.
# =============================================================================

import os
import glob
import argparse

from gpro.generator.wgan.wgan import WGAN_language
from gpro.evaluator.kmer import plot_kmer


def main():
    ap = argparse.ArgumentParser(description="WGAN@12 baseline repeat, generator only.")
    ap.add_argument('-seq', type=str, default='./data/seq.txt',
                    help='natural sequences (forward slashes)')
    ap.add_argument('-length', type=int, default=50)
    ap.add_argument('-epochs', type=int, default=12,
                    help="must stay 12 to match the baseline")
    ap.add_argument('-tag', type=str, required=True,
                    help="label for this repeat, e.g. run2 -- keeps outputs separate")
    args = ap.parse_args()

    seq_path = args.seq.replace('\\', '/')
    if not os.path.exists(seq_path):
        raise FileNotFoundError("Sequence file not found: " + seq_path)

    ckpt_root = './wgan_{}/'.format(args.tag)
    eval_dir = './evaluation_wgan_{}/'.format(args.tag)

    if os.path.exists(ckpt_root):
        raise SystemExit(
            "ERROR: {} already exists.\n"
            "Use a different -tag. Reusing a folder risks silently sampling a "
            "checkpoint from a previous run.".format(ckpt_root))

    print("\n=== WGAN baseline repeat: tag={} ===\n".format(args.tag))
    print("Config matches design.py Step 1 exactly:")
    print("  num_epochs=%d, print_epoch=%d, save_epoch=%d, length=%d\n"
          % (args.epochs, args.epochs, args.epochs, args.length))

    generator = WGAN_language(length=args.length, num_epochs=args.epochs,
                              print_epoch=args.epochs, save_epoch=args.epochs)
    generator.train(dataset=seq_path, savepath=ckpt_root)
    print("\nGenerator training finished.\n")
    generator.generate(sample_model_path=ckpt_root + 'wgan/checkpoints/net_G_{}.pth'.format(args.epochs), sample_number=1000)

    # train() writes the samples itself at the save epoch -- find them.
    pattern = os.path.join(ckpt_root, 'wgan', 'samples', '*')
    cands = [c for c in glob.glob(pattern) if os.path.isfile(c)]
    if not cands:
        raise FileNotFoundError(
            "No sample file under " + pattern + "\n"
            "train() did not write samples as expected. List the folder and check.")
    sample_path = max(cands, key=os.path.getmtime)
    print("Using generated samples:", sample_path)

    if not os.path.exists(eval_dir):
        os.makedirs(eval_dir)

    print("\n=== k-mer evaluation (WGAN vs natural) ===\n")
    r, plot = plot_kmer(seq_path, sample_path, report_path=eval_dir,
                        file_tag='WGAN_' + args.tag)
    print("\n" + "=" * 52)
    print("  tag: {}   WGAN@{} k-mer Pearson = {:.4f}".format(
        args.tag, args.epochs, r))
    print("  baseline (run1) for comparison       = 0.5731")
    print("  diffusion@12 run1 / run2             = 0.5180 / 0.4368")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    main()
