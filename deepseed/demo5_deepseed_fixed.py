# =============================================================================
# demo5_deepseed_fixed.py  --  GPro Demo5 (DeepSEED / conditional GAN), staged
# =============================================================================
#
# WHY THIS FILE EXISTS
#   GPro ships demo/demo5/script.py, which cannot run as-is on any machine other
#   than the authors'. Its analysis section reads a results file by a HARD-CODED
#   name containing the timestamp of the authors' own training run:
#
#       "...inducible_ecoli_mpra_-10_-35_2023-09-30-02-04-04_results.csv"
#
#   Every run writes that file with the timestamp of the moment it is produced,
#   so on any other machine the path does not exist and the analysis dies with
#   FileNotFoundError. This script globs for the file instead.
#
#   The original also runs everything as one straight-line block: two trainings
#   (10,000 + 3,000 iterations) and then the analysis. If the analysis fails --
#   which it always did -- the trainings are already finished and their console
#   output is gone. Here the work is split into stages that are run separately.
#
# WHAT DEMO5 IS
#   DeepSEED: a conditional GAN that designs promoter FLANKING sequences around
#   fixed motifs. Reproduces Fig. 2c of Zhang et al. Reference figure to compare
#   against: 4-mer frequency Pearson correlation ~= 0.946.
#
# THE KEY STRUCTURAL POINT (worth knowing before you spend hours)
#   The analysis reads the CONSTITUTIVE model's cache folder. The INDUCIBLE
#   training (10,000 iterations, by far the longest step) exists only to feed
#   model.generate(), which writes FASTA files that the analysis never reads.
#   So the ~0.946 figure needs ONLY the constitutive training (3,000 iters).
#   The inducible stage is a separate deliverable: it is the actual "design
#   flanking sequences around fixed motifs" demonstration.
#
# HOW TO RUN  (Windows, conda env "mygpro")
#   Must be run from inside the demo5 folder -- it imports the local utils
#   package and all paths are relative to it.
#
#       conda activate mygpro
#       cd "C:\Users\...\Desktop\GPro\demo\demo5"
#
#   Stage 1 -- constitutive training (3,000 iters). Produces the data the
#              analysis needs. Do this first; it is the shorter training.
#       python demo5_deepseed_fixed.py --stage constitutive
#
#   Stage 2 -- analysis. Seconds. Prints the 4-mer Pearson to compare vs 0.946.
#              Uses the LAST save point (the final model).
#       python demo5_deepseed_fixed.py --stage analysis
#
#   Stage 4 -- trajectory. Computes the 4-mer Pearson at EVERY save point and
#              plots it against training iteration. Costs seconds: training has
#              already written a results CSV at each save point, so the whole
#              convergence curve is sitting on disk for free.
#       python demo5_deepseed_fixed.py --stage trajectory
#
#              Why bother: a single end-point number cannot tell you whether
#              the metric had plateaued, was still climbing, or peaked earlier
#              and fell back. The curve can. In the diffusion experiment an
#              apparent difference between two generators turned out to be a
#              training-budget effect, not an architectural one -- exactly the
#              kind of thing one number hides and a curve exposes.
#              If you trained with a different save_iters, pass it:
#                  --stage trajectory --save_iters 500
#
#   Stage 3 -- inducible training (10,000 iters) + generate. The long one.
#              Optional for the 0.946 figure; run it for the full demo.
#       python demo5_deepseed_fixed.py --stage inducible
#
# HARMLESS MESSAGES
#   "findfont: Generic family 'sans-serif' not found ... Helvetica" -- repeated
#   many times. The authors set plt.rc('font', family='Helvetica'); Helvetica is
#   not installed on Windows and matplotlib falls back to a default. Affects the
#   lettering on the figure only, never the computed number. The font setting is
#   left exactly as the authors wrote it, so the figure matches theirs apart
#   from the typeface.
#
# WHAT TO RECORD
#   - the printed 'Coefficients: (r, p)' from stage 2  -> compare against 0.946
#   - wall-clock time of each training stage
#   - the final 'Training: iters: ... dloss/gloss/gl1' line from the log
# =============================================================================

import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd

import matplotlib as mpl
from matplotlib import pyplot as plt
from scipy.stats import pearsonr

from utils.seqdeal import kmer_count, remove_1035, get_kmer_stat


# --------------------------------------------------------------------------
# Stage 1 -- constitutive training  (produces the analysis input)
# --------------------------------------------------------------------------
def stage_constitutive():
    from gpro.generator.others.cgan.cgan import Deepseed

    print("\n=== Stage 1: constitutive training (3,000 iterations) ===\n")
    print("Writes a results CSV at every save point (iters 499, 999, ... 2999),")
    print("into ./checkpoints/cache/deepseed_ecoli_mpra_-10_-35/inducible/.")
    print("The analysis stage uses the most recent one (i.e. iteration 2999).\n")

    model = Deepseed(
        n_iters=3000,
        save_iters=500,
        dataset="./datasets/ecoli_mpra_-10_-35.csv",
        savepath="./checkpoints",
        data_name="ecoli_mpra_-10_-35",
        model_name="deepseed_ecoli_mpra_-10_-35",
    )
    model.train()
    print("\nDone. Now run:  python demo5_deepseed_fixed.py --stage analysis\n")


# --------------------------------------------------------------------------
# Stage 3 -- inducible training + generate  (the long one; optional)
# --------------------------------------------------------------------------
def stage_inducible():
    from gpro.generator.others.cgan.cgan import Deepseed

    print("\n=== Stage 3: inducible training (10,000 iterations) + generate ===\n")
    print("NOTE: this stage is NOT required for the 4-mer figure. It produces")
    print("the flanking-sequence design output (FASTA) instead.\n")

    model = Deepseed(
        n_iters=10000,
        save_iters=10000,
        dataset="./datasets/ecoli_mpra_3_laco.csv",
        savepath="./checkpoints",
    )
    model.train()

    # save_iters == n_iters, so train() saves exactly once, at i = n_iters-1.
    ckpt = "./checkpoints/check/deepseed_ecoli_mpra_3_laco/net_G_9999.pth"
    if not os.path.exists(ckpt):
        # be robust rather than trusting the arithmetic
        found = glob.glob("./checkpoints/check/deepseed_ecoli_mpra_3_laco/net_G_*.pth")
        if not found:
            raise FileNotFoundError("No generator checkpoint was written by training.")
        ckpt = max(found, key=os.path.getmtime)
        print("Expected net_G_9999.pth was absent; using", ckpt)

    model.generate(input_file="./datasets/input_promoters.txt",
                   sample_model_path=ckpt)
    print("\nDone. FASTA samples are under ./checkpoints/samples/\n")


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
CACHE_DIR = "./checkpoints/cache/deepseed_ecoli_mpra_-10_-35/inducible"
PATTERN = os.path.join(CACHE_DIR, "inducible_ecoli_mpra_-10_-35_*_results.csv")
NATURAL = "./datasets/ecoli_mpra_-10_-35.csv"
K_SIZE = 4
SAVE_ITERS = 500          # overridden by --save_iters at the bottom


def find_results_csvs():
    """All results CSVs written by training, oldest first.

    train() writes one at every save point, so chronological order IS
    save-point order. The filenames carry a timestamp, not an iteration
    number, so ordering by modification time is the only way to recover
    which is which.
    """
    found = sorted(glob.glob(PATTERN), key=os.path.getmtime)
    if not found:
        print("ERROR: no results CSV found at:\n  " + PATTERN)
        print("\nThe constitutive training has not been run, or wrote elsewhere.")
        print("Run:  python demo5_deepseed_fixed.py --stage constitutive")
        if os.path.isdir(CACHE_DIR):
            print("\nFolder exists and contains:")
            for f in sorted(os.listdir(CACHE_DIR)):
                print("   ", f)
        sys.exit(1)
    return found


def kmer_pearson(gen_data_path, mpra_data=None):
    """4-mer Pearson r between one results CSV and the natural sequences."""
    if mpra_data is None:
        mpra_data = pd.read_csv(NATURAL)
    gen_data = pd.read_csv(gen_data_path)

    # Strip the fixed -10 / -35 motifs so only the DESIGNED flanking regions
    # are compared -- the motifs are held constant by construction and would
    # otherwise inflate the correlation.
    mpra_flanking = remove_1035(mpra_data['realB'], mpra_data['realA'])
    gen_flanking = remove_1035(gen_data['fakeB'], gen_data['realA'])

    kmer_stat_mpra, kmer_stat_gen = get_kmer_stat(gen_flanking, mpra_flanking, K_SIZE)
    r = pearsonr(list(kmer_stat_mpra.values()), list(kmer_stat_gen.values()))
    return r, len(gen_data), kmer_stat_mpra, kmer_stat_gen


# --------------------------------------------------------------------------
# Stage 4 -- trajectory: 4-mer r at EVERY save point
# --------------------------------------------------------------------------
def stage_trajectory():
    """Compute the 4-mer correlation at every save point, not just the last.

    WHY: training writes a results CSV every save_iters iterations, so the
    whole convergence curve is already sitting on disk for free. A single
    end-point number cannot tell you whether the metric had plateaued, was
    still climbing, or had peaked earlier and come back down. The curve can.
    This matters directly here: in the diffusion experiment the apparent
    difference between two generators turned out to be a training-budget
    effect rather than an architectural one, which a single number hid.
    """
    print("\n=== Stage 4: convergence trajectory (4-mer r at every save point) ===\n")

    csvs = find_results_csvs()
    print("Found {} save points. Reading the natural sequences once...\n".format(len(csvs)))
    mpra_data = pd.read_csv(NATURAL)

    rows = []
    for idx, path in enumerate(csvs):
        # save point n (0-based) corresponds to iteration (n+1)*save_iters - 1
        iters = (idx + 1) * SAVE_ITERS - 1
        r, n_gen, _, _ = kmer_pearson(path, mpra_data)
        rows.append((iters, r[0], n_gen, os.path.basename(path)))
        print("  iter {:>5}   4-mer r = {:.4f}   ({} generated seqs)".format(
            iters, r[0], n_gen))

    print("\n" + "-" * 58)
    print("{:>10}  {:>12}  {:>12}".format("iteration", "4-mer r", "change"))
    print("-" * 58)
    prev = None
    for iters, r, n_gen, _ in rows:
        delta = "" if prev is None else "{:+.4f}".format(r - prev)
        print("{:>10}  {:>12.4f}  {:>12}".format(iters, r, delta))
        prev = r
    print("-" * 58)
    print("authors' reported reference: ~0.946")
    print("final value here:            {:.4f}".format(rows[-1][1]))
    print("-" * 58 + "\n")

    # save the table so it does not have to be recomputed
    out_csv = './results/4mer_trajectory.csv'
    if not os.path.exists('./results'):
        os.makedirs('./results')
    pd.DataFrame([{'iteration': a, 'kmer4_pearson': b, 'n_generated': c,
                   'source_csv': d} for a, b, c, d in rows]).to_csv(out_csv, index=False)
    print("Table saved to " + out_csv)

    # plot r vs iteration
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=200)
    xs = [a for a, b, c, d in rows]
    ys = [b for a, b, c, d in rows]
    ax.plot(xs, ys, marker='o', color='#2d004b', lw=1.4, ms=4, label='this run')
    ax.axhline(0.946, ls='--', lw=1.0, color='#b30000',
               label="authors' reference (0.946)")
    ax.set_xlabel('training iteration')
    ax.set_ylabel('4-mer Pearson r')
    ax.set_title('DeepSEED convergence: 4-mer correlation vs. training')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    out_png = './results/4mer_trajectory.png'
    plt.savefig(out_png)
    print("Figure saved to " + out_png + "\n")


# --------------------------------------------------------------------------
# Stage 2 -- analysis  (the part the original could not run)
# --------------------------------------------------------------------------
def stage_analysis():
    print("\n=== Stage 2: 4-mer analysis ===\n")

    MEDIUM_SIZE, SMALLER_SIZE = 8, 6
    plt.rc('font', family='Helvetica', size=MEDIUM_SIZE)   # as the authors wrote it
    plt.rc('axes', labelsize=MEDIUM_SIZE)
    plt.rc('axes', titlesize=MEDIUM_SIZE)
    plt.rc('xtick', labelsize=SMALLER_SIZE)
    plt.rc('ytick', labelsize=SMALLER_SIZE)
    plt.rc('figure', titlesize=MEDIUM_SIZE)
    plt.rc('legend', fontsize=MEDIUM_SIZE)
    FIG_HEIGHT, FIG_WIDTH = 2, 2

    k_size = 4
    mpra_consituitive_path = "./datasets/ecoli_mpra_-10_-35.csv"

    # ---- THE FIX -------------------------------------------------------
    # Original (authors' own timestamp, cannot exist on another machine):
    #   gen_data_path = "./checkpoints/cache/deepseed_ecoli_mpra_-10_-35/
    #                    inducible/inducible_ecoli_mpra_-10_-35_
    #                    2023-09-30-02-04-04_results.csv"
    # Glob for whatever this machine's training actually wrote, newest first.
    cache_dir = "./checkpoints/cache/deepseed_ecoli_mpra_-10_-35/inducible"
    pattern = os.path.join(cache_dir, "inducible_ecoli_mpra_-10_-35_*_results.csv")
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not candidates:
        print("ERROR: no results CSV found at:\n  " + pattern)
        print("\nThe constitutive training has not been run, or wrote elsewhere.")
        print("Run:  python demo5_deepseed_fixed.py --stage constitutive")
        if os.path.isdir(cache_dir):
            print("\nFolder exists and contains:")
            for f in sorted(os.listdir(cache_dir)):
                print("   ", f)
        sys.exit(1)

    gen_data_path = candidates[-1]      # newest == final save point (iter 2999)
    print("Found {} results file(s). Using the most recent:".format(len(candidates)))
    print("  " + gen_data_path)
    if len(candidates) > 1:
        print("  (earlier save points, from intermediate iterations, ignored)")
    print()
    # --------------------------------------------------------------------

    mpra_data = pd.read_csv(mpra_consituitive_path)
    gen_data = pd.read_csv(gen_data_path)
    print("natural rows: {}, generated rows: {}".format(len(mpra_data), len(gen_data)))

    # Strip the fixed -10 / -35 motifs so only the DESIGNED flanking regions
    # are compared -- the motifs are held constant and would otherwise inflate
    # the correlation.
    mpra_flanking = remove_1035(mpra_data['realB'], mpra_data['realA'])
    gen_flanking = remove_1035(gen_data['fakeB'], gen_data['realA'])

    kmer_stat_mpra, kmer_stat_gen = get_kmer_stat(gen_flanking, mpra_flanking, k_size)

    coefs = pearsonr(list(kmer_stat_mpra.values()), list(kmer_stat_gen.values()))
    print('Coefficients: {}'.format(coefs))
    print("\n  --> 4-mer Pearson r = {:.4f}".format(coefs[0]))
    print("  --> authors' reported reference: ~0.946\n")

    fig, ax = plt.subplots(figsize=(1.2 * FIG_WIDTH * 1.2, FIG_HEIGHT))
    plt.scatter(list(kmer_stat_mpra.values()), list(kmer_stat_gen.values()),
                s=0.3, c='#2d004b')
    csfont = {'family': 'Helvetica'}
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", va="top",
             rotation_mode="anchor")
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_aspect(1 * abs(x1 - x0) / abs(y1 - y0))
    ax.set_title('{}-mer frequency of PccGEO and Natural promoters'.format(k_size),
                 fontdict=csfont)
    ax.set_xlabel('Natural', fontdict=csfont)
    ax.set_ylabel('PccGEO', fontdict=csfont)
    fig.tight_layout()

    if not os.path.exists('./results'):
        os.makedirs('./results')
    out = './results/PccGEO_{}mer_scatter.pdf'.format(k_size)
    plt.savefig(out)
    print("Figure saved to " + out + "\n")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GPro Demo5 (DeepSEED), staged.")
    ap.add_argument('--stage', required=True,
                    choices=['constitutive', 'analysis', 'trajectory', 'inducible'],
                    help="constitutive: 3,000-iter training (do this first). "
                         "analysis: 4-mer Pearson of the LAST save point. "
                         "trajectory: 4-mer Pearson of EVERY save point + curve. "
                         "inducible: 10,000-iter training + generate (optional).")
    ap.add_argument('--save_iters', type=int, default=500,
                    help="The save_iters used during training (default 500). "
                         "Needed only by --stage trajectory, to label each save "
                         "point with its iteration number: the CSV filenames "
                         "carry a timestamp, not an iteration.")
    args = ap.parse_args()

    SAVE_ITERS = args.save_iters

    if not os.path.isdir('./datasets'):
        print("ERROR: no ./datasets folder here. Run this from inside demo/demo5.")
        sys.exit(1)

    {'constitutive': stage_constitutive,
     'analysis': stage_analysis,
     'trajectory': stage_trajectory,
     'inducible': stage_inducible}[args.stage]()
