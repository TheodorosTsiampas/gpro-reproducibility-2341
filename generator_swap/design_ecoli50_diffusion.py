# =============================================================================
# design_ecoli50_diffusion.py
# -----------------------------------------------------------------------------
# MODULE SWAP: WGAN generator  ->  Multinomial Diffusion generator
# Dataset: E. coli 50bp (the same ecoli_50 data used in the WGAN baseline run)
#
# Purpose
#   Demonstrate GPro's modular pipeline by replacing ONLY the generator
#   (WGAN -> Diffusion) while keeping everything else identical, then comparing
#   generation quality (k-mer frequency of generated vs. natural sequences)
#   against the existing WGAN baseline.
#
#   NOTE ON WHAT CHANGES: swapping the generator affects GENERATION QUALITY
#   (k-mer similarity), NOT the predictor's regression metrics. The CNN K15
#   predictor's Pearson/R2/Spearman are computed on the NATURAL sequences and
#   are therefore independent of which generator produced samples. So the new,
#   comparable result from this run is the Diffusion k-mer plot, to be set
#   beside the WGAN k-mer plot from the baseline run.
#
# API source: GPro wiki 4.1.2 Diffusion
#   from gpro.generator.diffusion.diffusion import Diffusion_language
#   model = Diffusion_language(length=50)
#   model.train(dataset=..., savepath=...)
#   model.generate(sample_model_path, sample_number)
#
# WINDOWS NOTE (important): the diffusion trainer uses DataLoader workers.
# On Windows set num_workers=0 (the wiki says so explicitly), otherwise the
# run can hang or crash. That is set below.
# =============================================================================

import os
import glob
import argparse

from gpro.generator.diffusion.diffusion import Diffusion_language
from gpro.evaluator.kmer import plot_kmer


def main():
    parser = argparse.ArgumentParser(
        description="WGAN->Diffusion module swap on E. coli 50bp."
    )
    parser.add_argument('-seq', type=str, default='./data/seq.txt',
                        help='natural sequences (one per line, all length 50)')
    parser.add_argument('-length', type=int, default=50,
                        help='sequence length (E. coli 50bp = 50)')
    parser.add_argument('-samples', type=int, default=1000,
                        help='number of sequences to generate for evaluation')
    parser.add_argument('-epochs', type=int, default=200,
                        help='diffusion training epochs (wiki default 200)')
    parser.add_argument('-check_every', type=int, default=None,
                        help='save a checkpoint every N epochs. GPro defaults to 20, '
                             'which means a run shorter than 20 epochs NEVER saves a '
                             'checkpoint - generate() then silently loads whatever stale '
                             'checkpoint is already on disk. Default here: min(20, epochs).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # WINDOWS PATH FIX (required)
    # -------------------------------------------------------------------------
    # GPro's PromoterDataset derives the dataset's root folder like this:
    #     file_list = file.split("/"); file_list.pop(); self.root = '/'.join(file_list)
    # It splits on "/" ONLY. Given a Windows path such as
    #     ..\quickstart\extdata\seq.txt
    # the split finds no "/", pop() empties the list, self.root becomes "" and
    # os.path.exists("") is False -> RuntimeError('Dataset not found.').
    # Normalising to forward slashes makes root resolve correctly; Python opens
    # forward-slash paths fine on Windows.
    seq_path = args.seq.replace('\\', '/')
    seq_len = args.length
    checkpoint_path = './checkpoints/'   # model saved under ./checkpoints/diffusion/

    # NOTE: PromoterDataset WRITES vocab.json and processed_{train,valid,test}.pt
    # into the folder containing seq.txt. Keep a local copy of seq.txt (e.g.
    # ./data/seq.txt) so these artefacts do not pollute the WGAN baseline folder.
    if not os.path.exists(seq_path):
        raise FileNotFoundError("Sequence file not found: " + seq_path)

    # -------------------------------------------------------------------------
    # Step 1 — Train the Diffusion generator (replaces WGAN_language)
    # -------------------------------------------------------------------------
    print("\n Step 1: Diffusion generator training \n")

    # num_workers=0 -> required on Windows. On Linux you may raise this (e.g. 4).
    #
    # check_every: GPro's default is 20. If epochs < 20 the trainer never writes a
    # checkpoint, and generate() then loads a STALE checkpoint from a previous run
    # (visible as "Loaded weights for model at 200/12 epochs"). Clamping it to the
    # epoch count guarantees the final epoch is saved.
    check_every = args.check_every if args.check_every else min(20, args.epochs)
    print("Using check_every =", check_every, "for", args.epochs, "epochs")

    model = Diffusion_language(
        length=seq_len,
        epochs=args.epochs,
        check_every=check_every,
        num_workers=0,
        model_name="diffusion",
    )
    model.train(dataset=seq_path, savepath=checkpoint_path)
    print("\n Diffusion training finished. Saved under ./checkpoints/diffusion \n")

    # -------------------------------------------------------------------------
    # Step 2 — Sample new sequences from the trained model
    # -------------------------------------------------------------------------
    print("\n Step 2: Sampling from the Diffusion model \n")

    sample_model_path = './checkpoints/diffusion/check/checkpoint.pt'
    model.generate(sample_model_path, args.samples)

    # Locate the generated samples file (a FASTA/txt under the samples folder).
    # The exact filename is assigned by GPro; glob it to stay robust.
    candidates = glob.glob('./checkpoints/diffusion/**/samples/*', recursive=True)
    candidates = [c for c in candidates if os.path.isfile(c)]
    if not candidates:
        raise FileNotFoundError(
            "Could not find the generated samples file under "
            "./checkpoints/diffusion/.../samples/ — check the run output and "
            "point generator_sampling_datapath at the produced file."
        )
    # newest file = the samples we just produced
    generator_sampling_datapath = max(candidates, key=os.path.getmtime)
    print("Using generated samples:", generator_sampling_datapath)

    # -------------------------------------------------------------------------
    # Step 3 — Evaluate generation quality: k-mer (Diffusion vs. natural)
    # -------------------------------------------------------------------------
    print("\n Step 3: k-mer evaluation (Diffusion vs. natural) \n")

    if not os.path.exists("./evaluation_diffusion"):
        os.makedirs("./evaluation_diffusion")

    plot_kmer(
        seq_path,                       # natural (training) sequences
        generator_sampling_datapath,    # Diffusion-generated sequences
        report_path="./evaluation_diffusion/",
        file_tag="Diffusion",
    )

    print("\n Done. Diffusion k-mer plot saved in ./evaluation_diffusion/ \n")
    print("Compare it against the WGAN k-mer plot (kmer_WGAN.png) from the "
          "baseline E. coli 50bp run.")


if __name__ == "__main__":
    main()
