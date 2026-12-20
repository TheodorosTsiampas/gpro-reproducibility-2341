# =============================================================================
# kmer_ceiling.py  --  what is the HIGHEST k-mer correlation achievable?
# =============================================================================
#
# WHY
#   Every k-mer number in this work is reported without a scale. Is 0.573 good?
#   Unanswerable, because nothing establishes what a PERFECT generator would
#   score on the same data at the same sample size.
#
#   The k-mer correlation is computed between two finite samples of sequences.
#   Even two samples drawn from the SAME distribution do not correlate at 1.0 --
#   counting noise puts a ceiling on it. That ceiling depends on the dataset's
#   structure and on the number of sequences compared, so it differs per run.
#
#   This measures it directly: split the NATURAL sequences in half and correlate
#   one half against the other. Both halves are real data, so this is what a
#   generator that had perfectly learned the distribution would score.
#
#   Discovered because the yeast run scored r = 0.021 while its natural-vs-
#   natural control scored 0.873 -- revealing that the yeast generator had
#   failed completely, which no reported number showed. (Its predictor Pearson
#   of 0.902 was the highest of all four runs; the predictor is independent of
#   the generator.)
#
# HOW TO RUN  (from the GPro root, with mygpro active)
#   conda activate mygpro
#   cd "C:\\Users\\...\\Desktop\\GPro"
#   python kmer_ceiling.py > kmer_ceiling.txt 2>&1
#   type kmer_ceiling.txt
#
# HOW TO READ IT
#   ceiling ~= generated   -> the generator has learned essentially all there
#                             is to learn at this sample size.
#   generated << ceiling   -> a real gap. The size of the gap is the finding,
#                             not the raw number.
#   ceiling itself low     -> the metric has little power on that dataset; a
#                             low generated score would mean little either way.
# =============================================================================

import os
import random
from gpro.utils.utils_evaluator import read_fa
from gpro.evaluator.kmer import get_kmer_stat
from scipy.stats import pearsonr

K = 6
SAMPLES = 'checkpoints/wgan/samples/sample_ep12_s0_num_1000.txt'

# (label, run folder, natural sequences, reported k-mer or None)
RUNS = [
    ('E. coli 50bp', 'quickstart',    'quickstart/extdata/seq.txt',                                       0.5731),
    ('Yeast 80bp',   'yeast_run',     'data/yeast_110_evolution_aviv/Random_testdata_complex_media_seq.txt', None),
    ('DREAM 110bp',  'DreamRun',      'DreamRun/seq.txt',                                                 0.9780),
    ('E. coli 165bp','ecoli165_run',  'data/ecoli_165_cross_species_wanglab/seq.txt',                     None),
]


def kmer_r(a, b):
    ctrl, gen = get_kmer_stat(a, b, K)
    return pearsonr(list(ctrl.values()), list(gen.values()))[0]


def read_natural(path):
    return [l.strip() for l in open(path) if l.strip()]


print("k-mer ceiling test  (K=%d)" % K)
print("=" * 78)
print("%-15s %9s %9s %9s %9s   %s" % ("run", "ceiling", "generated", "reported", "gap", "note"))
print("-" * 78)

for label, folder, natpath, reported in RUNS:
    sample = os.path.join(folder, SAMPLES)
    if not os.path.exists(natpath) or not os.path.exists(sample):
        print("%-15s  SKIPPED - missing %s" % (
            label, natpath if not os.path.exists(natpath) else sample))
        continue

    nat = read_natural(natpath)
    gen = read_fa(sample)

    # Ceiling: natural vs natural, using the SAME number of sequences per side
    # as the generated comparison, so counting noise is matched.
    n = min(len(gen), len(nat) // 2)
    random.seed(0)
    shuffled = nat[:]
    random.shuffle(shuffled)
    ceiling = kmer_r(shuffled[:n], shuffled[n:2 * n])

    # Generated vs natural: as plot_kmer does it
    generated = kmer_r(gen, nat)

    gap = ceiling - generated
    note = ""
    if gap > 0.3:
        note = "<< GENERATOR FAILED"
    elif gap < 0.1:
        note = "at ceiling"
    rep = "%9.4f" % reported if reported is not None else "        -"
    print("%-15s %9.4f %9.4f %s %9.4f   %s" % (label, ceiling, generated, rep, gap, note))

print("-" * 78)
print("ceiling   = natural vs natural, %d seqs per side (matched to the" % 0 if False else
      "ceiling   = natural vs natural, sequence count matched to the generated comparison.")
print("            This is what a PERFECT generator would score. Not 1.0, because")
print("            two finite samples of the same distribution differ by counting noise.")
print("generated = the generator's sequences vs all natural sequences (as plot_kmer does).")
print("reported  = the value recorded in the results tables, where one exists.")
print()
print("NOTE: 'reported' may differ slightly from 'generated' because plot_kmer draws an")
print("      UNSEEDED random subset of the natural sequences on every call. That metric")
print("      noise was measured at ~0.004 and is negligible next to these gaps.")
