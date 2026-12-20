# =============================================================================
# promodgde_sample.py  --  sample sequences from a PromoDGDE generator
# =============================================================================
#
# WHAT THIS IS
#   A driver that loads a PromoDGDE Diffusion-GAN generator and writes N
#   sequences to disk in the same format GPro's evaluator expects, so that the
#   two tools can be measured with one metric.
#
# WHY A DRIVER RATHER THAN EDITING THEIR CODE
#   Generator/diffusion_gan.py exposes only --run_name and --load_dir. The data
#   path (default '/Data/SC/SC_seq_short.txt') and the sequence length (80) are
#   constructor defaults, not command-line arguments, so they cannot be set from
#   outside without either editing the file or instantiating the class directly.
#   This script does the latter. Their file stays byte-identical to the published
#   repository, which is what lets the write-up say the code was run as released.
#
# THE ONE DEFECT THIS WORKS AROUND
#   Line 11 of diffusion_gan.py reads:
#       import Generator.torch_utils.language_helpers
#   Line 61 calls:
#       Generator.utils.language_helpers.load_dataset(...)
#   There is no Generator/utils package in the repository -- only torch_utils.
#   The constructor therefore fails before anything runs. Rather than patch their
#   source, this script registers Generator.utils as an alias of the module that
#   does exist. The fix lives here, in one visible place, and is documented.
#
# RUN FROM THE REPOSITORY ROOT (the folder containing Generator/), because every
# import in their code is of the form Generator.torch_utils.*, which requires the
# repository root -- not Generator/ -- to be on sys.path:
#
#   python promodgde_sample.py -weights Generator/checkpoint/G_SC.pth ^
#          -seq "<path to natural seq file>" -length 80 -n 1000 -tag SC_pretrained
#
# Use forward slashes in paths where possible. Output goes to
# ./promodgde_samples/<tag>/ as both FASTA and plain one-per-line, because GPro's
# plot_kmer reads the sampling file with read_fa while the natural file is read
# as plain lines, and having both removes any doubt about which is which.
# =============================================================================

import argparse
import os
import sys
import types

import torch

# =============================================================================
# IMPORT SHIM -- three defects in the shipped repository, all resolved here so
# that not a single line of their source is edited. See promodgde_train.py for
# the full explanation; briefly: Generator.utils does not exist, dnnlib is not
# shipped, and adaaug.py imports torch_utils without the Generator prefix that
# every other file uses.
# =============================================================================
import Generator as _pkg
import Generator.torch_utils as _tu
import Generator.torch_utils.language_helpers as _lh

_alias = types.ModuleType('Generator.utils')
_alias.language_helpers = _lh
sys.modules['Generator.utils'] = _alias
sys.modules['Generator.utils.language_helpers'] = _lh
_pkg.utils = _alias

sys.modules['torch_utils'] = _tu
for _sub in ('persistence', 'misc', 'utils', 'torch_utils', 'language_helpers',
             'ops', 'ops.upfirdn2d', 'ops.grid_sample_gradfix',
             'ops.conv2d_gradfix'):
    try:
        _full = 'Generator.torch_utils.' + _sub
        __import__(_full)
        sys.modules['torch_utils.' + _sub] = sys.modules[_full]
    except Exception as _e:                      # noqa: BLE001
        print('shim: could not alias %s (%s: %s)' % (_sub, type(_e).__name__, _e))
# =============================================================================

from Generator.diffusion_gan import GAN
from Generator.torch_utils.utils import decode_one_seq


def main():
    p = argparse.ArgumentParser(description='Sample from a PromoDGDE generator.')
    p.add_argument('-weights', required=True,
                   help='generator checkpoint, e.g. Generator/checkpoint/G_SC.pth')
    p.add_argument('-seq', required=True,
                   help='natural sequence file; needed because the constructor '
                        'builds its charmap from the data before any model exists')
    p.add_argument('-length', type=int, required=True,
                   help='sequence length; must match the checkpoint or the '
                        'state_dict will refuse to load')
    p.add_argument('-n', type=int, default=1000,
                   help='how many sequences to generate (protocol: 1000)')
    p.add_argument('-tag', required=True, help='output folder name')
    p.add_argument('-chunk', type=int, default=64,
                   help='sequences per forward pass. Their network is built with '
                        'batch_size=64; if it reshapes on that value, larger '
                        'requests fail. Chunking is harmless either way because '
                        'every chunk comes from the same fixed model.')
    args = p.parse_args()

    if not os.path.exists(args.weights):
        sys.exit('ERROR: weights not found: %s' % args.weights)
    if not os.path.exists(args.seq):
        sys.exit('ERROR: sequence file not found: %s' % args.seq)

    outdir = os.path.join('promodgde_samples', args.tag)
    if os.path.exists(outdir):
        sys.exit('ERROR: %s already exists. Use a different -tag.\n'
                 'Reusing a folder risks passing off one run\'s output as another\'s.'
                 % outdir)
    os.makedirs(outdir)

    print('Building the model. This reads the data file to construct the charmap.')
    model = GAN(run_name='driver_' + args.tag, data_dir=args.seq, seq_len=args.length)

    if not hasattr(model, 'G'):
        model.build_model()

    device = getattr(model, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    print('charmap:', model.charmap)
    print('inv_charmap:', model.inv_charmap)

    state = torch.load(args.weights, map_location=device)
    model.G.load_state_dict(state)
    model.G.eval()
    print('Loaded generator weights from', args.weights)

    seqs = []
    with torch.no_grad():
        while len(seqs) < args.n:
            want = min(args.chunk, args.n - len(seqs))
            out = model.sample_generator(want)
            arr = out.data.cpu().numpy()
            for row in arr:
                seqs.append(decode_one_seq(row, model.inv_charmap))
    seqs = seqs[:args.n]

    lengths = sorted(set(len(s) for s in seqs))
    print('generated %d sequences; distinct lengths present: %s' % (len(seqs), lengths))
    if lengths != [args.length]:
        print('WARNING: generated length does not match -length. Do not use these '
              'sequences for the comparison until this is understood.')

    fasta = os.path.join(outdir, 'sample_num_%d.fa' % args.n)
    plain = os.path.join(outdir, 'sample_num_%d.txt' % args.n)
    with open(fasta, 'w') as f:
        for i, s in enumerate(seqs):
            f.write('>seq_%d\n%s\n' % (i, s))
    with open(plain, 'w') as f:
        for s in seqs:
            f.write(s + '\n')

    # Composition, because a generator can match k-mer frequencies while getting
    # the base composition badly wrong -- observed for one GPro yeast generator
    # at 63.7% GC against a natural 50.2%. Cheap to record, awkward to recover
    # later if the sample files are lost.
    joined = ''.join(seqs).upper()
    gc = 100.0 * sum(c in 'GC' for c in joined) / max(1, len(joined))
    counts = {b: joined.count(b) for b in 'ACGT'}
    other = len(joined) - sum(counts.values())
    print('GC content of generated set: %.1f' % gc)
    print('base counts:', counts, 'non-ACGT characters:', other)

    print()
    print('FASTA :', fasta)
    print('plain :', plain)
    print()
    print('Measure with GPro, from the GPro folder, in the mygpro environment:')
    print('  python -c "from gpro.evaluator.kmer import plot_kmer; '
          'print(plot_kmer(\'<natural seq path>\', \'<the FASTA path above>\', '
          'report_path=\'./\', file_tag=\'PromoDGDE_%s\'))"' % args.tag)


if __name__ == '__main__':
    main()
