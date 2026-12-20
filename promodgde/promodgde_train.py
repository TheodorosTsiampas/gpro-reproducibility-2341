# =============================================================================
# promodgde_train.py  --  train PromoDGDE's generator ON A GPro DATASET
# =============================================================================
#
# THIS IS THE COMPARISON RUN.
#
#   The whole point of the exercise is to give the two programs the same input.
#   This script trains PromoDGDE's Diffusion-GAN from scratch on one of the
#   sequence files GPro was trained on, then samples from the model it produced.
#   Nothing here reuses the authors' pretrained weights: those were trained on
#   their own data and answer a different question.
#
#   The companion script promodgde_sample.py does the opposite -- it samples from
#   the shipped checkpoints. That is a pipeline check and a cross-dataset
#   curiosity. It is NOT this measurement and must not be reported as though it
#   were.
#
# WHAT IS KEPT IDENTICAL TO GPro
#   * the same seq.txt file, unmodified
#   * 1,000 generated sequences, because plot_kmer truncates the natural set to
#     the generated count and values only compare at a matched count
#   * measurement afterwards with GPro's plot_kmer, not with PromoDGDE's own
#     k-mer code, which operates on single sequence pairs and is degenerate at
#     these lengths
#
# WHAT IS DELIBERATELY NOT MATCHED
#   The training budget. PromoDGDE runs 3,000 iterations at batch 64 with
#   d_steps=10; GPro's WGAN runs 12 epochs with one discriminator step. Each tool
#   is run at its own published defaults, because the comparison is between the
#   tools as released. The difference is reported, not engineered away.
#
# THE ONE DEFECT WORKED AROUND
#   diffusion_gan.py line 11 imports Generator.torch_utils.language_helpers but
#   line 61 calls Generator.utils.language_helpers, and no Generator/utils
#   package exists. The constructor fails before anything runs. The alias below
#   supplies the missing name so their source stays byte-identical to the
#   published repository.
#
# RUN FROM THE REPOSITORY ROOT, UNBUFFERED:
#
#   python -u promodgde_train.py -seq ../GPro/quickstart/extdata/seq.txt ^
#          -length 50 -tag ecoli50 -n 1000
#
#   python -u promodgde_train.py ^
#          -seq ../GPro/data/yeast_110_evolution_aviv/Random_testdata_complex_media_seq.txt ^
#          -length 80 -tag yeast80 -n 1000
#
#   -u matters. Without it Python buffers output when redirected and a power loss
#   takes the log's tail with it -- which is exactly how the time of death of one
#   yeast run was lost.
# =============================================================================

import argparse
import os
import sys
import types

import torch

# =============================================================================
# IMPORT SHIM -- everything below exists because the repository cannot be
# imported as shipped. Three separate problems, all resolved here so that not a
# single line of their source is edited.
#
#   (1) diffusion_gan.py line 61 calls Generator.utils.language_helpers, but the
#       package is Generator.torch_utils. No Generator/utils exists.
#
#   (2) misc.py and persistence.py import dnnlib, which is neither shipped nor
#       declared. Supplied as a minimal dnnlib.py in the repository root.
#
#   (3) adaaug.py lines 12-16 import torch_utils WITHOUT the Generator prefix,
#       while diffusion.py, diffusion_gan.py and sampling.py import it WITH the
#       prefix. The two styles are mutually incompatible: from the repository
#       root the prefixed form resolves and the bare form does not; from inside
#       Generator/ the reverse. There is no working directory from which the
#       code imports cleanly. Both names are bound to the SAME module objects
#       below, so no module is loaded twice.
# =============================================================================
import Generator as _pkg
import Generator.torch_utils as _tu
import Generator.torch_utils.language_helpers as _lh

# (1) the missing Generator.utils
_alias = types.ModuleType('Generator.utils')
_alias.language_helpers = _lh
sys.modules['Generator.utils'] = _alias
sys.modules['Generator.utils.language_helpers'] = _lh
_pkg.utils = _alias

# (4) custom_ops, also absent. Generator/torch_utils/ops/upfirdn2d.py does
#     "from .. import custom_ops", but the module is not in the repository --
#     the same omission as dnnlib, from the same NVIDIA codebase. In the
#     original, get_plugin compiles a CUDA kernel and upfirdn2d falls back to a
#     pure-PyTorch reference implementation if that fails. We make get_plugin
#     fail deliberately, which selects their own documented fallback path:
#     slower, numerically equivalent.
_custom = types.ModuleType('Generator.torch_utils.custom_ops')


def _get_plugin(*_args, **_kwargs):
    raise RuntimeError(
        'custom_ops is not distributed with PromoDGDE and the CUDA sources it '
        'would compile are absent too. Falling back to the reference '
        'implementation, as the upstream code does when compilation fails.')


_custom.get_plugin = _get_plugin
_custom.verbosity = 'brief'
sys.modules['Generator.torch_utils.custom_ops'] = _custom
sys.modules['torch_utils.custom_ops'] = _custom
_tu.custom_ops = _custom

# (3) the bare torch_utils names adaaug.py expects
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

# =============================================================================
# (5) diffusion_gan.py line 45 is  torch.cuda.set_device(2)  -- the third GPU of
#     a machine with at least three. It is not a parameter and not a setting; it
#     is the authors' workstation written into the constructor. On any
#     single-GPU system it raises "invalid device ordinal" before training can
#     begin. self.device is set generically to torch.device("cuda") on the next
#     line, so clamping the index to a device that exists is sufficient and
#     changes nothing else.
# =============================================================================
_real_set_device = torch.cuda.set_device


def _clamped_set_device(device):
    try:
        idx = int(device)
    except (TypeError, ValueError):
        return _real_set_device(device)
    n = torch.cuda.device_count()
    if n == 0:
        print('note: their code calls torch.cuda.set_device(%d) but no CUDA '
              'device is present; ignoring.' % idx)
        return None
    if idx >= n:
        print('note: diffusion_gan.py line 45 hardcodes torch.cuda.set_device(%d); '
              'this machine has %d CUDA device(s). Using device 0.' % (idx, n))
        idx = 0
    return _real_set_device(idx)


torch.cuda.set_device = _clamped_set_device
# =============================================================================

from Generator.diffusion_gan import GAN
from Generator.torch_utils.utils import decode_one_seq


def write_outputs(seqs, outdir, n, tag, natural_path):
    fasta = os.path.join(outdir, 'sample_num_%d.fa' % n)
    plain = os.path.join(outdir, 'sample_num_%d.txt' % n)
    with open(fasta, 'w') as f:
        for i, s in enumerate(seqs):
            f.write('>seq_%d\n%s\n' % (i, s))
    with open(plain, 'w') as f:
        for s in seqs:
            f.write(s + '\n')

    joined = ''.join(seqs).upper()
    gc = 100.0 * sum(c in 'GC' for c in joined) / max(1, len(joined))
    counts = {b: joined.count(b) for b in 'ACGT'}
    print('GC content of generated set: %.1f' % gc)
    print('base counts:', counts,
          'non-ACGT characters:', len(joined) - sum(counts.values()))
    print('distinct sequences: %d of %d' % (len(set(seqs)), len(seqs)))

    print()
    print('FASTA :', os.path.abspath(fasta))
    print('plain :', os.path.abspath(plain))
    print()
    print('Now measure it with GPro. From the GPro folder, in the mygpro environment:')
    print('  python -c "from gpro.evaluator.kmer import plot_kmer; print(plot_kmer('
          "'%s', '%s', report_path='./', file_tag='PromoDGDE_%s'))\""
          % (natural_path, os.path.abspath(fasta).replace('\\', '/'), tag))
    return fasta, plain


def main():
    p = argparse.ArgumentParser(
        description="Train PromoDGDE's generator on a GPro dataset, then sample.")
    p.add_argument('-seq', required=True,
                   help='the GPro sequence file to train on, unmodified')
    p.add_argument('-length', type=int, required=True,
                   help='sequence length: 50 for quickstart E. coli, 80 for yeast')
    p.add_argument('-tag', required=True,
                   help='run name; output folders are derived from it and the '
                        'script refuses to start if they already exist')
    p.add_argument('-n', type=int, default=1000,
                   help='sequences to generate after training (protocol: 1000)')
    p.add_argument('-chunk', type=int, default=64,
                   help='sequences per forward pass; their network is built with '
                        'batch_size=64')
    args = p.parse_args()

    if not os.path.exists(args.seq):
        sys.exit('ERROR: sequence file not found: %s' % args.seq)

    run_name = 'gpro_' + args.tag
    for d in ('./checkpoint/' + run_name, './samples/' + run_name,
              os.path.join('promodgde_runs', args.tag)):
        if os.path.exists(d):
            sys.exit('ERROR: %s already exists.\n'
                     'Use a different -tag. Reusing a folder risks sampling a '
                     'checkpoint from a previous run and reporting it as new -- '
                     'the failure mode that produced a wrong published figure '
                     'earlier in this project.' % d)
    outdir = os.path.join('promodgde_runs', args.tag)
    os.makedirs(outdir)

    with open(args.seq) as f:
        natural = [l.strip() for l in f if l.strip()]
    lens = sorted(set(len(s) for s in natural))
    print('natural set: %d sequences, lengths present: %s'
          % (len(natural), lens[:5] + (['...'] if len(lens) > 5 else [])))
    if lens != [args.length]:
        print('NOTE: the natural file is not uniformly %d bp. load_dataset '
              'truncates anything longer to max_length and keeps the rest as is.'
              % args.length)

    print()
    print('=== Building the model on the GPro dataset ===')
    model = GAN(run_name=run_name, data_dir=args.seq, seq_len=args.length)
    if not hasattr(model, 'G'):
        model.build_model()

    device = getattr(model, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print('device      :', device)
    print('seq_len     :', model.seq_len)
    print('batch_size  :', getattr(model, 'batch_size', '?'))
    print('d_steps     :', getattr(model, 'd_steps', '?'))
    print('charmap     :', model.charmap)
    print('inv_charmap :', model.inv_charmap)
    print('checkpoints ->', model.checkpoint_dir)
    print('their samples ->', model.sample_dir)
    print()
    print('=== Training. Their loop prints every 10 iterations. ===')
    sys.stdout.flush()

    model.train_model('')

    print()
    print('=== Training finished. Sampling %d sequences from the FINAL model. ==='
          % args.n)
    model.G.eval()
    seqs = []
    with torch.no_grad():
        while len(seqs) < args.n:
            want = min(args.chunk, args.n - len(seqs))
            arr = model.sample_generator(want).data.cpu().numpy()
            for row in arr:
                seqs.append(decode_one_seq(row, model.inv_charmap))
    seqs = seqs[:args.n]

    got = sorted(set(len(s) for s in seqs))
    print('generated %d sequences; distinct lengths: %s' % (len(seqs), got))
    if got != [args.length]:
        print('WARNING: generated length does not match -length. Do not use these '
              'sequences for the comparison until this is understood.')

    write_outputs(seqs, outdir, args.n, args.tag,
                  os.path.abspath(args.seq).replace('\\', '/'))

    print()
    print('If the machine dies before this point, nothing is lost: their loop')
    print('saves the generator every 100 iterations into', model.checkpoint_dir)
    print('and promodgde_sample.py can sample 1,000 sequences from the last one')
    print('in seconds, with -weights pointing at G_weights_<iteration>.pth.')


if __name__ == '__main__':
    main()
