# Reproducibility archive — GPro promoter-design thesis (A.M. 2341)

This repository archives the scripts that produced every number reported in the
undergraduate thesis *«Αξιολόγηση της επαναληψιμότητας του GPro για τον σχεδιασμό
συνθετικών υποκινητών»* (University of Ioannina, Department of Biological Applications
and Technology, supervisor K. Papaloukas).

**This is an archive, not a package.** The files are the scripts exactly as they were
run, so that a reader can see what was executed rather than infer it from prose. They
are not set up for one-command reproduction: paths are machine-specific, the datasets
are not redistributed here, and no attempt has been made to make them portable. That
limitation is deliberate and is stated rather than hidden.

The thesis argues that published work in this field rarely reports enough for a result
to be reproduced — no attainable ceiling for the metric, no run-to-run variability, no
training seed. This archive exists so the thesis does not have the same gap.

## What is here

Each script corresponds to an appendix of the thesis. Appendices 1–4 of the thesis are
tables, not code, and are not represented here.

| Thesis appendix | File | What it does |
|---|---|---|
| 5 | `pipelines/design_ecoli50.py` | The base design pipeline, *E. coli* 50 bp. Generator (WGAN) → predictor (CNN-K15) → two optimizers → evaluation. Contains the 64 MB thread-stack workaround for the Windows stack-overflow crash in the gradient optimizer. |
| — | `pipelines/design_ecoli50_resume.py` | The same with training calls commented out, to resume an already-trained run at the optimization stage. |
| 6 | `pipelines/design_yeast80.py` | Yeast 80 bp. Differs from `design_ecoli50.py` in four lines, including `seq_len` passed to the gradient optimizer, without which it builds a generator of the wrong dimensions on any dataset whose length is not 50. |
| — | `pipelines/design_yeast80_resume.py` | Resume variant of the above. |
| 7 | `pipelines/design_dream110.py` | DREAM 2022 110 bp, the first external dataset. |
| 8 | `pipelines/design_ecoli165.py` | *E. coli* 165 bp, 13,972 sequences. `exp_mode` must stay `direct`: the expression values are log-scaled and mean-centred, so they include negatives. |
| 9 | `data_prep/convert_to_gpro.py` | Converts a two-column (sequence, expression) file into the two files GPro expects, filters to uniform length, validates the alphabet, and subsamples. Written for this work; GPro ships no equivalent. |
| 10 | `generator_swap/design_ecoli50_diffusion.py` | Replaces the WGAN generator with the multinomial diffusion generator on identical data — the test of the tool's modularity claim. Pins the checkpoint interval so it cannot exceed the epoch count; with the default of 20, a 12-epoch run writes no checkpoint and generation silently loads an older model. |
| 12 | `generator_swap/wgan_repeat.py` | Runs the generator stage alone, repeatedly. This is what made six independent runs affordable instead of three. |
| 11 | `deepseed/demo5_deepseed_fixed.py` | Replacement for the DeepSEED script shipped with the tool, whose analysis stage reads a filename containing the original authors' 2023 timestamp and therefore cannot complete on any other machine. Adds a trajectory stage that measures the metric at every save point. |
| 13 | `metrics/kmer_ceiling.py` | The positive control: splits the natural sequences in two disjoint halves and correlates one against the other, giving what a perfect generator would score on the same data. Deterministic. |
| 14 | `metrics/kmer_matched.py` | Diagnostic for the above. Found that the ceiling and the generator value were being measured under different protocols; adds the missing matched column. Effect on the reported percentages: at most 1.3 percentage points. |
| 15 | `automation/run_yeast_x3.bat` | Chains three full yeast runs. Computes no reported quantity — it only calls existing scripts, redirects output and renames folders. |
| 16 | `automation/C_deepseed_x3.bat` | Chains three DeepSEED runs of roughly four hours each. |
| 17 | `promodgde/promodgde_train.py` | Trains the second tool's generator from scratch on the same sequence file used for GPro, then samples 1,000 sequences. Documents and works around five defects in its published distribution, four of which prevent startup. |
| 18 | `promodgde/promodgde_sample.py` | Samples from an existing checkpoint without training. **Not executed during the work**, and therefore supports no reported measurement. |
| 19 | `promodgde/dnnlib.py` | A fifteen-line stand-in for a library the second tool's generator imports but neither ships nor declares. One name is used from it, in five places. |

## Environment

These are the values the check commands returned on the machine that produced the
measurements, not what was requested at install time.

| Component | Value |
|---|---|
| OS | Windows |
| CPU | AMD Ryzen 7 2700X, overclocked to 4.15 GHz |
| GPU | NVIDIA GeForce GTX 1660, 6,144 MiB |
| GPU driver | 610.62 (supports up to CUDA 13.3) |
| System CUDA Toolkit | 13.0, V13.0.88 |
| Python environment | conda `mygpro`, Python 3.9 |
| PyTorch | 2.0.1+cu118, torchvision 0.15.2+cu118, torchaudio 2.0.2+cu118 |
| NumPy | 1.23.5 (pinned by GPro's own dependencies) |
| GPro | 0.1.0, installed from source — commit `93feed74dca494d99fad52594cb1d3d789a7dec0`, 8 March 2024 |
| Second tool | separate conda environment `promodgde`, Python 3.9, PyTorch 2.0.1 |

PyTorch was deliberately taken for CUDA 11.8 rather than the system's 13.0: PyTorch
carries its own CUDA runtime, and NVIDIA's drivers are backward compatible.

## Data

**The datasets are not included.** They come from published studies and are not ours to
redistribute. The scripts expect them at machine-specific paths.

| Dataset | Source |
|---|---|
| *E. coli* 50 bp (11,884 sequences) | bundled with GPro, `data/` in the upstream repository |
| Yeast 80 bp (3,330 sequences) | bundled with GPro (`yeast_110_evolution_aviv`) |
| *E. coli* 165 bp (13,972 sequences) | bundled with GPro (`ecoli_165_cross_species`) |
| DREAM 2022 110 bp | Synapse `syn28469146`, converted and subsampled with `data_prep/convert_to_gpro.py` |

## Attribution and licence

GPro is by Wang and colleagues, <https://github.com/WangLabTHU/GPro>, MIT licence,
Copyright (c) 2023-2033 WangLabTHU. The pipeline scripts here are configurations and
fixes applied to that tool; none of them modifies a file inside the `gpro` package
itself, and every intervention is recorded in Appendix 3 of the thesis.

The second tool evaluated (PromoDGDE) belongs to its own authors; `promodgde/` contains
only the calling and workaround code written for this comparison, not their source.

Scripts written for this work are released under the MIT licence.
