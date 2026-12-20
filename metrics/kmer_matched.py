import os, random
from gpro.utils.utils_evaluator import read_fa
from gpro.evaluator.kmer import get_kmer_stat
from scipy.stats import pearsonr
K = 6
S = 'checkpoints/wgan/samples/sample_ep12_s0_num_1000.txt'
RUNS = [('E. coli 50bp','quickstart','quickstart/extdata/seq.txt'),
        ('Yeast 80bp','yeast_run','data/yeast_110_evolution_aviv/Random_testdata_complex_media_seq.txt'),
        ('DREAM 110bp','DreamRun','DreamRun/seq.txt'),
        ('E. coli 165bp','ecoli165_run','data/ecoli_165_cross_species_wanglab/seq.txt')]
def r(a, b):
    c, g = get_kmer_stat(a, b, K)
    return pearsonr(list(c.values()), list(g.values()))[0]
print('%-15s %8s %8s %8s %7s' % ('run','ceiling','matched','fullset','%ceil'))
for lab, fold, nat in RUNS:
    sp = os.path.join(fold, S)
    if not (os.path.exists(nat) and os.path.exists(sp)):
        print('%-15s SKIPPED' % lab)
        continue
    N = [l.strip() for l in open(nat) if l.strip()]
    G = read_fa(sp)
    n = min(len(G), len(N)//2)
    random.seed(0)
    sh = N[:]
    random.shuffle(sh)
    ce = r(sh[:n], sh[n:2*n])
    ma = r(G[:n], sh[:n])
    fu = r(G, N)
    print('%-15s %8.4f %8.4f %8.4f %6.1f%%' % (lab, ce, ma, fu, 100*ma/ce))