# convert_to_gpro.py
# Splits the DREAM train_sequences.txt (2-col TSV: sequence <tab> expression)
# into GPro's seq.txt / exp.txt, keeping only sequences of a target length.
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("input", help="Input TSV file")
parser.add_argument("out_seq", help="Output sequence file")
parser.add_argument("out_exp", help="Output expression file")
parser.add_argument("--length", type=int, default=110, help="Keep only sequences of exactly this length")
parser.add_argument("--max-rows", type=int, default=5000, help="Keep at most this many sequences")
args = parser.parse_args()

valid = set("ACGT")
kept = 0
skipped_len = 0
skipped_bad = 0

with open(args.input) as fin, open(args.out_seq, "w") as fs, open(args.out_exp, "w") as fe:
    for line in fin:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        seq, exp = parts[0].strip().upper(), parts[1].strip()

        # keep only exact target length
        if len(seq) != args.length:
            skipped_len += 1
            continue
        # validate pure ACGT
        if any(b not in valid for b in seq):
            skipped_bad += 1
            continue
        # validate expression is a number
        try:
            float(exp)
        except ValueError:
            skipped_bad += 1
            continue

        fs.write(seq + "\n")
        fe.write(exp + "\n")
        kept += 1
        if kept >= args.max_rows:
            break

print(f"Kept {kept} sequences of length {args.length}.")
print(f"Skipped {skipped_len} (wrong length), {skipped_bad} (bad sequence/expression).")