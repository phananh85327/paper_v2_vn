"""numbers_check.tex: the values of the control run (results, "A control run"; supplement, Full results), as \\setval lines.

The control run was made on 12 Dec 2026, after the main results: in the searched set a1 of each size,
PPCCPP is replaced by PCP, with the data, graphs, settings and seed 1 of the main runs. Its two training
logs and the output of the follow-up commands (h8_by_group.py, eval_emb.py --full-ranking) are in
evidence/check_pcp/. This script reads only files and never types a value by hand:

    python tools/make_check_vals.py --han ../han-improve --lmsps ../LMSPS --lang en   (paper_v2)
    python tools/make_check_vals.py --han ../han-improve --lmsps ../LMSPS --lang vi   (paper_v2_vn)

  evidence/check_pcp/*.txt                     the two logs and the follow-up output
  numbers.tex                                  a1's gaps by product group (bg-4-a1gap-no, bg-6-a1gap-no)
  <han>/output/AMAZON/v3/results.csv           a1, M5, M6 and the random draws at seed 1
  <han>/review/evidence/by_group.txt           the same runs by product group
  <han>/arch.py                                the ten random draws
  <lmsps>/hgb/logs/Fleet v3/final_ns4/search_ns4_seed1.json   the 36 candidates

The logs print Hit@10 with 4 decimals. Single-run Hit@10 keeps those 4 decimals here: the exact value of
the 4-path run (recovered from the integer hit counts that every printed group value allows) lies right on
a 3-decimal rounding boundary. Differences are given with 3 decimals, and the script stops if a range of
possible values does not round to one 3-decimal value.
"""
import argparse
import csv
import json
import math
import os
import re

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--han', required=True, help='the han-improve checkout')
ap.add_argument('--lmsps', required=True, help='the LMSPS checkout')
ap.add_argument('--out', default='numbers_check.tex')
ap.add_argument('--lang', choices=('en', 'vi'), required=True, help='number format: en 0.6625 and 1,234; vi 0,6625 and 1.234')
args = ap.parse_args()
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, 'evidence', 'check_pcp')
out = []


def vi(x, d):
    """The paper's number format: en with a decimal point and ',' for thousands, vi with a decimal comma and '.'."""
    s = f'{x:,.{d}f}'
    return s if args.lang == 'en' else s.replace(',', ' ').replace('.', ',').replace(' ', '.')


def put(key, value, note):
    out.append(f'\\setval{{{key}}}{{{value}}}  % {note}')


def r3(lo, hi, what):
    a, b = round(lo + 1e-12, 3), round(hi - 1e-12, 3)
    assert abs(a - b) < 1e-9, f'{what}: {lo:.6f}-{hi:.6f} rounds to {a} and {b}'
    return a


def feasible(n, shown):
    lo, hi = math.ceil((shown - 0.00005) * n - 1e-9), math.floor((shown + 0.00005) * n + 1e-9)
    return {k for k in range(max(lo, 0), min(hi, n) + 1) if abs(round(k / n, 4) - shown) < 1e-9}


def sums(sets):
    acc = {0}
    for s in sets:
        acc = {a + b for a in acc for b in s}
    return acc


def parse_log(path):
    t = open(path, encoding='utf-8', errors='replace').read()
    res = {'fp': re.search(r'fingerprint (\w+)', t).group(1)}
    res['hit'] = float(re.search(r'Hit@10: ([\d.]+)', t.split('Test ranking metrics:')[1]).group(1))
    res['val'] = float(re.search(r'Best epoch \d+, val bpr ([\d.]+)', t).group(1))
    att = t.split('Semantic attention over meta-paths:')[1].split('Test ranking')[0]
    res['beta'] = {p: float(b) for p, b in re.findall(r'^\s+(P\w*P): ([\d.]+)$', att, re.M)}
    deg = re.findall(r'^\s+deg[^(]*\(\s*(\d+) edges\)\s+NDCG@10 [\d.]+\s+Hit@10 ([\d.]+)', t, re.M)
    twin = re.findall(r'^\s+(?:no twin|twin) in train\s*\(\s*(\d+) edges\)\s+NDCG@10 [\d.]+\s+Hit@10 ([\d.]+)', t, re.M)
    n = sum(int(c) for c, _ in deg)
    assert n == sum(int(c) for c, _ in twin) == 81984, path
    k = feasible(n, res['hit']) & sums([feasible(int(c), float(h)) for c, h in deg]) \
        & sums([feasible(int(c), float(h)) for c, h in twin])
    assert k, path
    res['lo'], res['hi'] = min(k) / n, max(k) / n
    return res


f4 = parse_log(os.path.join(RUNS, 'han_f4_a1_pcp_s1.txt'))
f6 = parse_log(os.path.join(RUNS, 'han_f6_a1_pcp_s1.txt'))
assert f4['fp'] == f6['fp'] == 'c5f7bccbf61c1b0f'   # the data and split of every run in the report

rows = {r['file']: r for r in csv.DictReader(open(os.path.join(args.han, 'output', 'AMAZON', 'v3', 'results.csv'), encoding='utf-8'))}
hit = lambda f: float(rows[f]['hit10'])
a1_4, a1_6 = hit('han_amazon_lp_v3_f4_a1_s1.pt'), hit('han_amazon_lp_v3_f6_a1_s1.pt')
m5, m6 = hit('han_amazon_lp_manual_5_s1.pt'), hit('han_amazon_lp_manual_6_s1.pt')
r4 = [hit(f'han_amazon_lp_rand4_d{i}_s1.pt') for i in range(1, 6)]
r6 = [hit(f'han_amazon_lp_rand6_d{i}_s1.pt') for i in range(1, 6)]

put('chk-f4-hit', vi(f4['hit'], 4), f"Hit@10, a1 with PCP in place of PPCCPP, 4 paths, seed 1 (exact {f4['lo']:.5f}-{f4['hi']:.5f})")
put('chk-f6-hit', vi(f6['hit'], 4), f"the same swap with 6 paths (exact {f6['lo']:.5f}-{f6['hi']:.5f})")
put('chk-a1-4-hit', vi(a1_4, 4), 'a1, 4 paths, seed 1 (results.csv)')
put('chk-a1-6-hit', vi(a1_6, 4), 'a1, 6 paths, seed 1')
put('chk-m5-hit', vi(m5, 4), 'M5, seed 1')
put('chk-m6-hit', vi(m6, 4), 'M6, seed 1')
put('chk-r4-min', vi(min(r4), 4), 'the five random 4-path draws at seed 1: lowest')
put('chk-r4-max', vi(max(r4), 4), 'highest')
put('chk-r6-min', vi(min(r6), 4), 'the five random 6-path draws at seed 1: lowest')
put('chk-r6-max', vi(max(r6), 4), 'highest')
put('chk-f4-gain', vi(r3(f4['lo'] - a1_4, f4['hi'] - a1_4, 'f4 gain'), 3), 'gain over a1, 4 paths')
put('chk-f6-gain', vi(r3(f6['lo'] - a1_6, f6['hi'] - a1_6, 'f6 gain'), 3), 'gain over a1, 6 paths')
put('chk-f4-below-m5', vi(r3(m5 - f4['hi'], m5 - f4['lo'], 'f4 vs M5'), 3), 'M5 minus the swapped set')
put('chk-f6-below-m6', vi(r3(m6 - f6['hi'], m6 - f6['lo'], 'f6 vs M6'), 3), 'M6 minus the swapped set')
put('chk-f4-val', vi(f4['val'], 4), 'best validation BPR, swapped 4-path run')
put('chk-f6-val', vi(f6['val'], 4), 'best validation BPR, swapped 6-path run')
put('chk-f4-pcp-w', vi(f4['beta']['PCP'] * 4, 1), 'PCP weight as a multiple of an equal share (beta x 4)')
put('chk-f6-pcp-w', vi(f6['beta']['PCP'] * 6, 1), 'PCP weight as a multiple of an equal share (beta x 6)')
put('chk-f6-dropped', str(sum(b < 0.01 for b in f6['beta'].values())), 'near-empty paths HAN still drops at 6 paths (beta < 0.01)')


def groups(text):
    nore = dict(re.findall(r'^(\S+\.pt): Hit@10 [\d.]+\n  by product group:.*\n  P-C-C-P reaches the product: [\d.]+\s+does not: ([\d.]+)', text, re.M))
    top = dict(re.findall(r'^(\S+\.pt):.*?from the top 1% most-bought ([\d.]+)%', text, re.M | re.S))
    return {k: float(v) for k, v in nore.items()}, {k: float(v) for k, v in top.items()}


new_g, new_top = groups(open(os.path.join(RUNS, 'check_outputs.txt'), encoding='utf-8').read())
old_g, old_top = groups(open(os.path.join(args.han, 'review', 'evidence', 'by_group.txt'), encoding='utf-8').read())
gap4 = old_g['han_amazon_lp_manual_5_s1.pt'] - new_g['han_f4_a1_pcp_s1.pt']
gap6 = old_g['han_amazon_lp_manual_6_s1.pt'] - new_g['han_f6_a1_pcp_s1.pt']
put('chk-f4-gap-no', vi(r3(gap4 - 0.0001, gap4 + 0.0001, 'gap4'), 3), 'M5 minus the swapped set where P-C-C-P reaches nothing')
put('chk-f6-gap-no', vi(r3(gap6 - 0.0001, gap6 + 0.0001, 'gap6'), 3), 'M6 minus the swapped set where P-C-C-P reaches nothing')
nums = {m.group(1): m.group(2) for m in re.finditer(r'^\\setval\{([^}]*)\}\{(.*)\}[ \t]*(?:%.*)?$', open(os.path.join(HERE, 'numbers.tex'), encoding='utf-8').read(), re.M)}
for size in (4, 6):
    v = re.sub(r'\\ensuremath\{(.*)\}', r'\1', nums[f'bg-{size}-a1gap-no']).lstrip('-−')
    put(f'chk-a1-{size}-gap-no', v, f'the same gap for a1 itself: numbers.tex bg-{size}-a1gap-no without its sign')
put('chk-f4-top1', vi(new_top['han_f4_a1_pcp_s1.pt'], 1), '% of the full-ranking top 10 from the 1% most-reviewed products, swapped 4-path run')
put('chk-a1-4-top1', vi(old_top['han_amazon_lp_v3_f4_a1_s1.pt'], 1), 'the same for a1 (by_group.txt)')
put('chk-m5-top1', vi(old_top['han_amazon_lp_manual_5_s1.pt'], 1), 'the same for M5')
full = dict(re.findall(r'^=== \S*?(han_f[46]_a1_pcp_s1)\.pt ===\nFull-ranking metrics.*\n\s+Hit@10 ([\d.]+)', open(os.path.join(RUNS, 'check_outputs.txt'), encoding='utf-8').read(), re.M))
put('chk-f4-fhit', vi(float(full['han_f4_a1_pcp_s1']), 4), 'full-ranking Hit@10, swapped 4-path run (eval_emb.py)')
put('chk-f6-fhit', vi(float(full['han_f6_a1_pcp_s1']), 4), 'full-ranking Hit@10, swapped 6-path run')

cands = sorted(json.load(open(os.path.join(args.lmsps, 'hgb', 'logs', 'Fleet v3', 'final_ns4', 'search_ns4_seed1.json'), encoding='utf-8'))['candidates'])
EMPTY = {'PCCP', 'PCCPP', 'PCCPPP', 'PCCPCP', 'PCCPUP', 'PPCCPP'}   # no endpoint for 76-81% of products (HAN review/evidence/h8_results.py)
dense = [p for p in cands if 'C' in p and p not in EMPTY]
p4 = 1 - math.comb(len(cands) - len(dense), 4) / math.comb(len(cands), 4)
p6 = 1 - math.comb(len(cands) - len(dense), 6) / math.comb(len(cands), 6)
draws = re.findall(r'"amazon_lp_rand[46]_d\d": \[\s*\[([^\]]*)\]', open(os.path.join(args.han, 'arch.py'), encoding='utf-8').read())
assert len(cands) == 36 and len(draws) == 10
put('chk-dense-n', str(len(dense)), 'category candidates that reach (almost) every product: ' + ' '.join(dense))
names = [f'\\code{{{q}}}' for q in dense]
put('chk-dense-list', ', '.join(names[:-1]) + (' and ' if args.lang == 'en' else ' và ') + names[-1], 'the same paths, for the supplement')
put('chk-dense-p4', vi(100 * p4, 0), f'% of all 4-path draws from the 36 with at least one ({p4:.4f})')
put('chk-dense-p6', vi(100 * p6, 0), f'% of all 6-path draws with at least one ({p6:.4f})')
put('chk-rand-with', str(sum(any(q.strip(" '") in dense for q in d.split(',')) for d in draws)), 'of the 10 random draws in arch.py that contain one')

head = [f'% numbers_check.tex -- written by tools/make_check_vals.py --lang {args.lang}; do not edit by hand, run the script again.',
        '% The control run (12 Dec 2026, after the main results): a1 with PCP in place of PPCCPP, seed 1.',
        '% Sources: evidence/check_pcp/, numbers.tex, the HAN repo (results.csv, by_group.txt, arch.py), one LMSPS search record.']
open(os.path.join(HERE, args.out), 'w', encoding='utf-8').write('\n'.join(head + out) + '\n')
print('\n'.join(out))
