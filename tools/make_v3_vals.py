#!/usr/bin/env python3
r"""make_v3_vals.py -- the numbers of paper_v2_vn after the change of 20 December 2026: the six manual sets
M2, M3, M5, M6, M7 and M8 against the six LMSPS sets (a1, a2 and c with 4 and with 6 paths). No random sets,
no popularity model, no M1 (2 paths) and no M4 (3 paths, no path through users). Every one of the 12 sets
has three seeds in HAN and in metapath2vec (seeds 2 and 3 of the eight sets outside the old main comparison
were run on 20 December 2026), so the comparison uses the mean over the three seeds.

    python tools/make_v3_vals.py --lmsps ../LMSPS --han ../han-improve [--out .] [--lang vi] [--selftest]

It only reads the two checkouts, the same kind of run records as numbers.tex (make_numbers.py), and imports
the helpers of <lmsps>/paper/make_numbers.py without changing that file. It writes
    <out>/numbers_v3.tex       \setval{v3-...}{value}: every value that the 12-set design adds or changes
    <out>/figures/v3/*.dat     the data of the set figure (F3) and the weight figure (F4) over the 12 sets
--selftest first recomputes values of numbers.tex over all 24 sets with the old definitions (seed 1, the
original 32 HAN runs) and stops if one differs, so the code the new values come from is checked first.

Conventions: "mean" and "sd" are over the three seeds; places are 1 for the highest Hit@10. The sets are
compared by their scores: since 21 December 2026 no value here is an average of places (the mean rank of
each group is gone). Means are compared as printed (3 decimals for sampled metrics, 4 for full
ranking) where a count of pairs depends on it. "wins-man" counts the (manual, LMSPS)
pairs in which the manual set is higher, a tie counting one half (the Mann-Whitney U count); "sig" counts
the pairs whose two-sided Welch test over the 3 + 3 seeds gives p < 0.05. The path weights, the
product-group check and the warm-up check stay at seed 1, the only seed their records exist for (the
weights also get a count over all three seeds).
"""
import argparse
import csv
import glob
import importlib.util
import os
import re
import statistics as st
import sys
import tempfile

SRCH = ['amazon_lp_v3_f4_a1', 'amazon_lp_v3_f4_a2', 'amazon_lp_v3_f4_c',
        'amazon_lp_v3_f6_a1', 'amazon_lp_v3_f6_a2', 'amazon_lp_v3_f6_c']
MAN = ['amazon_lp_manual_2', 'amazon_lp_manual_3', 'amazon_lp_manual_5',
       'amazon_lp_manual_6', 'amazon_lp_manual_7', 'amazon_lp_manual_8']
KEEP = SRCH + MAN
THREE = ['amazon_lp_v3_f4_a1', 'amazon_lp_manual_5', 'amazon_lp_v3_f6_a1', 'amazon_lp_manual_6']  # old main runs
METRICS = [('hit', 'hit10', 3), ('ndcg', 'ndcg10', 3), ('fhit', 'hit10_full', 4), ('frec', 'recall20_full', 4)]
NAMES = set()            # keys whose value is a name (no number format)

VALUES, SEEN = [], set()


def put(key, value, note='', name=False):
    if not re.fullmatch(r'v3-[a-z0-9-]+', key):
        raise ValueError(f'bad key {key!r}')
    if key in SEEN:
        raise ValueError(f'duplicate key {key!r}')
    SEEN.add(key)
    if name:
        NAMES.add(key)
    VALUES.append((key, str(value), note))


def section(title):
    VALUES.append((None, title, ''))


def load_make_numbers(lmsps):
    path = os.path.join(lmsps, 'paper', 'make_numbers.py')
    spec = importlib.util.spec_from_file_location('make_numbers', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Data:
    """The run records, read as make_numbers.model_numbers reads them."""

    def __init__(self, M, lmsps, han):
        self.M = M
        self.han = han
        v3 = os.path.join(han, 'output', 'AMAZON', 'v3')
        self.logdir = os.path.join(v3, 'logs')
        with open(os.path.join(v3, 'results.csv'), encoding='utf-8') as fh:
            self.rows = list(csv.DictReader(fh))
        arch = M.load_module('han_arch', os.path.join(han, 'arch.py'))
        self.sets = {k: v[0] for k, v in arch.archs.items() if M.short(k)}
        assert len(self.sets) == 24 and all(a in self.sets for a in KEEP)
        self.logs = {}
        for p in sorted(glob.glob(os.path.join(self.logdir, '*_s*.txt'))):
            r = M.parse_log(p)
            if r['exit'] != 0 and not r['file'].startswith(('smoke', 'check', 'dry')):
                raise SystemExit(f'{p}: exit code {r["exit"]}')
            self.logs[r['file']] = r
        self.by = {}
        for x in self.rows:
            assert x['data'] == M.FINGERPRINT
            self.by.setdefault((x['model'], x['arch']), []).append(x)
        for m in ('HAN', 'metapath2vec'):
            for a in KEEP:
                assert sorted(x['seed'] for x in self.by[(m, a)]) == ['1', '2', '3'], (m, a)
        self.w5 = {}
        for a in self.sets:
            r = M.parse_log(os.path.join(self.logdir, 'beta-warmup-5', f'han_{a}_s1.txt'))
            assert r['warmup'] == 5 and r['exit'] == 0, a
            self.w5[a] = r
        with tempfile.TemporaryDirectory() as tmp:      # the search's mean alpha rank of every path
            os.makedirs(os.path.join(tmp, 'figures'))
            self.rank = M.search_numbers(lmsps, tmp)
        with open(os.path.join(han, 'review', 'evidence', 'by_group.txt'), encoding='utf-8') as fh:
            txt = fh.read().replace('\r', '')
        self.bg = {}
        for b in re.findall(r'^(\S+)_s1\.pt: Hit@10 ([\d.]+)\n  by product group: Book ([\d.]+)  DVD ([\d.]+)  '
                            r'Music ([\d.]+)  Video ([\d.]+)\n  P-C-C-P reaches the product: ([\d.]+)   does not: '
                            r'([\d.]+)\n  full-ranking top 10 of (\d+) test users: mean training degree ([\d.]+) '
                            r'\(all products ([\d.]+)\), from the top 1% most-bought ([\d.]+)%, distinct products '
                            r'(\d+)$', txt, re.M):
            self.bg[b[0]] = dict(hit=float(b[1]), book=float(b[2]), dvd=float(b[3]), music=float(b[4]),
                                 video=float(b[5]), reach=float(b[6]), no=float(b[7]), deg=float(b[9]),
                                 top1=float(b[11]), distinct=int(b[12]))
        assert all(f'{p}_{a}' in self.bg for p in ('han', 'm2v') for a in KEEP)

    def seed1(self, m, a):
        return next(x for x in self.by[(m, a)] if x['seed'] == '1')

    def v(self, m, a, col):                 # seed 1
        return float(self.seed1(m, a)[col])

    def seeds(self, m, a, col):             # seeds 1, 2, 3 in order
        return [float(x[col]) for x in sorted(self.by[(m, a)], key=lambda x: int(x['seed']))]

    def mean(self, m, a, col):
        return st.mean(self.seeds(m, a, col))

    def sd(self, m, a, col):
        return st.stdev(self.seeds(m, a, col))

    def family(self, a):
        return self.M.family(a)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def rank_text(r):
    return f'{r:.0f}' if r == int(r) else f'{r:.1f}'


def wins(man_vals, srch_vals):
    w = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in man_vals for b in srch_vals)
    return w, len(man_vals) * len(srch_vals)


def places(order, chosen, M):
    pos = [i + 1 for i, a in enumerate(order) if a in chosen]
    return ', '.join(M.ordinal(k) for k in pos[:-1]) + ' and ' + M.ordinal(pos[-1]) if len(pos) > 1 \
        else M.ordinal(pos[0])


def kind(p, M):
    return 'empty' if p in M.EMPTY else 'users' if 'U' in p else 'cat' if 'C' in p else 'pp'


def dense(ps, M):
    return any('C' in p and p not in M.EMPTY for p in ps)


def weights(D, chosen, seed=1):
    """HAN's path weights over the chosen sets at one seed, as multiples of an equal share."""
    beta = {a: D.logs[f'han_{a}_s{seed}']['beta'] for a in chosen}
    assert all(set(beta[a]) == set(D.sets[a]) for a in chosen)
    use = {}
    for a, b in beta.items():
        for p, x in b.items():
            use.setdefault(p, []).append(x * len(b))
    return beta, use


def kind_values(D, chosen):
    M = D.M
    beta, use = weights(D, chosen)
    out = {}
    for kd in ('users', 'empty', 'cat', 'pp'):
        ps = [p for p in use if kind(p, M) == kd]
        out[f'kind-{kd}-paths'] = M.n(len(ps))
        out[f'kind-{kd}-rank'] = M.f(st.mean((D.rank[(p, 4)] + D.rank[(p, 6)]) / 2 for p in ps), 1)
        out[f'kind-{kd}-uses'] = M.n(sum(len(use[p]) for p in ps))
        out[f'kind-{kd}-dropped'] = M.n(sum(1 for a in beta for p, x in beta[a].items() if kind(p, M) == kd and x < M.DROP))
        out[f'kind-{kd}-weight'] = M.f(st.median(x for p in ps for x in use[p]), 2)
    out['han-dropped'] = M.n(sum(1 for a in beta for x in beta[a].values() if x < M.DROP))
    for p in ('PUPUP', 'PUPPUP', 'PUP', 'PCP', 'PPCCPP'):
        out[f'weight-{p.lower()}'] = M.f(st.mean(use[p]), 2)
        out[f'uses-{p.lower()}'] = M.n(len(use[p]))
    return out, use


def search_score(D, a):
    ps = D.sets[a]
    ns = 4 if len(ps) <= 4 else 6 if len(ps) == 6 else None
    return st.mean(D.rank[(p, ns)] if ns else (D.rank[(p, 4)] + D.rank[(p, 6)]) / 2 for p in ps)


def pref(D, chosen, value):
    M = D.M
    r0, p = M.perm_spearman([search_score(D, a) for a in chosen], [value(a) for a in chosen])
    ps = f'{p:.3f}' if p < 0.1 else M.f(p, 2)
    return M.sg(r0, 2), ps, M.ptext(ps), M.n(len(chosen))


def wu5_values(D, chosen):
    M = D.M
    d = [D.w5[a]['hit10'] - D.v('HAN', a, 'hit10') for a in chosen]       # the same seed on both sides
    return {'wu5-diff-mean': M.sg(st.mean(d), 3), 'wu5-diff-min': M.sg(min(d), 3), 'wu5-diff-max': M.sg(max(d), 3),
            'wu5-dropped': M.n(sum(1 for a in chosen for x in D.w5[a]['beta'].values() if x < M.DROP)),
            'wu5-rho': M.f(M.spearman([D.w5[a]['hit10'] for a in chosen], [D.v('HAN', a, 'hit10') for a in chosen]), 2)}


def bg_gaps(D, srch, comp, ns):
    M = D.M
    out = {}
    for col in ('no', 'reach', 'book', 'music', 'dvd', 'video'):
        gap = st.mean(D.bg['han_' + a][col] for a in srch) - st.mean(D.bg['han_' + a][col] for a in comp)
        out[f'bg-{ns}-gap-{col}'] = M.sg(gap, 3)
        out[f'bg-{ns}-gapabs-{col}'] = M.f(abs(gap), 3)
    return out


def bg_other(D, chosen):
    M = D.M
    out = {'bg-han-deg-med': M.f(st.median(D.bg['han_' + a]['deg'] for a in chosen), 0),
           'bg-han-deg-min': M.f(min(D.bg['han_' + a]['deg'] for a in chosen), 0),
           'bg-han-deg-max': M.f(max(D.bg['han_' + a]['deg'] for a in chosen), 0),
           'bg-mtv-deg-med': M.f(st.median(D.bg['m2v_' + a]['deg'] for a in chosen), 0),
           'bg-han-top1-med': M.f(st.median(D.bg['han_' + a]['top1'] for a in chosen), 0),
           'bg-mtv-top1-max': M.f(max(D.bg['m2v_' + a]['top1'] for a in chosen), 1)}
    for col in ('book', 'music', 'dvd', 'video'):
        out[f'bg-han-mtv-{col}'] = M.sg(st.median(D.bg['han_' + a][col] - D.bg['m2v_' + a][col] for a in chosen), 3)
    return out


def run_logs(D, pre, chosen):
    """The logs of every run of a model on the chosen sets, all three seeds."""
    model = {'han': 'HAN', 'm2v': 'metapath2vec'}[pre]
    return [D.logs[f'{pre}_{a}_s{x["seed"]}'] for a in chosen for x in D.by[(model, a)]]


# ------------------------------------------------------------------------------------------------
# --selftest: the old definitions over the 24 sets must give numbers.tex back
# ------------------------------------------------------------------------------------------------
def selftest(D, numbers_tex, lang):
    M = D.M
    txt = open(numbers_tex, encoding='utf-8').read()
    old = dict(re.findall(r'^\\setval\{([a-z0-9-]+)\}\{(.*)\}(?:  %.*)?$', txt, re.M))
    a24 = list(D.sets)
    a23 = [a for a in a24 if a != 'amazon_lp_manual_4']
    got = {}
    kv, _ = kind_values(D, a24)
    got.update(kv)
    got.update(wu5_values(D, a24))
    for ns in (4, 6):
        sub = [a for a in a24 if len(D.sets[a]) == ns]
        z = [D.v('HAN', a, 'hit10') for a in sub]
        got[f'han-{ns}-span'] = M.f(max(z) - min(z), 3)
        srch = [a for a in sub if D.family(a) == 'searched']
        got.update(bg_gaps(D, srch, [a for a in sub if dense(D.sets[a], M)], ns))
    got['han-valtest-rho'] = M.ms(M.spearman([D.v('HAN', a, 'val_bpr') for a in a24],
                                             [D.v('HAN', a, 'hit10') for a in a24]), 2)
    got['han-wins-sampled'] = M.n(sum(D.v('HAN', a, 'hit10') > D.v('metapath2vec', a, 'hit10') for a in a24))
    got['mtv-wins-full'] = M.n(sum(D.v('metapath2vec', a, 'hit10_full') > D.v('HAN', a, 'hit10_full') for a in a23))
    got['han-mtv-rho'] = M.sg(M.spearman([D.v('HAN', a, 'hit10') for a in a23],
                                         [D.v('metapath2vec', a, 'hit10') for a in a23]), 2)
    got.update(bg_other(D, a23))
    r, p, pt, nn = pref(D, a24, lambda a: D.v('HAN', a, 'hit10'))
    got['pref-all-rho'], got['pref-all-p'] = r, p
    orig = [D.logs[f'han_{a}_s1'] for a in a24] + [D.logs[f'han_{a}_s{s}'] for a in THREE for s in (2, 3)]
    got['han-hours'] = M.f(sum(r['minutes'] for r in orig) / 60, 1)
    got['han-run-min'] = M.f(st.median(r['minutes'] for r in orig), 1)
    for k in ('han-f4a1-hit-mean', 'han-m6-hit-sd', 'mtv-m5-fhit-mean'):     # the old 3-seed values
        mod, s_, key = k.split('-')[0], k.split('-')[1], k.split('-')[2]
        arch = next(a for a in THREE if M.short(a) == s_)
        col = {'hit': 'hit10', 'fhit': 'hit10_full'}[key]
        model = {'han': 'HAN', 'mtv': 'metapath2vec'}[mod]
        z = D.seeds(model, arch, col)
        got[k] = M.f(st.mean(z) if k.endswith('mean') else st.stdev(z), 3 if key == 'hit' else 4)
    bad = []
    for k, val in got.items():
        mine = M.vi_value(k, val) if lang == 'vi' else val
        if old.get(k) != mine:
            bad.append(f'  {k}: numbers.tex {old.get(k)!r}, recomputed {mine!r}')
    if bad:
        raise SystemExit('selftest failed:\n' + '\n'.join(bad))
    print(f'selftest: {len(got)} values of numbers.tex recomputed with the old definitions, all equal')


# ------------------------------------------------------------------------------------------------
def compute(D, figdir):
    M = D.M
    S = lambda a: M.short(a)
    size = lambda a: len(D.sets[a])
    tags = (('han', 'HAN'), ('mtv', 'metapath2vec'))

    section('The 12 sets (HAN repository, arch.py): 6 LMSPS, 6 manual, 3 seeds each')
    used = {p for a in KEEP for p in D.sets[a]}
    put('v3-nsets', M.n(len(KEEP)))
    put('v3-nsets-man', M.n(len(MAN)))
    put('v3-nsets-srch', M.n(len(SRCH)))
    put('v3-seeds', M.n(3), 'seeds per set and model')
    put('v3-distinct-paths', M.n(len(used)), 'distinct paths over the 12 sets, all among the candidates')
    put('v3-size-min', M.n(min(size(a) for a in KEEP)))
    put('v3-size-max', M.n(max(size(a) for a in KEEP)))
    put('v3-hops-max', M.n(max(len(p) - 1 for p in used)), 'longest path in the 12 sets, hops')
    put('v3-man-list', ', '.join(S(a).upper() for a in MAN), name=True)
    put('v3-man-other-n', M.n(len([a for a in MAN if a not in ('amazon_lp_manual_5', 'amazon_lp_manual_6')])),
        'manual sets besides M5 and M6')
    later = [a for a in KEEP if a not in THREE]
    assert all(sorted(int(x['seed']) for x in D.by[(model, a)]) == [1, 2, 3]
               for a in KEEP for _, model in tags)
    put('v3-later-sets', M.n(len(later)), 'sets whose seeds 2 and 3 were run on 20 December 2026')
    commit, branch = M.git_head(D.han)
    put('v3-repo-han-commit', r'\detokenize{' + commit + '}', 'HAN checkout these runs were read from', name=True)
    put('v3-repo-han-branch', r'\detokenize{' + branch + '}', name=True)

    section('Every set: mean and SD over the three seeds')
    sds = {}
    for m, model in tags:
        for a in KEEP:
            for key, col, dg in METRICS + [('val', 'val_bpr', 4)]:
                put(f'v3-{m}-{S(a)}-{key}-mean', M.f(D.mean(model, a, col), dg))
                put(f'v3-{m}-{S(a)}-{key}-sd', M.f(D.sd(model, a, col), dg))
                sds.setdefault((m, key), []).append(D.sd(model, a, col))
            put(f'v3-{m}-{S(a)}-fndcg-mean', M.f(D.mean(model, a, 'ndcg10_full'), 4), 'full-ranking NDCG@10')
            put(f'v3-{m}-{S(a)}-fndcg-sd', M.f(D.sd(model, a, 'ndcg10_full'), 4))
            sds.setdefault((m, 'fndcg'), []).append(D.sd(model, a, 'ndcg10_full'))
        put(f'v3-{m}-fndcg-sd-max', M.f(max(sds[(m, 'fndcg')]), 4), 'largest seed SD over the 12 sets')
        put(f'v3-{m}-val-sd-max', M.f(max(sds[(m, 'val')]), 4), 'largest seed SD over the 12 sets')
        for key, col, dg in METRICS:
            put(f'v3-{m}-{key}-sd-max', M.f(max(sds[(m, key)]), dg), 'largest seed SD over the 12 sets')
            put(f'v3-{m}-{key}-sd-med', M.f(st.median(sds[(m, key)]), dg), 'median seed SD over the 12 sets')

    section('All 12 sets compared by the 3-seed mean: the mean of each group, top and bottom')
    # 21 December 2026: the paper compares the sets by their Hit@10 scores only. The mean rank of each
    # group (an average of places) is gone from the paper and from this file.
    for m, model in tags:
        for key, col, dg in METRICS:
            vals = {a: round(D.mean(model, a, col), dg) for a in KEEP}
            w, npairs = wins([vals[a] for a in MAN], [vals[a] for a in SRCH])
            put(f'v3-{m}-all-{key}-wins-man', rank_text(w), f'of {npairs} (manual, LMSPS) pairs, all sizes')
            top = sorted(KEEP, key=lambda a: -vals[a])
            put(f'v3-{m}-{key}-top', S(top[0]), 'highest of the 12', name=True)
            put(f'v3-{m}-{key}-min', M.f(min(D.mean(model, a, col) for a in KEEP), dg), 'lowest 3-seed mean of the 12')
            put(f'v3-{m}-{key}-max', M.f(max(D.mean(model, a, col) for a in KEEP), dg), 'highest 3-seed mean of the 12')
            put(f'v3-{m}-{key}-bottom', S(top[-1]), 'lowest of the 12', name=True)
            put(f'v3-{m}-{key}-top6-srch', M.n(sum(1 for a in top[:6] if a in SRCH)), 'LMSPS sets in the top half')
            six = [a for a in KEEP if size(a) == 6]
            nsix = sum(1 for a in top[:len(six)] if a in six)
            if m == 'han' and key in ('hit', 'fhit'):
                assert nsix == len(six), 'the text says the 6-path sets take the top places in HAN on both rankings'
            put(f'v3-{m}-{key}-top-six', M.n(nsix), f'sets of 6 paths among the top {len(six)} places')
            for g, sub in (('man', MAN), ('srch', SRCH)):
                put(f'v3-{m}-{key}-mean-{g}', M.f(st.mean(D.mean(model, a, col) for a in sub), dg),
                    'mean of the six sets of the group')
            mm = st.mean(D.mean(model, a, col) for a in MAN)
            sm = st.mean(D.mean(model, a, col) for a in SRCH)
            put(f'v3-{m}-{key}-all-rel', M.sg(100 * (sm - mm) / mm, 1),
                'mean of the six LMSPS sets against the mean of the six manual sets, %')
            put(f'v3-{m}-{key}-all-relabs', M.f(abs(100 * (sm - mm) / mm), 1))
    # Section 7.1 says these in Hit@10 terms: M2 and M3 (3 paths) are below every other manual set on HAN
    # sampled Hit@10, and they are the two lowest of the 12 on HAN full-ranking Hit@10.
    m2m3 = ('amazon_lp_manual_2', 'amazon_lp_manual_3')
    assert max(D.mean('HAN', a, 'hit10') for a in m2m3) < min(D.mean('HAN', a, 'hit10') for a in MAN
                                                             if a not in m2m3), 'Section 7.1: M2, M3 lowest manual'
    assert set(sorted(KEEP, key=lambda a: D.mean('HAN', a, 'hit10_full'))[:2]) == set(m2m3), \
        'Section 7.1: M2 and M3 are the two lowest of the 12 on HAN full-ranking Hit@10'
    t4 = sorted(KEEP, key=lambda a: -D.mean('HAN', a, 'hit10'))
    assert [S(a) for a in t4] == ['m6', 'f6a1', 'f6a2', 'f6c', 'm5', 'm8', 'm7', 'f4c', 'm3', 'f4a2', 'm2', 'f4a1'], \
        'tables/t4_main.tex lists the 12 sets in this order: HAN sampled Hit@10, unrounded 3-seed mean'

    section('GAT (supplement): its 3-seed mean against the best 3-seed mean of the 12 sets in either model')
    gat_rows = D.by[('GAT', '-')]
    assert sorted(x['seed'] for x in gat_rows) == ['1', '2', '3']
    won = 0
    for key, col, dg in METRICS:
        g = st.mean(float(x[col]) for x in gat_rows)
        best = max(D.mean(model, a, col) for _, model in tags for a in KEEP)
        won += g > best
    put('v3-gat-metrics-won', M.n(won), f'metrics (of {len(METRICS)}) on which GAT beats every set in both models')
    put('v3-nmetrics', M.n(len(METRICS)), 'sampled Hit@10 and NDCG@10, full Hit@10 and Recall@20')

    section('Within each size: k = 4 (M5, M7, M8 against a1, a2, c) and k = 6 (M6 against a1, a2, c)')
    for m, model in tags:
        for key, col, dg in METRICS:
            for ns in (4, 6):
                man = [a for a in MAN if size(a) == ns]
                srch = [a for a in SRCH if size(a) == ns]
                vals = {a: round(D.mean(model, a, col), dg) for a in man + srch}
                w, npairs = wins([vals[a] for a in man], [vals[a] for a in srch])
                put(f'v3-{m}-{ns}-{key}-wins-man', rank_text(w), f'of {npairs} (manual, LMSPS) pairs with {ns} paths')
                put(f'v3-{m}-{ns}-{key}-pairs', M.n(npairs))
                sig_m = sig_s = 0
                pmax = 0.0
                for x in man:
                    for y in srch:
                        diff, p = M.welch(D.seeds(model, x, col), D.seeds(model, y, col))
                        sig_m += diff > 0 and p < 0.05
                        sig_s += diff < 0 and p < 0.05
                        pmax = max(pmax, p)
                put(f'v3-{m}-{ns}-{key}-sig-man', M.n(sig_m), 'pairs where the manual set is higher, Welch p < 0.05')
                put(f'v3-{m}-{ns}-{key}-sig-srch', M.n(sig_s), 'pairs where the LMSPS set is higher, Welch p < 0.05')
                order = sorted(man + srch, key=lambda a: -D.mean(model, a, col))
                put(f'v3-{m}-{ns}-pos-{key}', places(order, srch, M), f'places of the LMSPS sets among the {len(order)}')
                mm = st.mean(D.mean(model, a, col) for a in man)
                sm = st.mean(D.mean(model, a, col) for a in srch)
                put(f'v3-{m}-{ns}-{key}-mean-man', M.f(mm, dg), 'mean of the manual sets of this size')
                put(f'v3-{m}-{ns}-{key}-mean-srch', M.f(sm, dg), 'mean of the three LMSPS sets')
                put(f'v3-{m}-{ns}-{key}-rel', M.sg(100 * (sm - mm) / mm, 1), 'LMSPS mean against manual mean, %')
                put(f'v3-{m}-{ns}-{key}-relabs', M.f(abs(100 * (sm - mm) / mm), 1))
                for g, sub in (('man', man), ('srch', srch)):
                    put(f'v3-{m}-{ns}-{key}-best-{g}', M.f(max(D.mean(model, a, col) for a in sub), dg))
                    put(f'v3-{m}-{ns}-{key}-worst-{g}', M.f(min(D.mean(model, a, col) for a in sub), dg))
            # both sizes together: the 12 same-size (manual, LMSPS) pairs
            tot = {'wins': 0.0, 'pairs': 0, 'sigm': 0, 'sigs': 0}
            for ns in (4, 6):
                man = [a for a in MAN if size(a) == ns]
                srch = [a for a in SRCH if size(a) == ns]
                vals = {a: round(D.mean(model, a, col), dg) for a in man + srch}
                w, npairs = wins([vals[a] for a in man], [vals[a] for a in srch])
                tot['wins'] += w
                tot['pairs'] += npairs
                tot['him'] = tot.get('him', 0) + sum(vals[x] > vals[y] for x in man for y in srch)
                tot['his'] = tot.get('his', 0) + sum(vals[x] < vals[y] for x in man for y in srch)
                for x in man:
                    for y in srch:
                        diff, p = M.welch(D.seeds(model, x, col), D.seeds(model, y, col))
                        tot['sigm'] += diff > 0 and p < 0.05
                        tot['sigs'] += diff < 0 and p < 0.05
            put(f'v3-{m}-same-{key}-wins-man', rank_text(tot['wins']), 'same-size pairs won by the manual set, both sizes')
            put(f'v3-{m}-same-{key}-pairs', M.n(tot['pairs']))
            put(f'v3-{m}-same-{key}-sig-man', M.n(tot['sigm']), 'of them with Welch p < 0.05')
            put(f'v3-{m}-same-{key}-sig-srch', M.n(tot['sigs']), 'pairs where the LMSPS set is higher with p < 0.05')
            put(f'v3-{m}-same-{key}-hi-man', M.n(tot['him']), 'pairs where the manual set is higher (printed precision)')
            put(f'v3-{m}-same-{key}-hi-srch', M.n(tot['his']), 'pairs where the LMSPS set is higher; the rest tie')
    # Section 7.1 in Hit@10 terms (HAN): with 4 paths the best LMSPS set is below the worst manual set on
    # sampled Hit@10 (printed precision), with 6 paths M6 is above all three LMSPS sets, and on full
    # ranking a1 is the lowest of the six 4-path sets.
    hit = lambda a, col: D.mean('HAN', a, col)
    four_m, four_s = [a for a in MAN if size(a) == 4], [a for a in SRCH if size(a) == 4]
    assert round(max(hit(a, 'hit10') for a in four_s), 3) < round(min(hit(a, 'hit10') for a in four_m), 3), \
        'Section 7.1: with 4 paths the best LMSPS set is below the worst manual set (HAN, sampled)'
    assert all(hit('amazon_lp_manual_6', 'hit10') > hit(a, 'hit10') for a in SRCH if size(a) == 6)
    assert min(four_m + four_s, key=lambda a: hit(a, 'hit10_full')) == 'amazon_lp_v3_f4_a1', \
        'Section 7.1: a1 is the lowest of the six 4-path sets on HAN full ranking'
    assert round(hit('amazon_lp_v3_f4_a1', 'hit10_full'), 4) < round(min(hit(a, 'hit10_full') for a in four_m), 4)

    section('Spread over each size and the validation picks (3-seed means)')
    for m, model in tags:
        for ns in (4, 6):
            sub = [a for a in KEEP if size(a) == ns]
            for key, col, dg in (('hit', 'hit10', 3), ('fhit', 'hit10_full', 4)):
                z = [D.mean(model, a, col) for a in sub]
                put(f'v3-{m}-{ns}-{key}-span', M.f(max(z) - min(z), dg), f'range over the {len(sub)} sets with {ns} paths')
            put(f'v3-{m}-{ns}-nsets', M.n(len(sub)))
        pick = min(KEEP, key=lambda a: D.mean(model, a, 'val_bpr'))
        put(f'v3-{m}-valpick', S(pick), 'lowest mean validation BPR among the 12 sets', name=True)
        put(f'v3-{m}-valpick-upper', S(pick).upper() if pick in MAN else S(pick), name=True)
        assert S(pick) == {'han': 'm6', 'mtv': 'm5'}[m], 'tables/t3_sets.tex marks M6 (HAN) and M5 (metapath2vec)'
        best = max(KEEP, key=lambda a: D.mean(model, a, 'hit10'))
        assert best == pick, f'{model}: the text says the validation pick {S(pick)} is also the top set ({S(best)})'
        put(f'v3-{m}-valpick-hit', M.f(D.mean(model, pick, 'hit10'), 3), 'its mean test Hit@10, the highest of the 12')
        vv = [D.mean(model, a, 'val_bpr') for a in KEEP]
        put(f'v3-{m}-valtest-rho', M.ms(M.spearman(vv, [D.mean(model, a, 'hit10') for a in KEEP]), 2),
            'mean validation BPR against mean test Hit@10, 12 sets (negative: lower loss, higher Hit@10)')
        put(f'v3-{m}-valfull-rho', M.ms(M.spearman(vv, [D.mean(model, a, 'hit10_full') for a in KEEP]), 2))

    section('HAN against metapath2vec over the 12 sets (3-seed means)')
    put('v3-han-wins-sampled', M.n(sum(D.mean('HAN', a, 'hit10') > D.mean('metapath2vec', a, 'hit10') for a in KEEP)),
        'of 12')
    put('v3-mtv-wins-full', M.n(sum(D.mean('metapath2vec', a, 'hit10_full') > D.mean('HAN', a, 'hit10_full')
                                    for a in KEEP)), 'of 12')
    put('v3-han-mtv-rho', M.sg(M.spearman([D.mean('HAN', a, 'hit10') for a in KEEP],
                                          [D.mean('metapath2vec', a, 'hit10') for a in KEEP]), 2), 'Spearman, 12 sets')

    section('Why the two rankings differ (Section 7.5, added 21 December 2026): Spearman over the 12 sets')
    sf = {m: M.spearman([D.mean(model, a, 'hit10') for a in KEEP], [D.mean(model, a, 'hit10_full') for a in KEEP])
          for m, model in tags}
    assert 0 < sf['mtv'] < sf['han'], 'the text: the two orders agree in HAN, much less in metapath2vec'
    for m, _ in tags:
        put(f'v3-{m}-sf-rho', M.ms(sf[m], 2), 'mean sampled against mean full-ranking Hit@10')
    empty = {a: sum(kind(p, M) == 'empty' for p in D.sets[a]) for a in KEEP}
    assert all(empty[a] == 0 for a in MAN) and all(empty[a] > 0 for a in SRCH), \
        'the text: no manual set holds a near-empty category path, every LMSPS set holds at least one'
    eh = {m: M.spearman([empty[a] for a in KEEP], [D.mean(model, a, 'hit10') for a in KEEP]) for m, model in tags}
    assert eh['mtv'] < -0.5 < eh['han'], 'the text: more near-empty paths, lower sampled Hit@10 in metapath2vec only'
    for m, _ in tags:
        put(f'v3-{m}-empty-hit-rho', M.ms(eh[m], 2), 'near-empty category paths in the set against mean sampled Hit@10')
    ef = M.spearman([empty[a] for a in KEEP], [D.mean('metapath2vec', a, 'hit10_full') for a in KEEP])
    assert abs(ef) < 0.3, 'the text: on full ranking the count hardly matters in metapath2vec'
    put('v3-mtv-empty-fhit-rho', M.ms(ef, 2), 'the same count against mean full-ranking Hit@10')
    dist = {a: D.bg['m2v_' + a]['distinct'] for a in KEEP}
    df = M.spearman([dist[a] for a in KEEP], [D.v('metapath2vec', a, 'hit10_full') for a in KEEP])
    assert df > 0.5
    put('v3-mtv-distinct-fhit-rho', M.ms(df, 2), 'different products in the full-ranking top 10 of the bg-users test '
        'users against full-ranking Hit@10, both seed 1 (by_group.txt)')
    m4, s4 = [a for a in MAN if size(a) == 4], [a for a in SRCH if size(a) == 4]
    m6, s6 = [a for a in MAN if size(a) == 6], [a for a in SRCH if size(a) == 6]
    assert len(m4) == len(s4) == len(s6) == 3 and len(m6) == 1
    assert min(dist[a] for a in s4) > max(dist[a] for a in m4), 'the text: at 4 paths every LMSPS list is more varied'
    assert dist[m6[0]] > max(dist[a] for a in s6), 'the text: at 6 paths the lists of M6 are more varied'

    section('By the user\'s number of training edges: Hit@10, 3-seed means (HAN logs); GAT against the HAN pick')
    def deg_mean(model, a, pre):
        rs = [D.logs[f'{pre}_{a}_s{x["seed"]}'] for x in D.by[(model, a)]]
        return {g: st.mean(r['deg'][lab][1] for r in rs) for g, lab in M.DEG}
    for m, model, pre in (('han', 'HAN', 'han'), ('mtv', 'metapath2vec', 'm2v')):
        groups = {a: deg_mean(model, a, pre) for a in KEEP}
        for a in KEEP:
            for g, _ in M.DEG[1:]:
                put(f'v3-{m}-{S(a)}-hit-{g}', M.f(groups[a][g], 3))
        for ns in (4, 6):
            man = [a for a in MAN if size(a) == ns]
            srch = [a for a in SRCH if size(a) == ns]
            for g, _ in M.DEG[1:]:
                gap = st.mean(groups[a][g] for a in srch) - st.mean(groups[a][g] for a in man)
                put(f'v3-{m}-{ns}-hit-{g}-gap', M.sg(gap, 3), 'LMSPS sets minus manual sets of this size')
                put(f'v3-{m}-{ns}-hit-{g}-man', M.f(st.mean(groups[a][g] for a in man), 3), 'manual sets of this size')
                put(f'v3-{m}-{ns}-hit-{g}-srch', M.f(st.mean(groups[a][g] for a in srch), 3), 'LMSPS sets of this size')
    hpick = min(KEEP, key=lambda a: D.mean('HAN', a, 'val_bpr'))
    gat = {g: st.mean(r['deg'][lab][1] for r in (D.logs[f'gat_union_s{s}'] for s in (1, 2, 3))) for g, lab in M.DEG}
    hd = deg_mean('HAN', hpick, 'han')
    for g, _ in M.DEG[1:]:
        put(f'v3-gat-lead-{g}', M.sg(gat[g] - hd[g], 3), f'GAT minus HAN {S(hpick)} (the validation pick)')
        put(f'v3-gat-hit-{g}', M.f(gat[g], 3), 'GAT, mean of seeds 1-3')

    section('Dense category paths within the kept sets of 4 and 6 paths (3-seed means)')
    for ns in (4, 6):
        sub = [a for a in KEEP if size(a) == ns]
        assert all(dense(D.sets[a], M) == (a in MAN) for a in sub), 'the text says the split is exact'
        yes = [D.mean('HAN', a, 'hit10') for a in sub if dense(D.sets[a], M)]
        no = [D.mean('HAN', a, 'hit10') for a in sub if not dense(D.sets[a], M)]
        for k, z in (('dense', yes), ('nodense', no)):
            put(f'v3-han-{ns}-{k}-min', M.f(min(z), 3))
            put(f'v3-han-{ns}-{k}-max', M.f(max(z), 3))
            put(f'v3-han-{ns}-{k}-n', M.n(len(z)))
    put('v3-man-dense-n', M.n(sum(dense(D.sets[a], M) for a in MAN)), 'manual sets with a dense category path')
    put('v3-srch-dense-n', M.n(sum(dense(D.sets[a], M) for a in SRCH)), 'LMSPS sets with a dense category path')

    section('What HAN does with the paths: weights at seed 1 over the 12 sets (LMSPS part 4b), and all seeds')
    kv, use = kind_values(D, KEEP)
    for k, val in kv.items():
        put('v3-' + k, val)
    for kd in ('users', 'empty', 'cat', 'pp'):            # the same counts over the three seeds
        uses = dropped = 0
        for s in (1, 2, 3):
            beta, _ = weights(D, KEEP, s)
            for a in KEEP:
                for p, x in beta[a].items():
                    if kind(p, M) == kd:
                        uses += 1
                        dropped += x < M.DROP
        put(f'v3-kind-{kd}-uses-all', M.n(uses), 'over the three seeds')
        put(f'v3-kind-{kd}-dropped-all', M.n(dropped), 'over the three seeds')
    for key, chosen in (('all', KEEP), ('srch', SRCH), ('man', MAN)):
        r, p, pt, nn = pref(D, chosen, lambda a: D.mean('HAN', a, 'hit10'))
        put(f'v3-pref-{key}-rho', r, f'search preference against HAN mean test Hit@10, n = {nn}')
        put(f'v3-pref-{key}-p', p, 'permutation p, 20,000 shuffles, Random(0)')
        put(f'v3-pref-{key}-pt', pt)
        put(f'v3-pref-{key}-n', nn)
    os.makedirs(figdir, exist_ok=True)
    f4_labels = {'PUPUP': 'south', 'PUPPUP': 'north', 'PUP': 'east', 'PPCCPP': 'east', 'PCCPCP': 'east',
                 'PCCP': 'south', 'PCCCP': 'north', 'PCP': 'east', 'PCPCP': 'east', 'PP': 'east', 'PPP': 'west'}
    posn = {p: ((D.rank[(p, 4)] + D.rank[(p, 6)]) / 2, st.mean(use[p])) for p in use}
    for kd in ('users', 'empty', 'cat', 'pp'):
        with open(os.path.join(figdir, f'f4_{kd}.dat'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(f'% paths of kind "{kd}" HAN used at seed 1 in the 12 kept sets: the search\'s mean alpha rank\n'
                     '% over both sizes (1 = most preferred of 36) and HAN\'s mean weight as a multiple of an equal share\n')
            fh.write('rank weight uses path\n')
            for p in sorted((p for p in use if kind(p, M) == kd), key=lambda p: posn[p][0]):
                fh.write(f'{posn[p][0]:.2f} {posn[p][1]:.3f} {len(use[p])} {p}\n')
    with open(os.path.join(figdir, 'f4_labels.dat'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('x y label anchor\n')
        for p, anchor in f4_labels.items():
            if p in posn:
                fh.write(f'{posn[p][0]:.2f} {posn[p][1]:.3f} {p} {anchor}\n')

    section('Where the LMSPS sets lose: Hit@10 by product group at seed 1, LMSPS minus manual sets of the same size')
    for ns in (4, 6):
        gaps = bg_gaps(D, [a for a in SRCH if size(a) == ns], [a for a in MAN if size(a) == ns], ns)
        for k, val in gaps.items():
            put('v3-' + k, val, 'mean of the LMSPS sets minus mean of the manual sets, seed 1')
    for k, val in bg_other(D, KEEP).items():
        put('v3-' + k, val, 'over the 12 sets, seed 1')

    section('Side check: HAN with a 5-epoch warm-up, seed 1, the 12 sets (against the seed-1 main runs)')
    for k, val in wu5_values(D, KEEP).items():
        put('v3-' + k, val)
    for ns in (4, 6):
        man = [a for a in MAN if size(a) == ns]
        srch = [a for a in SRCH if size(a) == ns]
        order = sorted(man + srch, key=lambda a: -D.w5[a]['hit10'])
        put(f'v3-wu5-{ns}-pos', places(order, srch, M), f'places of the LMSPS sets among the {len(order)}')
        w, npairs = wins([round(D.w5[a]['hit10'], 3) for a in man], [round(D.w5[a]['hit10'], 3) for a in srch])
        put(f'v3-wu5-{ns}-wins-man', rank_text(w), f'of {npairs} pairs')

    section('Training and cost of the reported runs (logs)')
    hanlogs, m2vlogs = run_logs(D, 'han', KEEP), run_logs(D, 'm2v', KEEP)
    gat_logs = [D.logs[f'gat_union_s{s}'] for s in (1, 2, 3)]
    assert len(hanlogs) == len(m2vlogs) == 3 * len(KEEP)
    for key, rs in (('han', hanlogs), ('mtv', m2vlogs), ('gat', gat_logs)):
        put(f'v3-{key}-runs', M.n(len(rs)), 'the 12 sets, three seeds each' if key != 'gat' else 'three seeds')
        put(f'v3-{key}-run-min', M.f(st.median(r['minutes'] for r in rs), 1), 'median minutes per run')
        put(f'v3-{key}-hours', M.f(sum(r['minutes'] for r in rs) / 60, 1), 'GPU hours')
    put('v3-models-hours', M.f(sum(r['minutes'] for r in hanlogs + m2vlogs) / 60, 0), 'HAN and metapath2vec')
    put('v3-models-hours-gat', M.f(sum(r['minutes'] for r in hanlogs + m2vlogs + gat_logs) / 60, 0),
        'HAN, metapath2vec and GAT')
    put('v3-runs-total', M.n(len(hanlogs) + len(m2vlogs)), 'reported model runs, HAN and metapath2vec')
    for key, rs, d in (('han', hanlogs, 0), ('mtv', m2vlogs, 1)):
        put(f'v3-{key}-stop-min', M.f(min(r['stop'] for r in rs), d))
        put(f'v3-{key}-stop-max', M.f(max(r['stop'] for r in rs), d))
    put('v3-han-params-min', M.f(min(r['params'] for r in hanlogs) / 1e6, 1), 'millions')
    put('v3-han-params-max', M.f(max(r['params'] for r in hanlogs) / 1e6, 1), 'millions')
    gains = [M.gain_last10(r) for r in hanlogs]
    put('v3-han-gain-med', M.f(st.median(gains), 4), 'validation BPR gained in the last 10 epochs')
    put('v3-han-gain-max', M.f(max(gains), 4))
    put('v3-searched-gain-max', M.f(max(M.gain_last10(r) for r in hanlogs if '_v3_' in r['file']), 4))

    section('F3 data: HAN test Hit@10 of the 12 sets, 3-seed mean and SD, one x slot per set')
    best4 = max(D.mean('HAN', a, 'hit10_full') for a in MAN if size(a) == 4)
    assert all(D.mean('HAN', a, 'hit10_full') > best4 for a in ('amazon_lp_v3_f4_c', 'amazon_lp_v3_f4_a2')), \
        'Section 7.1 and figures/f3_sets.tex say c and a2 (4 paths) beat every 4-path manual set on full ranking'
    order = [a for g in (3, 4, 6) for a in [x for x in MAN if size(x) == g] + [x for x in SRCH if size(x) == g]]
    assert [S(a) for a in order] == ['m2', 'm3', 'm5', 'm7', 'm8', 'f4a1', 'f4a2', 'f4c', 'm6', 'f6a1', 'f6a2', 'f6c'], \
        'figures/f3_sets.tex names the sets on its x axis in this order'
    xs, x = {}, 0.0
    for i, a in enumerate(order):
        x += 1.0 if i == 0 or size(a) == size(order[i - 1]) else 1.6     # a wider gap between the sizes
        xs[a] = x
    for fam in ('searched', 'manual'):
        with open(os.path.join(figdir, f'f3_{fam}.dat'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(f'% {fam} sets of the 12-set design: HAN test Hit@10, mean and SD over 3 seeds, sampled and\n'
                     '% full ranking; x = the set\'s slot on the axis of figures/f3_sets.tex (M2 M3 | M5 M7 M8 a1 a2 c |\n'
                     '% M6 a1 a2 c)\n')
            fh.write('x hit hitsd fhit fhitsd set\n')
            for a in (a for a in order if D.family(a) == fam):
                fh.write(f'{xs[a]:.1f} {D.mean("HAN", a, "hit10"):.4f} {D.sd("HAN", a, "hit10"):.4f} '
                         f'{D.mean("HAN", a, "hit10_full"):.4f} {D.sd("HAN", a, "hit10_full"):.4f} {S(a)}\n')


def write_tex(path, args, lang, M):
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('% numbers_v3.tex -- written by tools/make_v3_vals.py; do not edit by hand, run the script again.\n')
        fh.write(f'% python tools/make_v3_vals.py --lmsps {args.lmsps} --han {args.han} --lang {lang}\n')
        fh.write('% The 12-set design of 20 December 2026: M2, M3, M5, M6, M7, M8 against a1, a2, c (4 and 6 paths),\n')
        fh.write('% three seeds each. No random sets, popularity, M1 or M4. "mean" and "sd" are over the three seeds.\n')
        fh.write('% Uses \\setval from numbers.tex, so \\input{numbers} must come first. Notes stay in English.\n')
        for k, v, note in VALUES:
            if k is None:
                fh.write(f'\n% --- {v} ' + '-' * max(3, 96 - len(v)) + '\n')
                continue
            if lang == 'vi' and k not in NAMES:
                v = M.vi_value(k, v)
            fh.write(f'\\setval{{{k}}}{{{v}}}' + (f'  % {note}' if note else '') + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lmsps', required=True, help='LMSPS checkout (branch claude/fix-amazon-extraction)')
    ap.add_argument('--han', required=True, help='HAN-improve checkout (branch claude/han-review)')
    ap.add_argument('--out', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help='paper folder')
    ap.add_argument('--lang', choices=('en', 'vi'), default='vi')
    ap.add_argument('--selftest', action='store_true', help='check against numbers.tex over the 24 sets first')
    args = ap.parse_args()
    M = load_make_numbers(args.lmsps)
    D = Data(M, args.lmsps, args.han)
    if args.selftest:
        selftest(D, os.path.join(args.out, 'numbers.tex'), args.lang)
    compute(D, os.path.join(args.out, 'figures', 'v3'))
    out = os.path.join(args.out, 'numbers_v3.tex')
    write_tex(out, args, args.lang, M)
    print(f'{sum(1 for k, _, _ in VALUES if k)} values written to {out}')


if __name__ == '__main__':
    sys.exit(main())
