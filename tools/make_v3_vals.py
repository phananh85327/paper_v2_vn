#!/usr/bin/env python3
r"""make_v3_vals.py -- the numbers of paper_v2_vn after the change of 20 December 2026: the six manual
sets M2, M3, M5, M6, M7 and M8 against the six LMSPS sets (a1, a2 and c with 4 and with 6 paths).
No random sets, no popularity model, no M1 (2 paths) and no M4 (3 paths, no path through users).

    python tools/make_v3_vals.py --lmsps ../LMSPS --han ../han-improve [--out .] [--lang vi] [--selftest]

It only reads the two checkouts, the same run records as numbers.tex (make_numbers.py), and imports
the helpers of <lmsps>/paper/make_numbers.py without changing that file. It writes
    <out>/numbers_v3.tex       \setval{v3-...}{value}: every value that the 12 kept sets change
    <out>/figures/v3/*.dat     the data of the set figure (F3) and the weight figure (F4) over 12 sets
--selftest first recomputes values of numbers.tex over all 24 sets with the old definitions and
stops if one differs, so the code that the new values come from is checked against the old file.

Conventions (as in make_numbers.py): seed 1 for every set unless a key says "mean"; ranks and places
are 1 for the highest Hit@10 (or the lowest validation BPR); ranks are computed on the values as
printed (3 decimals for sampled metrics, 4 for full ranking), equal printed values share the
average rank. "wins-man" counts the (manual, LMSPS) pairs in which the manual set is higher, a tie
counting one half (the Mann-Whitney U count).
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
THREE = ['amazon_lp_v3_f4_a1', 'amazon_lp_manual_5', 'amazon_lp_v3_f6_a1', 'amazon_lp_manual_6']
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
                            r'\(all products ([\d.]+)\), from the top 1% most-bought ([\d.]+)%', txt, re.M):
            self.bg[b[0]] = dict(hit=float(b[1]), book=float(b[2]), dvd=float(b[3]), music=float(b[4]),
                                 video=float(b[5]), reach=float(b[6]), no=float(b[7]), deg=float(b[9]),
                                 top1=float(b[11]))

    def seed1(self, m, a):
        return next(x for x in self.by[(m, a)] if x['seed'] == '1')

    def v(self, m, a, col):
        return float(self.seed1(m, a)[col])

    def family(self, a):
        return self.M.family(a)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def avg_ranks(vals):
    """1 = highest; equal values share the average rank."""
    order = sorted(vals, key=lambda k: -vals[k])
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for q in range(i, j + 1):
            out[order[q]] = (i + j) / 2 + 1
        i = j + 1
    return out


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


def weights(D, chosen):
    """HAN's path weights at seed 1 over the chosen sets, as multiples of an equal share."""
    beta = {a: D.logs[f'han_{a}_s1']['beta'] for a in chosen}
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


def pref(D, chosen, col='hit10'):
    M = D.M
    r0, p = M.perm_spearman([search_score(D, a) for a in chosen], [D.v('HAN', a, col) for a in chosen])
    ps = f'{p:.3f}' if p < 0.1 else M.f(p, 2)
    return M.sg(r0, 2), ps, M.ptext(ps), M.n(len(chosen))


def wu5_values(D, chosen):
    M = D.M
    d = [D.w5[a]['hit10'] - D.v('HAN', a, 'hit10') for a in chosen]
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
    """The logs of every reported run of a model: seed 1 of each chosen set, seeds 2 and 3 of THREE."""
    out = []
    for a in chosen:
        for x in D.by[({'han': 'HAN', 'm2v': 'metapath2vec'}[pre], a)]:
            if x['seed'] == '1' or a in THREE:
                out.append(D.logs[f'{pre}_{a}_s{x["seed"]}'])
    return out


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
    r, p, pt, nn = pref(D, a24)
    got['pref-all-rho'], got['pref-all-p'] = r, p
    hanlogs = [r for k, r in D.logs.items() if k.startswith('han_')]
    got['han-hours'] = M.f(sum(r['minutes'] for r in hanlogs) / 60, 1)
    got['han-run-min'] = M.f(st.median(r['minutes'] for r in hanlogs), 1)
    bad = []
    for k, val in got.items():
        mine = M.vi_value(k, val) if lang == 'vi' else val
        if old.get(k) != mine:
            bad.append(f'  {k}: numbers.tex {old.get(k)!r}, recomputed {mine!r}')
    if bad:
        raise SystemExit('selftest failed:\n' + '\n'.join(bad))
    print(f'selftest: {len(got)} values of numbers.tex recomputed over the 24 sets, all equal')


# ------------------------------------------------------------------------------------------------
def compute(D, figdir):
    M = D.M
    S = lambda a: M.short(a)
    size = lambda a: len(D.sets[a])
    tags = (('han', 'HAN'), ('mtv', 'metapath2vec'))

    section('The 12 sets (HAN repository, arch.py): 6 LMSPS, 6 manual')
    used = {p for a in KEEP for p in D.sets[a]}
    put('v3-nsets', M.n(len(KEEP)))
    put('v3-nsets-man', M.n(len(MAN)))
    put('v3-nsets-srch', M.n(len(SRCH)))
    put('v3-distinct-paths', M.n(len(used)), 'distinct paths over the 12 sets, all among the candidates')
    put('v3-size-min', M.n(min(size(a) for a in KEEP)))
    put('v3-size-max', M.n(max(size(a) for a in KEEP)))
    put('v3-hops-max', M.n(max(len(p) - 1 for p in used)), 'longest path in the 12 sets, hops')
    put('v3-man-list', ', '.join(S(a).upper() for a in MAN), name=True)
    put('v3-man-other-n', M.n(len([a for a in MAN if a not in ('amazon_lp_manual_5', 'amazon_lp_manual_6')])),
        'manual sets besides M5 and M6')

    section('Overall ranking of the 12 sets at seed 1 (printed precision, ties share the average rank)')
    for m, model in tags:
        for key, col, dg in METRICS:
            vals = {a: round(D.v(model, a, col), dg) for a in KEEP}
            rk = avg_ranks(vals)
            for a in KEEP:
                put(f'v3-{m}-{S(a)}-{key}-rank', rank_text(rk[a]))
            put(f'v3-{m}-{key}-meanrank-man', M.f(st.mean(rk[a] for a in MAN), 1), 'mean rank of the manual sets')
            put(f'v3-{m}-{key}-meanrank-srch', M.f(st.mean(rk[a] for a in SRCH), 1), 'mean rank of the LMSPS sets')
            w, npairs = wins([vals[a] for a in MAN], [vals[a] for a in SRCH])
            put(f'v3-{m}-all-{key}-wins-man', rank_text(w), f'of {npairs} (manual, LMSPS) pairs, all sizes')
            top = sorted(KEEP, key=lambda a: -vals[a])
            put(f'v3-{m}-{key}-top', S(top[0]), 'highest of the 12', name=True)
            put(f'v3-{m}-{key}-bottom', S(top[-1]), 'lowest of the 12', name=True)
            put(f'v3-{m}-{key}-top6-srch', M.n(sum(1 for a in top[:6] if a in SRCH)), 'LMSPS sets in the top half')

    section('Within each size: k = 4 (M5, M7, M8 against a1, a2, c) and k = 6 (M6 against a1, a2, c)')
    for m, model in tags:
        for key, col, dg in METRICS:
            for ns in (4, 6):
                man = [a for a in MAN if size(a) == ns]
                srch = [a for a in SRCH if size(a) == ns]
                vals = {a: round(D.v(model, a, col), dg) for a in man + srch}
                w, npairs = wins([vals[a] for a in man], [vals[a] for a in srch])
                put(f'v3-{m}-{ns}-{key}-wins-man', rank_text(w), f'of {npairs} (manual, LMSPS) pairs with {ns} paths')
                put(f'v3-{m}-{ns}-{key}-pairs', M.n(npairs))
                order = sorted(man + srch, key=lambda a: -D.v(model, a, col))
                put(f'v3-{m}-{ns}-pos-{key}', places(order, srch, M), f'places of the LMSPS sets among the {len(order)}')
                mm = st.mean(D.v(model, a, col) for a in man)
                sm = st.mean(D.v(model, a, col) for a in srch)
                put(f'v3-{m}-{ns}-{key}-mean-man', M.f(mm, dg), 'mean of the manual sets of this size, seed 1')
                put(f'v3-{m}-{ns}-{key}-mean-srch', M.f(sm, dg), 'mean of the three LMSPS sets, seed 1')
                put(f'v3-{m}-{ns}-{key}-rel', M.sg(100 * (sm - mm) / mm, 1), 'LMSPS mean against manual mean, %')
                put(f'v3-{m}-{ns}-{key}-relabs', M.f(abs(100 * (sm - mm) / mm), 1))
                for g, sub in (('man', man), ('srch', srch)):
                    put(f'v3-{m}-{ns}-{key}-best-{g}', M.f(max(D.v(model, a, col) for a in sub), dg))
                    put(f'v3-{m}-{ns}-{key}-worst-{g}', M.f(min(D.v(model, a, col) for a in sub), dg))
            for g, sub in (('man', MAN), ('srch', SRCH)):
                put(f'v3-{m}-{key}-mean-{g}', M.f(st.mean(D.v(model, a, col) for a in sub), dg),
                    'mean of the six sets of the group, seed 1')

    section('Spread over each size and the validation picks (seed 1)')
    for m, model in tags:
        for ns in (4, 6):
            sub = [a for a in KEEP if size(a) == ns]
            for key, col, dg in (('hit', 'hit10', 3), ('fhit', 'hit10_full', 4)):
                z = [D.v(model, a, col) for a in sub]
                put(f'v3-{m}-{ns}-{key}-span', M.f(max(z) - min(z), dg), f'range over the {len(sub)} sets with {ns} paths')
            put(f'v3-{m}-{ns}-nsets', M.n(len(sub)))
        pick = min(KEEP, key=lambda a: D.v(model, a, 'val_bpr'))
        put(f'v3-{m}-valpick', S(pick), 'lowest validation BPR among the 12 sets', name=True)
        put(f'v3-{m}-valpick-upper', S(pick).upper() if pick in MAN else S(pick), name=True)
        put(f'v3-{m}-valpick-val', M.f(D.v(model, pick, 'val_bpr'), 4))
        for key, col, dg in METRICS:
            put(f'v3-{m}-valpick-{key}-s1', M.f(D.v(model, pick, col), dg))
        vv = [D.v(model, a, 'val_bpr') for a in KEEP]
        put(f'v3-{m}-valtest-rho', M.ms(M.spearman(vv, [D.v(model, a, 'hit10') for a in KEEP]), 2),
            'validation BPR against test Hit@10, 12 sets (negative: lower loss, higher Hit@10)')
        put(f'v3-{m}-valfull-rho', M.ms(M.spearman(vv, [D.v(model, a, 'hit10_full') for a in KEEP]), 2))

    section('HAN against metapath2vec over the 12 sets (seed 1)')
    put('v3-han-wins-sampled', M.n(sum(D.v('HAN', a, 'hit10') > D.v('metapath2vec', a, 'hit10') for a in KEEP)), 'of 12')
    put('v3-mtv-wins-full', M.n(sum(D.v('metapath2vec', a, 'hit10_full') > D.v('HAN', a, 'hit10_full') for a in KEEP)),
        'of 12')
    put('v3-han-mtv-rho', M.sg(M.spearman([D.v('HAN', a, 'hit10') for a in KEEP],
                                          [D.v('metapath2vec', a, 'hit10') for a in KEEP]), 2), 'Spearman, 12 sets')

    section('GAT against the HAN validation pick (means over the seeds run; HAN logs)')
    hpick = min(KEEP, key=lambda a: D.v('HAN', a, 'val_bpr'))

    def deg_mean(model, a, pre):
        rs = [D.logs[f'{pre}_{a}_s{x["seed"]}'] for x in D.by[(model, a)]]
        return {g: st.mean(r['deg'][lab][1] for r in rs) for g, lab in M.DEG}
    gat = {g: st.mean(r['deg'][lab][1] for r in (D.logs[f'gat_union_s{s}'] for s in (1, 2, 3))) for g, lab in M.DEG}
    hd = deg_mean('HAN', hpick, 'han')
    for g, _ in M.DEG[1:]:
        put(f'v3-gat-lead-{g}', M.sg(gat[g] - hd[g], 3), f'GAT minus HAN {S(hpick)} (the validation pick)')
    put('v3-han-valpick-seeds', M.n(len(D.by[('HAN', hpick)])), 'seeds run for the HAN validation pick')

    section('Dense category paths within the kept sets of 4 and 6 paths (seed 1)')
    for ns in (4, 6):
        sub = [a for a in KEEP if size(a) == ns]
        yes = [D.v('HAN', a, 'hit10') for a in sub if dense(D.sets[a], M)]
        no = [D.v('HAN', a, 'hit10') for a in sub if not dense(D.sets[a], M)]
        for k, z in (('dense', yes), ('nodense', no)):
            put(f'v3-han-{ns}-{k}-min', M.f(min(z), 3))
            put(f'v3-han-{ns}-{k}-max', M.f(max(z), 3))
            put(f'v3-han-{ns}-{k}-n', M.n(len(z)))
    put('v3-man-dense-n', M.n(sum(dense(D.sets[a], M) for a in MAN)), 'manual sets with a dense category path')
    put('v3-srch-dense-n', M.n(sum(dense(D.sets[a], M) for a in SRCH)), 'LMSPS sets with a dense category path')

    section('What HAN does with the paths: weights at seed 1 over the 12 sets (LMSPS part 4b)')
    kv, use = kind_values(D, KEEP)
    for k, val in kv.items():
        put('v3-' + k, val)
    put('v3-han-weights-sets', M.n(len(KEEP)))
    for key, chosen in (('all', KEEP), ('srch', SRCH), ('man', MAN)):
        r, p, pt, nn = pref(D, chosen)
        put(f'v3-pref-{key}-rho', r, f'search preference against HAN test Hit@10, n = {nn}')
        put(f'v3-pref-{key}-p', p, 'permutation p, 20,000 shuffles, Random(0)')
        put(f'v3-pref-{key}-pt', pt)
        put(f'v3-pref-{key}-n', nn)
    os.makedirs(figdir, exist_ok=True)
    f4_labels = {'PUPUP': 'south', 'PUPPUP': 'north', 'PUP': 'east', 'PPCCPP': 'east', 'PCCPCP': 'east',
                 'PCCP': 'south', 'PCCCP': 'north', 'PCP': 'east', 'PCPCP': 'east', 'PP': 'east', 'PPP': 'west'}
    posn = {p: ((D.rank[(p, 4)] + D.rank[(p, 6)]) / 2, st.mean(use[p])) for p in use}
    for kd in ('users', 'empty', 'cat', 'pp'):
        with open(os.path.join(figdir, f'f4_{kd}.dat'), 'w', encoding='utf-8') as fh:
            fh.write(f'% paths of kind "{kd}" HAN used at seed 1 in the 12 kept sets: the search\'s mean alpha rank\n'
                     '% over both sizes (1 = most preferred of 36) and HAN\'s mean weight as a multiple of an equal share\n')
            fh.write('rank weight uses path\n')
            for p in sorted((p for p in use if kind(p, M) == kd), key=lambda p: posn[p][0]):
                fh.write(f'{posn[p][0]:.2f} {posn[p][1]:.3f} {len(use[p])} {p}\n')
    with open(os.path.join(figdir, 'f4_labels.dat'), 'w', encoding='utf-8') as fh:
        fh.write('x y label anchor\n')
        for p, anchor in f4_labels.items():
            if p in posn:
                fh.write(f'{posn[p][0]:.2f} {posn[p][1]:.3f} {p} {anchor}\n')

    section('Where the LMSPS sets lose: Hit@10 by product group, LMSPS sets minus the manual sets of the same size')
    for ns in (4, 6):
        gaps = bg_gaps(D, [a for a in SRCH if size(a) == ns], [a for a in MAN if size(a) == ns], ns)
        for k, val in gaps.items():
            put('v3-' + k, val, 'mean of the LMSPS sets minus mean of the manual sets, seed 1')
    for k, val in bg_other(D, KEEP).items():
        put('v3-' + k, val, 'over the 12 sets')

    section('Side check: HAN with a 5-epoch warm-up, seed 1, the 12 sets')
    for k, val in wu5_values(D, KEEP).items():
        put('v3-' + k, val)
    for ns in (4, 6):
        man = [a for a in MAN if size(a) == ns]
        srch = [a for a in SRCH if size(a) == ns]
        order = sorted(man + srch, key=lambda a: -D.w5[a]['hit10'])
        put(f'v3-wu5-{ns}-pos', places(order, srch, M), f'places of the LMSPS sets among the {len(order)}')
        w, npairs = wins([round(D.w5[a]['hit10'], 3) for a in man], [round(D.w5[a]['hit10'], 3) for a in srch])
        put(f'v3-wu5-{ns}-wins-man', rank_text(w), f'of {npairs} pairs')
    rk = avg_ranks({a: round(D.w5[a]['hit10'], 3) for a in KEEP})
    put('v3-wu5-meanrank-man', M.f(st.mean(rk[a] for a in MAN), 1))
    put('v3-wu5-meanrank-srch', M.f(st.mean(rk[a] for a in SRCH), 1))

    section('Training and cost of the reported runs (HAN logs)')
    hanlogs, m2vlogs = run_logs(D, 'han', KEEP), run_logs(D, 'm2v', KEEP)
    gat = [D.logs[f'gat_union_s{s}'] for s in (1, 2, 3)]
    assert len(hanlogs) == len(m2vlogs) == len(KEEP) + 2 * len(THREE)
    for key, rs in (('han', hanlogs), ('mtv', m2vlogs)):
        put(f'v3-{key}-runs', M.n(len(rs)), 'seed 1 of the 12 sets, seeds 2-3 of a1, M5 and M6')
        put(f'v3-{key}-run-min', M.f(st.median(r['minutes'] for r in rs), 1), 'median minutes per run')
        put(f'v3-{key}-hours', M.f(sum(r['minutes'] for r in rs) / 60, 1), 'GPU hours')
    put('v3-models-hours', M.f(sum(r['minutes'] for r in hanlogs + m2vlogs + gat) / 60, 0), 'HAN, metapath2vec and GAT')
    put('v3-runs-total', M.n(len(hanlogs) + len(m2vlogs) + len(gat)), 'reported model runs')
    for key, rs, d in (('han', hanlogs, 0), ('mtv', m2vlogs, 1)):
        put(f'v3-{key}-stop-min', M.f(min(r['stop'] for r in rs), d))
        put(f'v3-{key}-stop-max', M.f(max(r['stop'] for r in rs), d))
    put('v3-han-params-min', M.f(min(r['params'] for r in hanlogs) / 1e6, 1), 'millions')
    put('v3-han-params-max', M.f(max(r['params'] for r in hanlogs) / 1e6, 1), 'millions')
    gains = [M.gain_last10(r) for r in hanlogs]
    put('v3-han-gain-med', M.f(st.median(gains), 4), 'validation BPR gained in the last 10 epochs')
    put('v3-han-gain-max', M.f(max(gains), 4))

    section('F3 data: HAN test Hit@10 of the 12 sets, seed 1 (x = group 1: 3 paths, 2: 4, 3: 6)')
    base, spread = {'searched': -0.15, 'manual': 0.15}, {'searched': 0.05, 'manual': 0.06}
    groups, xy = {}, {}
    for a in KEEP:
        g = 1 if size(a) <= 3 else 2 if size(a) == 4 else 3
        groups.setdefault((g, D.family(a)), []).append(a)
    for (g, fam), sub in groups.items():
        sub.sort(key=lambda a: D.v('HAN', a, 'hit10'))
        off = 0.0 if g == 1 else base[fam]
        step = 0.15 if g == 1 else spread[fam]
        for i, a in enumerate(sub):
            xy[a] = (g + off + step * (i - (len(sub) - 1) / 2), g)
    for fam in ('searched', 'manual'):
        with open(os.path.join(figdir, f'f3_{fam}.dat'), 'w', encoding='utf-8') as fh:
            fh.write(f'% {fam} sets kept (12-set design): HAN test Hit@10 at seed 1, sampled and full ranking;\n'
                     '% x = group 1 (3 paths), 2 (4) or 3 (6)\n')
            fh.write('x hit fhit set\n')
            for a in sorted((a for a in KEEP if D.family(a) == fam), key=lambda a: xy[a][0]):
                fh.write(f'{xy[a][0]:.3f} {D.v("HAN", a, "hit10"):.4f} {D.v("HAN", a, "hit10_full"):.4f} {S(a)}\n')
    with open(os.path.join(figdir, 'f3_labels.dat'), 'w', encoding='utf-8') as fh:
        fh.write('x y label anchor\n')
        for a in KEEP:
            x, g = xy[a]
            y = D.v('HAN', a, 'hit10')
            if D.family(a) == 'manual':
                fh.write(f'{x:.3f} {y:.4f} {S(a).upper()} {"north" if S(a) == "m5" else "east" if S(a) == "m8" else "west"}\n')
            elif g == 2:
                fh.write(f'{x:.3f} {y:.4f} {S(a)[2:]} east\n')
            elif S(a) == 'f6a2':
                fh.write(f'{x:.3f} {y:.4f} a1,a2,c north\n')


def write_tex(path, args, lang, M):
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('% numbers_v3.tex -- written by tools/make_v3_vals.py; do not edit by hand, run the script again.\n')
        fh.write(f'% python tools/make_v3_vals.py --lmsps {args.lmsps} --han {args.han} --lang {lang}\n')
        fh.write('% The 12-set design of 20 December 2026: M2, M3, M5, M6, M7, M8 against a1, a2, c (4 and 6 paths).\n')
        fh.write('% No random sets, popularity, M1 or M4. Same run records as numbers.tex; seed 1 unless "mean".\n')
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
