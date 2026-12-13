import argparse
import json
import statistics
from pathlib import Path

MODELS = ('lwr', 'arz')
OUTPUTS = dict(lwr=('density', 'speed'), arz=('w1', 'w2'))
SEEDS = range(5)


def fmt(values, d=3):
    sd = statistics.stdev(values) if len(values) > 1 else 0.
    return f'{statistics.fmean(values):.{d}f} ± {sd:.{d}f}'


def load(root, folder, model, rate):
    runs = []
    for seed in SEEDS:
        p = root / folder / f'pegp_{model}_rate{rate}_seed{seed}.json'
        if p.exists():
            runs.append(json.loads(p.read_text()))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--rates', default='10,20,30,40,50')
    ap.add_argument('--unit', default='%')
    a = ap.parse_args()
    root, rates = Path(a.root), [int(r) for r in a.rates.split(',')]
    shares, cka, summary = [], [], []
    for m in MODELS:
        names = OUTPUTS[m]
        shares += [f'\n## PEGP-{m.upper()} component shares, all grid cells (fractions)\n',
                   '| rate | seeds | ' + ' | '.join(f'{o} S_phys | {o} S_res | {o} E_phys | {o} E_res' for o in names)
                   + ' | joint res:phys |',
                   '|' + '---|' * (3 + 4 * len(names))]
        cka += [f'\n## PEGP-{m.upper()} CKA and principal angles (degrees, top r = 5 eigenvectors)\n',
                '| rate | FREE CKA | FREE min angle | FREE max angle | CONG CKA | CONG min angle | CONG max angle '
                '| trace fraction of top 5: phys / res (FREE, CONG) |',
                '|---|---|---|---|---|---|---|---|']
        for rate in rates:
            full = load(root, 'full_model', m, rate)
            if full:
                sh = lambda o, k: [r['shares']['all'][o][k] for r in full]
                shares.append(f'| {rate}{a.unit} | {len(full)} | ' + ' | '.join(fmt(sh(o, k)) for o in names
                                                                        for k in ('S_phys', 'S_res', 'E_phys', 'E_res'))
                              + f' | {fmt(sh("joint", "ratio_res_phys"))} |')
                si = lambda g, k: [r['similarity'][g][k] for r in full]
                tf = ', '.join(f'{fmt(si(g, "trace_fraction_phys"), 2)} / {fmt(si(g, "trace_fraction_res"), 2)}'
                               for g in ('free', 'congested'))
                cka.append(f'| {rate}{a.unit} | ' + ' | '.join(fmt(si(g, k)) for g in ('free', 'congested')
                                                       for k in ('cka', 'min_deg', 'max_deg')) + f' | {tf} |')
                summary.append(dict(model=m, rate=rate, seeds=len(full), cases=[r['case'] for r in full],
                                    scores=[r['scores'] for r in full], shares=[r['shares'] for r in full],
                                    similarity=[r['similarity'] for r in full],
                                    characteristic_speeds_mps=[r['characteristic_speeds_mps'] for r in full]))
    head = 'Mean ± sd over probe seeds 0-4; standardized output coordinates (dimensionless); definitions in tools/pegp_components.py.\n'
    for name, lines in (('table_component_shares.md', shares), ('table_cka_principal_angles.md', cka)):
        (root / name).write_text(head + '\n'.join(lines) + '\n')
        print(f'--- {name}\n' + '\n'.join(lines))
    (root / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
