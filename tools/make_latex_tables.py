import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    'pegp_arz': 'PEGP--ARZ', 'pegp_lwr': 'PEGP--LWR',
    'hcgp': 'HC-GP--ARZ', 'hcgp_lwr': 'HC-GP--LWR',
    'gprot': 'GP-Rotated', 'pinn_arz': 'PINN--ARZ', 'pinn_lwr': 'PINN--LWR',
    'prgp_arz': 'PRGP--ARZ', 'prgp_lwr': 'PRGP--LWR', 'tfgan': 'TrafficFlowGAN', 'asm': 'ASM',
}
ORDER = list(NAMES)
LOOP_ORDER = ['asm', 'gprot', 'prgp_lwr', 'prgp_arz', 'pinn_lwr', 'pinn_arz', 'tfgan', 'hcgp', 'hcgp_lwr', 'pegp_arz', 'pegp_lwr']
HEAD = 'Method & Speed MAE & Speed RMSE & Density MAE & Density RMSE'
UNITS = 'speed in m/s, density in veh/km'
PROBE = f'Mean $\\pm$ standard deviation over five probe seeds; {UNITS}. Bold: best at each penetration rate.'
TABLES = [
    ('highd_20m10s', 'Speed and density reconstruction errors at different penetration rates (HighD). ' + PROBE, 'tab:highd_final'),
    ('ngsim_20m10s', 'Speed and density reconstruction errors at different penetration rates (NGSIM). ' + PROBE, 'tab:ngsim_final'),
    ('mitra_t3', 'Speed and density reconstruction errors on MiTra T3 (free flow). ' + PROBE, 'tab:mitra_t3'),
    ('mitra_t4', 'Speed and density reconstruction errors on MiTra T4 (stop-and-go). ' + PROBE, 'tab:mitra_t4'),
    ('mitra_t8', 'Speed and density reconstruction errors on MiTra T8 (near standstill). ' + PROBE, 'tab:mitra_t8'),
    ('pems', 'Speed and density reconstruction errors at the masked stations (PeMS). Mean $\\pm$ standard deviation over '
             'station masks (5 masks for 4 and 7 masked stations; a single case for 9 masked stations); speed in m/s, '
             'density in veh/km/lane. Bold: best for each number of masked stations.', 'tab:pems_final'),
]


def cells(rows, show_std):
    best = [min(r['mean'][k] for r in rows) for k in range(4)]
    for r in rows:
        out = []
        for k in range(4):
            v = f"{r['mean'][k]:.3f}"
            if r['mean'][k] == best[k]:
                v = f'\\textbf{{{v}}}'
            if show_std and r['seeds'] > 1:
                v += f" $\\pm$ {r['std'][k]:.3f}"
            out.append(v)
        yield r, ' & '.join(out)


def wrap(caption, label, spec, head, body):
    return [r'\begin{table}[H]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
            f'\\caption{{{caption}}}', f'\\label{{{label}}}', r'\resizebox{\linewidth}{!}{%', f'\\begin{{tabular}}{{{spec}}}',
            r'\toprule', head + r' \\', r'\midrule', *body, r'\bottomrule', r'\end{tabular}', '}', r'\end{table}', '']


def grouped(ds, data, caption, label):
    first = 'Masked stations' if ds == 'pems' else 'Penetration rate'
    rates = [r for r in dict.fromkeys(row['rate'] for row in data['rows']) if isinstance(r, int)]
    body = []
    for gi, rate in enumerate(rates):
        rows = sorted([r for r in data['rows'] if r['rate'] == rate and r['method'] in NAMES], key=lambda r: ORDER.index(r['method']))
        if gi:
            body.append(r'\addlinespace')
        g = f'{rate} of 11' if ds == 'pems' else f'{rate}\\%'
        body += [f"{g if i == 0 else ''} & {NAMES[r['method']]} & {c} \\\\" for i, (r, c) in enumerate(cells(rows, True))]
    return wrap(caption, label, 'llrrrr', f'{first} & {HEAD}', body)


def loop(data):
    rows = sorted([r for r in data['rows'] if r['rate'] == 'loop4' and r['method'] in LOOP_ORDER],
                  key=lambda r: LOOP_ORDER.index(r['method']))
    body = [f"{NAMES[r['method']]} & {c} \\\\" for r, c in cells(rows, False)]
    return wrap('Reconstruction errors for different methods with four loop detectors (NGSIM).', 'tab:loop_ngsim',
                'lrrrr', HEAD, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', default=None)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'latex_tables.tex'))
    a = ap.parse_args()
    if a.tables:
        src = {ds: Path(a.tables) / f'{ds}.json' for ds, _, _ in TABLES}
    else:
        src = {'highd_20m10s': ROOT / 'results' / 'highd_20m10s' / 'summary.json',
               'ngsim_20m10s': ROOT / 'results' / 'ngsim_20m10s' / 'summary.json',
               'pems': ROOT / 'results' / 'pems' / 'summary.json',
               **{f'mitra_{d}': ROOT / 'results' / 'mitra' / f'mitra_{d}.json' for d in ('t3', 't4', 't8')}}
    doc = [r'\documentclass[11pt]{article}', r'\usepackage[margin=2cm]{geometry}', r'\usepackage{booktabs}',
           r'\usepackage{graphicx}', r'\usepackage{float}', r'\begin{document}', '']
    for ds, caption, label in TABLES:
        data = json.loads(src[ds].read_text())
        doc += grouped(ds, data, caption, label)
        if ds == 'ngsim_20m10s':
            doc += loop(data)
    doc += [r'\end{document}', '']
    Path(a.out).write_text('\n'.join(doc))
    print('written', a.out)


if __name__ == '__main__':
    main()
