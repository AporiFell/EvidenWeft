"""Publication charts (optional matplotlib 3.10), using compact results only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def chart(results, destination):
    selected = results['selection']
    budgets = sorted(map(int, selected))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout='constrained')
    modes = {'uniform':'Uniform time','hsv':'HSV difference','historical':'Historical D1–D6',
             'measured':'Measured local support','stage14_pair':'Stage 14 pair','point_pair':'Point-pair candidate'}
    for method, label in modes.items():
        for ax, key, denominator in zip(axes, ('roles','ordered'), ('role_total','ordered_total'), strict=True):
            points = [selected[str(b)][method] for b in budgets]
            ax.plot(budgets, [p[key] / max(1,p[denominator]) for p in points], marker='o', label=label)
            ax.set(xlabel='Images selected', ylabel='Witness coverage', ylim=(0,1.05))
            ax.grid(alpha=.2)
    axes[0].set_title('Visible roles')
    axes[1].set_title('Ordered combinations')
    axes[0].set_xticks(budgets, [f'{b}\n(n={selected[str(b)]["uniform"]["cases"]})' for b in budgets])
    axes[1].set_xticks(budgets)
    axes[1].legend(fontsize=8, loc='upper left')
    fig.savefig(destination/'coverage-curves.png', dpi=150)
    plt.close(fig)


def heatmap(results, destination):
    scenes = sorted(results['by_scene'])
    arms = [m for m in 'ABCTD' if m in results['arms']]
    dims = list(results['arms']['A']['dimension_marginal_roles'])
    panels = [
        ('Natural visible roles', scenes, arms, [[
            results['by_scene'][s].get(m,{}).get('natural',{}).get('roles',0)
            / max(1,results['by_scene'][s].get(m,{}).get('natural',{}).get('role_total',0))
            for m in arms] for s in scenes]),
        ('Roles lost after removing one dimension', arms, dims,
         [[results['arms'][m]['dimension_marginal_roles'][d] for d in dims] for m in arms]),
    ]
    fig, axes = plt.subplots(1,2,figsize=(11,5.4),layout='constrained')
    for axis, (title, rows, cols, values) in zip(axes,panels,strict=True):
        data = np.asarray(values)
        axis.imshow(data, cmap='Blues', aspect='auto')
        axis.set(title=title, xticks=range(len(cols)), xticklabels=cols,
                 yticks=range(len(rows)), yticklabels=rows)
        for y,x in np.ndindex(data.shape):
            label = f'{data[y,x]:.0%}' if data.dtype.kind=='f' else f'{data[y,x]}'
            axis.text(x,y,label,ha='center',va='center',
                      color='white' if data[y,x] > .6 * data.max() else '#14273a', fontsize=8)
    fig.savefig(destination/'dimension-and-scene-heatmaps.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('results', type=Path)
    cli.add_argument('--suite', default='pilot')
    args = cli.parse_args()
    results = json.loads((args.results/'summary.json').read_text())['suites'][args.suite]
    chart(results,args.results)
    heatmap(results,args.results)
