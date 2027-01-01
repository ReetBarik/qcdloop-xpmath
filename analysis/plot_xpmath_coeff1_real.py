#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coeff1 real precise digits for four xpmath backends, one row of panels.

Each panel keeps the yellow box and red median. The shared y-axis stops at 32.
Panels run FloatFloat, Double, TripleFloat, QuadFloat, DoubleDouble so a
median on the cap steps upward. Double is host arithmetic on the same quad
kinematics, rounded to double. Inputs are result_xpmath/<device>/<backend>/.

Box_true.txt is loaded once (from xpmath_accuracy_cache/baseline.pkl on later
runs). Each backend is loaded once from its own pickle.

Usage:
    python3 plot_xpmath_coeff1_real.py --device mi250
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_quad_accuracy as pqa

PANEL_ORDER = ('ff', 'dp', 'tf', 'qf', 'dd')
Y_MAX = 32


def load_coeff1_real(baseline, device, backend):
    info = pqa.BACKENDS[backend]
    cap = info['bits'] * np.log10(2)
    values = pqa.load_backend_coeffs(device, backend)
    by_integral = {}
    for integral in pqa.ALL_INTEGRALS:
        base = baseline.get(integral)
        test = values.get(integral)
        if base is None or test is None or len(base) == 0 or len(test) == 0:
            by_integral[integral] = None
            print('  {}: missing'.format(integral))
            continue
        digits = pqa.coeff_digits(base, test, 'coeff1_real', cap)
        by_integral[integral] = digits
        print('  {} {}: median {:.2f}'.format(
            info['label'], integral, float(np.median(digits))))
    return by_integral


def draw(device):
    print('Loading baseline once')
    baseline = pqa.load_baseline_coeffs()
    fig, axes = plt.subplots(1, 5, figsize=(26, 5), sharex=True, sharey=True)
    for ax, backend in zip(axes, PANEL_ORDER):
        info = pqa.BACKENDS[backend]
        print('Loading {} ({:.1f} digit cap)'.format(
            info['label'], info['bits'] * np.log10(2)))
        by_integral = load_coeff1_real(baseline, device, backend)
        positions = []
        series = []
        for idx, integral in enumerate(pqa.ALL_INTEGRALS):
            vals = by_integral.get(integral)
            if vals is not None and len(vals) > 0:
                positions.append(idx + 1)
                series.append(vals)
        if series:
            bp = ax.boxplot(
                series, positions=positions, patch_artist=True, widths=0.6,
                flierprops=dict(marker='o', markerfacecolor='darkorange',
                                markeredgecolor='darkorange',
                                markersize=3, linestyle='none',
                                markeredgewidth=0.3))
            for patch in bp['boxes']:
                patch.set_facecolor('yellow')
                patch.set_edgecolor('black')
            for median in bp['medians']:
                median.set_color('red')
                median.set_linewidth(1.5)
        ax.set_title('Coeff1 - Real - {}'.format(info['label']),
                     fontsize=11, fontweight='bold')
        ax.set_ylim(0, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, len(pqa.ALL_INTEGRALS) + 1))
        ax.set_xticklabels(pqa.ALL_INTEGRALS, rotation=45, ha='right', fontsize=7)
        ax.set_xlabel('Target Integral', fontsize=10)

    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.tight_layout()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'xpmath_accuracy_plots')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'xpmath_{}_coeff1_real.png'.format(device))
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved {}'.format(out_path))


def main():
    device = 'mi250'
    if len(sys.argv) == 3 and sys.argv[1] == '--device':
        device = sys.argv[2]
    elif len(sys.argv) != 1:
        print('Usage: plot_xpmath_coeff1_real.py [--device mi250]')
        return 1
    draw(device)
    return 0


if __name__ == '__main__':
    sys.exit(main())
