from __future__ import annotations

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt


def plot_constellation(symbols: np.ndarray,
                       title: str,
                       save_path: str,
                       *,
                       alpha: float = 0.5,
                       s: float = 10.0,
                       show_ideal_grid: bool = True) -> None:
    syms = np.asarray(symbols).reshape(-1)

    fig, ax = plt.subplots(figsize=(5, 5), dpi=120)
    ax.scatter(syms.real, syms.imag, s=s, alpha=alpha, edgecolors='none')
    ax.set_title(title)
    ax.set_xlabel('In-phase')
    ax.set_ylabel('Quadrature')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_aspect('equal', adjustable='box')

    lim = max(1.2 * np.max(np.abs(syms.real)), 1.2 * np.max(np.abs(syms.imag)), 1.0)
    ax.set_xlim([-lim, lim])
    ax.set_ylim([-lim, lim])

    if show_ideal_grid:
        import itertools
        a = np.array([1, 3, 5, 7], dtype=float) / np.sqrt(42.0)
        pts = np.array(list(itertools.product([-a[3], -a[2], -a[1], -a[0], a[0], a[1], a[2], a[3]], repeat=2)))
        ax.scatter(pts[:, 0], pts[:, 1], s=8, c='red', marker='x', alpha=0.5, label='Ideal grid')
        ax.legend(loc='best', fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


