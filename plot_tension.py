"""Tension logR between likelihoods, for each flexknot model on its own.

Each figure is a named preset (see PRESETS at the bottom), e.g.

    python plot_tension.py dovekie --n 20
    python plot_tension.py pantheonplus_des5y --n 20

Reads <names>_logRi.npy from `npys` (written by `tension.py --single`), and the
ΛCDM chains for the dashed ΛCDM line, from
- jesi layout:      <chains>/<name>/lcdm
- otherwise:        <chains>/<name>/<name>_lcdm
where <name> is a likelihood or the likelihoods joined by '_'.
Figures are saved to plots/<preset>/.
"""
import fire
import numpy as np
from matplotlib import pyplot as plt
import smplotlib
from anesthetic import read_chains
from pathlib import Path


def tensionplot(likelihoods, n, ax, color, label, chains="chains", jesi=False, npys="."):
    def lcdm(name):
        return read_chains(f"{chains}/{name}/lcdm" if jesi else f"{chains}/{name}/{name}_lcdm")

    name = '_'.join(likelihoods)
    lcdm_h0 = lcdm(name)
    lcdm_h1s = [lcdm(likelihood) for likelihood in likelihoods]

    logZH0 = lcdm_h0.logZ(nsamples=1000)
    logZH1 = np.sum(
        [lcdm_h1.logZ(nsamples=1000) for lcdm_h1 in lcdm_h1s],
        axis=0
    )
    logR = logZH0 - logZH1
    # row 0: ΛCDM, rows 1..n: model i on its own
    logRi = np.concatenate([logR.to_numpy()[None, ...],
                            np.load(Path(npys) / f"{name}_logRi.npy")])

    ax.errorbar(np.arange(len(logRi[1:]))+1, logRi[1:].mean(axis=-1),
                yerr=logRi[1:].std(axis=-1),
                linestyle='None', marker='_',
                color=color, label=label)

    ax.set(xlabel="$n$", ylabel=r'$\log R$')
    idx = np.arange(n)+1
    ax.set_xticks(idx[4::5])
    ax.set_xticks(idx, minor=True)
    logRlcdm = logRi[0]
    ax.axhline(logRlcdm.mean(), color=color, linestyle='--')
    ax.text(n-2, logRlcdm.mean()+0.1, r'$\Lambda$CDM', color=color)


def pantheonplus_des5y(n, chains, npys):
    """DESI DR1 and DR2 vs Pantheon+ and vs DES-5Y (papers 1 and 2)."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
    kw = dict(chains=chains, npys=npys)
    tensionplot(["desidr1", "pantheonplus"], n, ax[0], '#1f77b4', 'DESI DR1 vs Pantheon+', **kw)
    tensionplot(["desidr2", "pantheonplus"], n, ax[0], '#ff964f', "DESI DR2 vs Pantheon+", **kw)
    tensionplot(["desidr1", "des5y"], n, ax[1], '#7B0043', 'DESI DR1 vs DES5Y', **kw)
    tensionplot(["desidr2", "des5y"], n, ax[1], '#caa0ff', 'DESI DR2 vs DES5Y', **kw)
    ax[0].set(title="DESI vs Pantheon+")
    ax[1].set(title="DESI vs DES5Y")
    return fig, ax


def dovekie(n, chains, npys):
    """DESI DR2 vs DES-5Y and DES-Dovekie, without and with Δm_B (jesi chains, paper 3)."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    kw = dict(chains=f"{chains}/jovekie", jesi=True, npys=npys)
    tensionplot(["desidr2", "des5y"], n, ax[0], "C1", 'DESI DR2 vs DES-5Y', **kw)
    tensionplot(["desidr2", "dovekie"], n, ax[0], "#76cd26", 'DESI DR2 vs DES-Dovekie', **kw)
    tensionplot(["desidr2", "des5yoffset"], n, ax[1], "C1", "DESI DR2 vs DES-5Y", **kw)
    tensionplot(["desidr2", "dovekieoffset"], n, ax[1], "#58acbc", 'DESI DR2 vs DES-Dovekie', **kw)
    ax[0].set(title="Vanilla")
    ax[1].set(title="with $\\Delta m_\\mathrm{B}$")
    return fig, ax


PRESETS = dict(
    pantheonplus_des5y=pantheonplus_des5y,
    dovekie=dovekie,
)


def main(figure, n=20, chains="chains", npys=".", show=True):
    """Make a preset tension figure.

    Args:
        figure: one of pantheonplus_des5y, dovekie
        n: number of models (1 = wCDM, 2..n = flexknots)
        chains: root directory holding the chain folders
        npys: directory holding the tension.py --single outputs
        show: open the figure window after saving
    """
    fig, ax = PRESETS[figure](n, chains, npys)
    for _ax in ax:
        _ax.legend(frameon=True, framealpha=0.5)
    ax[1].tick_params(labelleft=True)
    fig.tight_layout()

    plotpath = Path("plots") / figure
    plotpath.mkdir(parents=True, exist_ok=True)
    for extension in ".png", ".pdf":
        fig.savefig(plotpath / f"{figure}_{n}_tension_i{extension}", bbox_inches='tight')
    if show:
        plt.show()


if __name__ == "__main__":
    fire.Fire(main)
