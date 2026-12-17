"""Flexknot w(a) and w(z) reconstructions with D_KL, evidences, and a corner plot.

Each figure is a named preset (see PRESETS at the bottom), e.g.

    python plot.py dovekie --n 20
    python plot.py polychord_vs_blackjax --n 20 --single --chains /elsewhere/chains

Runs can be drawn overlaid (one w(a) and one w(z) panel) or stacked (one row
per run, stacked=True in plot()). Figures are saved to plots/<preset>/.

The PolyChord presets expect the local names <name>/<name>_wide_<i>; the
paper 3 Zenodo record has the same files as <name>/<name>_<i>.

Merged from plot.py and plot_dovekie.py (Dec 2026); older one-off figures are
in the git history of this file as commented-out calls in __main__.
"""
from pathlib import Path
import fire
import numpy as np
from scipy.special import logsumexp
from matplotlib import pyplot as plt
from matplotlib import gridspec
import smplotlib
from fgivenx import plot_lines, plot_dkl
from anesthetic import read_chains, make_2d_axes
from anesthetic.samples import merge_samples_weighted
from pypolychord.output import PolyChordOutput
from common import flexknotparamnames
from flexknot import FlexKnot
from alpha_plot import alpha_plot
from collections import namedtuple


aclogZ = namedtuple("aclogZ", ["logZ", "logZerr"])


def collect_chains(name, n, single=False, cobaya=False, dodgy_wcdm=False, zenodo=False, suffix="", jesi=False,
                   chains="chains"):
    """Returns idx, ns, nss, pcs, prior

    Chain layouts, all under `chains`:
    - default:    <name>_<i>                  (PolyChord)
    - zenodo:     <name>/<name><suffix>_<i>   (PolyChord)
    - jesi:       <name>/wcdm, <name>/flexknot_n=<i>  (jesi CSV)
    - dodgy_wcdm: <name>_<i>, with <name>_test_1 for wCDM
    - cobaya:     absolute paths on the cluster
    """
    if single:
        idx = [n]
    else:
        idx = range(1, n+1)
    if cobaya:
        nss = [read_chains(f"/home/ano23/dp/desi/chains/nonlinear_pk_v{i}/{name}/{name}_polychord_raw/{name}") for i in idx]
        pcs = [PolyChordOutput(f"/home/ano23/dp/desi/chains/nonlinear_pk_v{i}/{name}/{name}_polychord_raw", name) for i in idx]
    elif dodgy_wcdm:
        nss = [read_chains(f"{chains}/{name}_{i}" if i != 1 else f"{chains}/{name}_test_{i}") for i in idx]
        pcs = [PolyChordOutput(chains, f"{name}_{i}" if i != 1 else f"{name}_test_{i}")for i in idx]
    elif zenodo:
        nss = [read_chains(f"{chains}/{name}/{name}{suffix}_{i}") for i in idx]
        pcs = [PolyChordOutput(chains, f"{name}/{name}{suffix}_{i}") for i in idx]
    elif jesi:
        if not single:
            nss = [read_chains(f"{chains}/{name}/wcdm")]
            nss += [read_chains(f"{chains}/{name}/flexknot_n={i}") for i in idx[1:]]
        else:
            nss = [read_chains(f"{chains}/{name}/flexknot_n={i}") for i in idx]
        for i in range(len(nss)):
            if "wn-1" in nss[i]:
                nss[i]['wn'] = nss[i]['wn-1']
        _logZs = [_ns.logZ(nsamples=1000) for _ns in nss]
        pcs = [aclogZ(logZ=logZ.mean(), logZerr=logZ.std()) for logZ in _logZs]
    else:
        nss = [read_chains(f"{chains}/{name}_{i}") for i in idx]
        pcs = [PolyChordOutput(chains, f"{name}_{i}") for i in idx]
    if single:
        ns = nss[0]
        prior = ns.prior()
    else:
        prior = merge_samples_weighted([_ns.prior() for _ns in nss])
        # ns = merge_samples_weighted(nss)
        ns = merge_samples_weighted(nss, weights=[pc.logZ for pc in pcs])
    return idx, ns, nss, pcs, prior


def plot_samples_dkl(f, x, ns, prior, ax, color='C0', log=False, max_alpha=1.0,
                     **kwargs):
    # needs fgivenx's skillissue branch, where plot_lines returns the samples
    fsamps = plot_lines(f, x, ns, weights=ns.get_weights(),
                        ax=ax[0], color=color)
    mean = np.mean(fsamps, axis=-1)
    sigma = np.std(fsamps, axis=-1)

    if "cache" in kwargs:
        kwargs['prior_cache'] = kwargs['cache'] + "_prior"
    ax[1].autoscale(axis='y')  # undo the previous run's set_ylim, so overlaid runs fit
    dkl = plot_dkl(f, x, ns, prior_samples=prior,
                   weights=ns.get_weights(), ax=ax[1], color=color, **kwargs)
    alpha_plot(x, mean, sigma, ax[0], color, dkl,
               linecolor='k',
               max_alpha=max_alpha, **kwargs)
    ax[1].set_ylim(bottom=0)


def corner_plot(ns, cols, ax, color='C0'):
    if len(cols) > 1:
        _axes = ns.plot_2d(ax, label="posterior", color=color,
                           kinds=dict(
                               lower="kde_2d",
                               diagonal="hist_1d",
                               upper="scatter_2d"),
                           upper_kwargs=dict(ncompress=1000, alpha=0.1),
                           diagonal_kwargs=dict(alpha=0.5),
                           lower_kwargs=dict(alpha=0.5,
                                             levels=[0.99, 0.95, 0.68],
                                             nplot_2d=10_000))
        _axes.tick_params(labelsize='large')
        for ii in range(len(_axes)):
            for i in range(len(_axes)):
                _axes.iloc[ii, i].xaxis.get_offset_text().set_fontsize("large")
                _axes.iloc[ii, i].yaxis.get_offset_text().set_fontsize("large")
    else:
        ns[cols[0]].plot.hist(ax=ax, alpha=0.5, color=color,
                              bins=40, density=True)
        ax.set_xlabel(ns[cols].get_labels()[0])
        ax.tick_params()


def bayes_and_tension(name, n, idx, pcs, fig, ax, label=None, color='C0',
                      tension=False, cobaya=False, zenodo=False, jesi=False,
                      chains="chains"):
    ax[0].set_xlabel("$n$", fontsize='x-large')
    ax[0].set_ylabel(r"$\log{Z_n}$", fontsize='x-large')

    pclogZs = []
    pclogZerrs = []
    for i, pc in zip(idx, pcs):
        pclogZs.append(pc.logZ)
        pclogZerrs.append(pc.logZerr)
    pclogZs, pclogZerrs = np.array(pclogZs), np.array(pclogZerrs)
    try:
        if cobaya:
            lcdm = PolyChordOutput(f"/home/ano23/dp/desi/chains/nonlinear_pk_0/{name}/{name}_polychord_raw", name)
        elif jesi:
            lcdm = read_chains(f"{chains}/{name}/lcdm")
        else:
            lcdm = PolyChordOutput(chains, f"{name}/{name}_lcdm" if zenodo else f"{name}_lcdm")
        # pclogZs -= lcdm.logZ
        # pclogZerrs = np.sqrt(pclogZerrs**2 + lcdm.logZerr**2)
        ax[0].set_ylabel(r"$\log Z_n$",  # -\log Z_{\Lambda\text{CDM}}$",
                         fontsize='x-large')
        logZtot = logsumexp(pclogZs) - np.log(n)
        partials = np.e**(pclogZs - logsumexp(pclogZs))
        logZtoterr = (np.sum((partials * pclogZerrs)**2))**(0.5)
        print(f"logZ = {logZtot} \\pm {logZtoterr}")
        # logR = logsumexp(pclogZs) - np.log(n)
        # partials = np.e**(pclogZs - logsumexp(pclogZs))
        # logRerr = (np.sum((partials * pclogZerrs)**2)
        #            + lcdm.logZerr**2)**(0.5)
        # ax[0].set_title("Bayes factors",
        #                 # f"\n$\\log Z_\\mathrm{{flexknot}}"
        #                 # f" - \\log Z_{{\\Lambda\\text{{CDM}}}}"
        #                 # f" = {logR:.2f} \\pm {logRerr:.2f}$"
        #                 # if "_" not in name else "Bayes factors",
        #                 fontsize='x-large')

        # label = f"{label}\n($\\log Z = {logR:.2f} \\pm {logRerr:.2f}$)"
        ax[0].set_xticks(idx[4::5])
        ax[0].set_xticks(idx, minor=True)
        if jesi:
            lcdmlogZ = lcdm.logZ()
            lcdmlogZerr = lcdm.logZ(nsamples=1000).std()
        else:
            lcdmlogZ = lcdm.logZ
            lcdmlogZerr = lcdm.logZerr
        ax[0].axhline(lcdmlogZ, color=color, linestyle='--', xmin=2.7/20)
        ax[0].fill_between([0, idx[-1]+1], [lcdmlogZ+lcdmlogZerr]*2, [lcdmlogZ-lcdmlogZerr]*2, color=color, alpha=0.4)
        ax[0].text(0.5, lcdmlogZ-0.025, r'$\Lambda$CDM', color=color, verticalalignment='center')
        ax[0].set_xlim(idx[0]-1, idx[-1]+1)
    except FileNotFoundError:
        print("LCDM file not found :(")
    ax[0].errorbar(idx, pclogZs, yerr=pclogZerrs,
                   label=label,
                   marker='+', linestyle='None',
                   color=color)
    # plot tensions (old layout: tensions/<name>_logRi.npy and <name>/<name>_lcdm chains)
    if tension:
        a, b = name.split('_')
        logRi = np.load(f"tensions/{name}_logRi.npy")
        nsa = read_chains(f"{chains}/{a}/{a}_lcdm")
        nsb = read_chains(f"{chains}/{b}/{b}_lcdm")
        nsab = read_chains(f"{chains}/{name}/{name}_lcdm")

        logRlcdm = nsab.stats(nsamples=1000).logZ - (
            nsa.stats(nsamples=1000).logZ + nsb.stats(nsamples=1000).logZ)

        ax[1].errorbar(idx, logRi.mean(axis=1), yerr=logRi.std(axis=1),
                       linestyle='None', marker='_', color=color)
        ax[1].axhline(logRlcdm.mean(), color=color, linestyle='--', label='LCDM')
        ax[1].text(n-2, logRlcdm.mean()+0.1, r'$\Lambda$CDM', color=color)
        ax[1].set_xlabel("$n$", fontsize='x-large')
        ax[1].set_ylabel(r"Tension $\log R_n$", fontsize='x-large')
        fig.align_ylabels(ax)


def plot(name, n, single, cobaya, fig=None, ax=None,
         color='C1', label=None, cols=None, dodgy_wcdm=False,
         tension=False, lower_a=0., zenodo=False, upper_w=0,
         suffix="", row=0, jesi=False, stacked=False, chains="chains"):
    """Plot one run. Pass fig, ax back in to add further runs to the same figure.

    stacked: give each run its own w(a) and w(z) row (two rows; the run's row
    is `row`), instead of overlaying them. Set when the figure is created.
    """
    params = flexknotparamnames(n, tex=False)

    idx, ns, nss, pcs, prior = collect_chains(name, n, single, cobaya,
                                              dodgy_wcdm, zenodo, suffix=suffix, jesi=jesi,
                                              chains=chains)
    if "delta_mb" in ns: print(f"delta_mb {ns.delta_mb.mean()} \\pm {ns.delta_mb.std()}")
    ns_comp = ns.compress(1000)
    prior_comp = prior.compress(1000)

    if 'h0rd' in ns:
        ns["H0rd"] = ns.h0rd
        ns.set_label("H0rd", r"$H_0r_\mathrm{d}$")
    if "rdrag" in ns and "H0" in ns:
        ns["H0rd"] = ns.rdrag * ns.H0
        ns.set_label("H0rd", r"$H_0r_\mathrm{d}$")
    if "omegam" in ns:
        ns = ns.rename(columns={"omegam": "Omegam"})
        ns.set_label("Omegam", r"$\Omega_\mathrm{m}$")

    if cols is None:
        cols = ['Omegam']
        for col in 'H0rd', 'H0', 'delta_mb':
            if col in ns:
                cols.append(col)

    new_fig = fig is None
    if new_fig:
        nrows = 2 if stacked else 1
        if stacked:
            fig = plt.figure(figsize=(12, 16))
            gs = gridspec.GridSpec(2, 2, height_ratios=[10, 6])
        else:
            fig = plt.figure(figsize=(12, 12))
            gs = gridspec.GridSpec(2, 2)
        anesthetic_axes = make_2d_axes(cols, fig=fig, subplot_spec=gs[1, 0])[1]
    else:
        anesthetic_axes = ax[2]

    corner_plot(ns, cols, anesthetic_axes, color=color)
    if new_fig:

        # w(a) rows + D_KL top left, w(z) rows + D_KL top right
        top_left = gridspec.GridSpecFromSubplotSpec(nrows+1, 1,
                                                    subplot_spec=gs[0, 0],
                                                    hspace=0.1,
                                                    height_ratios=[1]*nrows + [0.5])
        if tension:
            top_right = gridspec.GridSpecFromSubplotSpec(2, 1,
                                                         subplot_spec=gs[1, 1],
                                                         hspace=0.1,
                                                         height_ratios=[3, 2])
            ax_logR = fig.add_subplot(top_right[1])
        bottom_right = gridspec.GridSpecFromSubplotSpec(nrows+1, 1,
                                                        subplot_spec=gs[0, 1],
                                                        hspace=0.1,
                                                        height_ratios=[1]*nrows + [0.5])
        ax_dkl = fig.add_subplot(top_left[nrows])
        ax_zkl = fig.add_subplot(bottom_right[nrows])
        ax = [
            [
                *[fig.add_subplot(top_left[r], sharex=ax_dkl) for r in range(nrows)],
                ax_dkl,
            ],
            [
                fig.add_subplot(top_right[0], sharex=ax_logR),
                ax_logR,
            ] if tension else [fig.add_subplot(gs[1, 1])],
            anesthetic_axes,
            [
                *[fig.add_subplot(bottom_right[r], sharex=ax_zkl) for r in range(nrows)],
                ax_zkl,
            ],
        ]
        for r in range(nrows):
            plt.setp(ax[0][r].get_xticklabels(), visible=False)
        if tension:
            plt.setp(ax[1][0].get_xticklabels(), visible=False)
        for r in range(nrows):
            plt.setp(ax[3][r].get_xticklabels(), visible=False)

    fk = FlexKnot(lower_a, 1)

    def f(x, theta):
        theta = theta[~np.isnan(theta)]
        return fk(x, theta)

    x = np.linspace(lower_a, 1, 100)
    plot_samples_dkl(
        f, x, ns_comp[params], prior_comp[params],
        [ax[0][row], ax[0][-1]],
        color=color, max_alpha=0.9,

    )
    ax[0][row].axhline(-1, color='k', linestyle='--')
    ax[0][-1].set_xlabel("$a$", fontsize='x-large')
    ax[0][-1].set_ylabel(r"$D_\mathrm{KL}(\mathcal{P}||\pi)$",
                        fontsize='x-large')
    ax[0][row].set_ylabel("$w(a)$", fontsize='x-large')
    ax[0][row].set(xlim=(0, 1), ylim=(-3, upper_w))
    # ax[0][1].set_ylim(top=1.4)

    for _ax in fig.axes:
        _ax.tick_params(labelsize='large')

    if not single:
        bayes_and_tension(name, n, idx, pcs, fig, ax[1], label=label,
                          color=color, tension=tension, cobaya=cobaya,
                          zenodo=zenodo, jesi=jesi, chains=chains)

        if label is not None:
            ax[1][0].legend(fontsize='medium', frameon=True, framealpha=0.5, loc="upper right")
    else:
        from PIL import Image
        ax[1][0].imshow(np.asarray(Image.open("why_is_it_empty.png")),
                        origin='lower', extent=(0, 1, 0, 1))

    def fz(z, theta):
        theta = theta[~np.isnan(theta)]
        return fk(1/(1+z), theta)

    z = np.logspace(-3, np.log10(2.5), 100)
    plot_samples_dkl(fz, z, ns_comp[params], prior_comp[params], [ax[3][row], ax[3][-1]],
                     max_alpha=0.9,
                     color=color, log=True)
    ax[3][-1].set_xlabel("$z$", fontsize='x-large')
    ax[3][row].set_ylabel("$w(z)$", fontsize='x-large')
    ax[3][row].set(xlim=(min(z), max(z)), ylim=(-3, upper_w), xscale='log')

    ax[3][-1].set_ylabel(r"$D_\mathrm{KL}(\mathcal{P}||\pi)$",
                        fontsize='x-large')
    # ax[3][1].set_ylim(top=1.4)
    ax[3][row].axhline(-1, color='k', linestyle='--')

    ax[0][0].set_title(r"$w(a)$ reconstruction", fontsize='x-large')
    ax[3][0].set_title(r"$w(z)$ reconstruction", fontsize='x-large')
    fig.align_ylabels(ax[0])
    fig.align_ylabels(ax[3])

    return fig, ax


colors = dict(
    desidr1='#58acbc',
    desidr2='#58acbc',
    pantheonplus='#d05a5c',
    desi_sdss='#867db8',
    desidr1_pantheonplus='#1f77b4',  # for desi+ia
    terminal_blue='#81A1C1',
    desidr1_des5y='#7B0043',
    desidr2_pantheonplus='#ff964f',
    desidr2_des5y='#caa0ff',
    desi='#58acbc',
    desi3='#58acbc',
    ia_h0='#d05a5c',
    desiia_h0='#1f77b4',  # for desi+ia
    desides5y='#7B0043',
    des5y='C1',
    arsenal_red='#EF0107',
    desi3ia_h0='#ff964f',
    desi3des5y='#caa0ff',
    dovekie="#76cd26"
)

titles = dict(
    desi="DESI",
    desi_sdss="DESI with SDSS LRGs",
    ia_h0="Pantheon+",
    des5y="DES5Y",
    desiia_h0="DESI + Pantheon+",
    desides5y="DESI + DES5Y",
    desi3ia_h0='DESI DR2 + Pantheon+',
    desi3des5y='DESI DR2 + DES5Y',
)


def _delta_mb_axes(ax):
    """Mark the DES Δm_B prior in the corner plot."""
    ax[2].loc["delta_mb", "delta_mb"].axvline(-0.04, linestyle="--", color='k')
    ax[2].loc["delta_mb", "delta_mb"].set_xlim(-0.1, 0.1)
    ax[2].loc["delta_mb", "Omegam"].tick_params('x', bottom=True, labelbottom=True)
    ax[2].loc["delta_mb", "Omegam"].set_xlabel(r"$\Omega_\mathrm{m}$", visible=True)


def dovekie(n, single, chains):
    """DESI DR2 + DES-Dovekie, with and without the Δm_B offset (jesi chains, paper 3)."""
    chains = f"{chains}/jovekie"
    cols = ["Omegam", "delta_mb"]
    fig, ax = plot("desidr2_dovekie", n, single, False, cols=cols, color=colors['dovekie'], upper_w=1.0,
                   label="DESI + DES-Dovekie", jesi=True, stacked=True, chains=chains)
    fig, ax = plot("desidr2_dovekieoffset", n, single, False, fig, ax, cols=cols, color=colors['desidr2'], upper_w=1.0,
                   label="DESI + DES-Dovekie with offset", row=1, jesi=True, chains=chains)
    fig.suptitle("DES-Dovekie vs DES-Dovekie with offset $\\Delta m_\\mathrm{B}$, + DESI BAO", fontsize="xx-large")
    _delta_mb_axes(ax)
    return fig


def des5y_offset(n, single, chains):
    """DES-5Y with and without the Δm_B offset (PolyChord, wide prior, Zenodo layout, paper 3)."""
    cols = ["Omegam", "delta_mb"]
    fig, ax = plot("des5y", n, single, False, cols=cols, color=colors['des5y'], zenodo=True, upper_w=1.0,
                   suffix="_wide", label="DES-5Y", stacked=True, chains=chains)
    fig, ax = plot("des5yoffset", n, single, False, fig, ax, cols=cols, color=colors['desi_sdss'], zenodo=True,
                   upper_w=1.0, suffix="_wide", label="DES-5Y with offset", row=1, chains=chains)
    fig.suptitle("DES-5Y vs DES-5Y with offset $\\Delta m_\\mathrm{B}$", fontsize="xx-large")
    _delta_mb_axes(ax)
    return fig


def polychord_vs_blackjax(n, single, chains):
    """DESI DR2 + DES-5Y: PolyChord (Zenodo layout) vs BlackJAX with rejection sampling (jesi chains)."""
    fig, ax = plot("desidr2_des5y", n, single, False, color='C1', label="PolyChord", zenodo=True,
                   suffix="_wide", upper_w=1.0, chains=chains)
    fig, ax = plot("desidr2_des5y", n, single, False, fig, ax, color=colors['dovekie'], label="BlackJAX",
                   jesi=True, upper_w=1.0, chains=f"{chains}/rejection")
    fig.suptitle("DESI + DES-5Y: PolyChord vs BlackJAX with rejection sampling", fontsize="xx-large")
    return fig


PRESETS = dict(
    dovekie=dovekie,
    des5y_offset=des5y_offset,
    polychord_vs_blackjax=polychord_vs_blackjax,
)


def main(figure, n=20, single=False, chains="chains", show=True):
    """Make a preset figure.

    Args:
        figure: one of dovekie, des5y_offset, polychord_vs_blackjax
        n: number of models (1 = wCDM, 2..n = flexknots)
        single: plot model n on its own instead of models 1..n combined
        chains: root directory holding the chain folders
        show: open the figure window after saving
    """
    plt.rcParams.update({
        'axes.labelsize': 'x-large',
    })
    fig = PRESETS[figure](n, single, chains)
    fig.tight_layout()

    plotpath = Path("plots") / figure
    plotpath.mkdir(parents=True, exist_ok=True)
    for extension in ".png", ".pdf":
        fig.savefig(plotpath / f"{figure}_{n}{'_i' if single else ''}_wa{extension}",
                    bbox_inches='tight')
    if show:
        plt.show()


if __name__ == "__main__":
    fire.Fire(main)
