import numpy as np
from matplotlib import pyplot as plt
from fgivenx import plot_lines, plot_dkl
from flexknot import FlexKnot
from plot import collect_chains
from alpha_plot import alpha_plot
from common import flexknotparamnames

n = 20

params = flexknotparamnames(n, tex=False)

fk = FlexKnot(0, 1)


def f(x, theta):
    theta = theta[~np.isnan(theta)]
    return fk(x, theta)


x = np.linspace(0, 1, 500)

_, ns, *_, prior = collect_chains("desidr1", n, zenodo=True)
ns = ns.compress(1000)
prior = prior.compress(1000)

fig, ax = plt.subplots(2, sharex=True, figsize=(8, 6),
                       height_ratios=[1, 0.5],
                       gridspec_kw={'hspace': 0.1})

dkl = plot_dkl(f, x, ns[params], prior_samples=prior[params],
               weights=ns.get_weights(), ax=ax[1], color='C1')
ax[1].set(xlabel="$a$", ylabel=r"$D_\mathrm{KL}(\mathcal{P}||\pi)$")
# plot(prior, ax[0], 'C0')
fsamps = plot_lines(f, x, ns[params], weights=ns.get_weights(),
                    ax=ax[0], color='C1')
mean = np.mean(fsamps, axis=-1)
sigma = np.std(fsamps, axis=-1)
alpha_plot(x, mean, sigma, ax[0], 'C1', dkl)
print(dkl)
ax[0].axhline(-1, color='k', linestyle='--')
ax[0].set(ylabel="$w(a)$",
          xlim=(0, 1), ylim=(-3, 0))

fig.savefig('flexknot_dkl.pdf', bbox_inches='tight')
fig.savefig('flexknot_dkl.png', bbox_inches='tight')

plt.show()
