"""Tension statistics between likelihoods, for flexknot models with 1..N knots.

Compares the joint run of the likelihoods (H0) against their separate runs (H1),
giving logZ, logR = logZ(H0) - logZ(H1), and the suspiciousness logS.

Two modes:
- global (default): for each i, combine models 1..i, evidence-weighted
- --single: for each i, use model i on its own

Reads chains in the CSV layout, from CHAINS/<name>/wcdm.csv (model 1) and
CHAINS/<name>/flexknot_n=<i>.csv (models 2..N), where <name> is a likelihood or
the likelihoods joined by '_'.

Writes <names>_logZ.npy, _logZH1.npy, _logR.npy and _logS.npy, with an 'i'
suffix in --single mode (e.g. desidr2_des5y_logRi.npy).

Example: python tension.py 9 desidr2 des5y --single --chains chains/jovekie
"""
import fire
import numpy as np
from numpy import e
from scipy.special import logsumexp
from anesthetic import read_chains
from tqdm import tqdm
from pathlib import Path


def read_chainss(name, n, chains):
    path = Path(chains) / name
    return [read_chains(path/"wcdm.csv")] + [
        read_chains(path/f"flexknot_n={i}.csv")
        for i in tqdm(range(2, n+1))
    ]


def logZ(nss, n):
    return logsumexp(
        [nsi.logZ(nsamples=1000) for nsi in tqdm(nss)], axis=0
    ) - np.log(n)


def logLP(nss, n):
    logLPi = np.array([nsi.logL_P(nsamples=1000) for nsi in nss])
    logZi = np.array([nsi.logZ(nsamples=1000) for nsi in nss])
    logZi -= np.max(logZi)

    # pull out factor of most extreme logZ for logsumexp-style stability
    # since it factors out
    # maxlogZi = logZi[np.argmax(np.abs(logZi), axis=1)]
    # assert np.isclose(np.sum(logLPi * e**logZi) / np.sum(e**logZi),
    #                   np.sum(logLPi * e**(logZi - maxlogZi))
    #                   / np.sum(e**(logZi - maxlogZi)))
    return np.sum(logLPi * e**logZi, axis=0) / np.sum(e**logZi, axis=0)
    # return np.sum(logLPi * e**(logZi - maxlogZi), axis=0) / np.sum(e**(logZi - maxlogZi), axis=0)


def main(n, *likelihoods, single=False, chains="chains"):
    """Tension statistics for models 1..n between the given likelihoods.

    Args:
        n: number of models (1 = wCDM, 2..n = flexknots)
        likelihoods: likelihoods to compare
        single: statistics for each model on its own, not models 1..i combined
        chains: directory holding the chain folders
    """
    logZs = []
    logZH1s = []
    logRs = []
    logSs = []
    nssH0 = read_chainss("_".join(likelihoods), n, chains)
    nssH1s = [read_chainss(likelihood, n, chains) for likelihood in likelihoods]

    for i in range(1, n+1):
        print(f"{i=}")
        logZH0 = logZ(nssH0[i-1:i], 1) if single else logZ(nssH0[:i], i)
        logZH1 = np.sum(
            [logZ(nssH1[i-1:i], 1) for nssH1 in nssH1s] if single else [logZ(nssH1[:i], i) for nssH1 in nssH1s],
            axis=0,
        )
        logZs.append(logZH0)
        logZH1s.append(logZH1)
        print(f"{logZH0.mean()}±{logZH0.std()}")
        print(f"{logZH1.mean()}±{logZH1.std()}")
        logR = logZH0-logZH1
        print(f"logR={logR.mean()}±{logR.std()}")
        logRs.append(logR)

        logLPH0 = logLP(nssH0[i-1:i], 1) if single else logLP(nssH0[:i], i)
        logLPH1 = np.sum(
            [logLP(nssH1[i-1:i], 1) for nssH1 in nssH1s] if single else [logLP(nssH1[:i], i) for nssH1 in nssH1s],
            axis=0,
        )
        print(f"{logLPH0.mean()}±{logLPH0.std()}")
        print(f"{logLPH1.mean()}±{logLPH1.std()}")
        logS = logLPH0-logLPH1
        print(f"logS={logS.mean()}±{logS.std()}")
        logSs.append(logS)

    stem = "_".join(likelihoods)
    suffix = "i" if single else ""
    np.save(f"{stem}_logZ{suffix}.npy", logZs)
    np.save(f"{stem}_logZH1{suffix}.npy", logZH1s)
    np.save(f"{stem}_logR{suffix}.npy", logRs)
    np.save(f"{stem}_logS{suffix}.npy", logSs)


if __name__ == "__main__":
    fire.Fire(main)
