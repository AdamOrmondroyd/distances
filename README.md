# distances

A hand-rolled flexknot dark energy analysis: background distances, BAO and SN
likelihoods, PolyChord, and tension statistics. Archived on
[Zenodo](https://zenodo.org/records/15025604); later superseded by
[jesi](https://github.com/AdamOrmondroyd/jesi).

## Setup

```bash
python -m venv .venv
.venv/bin/pip install ../PolyChordLite   # PolyChordLite first (not on PyPI)
.venv/bin/pip install <the dependencies in pyproject.toml>
cobaya-install bao.desi_2024_bao_all sn.pantheonplus sn.desy5 -p ../clik_installs/desi
```

DESI DR2 data is in `desidr2/`.

## Use

- `python desidr2_des5y.py <n>` etc.: run PolyChord, chains to `chains/`
- `python tension.py <n> desidr2 des5y --single --chains <dir>`: tension statistics (`.npy`)
- `python plot.py <preset>`, `python plot_tension.py <preset>`: figures, see the presets at the bottom of each

Paper 3 ([arXiv:2509.13220](https://arxiv.org/abs/2509.13220)) chains are on
Zenodo in the jesi layout these scripts read.
