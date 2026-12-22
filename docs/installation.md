# Installation

## Requirements

- Python 3.12+
- `numpy`
- `scipy`
- `numba`
- `healpy`
- `tqdm`

## From source

```bash
git clone https://github.com/mjlarson/kingmaker.git
pip install ./kingmaker
```

To use `KingPSFFitter.plot_fit` or run the example notebooks, also install
matplotlib:

```bash
pip install "./kingmaker[plot]"
```

## Development install

To install with testing and linting tools:

```bash
pip install -e "./kingmaker[dev]"
```
