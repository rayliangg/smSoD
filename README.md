# smSoD

**smSoD** (skew multidimensional split-on-demand) turns real-valued variables into discrete codes so ECGA can optimize them. It adaptively picks split points from the current samples, not at random, and targets high-dimensional, multimodal problems.

## Please cite

Che-Wei Liang and Tian-Li Yu, “Novel Discretization Scheme for Multidimensional Split-on-Demand on Real-Valued Optimization with High Multi-modality,” in *Proc. International Joint Conference on Computational Intelligence*, Springer, 2025, pp. 281–294.

```bibtex
@inproceedings{liang2025novel,
  title={Novel Discretization Scheme for Multidimensional Split-on-Demand on Real-Valued Optimization with High Multi-modality},
  author={Liang, Che-Wei and Yu, Tian-Li},
  booktitle={International Joint Conference on Computational Intelligence},
  pages={281--294},
  year={2025},
  organization={Springer}
}
```

## Usage

Needs Linux and a C++17 compiler.

1. Put your problem in `objfun.h`, and set `globalMinimum` to its lowest possible value.
2. Build and run:

```bash
make
./main --m 50 --k 2 --pop 50 --seed 1
```

| Option | Meaning | Default |
|---|---|---|
| `--m` | number of subproblems | 5 |
| `--k` | variables per subproblem (1 to 128) | 2 |
| `--pop` | population size (8 or more) | 200 |
| `--seed` | random seed | random |
| `--out` | output csv file | `../mk.csv` |

Each run lasts 2000 generations and adds one line to the csv file. `error` is the best fitness in the last population minus `globalMinimum`. Other settings are in `parameter.cpp`.

Each run uses all your CPU cores (OpenMP). To run more than one at a time, set `OMP_NUM_THREADS=1` so each run uses just one core.

## GPU version

You need Linux, an NVIDIA GPU, and the CUDA toolkit (`nvcc`). Every mpm pair is scored on the GPU; the rest of the program runs on all your CPU cores. If there is no GPU, the program stops with an error.

```bash
make gpu
./main_gpu --m 200 --k 2 --pop 50 --seed 1
```
