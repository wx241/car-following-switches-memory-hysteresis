# Car-following models: switches, memory and hysteresis

This repository holds the code of the experiments in the paper "On the Structural Origin of Gradient Failure in
Calibrating Car-Following Models: Regime Switches, Memory, and Hysteresis", by Wuping Xin.

A car-following model computes how a driver follows the vehicle ahead, the leader. Calibration searches for the
parameters with which the model best reproduces a recorded follower. The calibration objective is the score of that fit.
Its gradient says how the score changes with each parameter, and automatic differentiation computes the gradient by
applying the chain rule to every operation of the code.

Many car-following models switch between driving regimes at thresholds, and some store a value, such as the last
acceleration, from one time step to the next. The experiments measure two effects of these operations:

- The objective can jump when a parameter changes by a tiny amount, and the gradient does not show the jump.
- Behind a leader at a steady speed, a follower may be able to rest at many spacings and not only at one. Its spacing at
  a given speed then depends on whether it was slowing down or speeding up. This is hysteresis, and a plot of spacing
  against speed shows it as a loop.

Hysteresis does not by itself make the gradient fail. One experiment calibrates four simple models, called rules. In
each, the follower keeps its speed over the same range of spacings, so all four have the same hysteresis loop. They
differ in the acceleration outside the range. Calibration by the gradient recovers the width of the range best in the
two rules whose acceleration starts from zero at the edges of the range.

## What can be reproduced

The repository holds no recorded data, so the numbers that rest on recorded drivers need the datasets from their owners.
The scripts here cut the datasets of Interstate 80, of the Arizona experiments and of the platoon of 25 cars into the
files that the programs read. For the first two, the folder `checksums` shows whether these files are those of the
study. The library and the tests need no recorded data. Most programs read episode files, which can be made from any
trajectory data, as the section on data says.

## Folders

| Folder | Contents |
|---|---|
| `include/car_following` | The library. It simulates a model behind a recorded leader, scores the result, and computes the gradient of the score |
| `include/car_following/models` | The models |
| `src` | The programs of the experiments |
| `python` | The scripts that prepare inputs, analyze outputs and draw figures, and their tests |
| `tests` | The tests of the library and of the program `rate_test` |
| `checksums` | The checksums of the episodes of Interstate 80 and of the Arizona experiments |

Each program and script states its purpose, its command line and its files in the comment at its head.

## Models

The files are in `include/car_following/models` unless another file is named.

| Model | File |
|---|---|
| Constant acceleration | `const_accel.hpp` |
| Intelligent driver model, and a variant with an added switch | `idm.hpp`, `idm_step.hpp` |
| Full velocity difference model, and two variants with one and two parameters fixed | `fvdm.hpp` |
| Gazis, Herman and Rothery | `gazis_herman_rothery.hpp` |
| Gipps | `gipps.hpp` |
| Helly | `helly.hpp` |
| Newell (2002) | `newell.hpp` |
| Ni's longitudinal control model | `ni.hpp` |
| Optimal velocity model with a hyperbolic tangent | `optimal_velocity.hpp` |
| Wiedemann 99 in its base formulation, and a version with smoothed thresholds | `w99.hpp`, `w99_blend.hpp` |
| Wiedemann 99 as in SUMO, an open-source traffic simulator, and a version with smoothed thresholds | `w99_sumo.hpp`, `w99_sumo_blend.hpp` |
| Wiedemann 99 as in SUMO, without its stored acceleration | `w99_sumo.hpp`, with the setting `w99_sumo_memoryless` |
| Wiedemann 99 in the equations of Chaudhari and colleagues (2022) | `w99_chaudhari.hpp` |
| Wiedemann 99 as in SUMO, using only the sign of the stored acceleration | `src/rate_test/models.hpp` |
| Wiedemann 99 with the following rule that Chaudhari and colleagues propose | `src/rate_test/models.hpp` |
| Optimal velocity model with a linear function | `src/rate_test/models.hpp` |
| A rule with a synchronization distance, adapted from Kerner and colleagues (2002) | `src/rate_test/models.hpp` |
| A rule with two curves of speed against spacing, adapted from Newell (1962) | `src/rate_test/models.hpp`, `spacing_band.hpp` |
| Three rules that keep the speed between the same two curves and accelerate differently elsewhere | `spacing_band.hpp` |
| The timid driver of Laval and Leclercq (2010) | `src/rate_test/models.hpp` |

The four rules of the experiment on learning are the rule adapted from Newell, the same rule with a jump of the
acceleration at the edges of the range, a push that grows with the distance from the range, and a push of full strength.
In `spacing_band.hpp` they are named `newell`, `newell_jump`, `gradual_push` and `sudden_push`, in this order.

## Build

The code has been built and tested on 64-bit Windows with GCC 16.2. It uses features of C++26 that need a recent
compiler, among them reflection and contracts. The programs need a processor with AVX2 and FMA instructions. The
compiler that was used comes from WinLibs, https://winlibs.com. Unpack it, add its folder `bin` to the PATH, and check
that `g++ --version` prints 16.2 or later.

Each program is built by its own script, which puts it into the folder `build` and does not run it. Open PowerShell in
the folder of this file. For example, this builds the tests of the library and the programs `refine_test` and
`rate_test`:

```
.\build_tests.bat
.\build_refine_test.bat
.\build_rate_test.bat
```

The other programs are built by `build_switch_check.bat`, `build_scan_figure.bat`, `build_mechanism_test.bat`,
`build_second_test.bat` and `build_synth_episodes.bat`. Three libraries that the Python scripts load are built by
`build_grad_lib.bat`, `build_scalar_replay_lib.bat` and `build_band_lib.bat`. The builds of `rate_test` and of the tests
print a warning about mismatched allocation functions from the compiler's own library, which can be ignored.

The scripts in `python` were run with Python 3.14, NumPy 2.4, SciPy 1.17, pandas 3.0 and Matplotlib 3.10:

```
python -m pip install numpy scipy pandas matplotlib
```

## Test

The tests use data made up in the code. The tests of the library can take more than half an hour, and the others take
seconds to minutes. Each prints its result, and a test that passes ends with exit code 0.

```
.\build\tests.exe
.\build\refine_test.exe --self-test
python python\test_analyze_refine.py
python python\test_rate_test.py new_folder build\rate_test.exe
```

The programs `mechanism_test`, `scan_figure`, `second_test` and `switch_check` have the option `--self-test` too. The
other tests of the scripts are the files `python\test_*.py`, and they need no arguments. The file `test_band.py` needs
`build\band_lib.dll`, and `test_band_fit.py` needs it and `build\grad_lib.dll`. The file `test_gradient_episodes.py`
skips some tests if `build\grad_lib.dll` is missing. The last command above needs `rate_test.exe`, and it creates
`new_folder`, which must not exist yet.

## Experiments

A comparison is a test in the code of a model, such as whether the spacing is below a threshold. The stored acceleration
is the value that some models keep from one time step to the next.

| Question | Program | Analysis |
|---|---|---|
| At which comparisons does the speed or the acceleration that a model computes jump? | `switch_check` | `summarize_run.py` |
| What does the objective look like along one parameter? | `scan_figure` | `plot_scan_figure.py` |
| How do the jumps of the objective change when the time step is made smaller? | `refine_test` | `analyze_refine.py`, `analyze_refine_limits.py` |
| Does the stored acceleration cause a jump of the objective? | `mechanism_test` | `analyze_mechanism.py`, `analyze_mechanism_pooled.py` |
| How does a simulated follower cross a threshold? | `second_test` | `analyze_second.py` |
| At which spacings can a follower rest, and which hysteresis loops does it trace? | `rate_test` | `analyze_rate_test.py`, `analyze_rate_steps.py` |
| What does automatic differentiation return? | `gradient_experiment.py`, which loads `grad_lib` and `scalar_replay_lib` | `analyze_gradient.py`, `analyze_gradient_misses.py` |
| Can calibration recover known parameters? | `synth_episodes`, then `recovery_experiment.py`, which loads `grad_lib` | `analyze_recovery.py` |
| Can a gradient learn the parameters of a rule with hysteresis? | `band_experiment.py`, which loads `band_lib` | `analyze_band.py` |
| Does a search with the gradient fit recorded speeds as well as one without it? | `band_fit_experiment.py`, which loads `band_lib` and `grad_lib` | `analyze_band_fit.py` |

This example runs one experiment and its analysis. The folder `episodes` and the list `ids.txt` are described in the
next section. The folder `run\test` receives the results. The second command runs `analyze_refine.py`, whose report goes
into the folder `run\analysis`, and records the checksums of the files in `run\run_record.txt`:

```
.\build\refine_test.exe --episodes-dir episodes --episode-ids ids.txt --out-dir run\test --threads 8
python python\run_refine_analysis.py run --episode-ids ids.txt
python python\analyze_refine_limits.py run run\limits
```

Some steps need more than this:

- `rate_test` reads a file of parameters that `rate_test_vectors.py` writes. Its part 1 puts each model behind a leader
  at a constant speed, and its part 2 behind a leader whose speed varies slowly. They need no episodes. Its parts 3 to 6
  use recorded drivers, and need them. Part 5 also needs a file of groups, with the header `group,episode` and one row
  for each episode. The study has not run parts 5 and 6, so it has no such file.
- `summarize_run.py` reads one folder that holds the output of `switch_check` in the folder `check` and the output of
  `scan_figure` in the folder `scan`.
- `second_test` reads a list that `analyze_second.py --extract-straddle` makes from the output of `refine_test`. That
  script also requires the file `run_record.txt` that `run_refine_analysis.py` writes in the example above.
- `gradient_experiment.py` needs a folder that holds the listed episodes and no others.

## Data

An episode is one recorded stretch of one follower behind one leader. It is kept in a binary file `episode_NNNN.bin`,
where `NNNN` is its number. The head of `include/car_following/episode.hpp` describes the format, and any trajectory
data can be written in it. A program also reads a text file with the numbers of the episodes to use, one on each line,
in increasing order. The head of `include/car_following/episode_list.hpp` describes it. The episodes must have 10 frames
per second. Only `refine_test` also takes 30. The program `synth_episodes` names its files `synthetic_NNNNN.bin`.

The datasets of the study are the reconstructed Interstate 80 data, the Arizona ring experiments, highD, I-24 MOTION,
and the platoon and ring experiments of Jiang, Zheng and colleagues. All are available from their owners. The programs
in this repository read recorded episodes from these three:

- The reconstructed Interstate 80 data of Montanino and Punzo, http://www.multitude-project.eu/exchange/101.html. Their
  terms forbid redistribution.
- The Arizona ring experiments of Wu and colleagues, described in Transportation Research Part C, volume 99, pages 82 to
  109 (2019), https://doi.org/10.1016/j.trc.2018.12.012. Their licence is Creative Commons Attribution-ShareAlike 3.0.
  The dataset is at https://hdl.handle.net/1803/9358, and its archive `ARED.zip` at
  https://ir.vanderbilt.edu/bitstreams/5510ec8b-7ea9-4567-b763-d48a1d6b4556/download. The episodes of the study are not
  in this repository, and `python\make_episodes.py` makes them from the archive.
- The platoon of 25 cars of Jiang and colleagues, described in PLoS ONE, volume 9, article e94351 (2014),
  https://doi.org/10.1371/journal.pone.0094351. The data may not be redistributed.

`python\make_episodes.py` cuts the first two datasets into the episodes of the study. The head of the script gives the
rules by which it selects and cuts them. The folder `checksums` holds the checksum of each of the 1,340 episodes of
Interstate 80 and the 1,342 of the Arizona experiments. With `--expected`, the script writes the episodes only if every
one of them has its checksum, so they are the episodes of the study, byte for byte:

```
python python\make_episodes.py interstate-80 --source "DATA (NO MOTORCYCLES).txt" --out-dir i80 --expected checksums\interstate-80.txt
python python\make_episodes.py arizona --source ARED.zip --out-dir arizona --expected checksums\arizona.txt
```

The script also writes the list of the episode numbers, `episode_ids.txt`, and the checksums, `SHA256SUMS.txt`.

`python\convert_arizona_30hz.py` makes episodes at 30 frames per second from the same archive and from the Arizona
episodes that `make_episodes.py` writes. It asks for the SHA-256 checksum of the archive and of the file
`SHA256SUMS.txt` beside those episodes:

```
python -I python\convert_arizona_30hz.py --raw-zip ARED.zip --raw-sha256 decdb2429a6e812c1a657671939becde31f252c78cd246a952bb4ad2dad54f23 --episodes-10hz arizona --episodes-10hz-sha256 913f990b24ed377e2561332cddf2a7faaa97b47f755d51c9c8dd0ba83b7b7a2f --out-root arizona-30hz
```

`python\jiang_reader.py` makes episodes from the three spreadsheets of the experiment of Jiang and others with a platoon of
25 cars, which their authors provide. It writes the whole episodes and their cruise parts, each at several lengths of a
car, and a report. It needs the package `xlrd`. The data may not be redistributed, and neither may the episodes.

## Licence

The code is available under the Eclipse Public License 2.0, in the file `LICENSE`. The file `NOTICE` names the programs
from which parts of the code are adapted, and their licences. They are Eclipse SUMO, which is available under the same
licence, w99-demo, and xsimd with its sources.
