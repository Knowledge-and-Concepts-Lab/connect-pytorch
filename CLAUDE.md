# CONNECT (connect-pytorch)

PyTorch library and tutorial series for continuous-time, fully recurrent networks and damage simulations in
cognitive modelling. It succeeds the TensorFlow `connectionist` package (`C:\Github\connectionist`), which is a design
reference only: do not port its code.

- Design document: https://claude.ai/artifact/NYr2stDT8TDKUgZ44jEfNT (a Claude Doc; read it with the docs tools).
- Network API, reviewed and approved by TR: `docs/design/network-api.md` (its decisions table is authoritative).
- Distribution name `connect-pytorch`; import name `connect`; brand name CONNECT.
- The step size is called `dt`, not `tau`. Updating is synchronous by default, with an `update="async"` option.
  Time-averaging integrates activations by default (`integrate="activation"`, as in LENS); `integrate="net"` is the
  alternative (PMSP). Units start at rest, f(0).
- Tutorials (a)–(d) use plain PyTorch, not this library; (d) writes the continuous-time loop out by hand and is the
  reference behaviour for the library's `Network`. The library is introduced in (e) (decided 2026-12-09). The TensorFlow originals are in
  `C:\Github\lab-website\content\tutorials\tensorflow\`.
- Environment: conda env `connect` (`environment.yml`; conda for Python, pip for packages, because conda's classic
  solver stalls on the full list). Interpreter: `C:\Users\ttrog\Anaconda3\envs\connect\python.exe`.
- Tests: `pytest --nbmake tutorials tests`. `tutorials/conftest.py` skips `*_exercise.ipynb`; cells tagged
  `skip-execution` (Colab-only, e.g. mounting Google Drive) are not run.

## Tutorial notebooks

- The complete notebook (`<name>.ipynb`) is the single source. It is committed with its outputs, because the lab
  website shows the complete notebook with results.
- After editing one, rerun it with `python tools/execute_notebooks.py <notebook>`, then regenerate the exercise version
  with `python tools/make_exercises.py <notebook>`. Never edit `*_exercise.ipynb` by hand.
- In the complete notebook, a code cell tagged `exercise` is blanked in the exercise version and replaced by the
  comment lines in its `exercise_hint` metadata.
- Seeds are fixed so results reproduce. Check the figures after any change to training settings: the Rumelhart
  network needs about 10,000 Adam epochs to learn all 36 attributes, and XOR gets stuck from about 1 seed in 5.
  The SRN notebook (b) takes 5-10 minutes; its 3-back SRN needs about 2,000 RMSprop epochs, and the LSTM there
  memorises its training set (that contrast is the point of the section, so recheck it after any change).
  The DCNN notebook (c) needs torchvision and downloads MNIST into `tutorials/c-dcnn/data/` (git-ignored).
  Tutorial (e) `pmsp_reading.ipynb` takes about 6 minutes; part 3 downloads Plaut's PMSP files via
  `connect.datasets.load_pmsp()` (cached in `~/.cache/connect`). Never commit those files: they are Plaut's, and the copyright notice on
  his paper pages says his works may not be reposted without permission. Its made-up language needs about 2,000 epochs for the low-frequency exceptions
  to be learned; the frequency × regularity interaction only appears once they are, so recheck it after any change.
  Tutorial (e) `hub_and_spokes.ipynb` takes about a minute; its progressive-differentiation plot and the
  general-before-specific naming order are the points of the notebook, so recheck them after any change.
  Tutorial (f) `rumelhart_damage.ipynb` trains the network of (a) (seed 1, 10,000 Adam epochs) and must keep the same
  data, class and training as (a); if (a) changes, change (f) to match.
  Tutorial (g) `recurrent_damage.ipynb` takes about 4 minutes (the PMSP training with semantics is most of it). It
  follows PMSP simulation 4 in an attractor network: sqrt(f + 2) error weights, semantic soft input
  S = g log(f+2) t / (log(f+2) t + k) with g = 3, k = 2000, and Adam with weight_decay=1e-4 (L2, not AdamW: decoupled
  decay does not give the error-vs-decay balance the division of labor depends on). With g = 5 the phonological
  pathway gives up even the high-frequency exceptions. Hub latency and error types use weight noise into the hub:
  removing hub units does not slow naming in this model.

## Tutorial narrative and website

- The tutorials are for anyone learning, not for a particular class: do not refer to a class, lecture or course.
- Do not assume the reader knows Keras. Comparisons with TensorFlow/Keras are optional asides marked
  **For Keras users:**, and every sentence must make sense to a reader who skips them.
- The Hugo website is in `website/` (see `website/README.md`). It reads the notebooks from `tutorials/` and shows their
  saved outputs. A new notebook needs a page in `website/content/tutorials/`.
