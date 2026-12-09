# CONNECT (connect-pytorch)

PyTorch library and tutorial series for continuous-time, fully recurrent networks and damage simulations in
cognitive modelling. It succeeds the TensorFlow `connectionist` package (`C:\Github\connectionist`), which is a design
reference only: do not port its code.

- Design document: https://claude.ai/artifact/NYr2stDT8TDKUgZ44jEfNT (a Claude Doc; read it with the docs tools).
- Distribution name `connect-pytorch`; import name `connect`; brand name CONNECT.
- The step size is called `dt`, not `tau`. Updating is synchronous by default, with an `update="async"` option.
- Tutorials (a)–(c) use plain PyTorch, not this library. The TensorFlow originals are in
  `C:\Github\lab-website\content\tutorials\tensorflow\`.
- Environment: conda env `connect` (`environment.yml`). Run tests with `pytest`, and notebooks with
  `pytest --nbmake tutorials`.
