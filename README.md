# CONNECT

**Contemporary Neural Networks for Engaging Cognitive Theory**: tools and tutorials for building
neural network models of cognition in PyTorch.

CONNECT is for researchers and students who want to:

- build continuous-time, fully recurrent networks from named groups of units and the projections between them;
- simulate brain damage in any trained model by lesioning weights, silencing units, cutting projections or adding
  noise, all reversible and reproducible;
- work through a tutorial series, from feed-forward networks to damage in recurrent attractor networks.

> **Status:** early development. The core `Network`, the losses, damage (`connect.damage`), the PMSP and
> hub-and-spokes models and the PMSP materials are in place. Tutorials (0) and (a)–(g) are drafted.

## Tutorials

| Part | Topic | Status |
| --- | --- | --- |
| (0) | Python for PyTorch: classes, `__init__`, `self` and the PyTorch workflow, for readers new to them | [draft](tutorials/0-python-for-pytorch/) |
| (a) | Feed-forward networks: the Rumelhart model of semantic cognition | [draft](tutorials/a-feed-forward/) |
| (b) | Simple recurrent networks: the n-back task | [draft](tutorials/b-simple-recurrent/) |
| (c) | Deep convolutional networks for image classification | [draft](tutorials/c-dcnn/) |
| (d) | Continuous-time recurrence: spelling words over time | [draft](tutorials/d-continuous-time/) |
| (e) | Fully recurrent continuous-time models: PMSP and hub-and-spokes; introduces the CONNECT library | [draft](tutorials/e-fully-recurrent/) |
| (f) | Damage in a feed-forward model: the Rumelhart network and semantic dementia | [draft](tutorials/f-damage-feed-forward/) |
| (g) | Damage in recurrent models: semantic dementia in the hub-and-spokes model; surface and phonological dyslexia in PMSP | [draft](tutorials/g-damage-recurrent/) |

Each tutorial is a Jupyter notebook that runs in Google Colab, with a "try it yourself" version that leaves the code
for you to write.

The tutorial website (source in [`website/`](website/)) shows every notebook with its results, with buttons to open it
in Colab. No experience with TensorFlow/Keras is assumed; notes marked **For Keras users** compare the two.

## Development setup

```bash
conda env create -f environment.yml
conda activate connect
pip install -e . --no-deps
pytest --nbmake tutorials tests
```

After editing a tutorial notebook, rerun it and regenerate its exercise version:

```bash
python tools/execute_notebooks.py tutorials/a-feed-forward/rumelhart_network.ipynb
python tools/make_exercises.py tutorials/a-feed-forward/rumelhart_network.ipynb
```

## Background

CONNECT succeeds the TensorFlow [connectionist](https://pypi.org/project/connectionist/) package and the lab's
TensorFlow tutorials. It is a rewrite in PyTorch, not a port.

## License

MIT. See [LICENSE](LICENSE).
