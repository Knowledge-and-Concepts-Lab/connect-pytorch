# CONNECT

**Contemporary Neural Networks for Engaging Cognitive Theory**: tools and tutorials for building
neural network models of cognition in PyTorch.

CONNECT is for researchers and students who want to:

- build continuous-time, fully recurrent networks from named groups of units and the projections between them;
- simulate brain damage in any trained model by lesioning weights, silencing units, cutting projections or adding
  noise, all reversible and reproducible;
- work through a tutorial series, from feed-forward networks to damage in recurrent attractor networks.

> **Status:** early development. The library API is not yet implemented. The first tutorial, a feed-forward model of
> semantic cognition, is under way.

## Tutorials

| Part | Topic | Status |
| --- | --- | --- |
| (a) | Feed-forward networks: the Rumelhart model of semantic cognition | in progress |
| (b) | Simple recurrent networks: the n-back task | planned |
| (c) | Deep convolutional networks for image classification | planned |
| (d) | Continuous-time recurrence, first step | planned |
| (e) | Fully recurrent continuous-time models: PMSP and hub-and-spokes | planned |
| (f) | Damage in a feed-forward model | planned |
| (g) | Damage in a recurrent model | planned |

Each tutorial is a Jupyter notebook that runs in Google Colab, with a "try it yourself" version that leaves the code
for you to write.

## Development setup

```bash
conda env create -f environment.yml
conda activate connect
pip install -e . --no-deps
pytest
```

## Background

CONNECT succeeds the TensorFlow [connectionist](https://pypi.org/project/connectionist/) package and the lab's
TensorFlow tutorials. It is a rewrite in PyTorch, not a port.

## License

MIT. See [LICENSE](LICENSE).
