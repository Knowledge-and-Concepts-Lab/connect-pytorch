# CONNECT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25201097.svg)](https://doi.org/10.5281/zenodo.25201097)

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

## How to cite

If you use CONNECT in published work, please cite it:

> Rogers, T. T. (2026). *CONNECT: Contemporary Neural Networks for Engaging Cognitive Theory* (Version 0.0.1)
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25201097

```bibtex
@software{Rogers_CONNECT_2026,
  author    = {Rogers, Timothy T.},
  title     = {{CONNECT}: Contemporary Neural Networks for Engaging Cognitive Theory},
  year      = {2026},
  version   = {0.0.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25201097},
  url       = {https://doi.org/10.5281/zenodo.25201097}
}
```

This DOI always points to the latest version; each release also has its own DOI, listed on the
[Zenodo record](https://doi.org/10.5281/zenodo.25201097), for citing the exact version you used. The same information is in
[CITATION.cff](CITATION.cff); GitHub's **Cite this repository** button (on the repository
page) gives it in APA and BibTeX. If you use one of the ready-made models, please also cite the paper that introduced
it: Plaut, McClelland, Seidenberg and Patterson (1996) for `connect.models.pmsp`, and Rogers et al. (2004) for
`connect.models.hub_and_spokes`.

## Acknowledgements

CONNECT is derived from [connectionist](https://github.com/JasonLo/connectionist), a TensorFlow toolbox for
cognitive neural network models developed by Jason Lo with Tim Rogers, and from the lab's TensorFlow tutorials built
on it. CONNECT is a rewrite in PyTorch rather than a port, but its approach to continuous-time networks comes from
that earlier work.

## License

MIT. See [LICENSE](LICENSE).
