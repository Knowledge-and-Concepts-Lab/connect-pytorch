---
title: CONNECT
lede: Free tutorials and a PyTorch library for building neural network models of human cognition, from classic feed-forward networks to continuous-time attractor networks, and for simulating what happens to them after brain damage.
---

## What the tutorials are for

Neural network models have been central to theories of how people perceive, remember, read, speak and understand
the world, and of how these abilities break down after brain damage. The tools for building such models have changed
a great deal. Today most neural network research uses general-purpose deep-learning libraries such as PyTorch, which
are powerful and widely supported but are not designed with cognitive modelling in mind.

The CONNECT tutorials teach you to build cognitive models with these modern tools. They have three goals:

- **To build models yourself.** Each tutorial builds, trains and analyses a model step by step, in PyTorch, so that by
  the end you can adapt it to your own questions.
- **To understand what the models do.** The aim is not only to make a network run, but to look inside it: at the
  representations it learns, how they change during learning, how its activity unfolds over time, and why it behaves
  as it does.
- **To connect models to theory and data.** The models come from influential theories of semantic memory, reading and
  working memory, and the tutorials compare what they do with what people do, including people with brain damage.

The tutorials are for anyone who wants to learn: students, researchers and the curious, in psychology, neuroscience,
linguistics or computer science. You need some basic Python (variables, lists, loops and functions); the first
tutorial covers the rest of the Python you need. No experience with neural-network libraries is assumed. For those
familiar with TensorFlow/Keras, the tutorials explain similarities and differences throughout, in notes marked
**For Keras users**.

## The CONNECT library

Many classic models of cognition work differently from the networks that general-purpose libraries are built for.
Their units are organised into named groups (orthography, phonology, semantics) that send activation back and forth;
activity builds up gradually in continuous time and settles into stable states; and the time a network takes to
settle, or what it gets wrong after damage, is compared with people's reaction times and errors. CONNECT
(**Co**ntemporary **N**eural **N**etworks for **E**ngaging **C**ognitive **T**heory) adds these to PyTorch:

<ul class="feature-list">
<li><strong>Networks described, not coded</strong>Name the groups of units and say which are connected, in any
arrangement, including connections in both directions and within a group. CONNECT runs the network over time.</li>
<li><strong>Continuous time</strong>Units change gradually, with a step size <code>dt</code> you can change after
training. Inputs can be clamped or applied softly, for some ticks and not others, and every group's activity is
recorded over time.</li>
<li><strong>Losses for settling networks</strong>Targets can be left out (as <code>NaN</code>) wherever there should
be no error, for example before the network has had time to settle, and patterns or units can be weighted, for
instance by frequency.</li>
<li><strong>Simulated brain damage</strong>Remove units, cut connections, add noise to weights or weaken them, in any
PyTorch model. Damage is reversible and reproducible, and a single call sweeps over levels of severity.</li>
</ul>

A CONNECT network is an ordinary PyTorch model, so PyTorch's optimizers and everything else in PyTorch work with it.
It also comes with ready-made versions of two well-known models: the reading model of Plaut, McClelland, Seidenberg
and Patterson (1996), and a hub-and-spokes model of semantic memory (Rogers et al., 2004).

The early tutorials write everything out in plain PyTorch, so you can see how a network works step by step. The
library enters in tutorial (e), once you know what it is doing for you.

CONNECT is derived from [connectionist](https://github.com/JasonLo/connectionist), a TensorFlow toolbox for
cognitive neural network models developed by Jason Lo with Tim Rogers. CONNECT is a rewrite in PyTorch rather than a
port, but its approach to continuous-time networks comes from that earlier work.

## Quick start {#quick-start}

### Run the tutorials in your browser

The quickest way to start needs nothing installed:

<ol class="steps">
<li>Pick a tutorial from the <a href="#tutorials">list below</a>. If you are new to PyTorch, start with (0) or (a).</li>
<li>Click <strong>Open in Colab</strong>. The notebook opens in <a href="https://colab.research.google.com">Google
Colab</a>, a free service that runs Python in your browser. You need a Google account to run the code.</li>
<li>Run the cells one at a time, from the top, with Shift + Enter, and read along as you go. Tutorials that use
CONNECT install it in their first code cell.</li>
<li>To keep your changes, save a copy in your Google Drive (<em>File → Save a copy in Drive</em>).</li>
</ol>

## Install CONNECT on your own computer {#install}

To use CONNECT in your own projects, or to run the tutorials without Colab, install it on your computer. It works on
Windows, macOS and Linux.

<ol class="steps">
<li><strong>Get Python 3.10 or later.</strong> If you don't have it, the simplest route is
<a href="https://www.anaconda.com/download">Anaconda</a> or <a href="https://www.python.org/downloads/">python.org</a>.
Check your version by typing <code>python --version</code> in a terminal (on Windows, the Anaconda Prompt).</li>
<li><strong>Optionally, make a separate environment</strong> for CONNECT, so that it doesn't interfere with other
projects. With Anaconda: <code>conda create -n connect python=3.12</code>, then <code>conda activate connect</code>.</li>
<li><strong>Install CONNECT</strong> with pip. This also installs PyTorch and NumPy if you don't have them:
<pre><code>pip install git+https://github.com/Knowledge-and-Concepts-Lab/connect-pytorch</code></pre></li>
<li><strong>Install the packages the tutorials use</strong> for plotting and analysis, and JupyterLab to open the
notebooks:
<pre><code>pip install matplotlib pandas scipy scikit-learn torchvision jupyterlab</code></pre></li>
<li><strong>Check that it works:</strong> <code>python -c "import connect; print(connect.__version__)"</code> should
print the version number. Then download a tutorial notebook from its page, and open it with <code>jupyter lab</code>.</li>
</ol>

The tutorials run comfortably on an ordinary laptop, without a graphics card (GPU). If you have an NVIDIA GPU and want
to use it, install the matching version of PyTorch first, following the instructions at
[pytorch.org](https://pytorch.org/get-started/locally/), and then install CONNECT. To update CONNECT to the latest
version later, run
`pip install --force-reinstall --no-deps git+https://github.com/Knowledge-and-Concepts-Lab/connect-pytorch`.

### Check it works: a first CONNECT network

Here is a small attractor network that learns to fill in four patterns from half of each, and is then damaged. It
shows the main pieces of the library: groups and connections, clamped inputs over time, targets that apply only once
the network has settled, and reversible damage.

```python
import torch
import connect
from connect import damage, losses

torch.manual_seed(0)

# 10 visible units, connected in both directions with 20 hidden units
net = connect.Network(dt=0.2)
net.add_group('visible', 10)
net.add_group('hidden', 20)
net.connect('visible', 'hidden', bidirectional=True)

# Four patterns to store. Each trial clamps the first half of a pattern for 5 ticks, then lets the
# network run freely; over the last 5 of 20 ticks, every visible unit should show the whole pattern.
patterns = (torch.rand(4, 10) > 0.5).float()
inputs = torch.full((4, 20, 10), float('nan'))     # NaN = not clamped
inputs[:, :5, :5] = patterns[:, None, :5]
targets = torch.full((4, 20, 10), float('nan'))    # NaN = no target
targets[:, 15:] = patterns[:, None]

optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for epoch in range(300):
    trace = net(inputs={'visible': inputs}, ticks=20)   # activations of every group on every tick
    loss = losses.bce(trace['visible'], targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def accuracy():
    with torch.no_grad():
        out = net(inputs={'visible': inputs}, ticks=20).final('visible')
    return ((out > 0.5).float() == patterns).float().mean().item()

print(f'intact {accuracy():.0%}')

# Add noise to the hidden -> visible weights; the damage is undone when the block ends
with damage.weight_noise(net, sd=2.0, projections='hidden->visible', seed=1):
    print(f'damaged {accuracy():.0%}')
print(f'restored {accuracy():.0%}')
```

```text
intact 100%
damaged 80%
restored 100%
```

The tutorials explain each of these pieces in detail, starting with [the reading model in tutorial
(e1)](tutorials/e1-pmsp-reading/).

## How to cite {#cite}

If you use CONNECT in published work, please cite it:

<p class="citation">Rogers, T. T. (2026). <em>CONNECT: Contemporary Neural Networks for Engaging Cognitive
Theory</em> (Version 0.0.1) [Computer software]. Zenodo.
<a href="https://doi.org/10.5281/zenodo.25201097">https://doi.org/10.5281/zenodo.25201097</a></p>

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

This DOI always points to the latest version of CONNECT. Each release also has its own DOI, listed on the
[Zenodo record](https://doi.org/10.5281/zenodo.25201097), if you want to cite the exact version you used. The repository's **Cite this
repository** button on GitHub gives the citation in other formats. If you use one
of the ready-made models, please also cite the paper that introduced it:

- the reading model, `connect.models.pmsp`: Plaut, D. C., McClelland, J. L., Seidenberg, M. S., & Patterson, K.
  (1996). Understanding normal and impaired word reading: Computational principles in quasi-regular domains.
  *Psychological Review, 103*(1), 56–115. [doi:10.1037/0033-295X.103.1.56](https://doi.org/10.1037/0033-295X.103.1.56)
- the hub-and-spokes model, `connect.models.hub_and_spokes`: Rogers, T. T., Lambon Ralph, M. A., Garrard, P.,
  Bozeat, S., McClelland, J. L., Hodges, J. R., & Patterson, K. (2004). Structure and deterioration of semantic
  memory: A neuropsychological and computational investigation. *Psychological Review, 111*(1), 205–235.
  [doi:10.1037/0033-295X.111.1.205](https://doi.org/10.1037/0033-295X.111.1.205)
