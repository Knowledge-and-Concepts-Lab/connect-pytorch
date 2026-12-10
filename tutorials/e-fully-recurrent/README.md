# (e) Fully recurrent networks: PMSP and hub-and-spokes

The first tutorial that uses the CONNECT library.

## `pmsp_reading.ipynb`: reading aloud with an attractor network

Builds the attractor network of Plaut, McClelland, Seidenberg and Patterson (1996), simulation 3 (orthography → hidden
↔ phonology, with phonology connected to itself), first group by group with `connect.Network` and then with
`connect.models.pmsp`. It introduces clamped inputs, traces, NaN targets (error only once the network has had time to
settle) and frequency-weighted losses.

- **Part 1–2, a made-up language** of 200 consonant-vowel-consonant words, crossing frequency (high/low) with
  regularity (the vowel letter's short vowel, or the long vowel for exceptions). The network learns regular words
  first and low-frequency exceptions last; settling time at a small `dt` shows the frequency × regularity interaction
  (1.07, 1.18 for high/low-frequency regular words; 1.25, 1.55 for exceptions); and nonwords are mostly read
  regularly, with analogy readings for nonwords that share a body with a trained exception.
- **Part 3, the original PMSP words** (2,998 words, 105 grapheme and 61 phoneme units), downloaded from David Plaut's
  website by `connect.datasets.load_pmsp()`. The full-size model reaches 99% correct in 200 epochs and shows the
  interaction on the Taraban and McClelland (1987) words, with regular-inconsistent and ambiguous words in between.

| File | What it is |
| --- | --- |
| `pmsp_reading.ipynb` | The complete notebook, with results |
| `pmsp_reading_exercise.ipynb` | The "try it yourself" version: building the network, the targets, training and the settling-time measure are left for you to write |

The made-up language trains in about a minute; part 3 takes about 5 minutes on a laptop CPU and needs an internet
connection the first time (about 1 MB).

There was no TensorFlow version of this tutorial. Notes:

- The PMSP files belong to David Plaut and are not in this repository: `load_pmsp` downloads
  `xerion-3.1-nets-share.tar.gz` from https://www.cnbc.cmu.edu/~plaut/xerion/ and caches it in `~/.cache/connect`
  (or `$CONNECT_DATA`). The architecture follows the simulation 3 network file in the same place
  (`xerion-3.1-nets-PMSPsim3-attr.tar.gz`), which also contains Plaut's trained weights.
- Training differs from the paper's (gradient descent with momentum for 1,900 epochs, weight decay, a zero-error
  radius of 0.2): it uses Adam, which is much faster. Nonword accuracy is scored only against the rule-based
  pronunciation in the file; PMSP also accepted pronunciations consistent with a word with the same body.
- Settling time is the first time at which the mean absolute change in phonological activation, per unit of time,
  falls below 0.01, with `dt = 0.05`.
- The made-up language gave the same pattern of settling times with seeds 1 and 2 (and with a low-frequency weight of
  0.4); with only 600 epochs the low-frequency exceptions are not yet learned and the interaction does not appear.

## `hub_and_spokes.ipynb`

Planned.
