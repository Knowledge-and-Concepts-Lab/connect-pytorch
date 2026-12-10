# (g) Simulating brain damage in fully recurrent networks

Damages the two fully recurrent networks of tutorial (e).

- **Part 1: the hub-and-spokes model** (16 items, visual, verbal-descriptor and name spokes, trained as in (e)).
  - Removing hub units gives semantic dementia in every modality at once: specific names are lost before basic and
    general names, whether the item is seen or described in words, and item-level features are lost first
    when the network "draws" an item from its name.
  - Noise on the hub's incoming weights slows naming before it makes it wrong (the specific names the network still
    gets right arrive later), and the errors are mostly other members of the same category, or the basic name only.
  - Removing the connections between the visual spoke and the hub gives modality-specific deficits instead: from the
    visual spoke to the hub, only naming from vision suffers; from the hub to the visual spoke, only producing an
    item's appearance.
- **Part 2: the PMSP reading model, trained on the original words** (downloaded by `connect.datasets.load_pmsp()`).
  Following PMSP simulation 4, the network is trained with a growing semantic input to the phonological units (a
  CONNECT soft input) and weight decay, so that semantics takes over part of the work.
  - Weakening the semantic input gives surface dyslexia: low-frequency exception words fail first, then
    high-frequency ones, while regular words and nonwords are spared, and almost all errors are regularizations.
  - Removing semantics at different points in training gives milder (like patient MP) or more severe (like KT)
    surface dyslexia: the phonological pathway relies more on semantics the longer it trains.
  - Without semantics, a few high-frequency *regular* words are misread too (*did* read like *died*, *stop* with the
    vowel of *stow*). The notebook shows why: the semantic input grows with frequency, so the phonological pathway
    leans on it most for common words, and consistent words come to show a reversed frequency effect over training;
    the words that fail are those with close neighbours that have another vowel.
  - Adding noise to the phonological pathway with semantics intact gives phonological dyslexia: nonwords fail before
    words.

| File | What it is |
| --- | --- |
| `recurrent_damage.ipynb` | The complete notebook, with results |
| `recurrent_damage_exercise.ipynb` | The "try it yourself" version: the naming and feature measures and the PMSP training loop are left for you to write |

The notebook runs in about 4 minutes. There was no TensorFlow version of this tutorial.
