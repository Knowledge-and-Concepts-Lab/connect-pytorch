# (f) Simulating brain damage in a feed-forward network: semantic dementia

Trains the Rumelhart network exactly as in tutorial (a), then damages it with `connect.damage` to show the pattern of
semantic dementia (Rogers & McClelland, 2004): specific names are lost before basic and general names, and distinctive
properties before shared ones, with few false alarms.

- **Part 1** damages the plain PyTorch model: one lesion (weight noise on the item-to-representation weights), how
  `undo` and `with` blocks work, then `damage.sweep` over noise levels (20 repeats each) and over removed connections.
  With noise sd 4, the network keeps every general and basic name but loses the specific names of half the items.
- **Part 2** shows why removing *units* from a plain PyTorch model is not straightforward (the `item_rep` layer's
  output is a net input, so "removed" sigmoid units sit at 0.5), rebuilds the same network as a CONNECT network with
  instant groups, copies the trained weights into it (outputs agree to about 1e-9), and removes units properly.
  Removing item representation units gives the specific-to-general gradient; removing hidden units impairs all levels
  much more evenly.

| File | What it is |
| --- | --- |
| `rumelhart_damage.ipynb` | The complete notebook, with results |
| `rumelhart_damage_exercise.ipynb` | The "try it yourself" version: the knowledge measures, the noise sweep and the CONNECT network are left for you to write |
| `rumpats.csv` | The training patterns (the same file as in tutorial (a)) |

The notebook runs in about a minute. There was no TensorFlow version of this tutorial.
