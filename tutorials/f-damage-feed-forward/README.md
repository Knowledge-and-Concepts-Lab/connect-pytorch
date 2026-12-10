# (f) Simulating brain damage in a feed-forward network: semantic dementia

Trains the Rumelhart network exactly as in tutorial (a), then damages it with `connect.damage` to show the pattern of
semantic dementia (Rogers & McClelland, 2004): specific names are lost before basic and general names, and distinctive
properties before shared ones, with few false alarms.

- **Part 1** damages the plain PyTorch model: one lesion (weight noise on the item-to-representation weights), how
  `undo` and `with` blocks work, then `damage.sweep` over noise levels (20 repeats each) and over removed connections.
  With noise sd 4, the network keeps every general and basic name but loses the specific names of half the items.
- **How often the network gets feedback.** Shows how to scale the error of particular patterns or output units with
  `nn.BCELoss(weight=...)` (and `unit_weight=` in CONNECT's losses), as a stand-in for presenting them less often.
  Using the extended training environment of Rogers & McClelland (2004) (21 items, 6 relations), it gives the
  general-name patterns 5% of the error and the five mammals' basic-name patterns 4 times as much, so that *dog* gets
  as much error per epoch as *bird* (the mammals have no specific names). Basic names are then learned first and are
  the most active in the healthy network (0.98, against 0.86 for general names), yet general names are by far the
  most robust to damage (70% correct at the heaviest noise, against 20% for basic names). The same pattern held with
  a second seed. A last section uses the attribute labels to show that properties shared by many items survive damage
  longer than distinctive ones (the canary keeps *can move* but loses *can sing*), and that coherence matters as well
  as number: *is red* (4 items from four categories) is lost sooner than *has wings* (the 4 birds), and under heavy
  damage is increasingly given to items that are not red.
- **Part 2** shows why removing *units* from a plain PyTorch model is not straightforward (the `item_rep` layer's
  output is a net input, so "removed" sigmoid units sit at 0.5), rebuilds the same network as a CONNECT network with
  instant groups, copies the trained weights into it (outputs agree to about 1e-9), and removes units properly.
  Removing item representation units gives the specific-to-general gradient; removing hidden units impairs all levels
  much more evenly.

| File | What it is |
| --- | --- |
| `rumelhart_damage.ipynb` | The complete notebook, with results |
| `rumelhart_damage_exercise.ipynb` | The "try it yourself" version: the knowledge measures, the noise sweep and the CONNECT network are left for you to write, with the error weighting |
| `rumpats.csv` | The training patterns (the same file as in tutorial (a)) |
| `rumext_output_pats.csv` | The extended training environment of Rogers & McClelland (2004): 126 patterns (21 items × 6 relations) by 53 attributes, with an `item` and a `query` column and a header naming each attribute |

The notebook runs in about two minutes. There was no TensorFlow version of this tutorial.
