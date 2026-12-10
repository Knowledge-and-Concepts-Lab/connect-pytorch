# (d) Continuous-time recurrent networks: spelling words over time

Shows how a continuous-time unit integrates its input, and what the time step `dt` means, then builds a small network
in plain PyTorch whose 5 continuous-time hidden units learn to spell 20 three-letter words over 30 ticks from a static
word input. The analyses decode the winning letter at each tick, plot letter and hidden-unit activations over time,
trace hidden-state trajectories with PCA, and measure directly how the hidden states group by first letter, vowel and
last letter over time (the PCA plot alone suggests a misleading answer). A final section runs the trained network
with a different `dt` and for longer than it was trained.

| File | What it is |
| --- | --- |
| `continuous_speller.ipynb` | The complete notebook, with results |
| `continuous_speller_exercise.ipynb` | The "try it yourself" version: the explanations, with the data, model, training and plotting code left for you to write |

The notebook runs in under a minute.

Adapted from the lab's TensorFlow tutorial, which used the `TimeAveragedRNN` layer from the old `connectionist`
package. Differences from the original:

- The continuous-time update is written out as a loop, like the SRN in tutorial (b).
- The update averages each unit's *net input* over time, net(t) = dt · input + (1 − dt) · net(t − 1), as planned for
  the CONNECT library. The old layer averaged activations instead.
- With this update, the original's SGD with learning rate 10 did not learn the task in 1000 epochs (it works with
  activation averaging). The notebook uses Adam with learning rate 0.01 for 3000 epochs instead. A check over 5 seeds
  each found the same time course of hidden-state grouping (first letter, then vowel, then last letter) with either
  update rule and with Adam or SGD, so these changes do not alter the network's solution.
