# (b) Simple recurrent networks: the n-back task

Builds a simple recurrent (Elman) network in plain PyTorch, writing the loop over time steps out explicitly, and trains
it on the 2-back task. It then asks whether the network has learned the task or memorised its training sequences,
using hit and false-alarm rates, much longer test sequences, and a run with only 10 training sequences. Finally it
compares the SRN with an LSTM on 3-back: the LSTM memorises its training set, while the SRN learns the rule.

| File | What it is |
| --- | --- |
| `srn_nback.ipynb` | The complete notebook, with results |
| `srn_nback_exercise.ipynb` | The "try it yourself" version: the explanations, with the model-building and training code left for you to write |

The whole notebook takes about 5–10 minutes to run on a laptop CPU; most of that is the 3-back comparison at the end.

Adapted from the lab's TensorFlow tutorial of the same name.
