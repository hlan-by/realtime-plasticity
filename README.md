# Real-time plasticity

Companion code for Anton Hladkevich's book in progress about a network that learns while answering a stream of signals.

Run with Python 3.10 or later, from this directory:

```sh
python plasticity.py
python -m unittest -v
```

The example accepts a timestamped two-channel episode and immediately predicts an output spike in event time. Each episode has one asynchronous observer. It holds the activation trace until its exponential envelope falls to 5% of its peak. It then applies timing-dependent increments to the shared weights. A later response reads the latest committed version. A weak cue alone can acquire the ability to fire the output.

The demo submits 1,000 overlapping episodes. Half place the cue 10 ms before the output spike and half place it 10 ms after. The cue increments cancel. The driver reaches its upper bound. An in-process lock serializes updates; clipping occurs after each commit, so order can matter near a bound. Each submitted episode is a distinct local event. This version has no durable event delivery, shared membrane between episodes, structural rewiring, trained language model or hard real-time guarantee.

## Scientific basis

Timing-dependent plasticity in hippocampal cultures motivates the signed update. The symmetric amplitudes, time constant, bounds and observer lifetime here are explicit engineering choices. [Bi and Poo, 1998](https://pubmed.ncbi.nlm.nih.gov/9852584/)

New spine formation, weakening and elimination are separate experimental observations. They motivate later experiments with structural connectivity. [Kwon and Sabatini, 2011](https://pubmed.ncbi.nlm.nih.gov/21552280/) · [Oh, Hill and Zito, 2013](https://pubmed.ncbi.nlm.nih.gov/23269840/) · [Wiegert and Oertner, 2013](https://oertner.com/PDF/Wiegert2013.pdf)

## Next experiment

Compare the same base language model with and without additional training on episodes that include internal needs, actions and delayed outcomes. Add a shuffled-feedback control and match compute, token counts and episode splits. Test whether a state intervention changes the agent's choices on unfamiliar tasks without emotion words. Evaluate prediction of outcomes, appropriate action changes and retention after online learning. This tests functional analogues of sensation and affect.
