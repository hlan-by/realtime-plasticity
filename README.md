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

## Qwen coactivation experiment

Run from the repository root in an isolated Python 3.12 environment. The default run loads the public Qwen2.5-0.5B base checkpoint at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. The first run downloads approximately 1 GB of weights. The model runs on CPU in float32. [Official model card](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

```sh
python -m pip install -r requirements-qwen.txt
python -m unittest -v
python qwen_online.py
```

For offline use, supply the downloaded snapshot directory with `--local-model PATH`. Use repeated `--signal TEXT` arguments for successive signals on the same weights. A probe repeats the prompt before and after each update. It scores the permitted single-token responses ` A` and ` B`, normalizes over those two, and reports their probabilities and greedy choices. Probe passes are read-only. To retain the resulting model and tokenizer, pass `--save-model NEW_DIRECTORY`. The checkpoint contains the changed weights. Each new experiment starts a fresh event ledger and recalculates its weight bounds.

The model owner observes the last token at the final block's MLP down-projection. The top-left 64 × 64 block is fixed before any signal. Initially positive entries are eligible. An entry with input activation above 0.0001 and output activation above 0.0001 moves 5% of the remaining distance toward twice its initial weight. If only its input crosses threshold, the entry loses 0.5% of its current value. Other entries retain their values. These thresholds and bounds are engineering choices for a mechanism check.

A separate Python process waits for activation records and proposes operations on eligible coordinates. The model owner applies those operations to the current weights between decisions. It records each signal ID and resulting version in memory. The example verifies frozen replay and deliberately redelivers a proposal to check idempotence. The tests also exercise two proposals that observed the same earlier version. In this experiment a signal is one complete prompt. This online probe uses a fresh model and an in-memory ledger. The separate initial-training experiment below uses linked task outcomes.

The JSON output gives the observed and committed versions, numbers of operations and changed weights, maximum projection change, and the change in conditional action probability on replay. A change in that probability demonstrates propagation through the model. Estimating benefit to the task requires independent evaluation episodes and controls.

## Behavioral experiment

Compare the same base language model with and without additional training on episodes that include internal needs, actions and delayed outcomes. Add a shuffled-feedback control and match compute, token counts and episode splits. Test whether a state intervention changes the agent's choices on unfamiliar tasks without emotion words. Evaluate prediction of outcomes, appropriate action changes and retention after online learning. This tests functional analogues of sensation and affect.

## Initial training on linked transfers

On the frozen base model, learn a residual adapter between the final normalization and the vocabulary projection. Scoring uses two single-token answers. Each scene asks which Figure to inspect, then whether to approach or bypass it. A useful transfer moves the reserve toward its target. The environment supplies the remembered transfers and current reserve. Training pairs correctly linked and shuffled subsequent outcomes at three seeds. The tests hold out Figure pairs and replace the answer alphabet. A representation intervention shifts the final hidden vector along an estimated reserve direction and compares an equal-length orthogonal displacement.

Reproduce the CPU experiment with the Qwen dependencies above. The default loads the pinned public base. Supply its snapshot directory with `--local-model` for offline use.

```sh
python initial_training.py --output reproduced
python initial_training.py --weights experiments/initial-linked.safetensors --labels AB --prompt "Reserve low. Low needs a gain. High needs a loss. Last transfers: N3 +1, P5 -1. Inspect one. A: N3. B: P5. Answer:"
```

The two saved adapters correspond to seed 11. The report includes all scene texts, source permutations, scores at all three seeds, per-prompt probabilities from each trained adapter and SHA-256 digests for the saved weights. Both stages of a decision share one adapter. Their joint payoff and forced-choice accuracies are reported separately. [CPU measurements](experiments/initial-cpu.json)

## Signed plasticity and sparse growth

Run the chapter 4 experiment with the same Qwen dependencies and the published linked seed-11 adapter. Each prompt produces one local update in the stream. The experiment compares eight existing signed weights with eight new cross-block routes under three selection rules. All conditions share the calibration and test prompts. Only the order of the 96 stream presentations changes between seeds.

```sh
python plastic_growth.py --output growth-reproduced.json
```

For offline use add `--local-model PATH`. The two answer probabilities use the chapter 3 readout. The report gives the frozen baseline, the eight coordinates and signs for each layout, initial magnitudes or signed weights, bounds, and results on the 48 test prompts. Each event records the stream prompt index and two bit masks. Bit k selects entry k of that condition’s layout for strengthening or weakening. Each run starts from the original projection. New cross-block weights exist for that run and begin at zero. [CPU measurements](experiments/growth-cpu.json)

## Body interfaces and endocrine modulation

The [interface map](body_interfaces.json) covers eleven human organ systems at functional-group resolution, 43 fluids, secretions or related media, nervous routes and proposed robot operations. Each of the 187 numbered records from the reference endocrine list has its own source serial. Records include aliases, precursors, conjugates and neuropeptides. The independent index of 98 reviewed human protein accessions preserves processing products and related proteins. Organ, fluid and signal counts have different units. Source families describe representative routes, and absent receptor measurements are left open. Proposed robot operations have engineering provenance.

The register adapts S1 and S2 Data from Sender et al. (2026), including receptor annotations, source rows, assay context and source-file digests. Both supplementary datasets are CC BY 4.0. Human protein names and accessions are from the UniProt Consortium, also CC BY 4.0. Adaptations include functional groupings, Belarusian descriptions, alias links and interface assignments. [Primary study](https://doi.org/10.1371/journal.pbio.3003864) · [S1 Data](https://doi.org/10.1371/journal.pbio.3003864.s001) · [S2 Data](https://doi.org/10.1371/journal.pbio.3003864.s002) · [UniProt human hormone keyword query](https://www.uniprot.org/uniprotkb?query=%28organism_id%3A9606%29%20AND%20%28reviewed%3Atrue%29%20AND%20%28keyword%3AKW-0372%29) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

`organism.py` defines the body, reflex, drive and experience-memory interfaces. In `robot_feeding.py` a simulated coupling closes, a pump transfers material, and conversion of each metered portion later changes energy and tank level. A SQLite journal associates observations with the initiating action and separates them from weight commits. Each run uses a temporary session database. The test suite reopens the journal after abrupt process exit on either side of commit. The motor simulator keeps its own state in memory.

```sh
python robot_feeding.py
python hormonal_body.py
python qwen_online.py --hormone-profile experiments/plasticity-profile.json
python endocrine_stream.py
python endocrine_stream.py --neutral
```

The two Qwen entry points above accept `--local-model PATH`. The growth probe also accepts `--hormone-profile FILE`. A profile supplies normalized levels and receptor sensitivities for destination rows. Levels may be constant or supplied in presentation order. The unmodulated default preserves the previous rule. At each signal, the agent stores a snapshot and separate strengthening and weakening gains. The owner applies the bounded update once to the current weights. A missing receptor contributes zero to the gain adjustment. Aliases use their canonical signal ID. All coefficients in the example profile are experimental.

The two-pool example tests insulin-like storage and glucagon-like release. The four-presentation Qwen probe uses a constructed tank-overfill proxy to drive an h055-labelled plasticity channel. This assignment and its time course are engineering settings. The scripted pump acts through the reflex; the Qwen choices in this experiment are readouts. [Robot outcomes](experiments/robot-feeding.json) · [Static and body-driven Qwen results](experiments/endocrine-cpu.json)

## Choice under memory and body-state interventions

The chapter 6 probe scores the first pump or stop decision from a reset simulator state. Four cartridge names occur with both yields across two layouts. Each trial has a matched observation, four balanced memory permutations and a masked-memory condition. For each of three prompt sets the evaluator scores 64 trial configurations. The trained readouts are the saved linked and shuffled seed-11 adapters. No fitting takes place during evaluation.

```sh
python affect_choice.py --output affect-choice-reproduced.json
```

For offline use add `--local-model PATH`. The report records 288 prompts, the mapping from trials to model inputs, the two-token decisions and the effects of three activation interventions. On the new names at fee 6, all three readouts chose A under both action mappings. With linked memory each earned −7 on average, compared with 0 for stopping and +1.75 for choosing the more valuable action in each state. [CPU measurements](experiments/affect-choice-cpu.json)

## Delayed learning and retention in a changing stream

The chapter 7 experiment adds a bounded 896-weight motor readout to the frozen linked seed-11 adapter. Each four-contact block records greedy choices before releasing any measured pump outcomes. A fixed pump contact supplies feedback for every cue, including those the model would have bypassed. Two cartridge yields reverse after block 12. The two unchanged cues then receive read-only probes. The report retains the event links, before and after margins, and every clipping decision for three paired schedules. The checkpoint contains the final linked readout for schedule 11 and the two calibration centers.

```sh
python stream_readout.py --output reproduced-stream
python audit_stream.py experiments/stream-cpu.json
python stream_readout.py --replay experiments/stream-readout.safetensors
```

The two model commands accept `--local-model PATH`. The audit needs only the Python standard library and replays all nine trajectories from recorded inner products. [Trial records](experiments/stream-cpu.json) · [Motor readout](experiments/stream-readout.safetensors)
