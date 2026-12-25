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

## Closed-loop learning from chosen actions

Run from the repository root with the Qwen dependencies. Each command needs a new output directory. Both accept `--local-model PATH` for offline use and `--full` for the event histories of all 60 runs.

```sh
python closed_loop.py --output first-loop
python closed_loop.py --weights first-loop/closed-loop.safetensors --output next-loop
```

The first command starts the motor weights at zero. The second loads the learned policy into fresh bodies and repeats the schedules. It checks the stored features and initial scores against the encoder and adapter. The checkpoint stores the linked weights for seed 11. Body state, pending actions and the random stream belong to each simulation.

The agent observes one of four cues and two sensor flags (energy below 50, another portion would exceed tank level 60). The fixed Qwen encoder and chapter 3 adapter process both assignments of A and B to pump and stop. The controller averages the motor score differences and centres the cue vectors within each sensor state. Each state has its own 897 trainable coefficients, including the shared bias feature. A sigmoid maps the corrected score to a pump probability with a 5% exploration floor for either action. The precomputed 32 prompts contain only observations available to the policy.

The body starts with energy 30 and tank 48. Energy falls by 3 per tick down to zero. A pump adds 12 tank units, costs 6 plus twice the additional overfill, then delivers energy three ticks later. A stop leaves any earlier conversions in flight and supplies no new pump measurement. The score for a pump is the observed reduction in distance from 50–80 at conversion minus its intake cost. Its sign determines the update to the original trace, with a zero score leaving the weights intact. Shortage (h088) scales strengthening by up to 1.5 and current overfill (h055) scales weakening by up to 1.25 using the decision-time readings. These gains are experimental. The step is 0.6 and each row norm is capped at 8.

Each seed fixes the cue order and sampling draws for five separate bodies. Q2 and L8 exchange yields halfway through the 384 decisions. Compare immediate linked learning with the frozen policy and the neutral-gain learner. Compare batched and shuffled learning at the same four-observation release rule. Shuffling permutes only completed pump outcomes, with no fixed points except a possible last singleton. The policies can experience different numbers of contacts. The report provides per-phase results, final pump probabilities by state and cue, and the linked seed-11 event history. Reward belongs to the initiating tick, including outcomes drained after the last choice. [Results](experiments/closed-loop.json) · [Learned motor policy](experiments/closed-loop.safetensors)

## Delayed updates inside Qwen

```sh
python inner_loop.py --output inner-run
python inner_loop.py --replay experiments/inner-loop.safetensors
```

Both commands accept `--local-model PATH`. Use a new directory and add `--full` to the first command for all 72 event histories. Replay installs the saved changes in the final MLP down-projection and evaluates all 32 prompts with the full model. The checkpoint also contains the original selected weights, their coordinates and the motor rows for joint learning on schedule 11. Use the same Qwen snapshot and linked adapter as in the report.

The 64 input and 64 output coordinates with the highest activation standard deviations across the initial prompts define the candidate block. At pump time, both label assignments must exceed the median absolute input threshold for a connection to participate. Positive feedback reinforces a connection only if both assignments also exceed the output threshold and the signed contributions align with the observed output. Other participating connections weaken. Negative feedback weakens all participating connections. Zero has no effect. The chapter 4 signed rule uses the chapter 8.4 decision-time gains. The implementation caches inputs upstream of this projection and recomputes the changed outputs, normalization, answer scores and motor features after each write.

Compare frozen, motor-only, internal-only and joint learning. The two batch arms use four completed outcomes and keep motor feedback correctly linked. Only the internal feedback is permuted in the shuffled arm. The report pairs action sequences using identical cue orders and sampling draws. Its restoration probe holds final motor weights fixed while reverting the internal projection. The flip count compares probabilities above 0.5. Sampled actions use the recorded draws. [Results](experiments/inner-loop.json) · [Projection and motor weights](experiments/inner-loop.safetensors)

## Which connections contribute to a Figure?

```sh
python figure_probe.py --output figure-reproduced.json
python motor_probe.py --output motor-reproduced.json
```

Both experiments accept `--local-model PATH` and start from the joint schedule-11 checkpoint. The target is B6. Coordinates are zero-based, with output row first and input column second. The projection probe screens the 4,096 candidates in the last MLP. Identity is a cosine margin over the nearest competing name. Each prototype averages the other three sensor states in the discovery template. Need is the pump probability at low reserve minus that at adequate reserve with room in the tank. At low reserve with room, the memory contrast changes a stated prior payoff from −4 to +4 against zero. The background contrast compares a stated payoff of +4 against a reference of zero versus +8. These text interventions probe a proposed component of appraisal.

Loss is the intact contrast minus the contrast with a weight set to zero. Specificity is B6 loss minus mean absolute loss on the other three cues. For each measure the eight highest discovery scores define a group. Its 64 control groups retain the same input columns and sample among eight nearby weight magnitudes. Reversion substitutes the pre-learning weights. A second wording tests the selected groups. For an exploratory follow-up one edge per group maximizes the lower of its first two specificity scores. A third wording compares that edge to the entire selected column. The full-model check masks the union of those four finalists. The motor controls retrain the motor rows with the internal checkpoint fixed, using the same linked or shuffled batch protocol as the closed loop.

The motor probe separately screens the 1,792 non-bias coefficients of the two room-available rows. It selects eight on the first wording and tests the same group on both further wordings. Its controls match the state and sample among sixteen nearby magnitudes. The reports preserve cue-wise effects, control scores, and the selected coordinates. [Projection results](experiments/figure-probe.json) · [Motor results](experiments/motor-probe.json)

## Appraisal against the agent's recent outcomes

```sh
python affect_background.py --output background-run
python affect_background.py --replay experiments/affect-background.safetensors
```

Both commands accept `--local-model PATH`. Use a new output directory. Add `--full` for every decision or for the full transfer trace on replay. The default report includes the free-coefficient run for seed 11 and summaries for all 72 runs. The checkpoint restores that run's internal projection, motor weights and two coefficients for the fresh-body transfer test.

The observation text contains the cue and body state. Each completed pump outcome supplies a signed value (payoff divided by 14 and clipped to [−1, 1]). A cue and decision-state pair stores its first value, then averages its previous record and the latest value. The global background starts at zero and moves one eighth of the way to each new value. The action score receives a correction only for a known pair. Delayed learning uses the memory, background and prediction saved at the original decision. Stops produce no new pump feedback.

The joint baseline reproduces the previous closed loop. Compare memory alone, a learned multiplier on memory minus background, and two independent multipliers. Each starts at zero and learns to predict normalized outcomes with step 0.1 and bounds ±2. Two more conditions delay the appraisal updates until four outcomes have arrived, either preserving or permuting their links. Internal and motor learning always use the real action outcome immediately on conversion. The final partial batch is settled before transfer.

The intervention holds the final policy and the low-energy B6 memory with room in the tank fixed while replacing the background with two observed quartile values. A separate local comparison sets only the background contribution to zero at each actual decision and reuses the draw. Transfer uses four new cartridge labels for 192 choices, a fresh body and empty history. During transfer, coefficients and network weights stay fixed while new experiences accumulate. [Measurements](experiments/affect-background.json) · [Transfer checkpoint](experiments/affect-background.safetensors)

## Does a recent outcome change the response to B6 through particular weights?

```sh
python trace_probe.py --output trace-reproduced.json
```

Use a fresh filename. Supply `--local-model PATH` for a local copy. With `--full` the report keeps all 38,400 decisions. The default retains the linked discovery trajectory and all summaries. The fixed inputs are the [initial readout](experiments/initial-linked.safetensors) and the [joint schedule-11 checkpoint](experiments/inner-loop.safetensors).

The last MLP projection has an added 64-component buffer. Each component starts at zero. A completed pump action supplies its clipped net payoff divided by 14, multiplied by the corresponding decision-time activity. Activity is the mean absolute input across both label orders divided by itself plus the original median absolute input. Each component moves one eighth of the way to its target. The effective weight in the tested 64 by 64 block is its saved value times one plus the corresponding input component of the buffer. This rule is engineered. It changes the projection before normalization while leaving the stored weights fixed. The cached calculation is checked against full forward passes with the effective weights, intact and masked.

Use groups of four completed outcomes, settling the last partial group at the end. Compare the trace disabled, correctly linked, shuffled within group and linked with the mean activity broadcast across channels. A run starts with a fresh body and buffer. The original and renamed schedules use the same yields, order and random draws. V7 takes the place of B6. The renamed runs allow histories to diverge. In the exploratory `single_rename` test, keep Q2, L8 and W3 and replay the original terminal buffers with V7 substituted only for B6. Recompute the within-vocabulary references.

At low energy with room, compare the final trace with zero. For each mask subtract the masked change in pump margin from the intact change. Specificity is the absolute interaction for B6 minus the mean absolute interaction on the three other cues. Select eight individual weights from 4,096 on schedule 11. Test their joint removal on schedules 201–212 against 64 groups matched by input column and nearby magnitude. The decoder compares the name with its nearest rival using neutral, intact reference vectors from the other three sensor states within each vocabulary. Report dimensions are [intact, masked] × [zero, final] × cue, with a state axis before cue for identity. The action replays separately remove the entire trace or just the modulation on eight connections, reusing the original draw at each decision. [Measurements and coordinates](experiments/trace-probe.json)

## Recognition and learned value without cartridge codes

```sh
python compound_figure.py --output compound-run
```

Supply a new directory and optionally `--local-model PATH`. Add `--full` for all 193,536 decisions. The default retains summaries and the two correctly linked examples for schedule 301, mapping 0. [Report](experiments/compound-figure.json) · [Readouts and references](experiments/compound-figure.safetensors)

The frozen Qwen projection and initial motor rows come from [joint learning](experiments/inner-loop.safetensors) with the [initial adapter](experiments/initial-linked.safetensors). Only descriptions enter Qwen. Figure indices in the logs identify red circle, red square, blue square and blue circle in that order. The simulator slot is the index XOR the mapping bit. Slots 0 and 2 supply 20 units, the others 2. Each colour and each shape occurs once at each yield. Both mappings use identical physical cue orders and action draws.

Each of twelve schedules (301–312) uses 192 original descriptions for learning. Compare frozen, correctly linked (`batched`) and shuffled outcomes in groups of four completed pump actions. The three-tick delay, settlement of the final partial group, state modulation, update step and norm bound follow `closed_loop.py`. Each transfer condition starts from the same trained weights with a fresh body, a new matched schedule of 192 choices and no further weight changes.

The linear readout updates the initial motor rows. The exploratory memory readout keeps that initial score and learns four additional weights per sensor state, starting from zero. The active weight is selected by nearest cosine similarity to the four original, state-matched Qwen vectors. This association is deliberately provided. The two readouts have different update geometries and norm constraints. The transformer stays fixed.

For each state average the two action-label orders. Subtract the original four-Figure mean or, in the `_recentered` calibration, the unlabelled mean of all four new descriptions for that state. Compare normalized vectors to the original references. Original recognition is a self-match. Gaps are mean pump probability for high-yield minus low-yield Figures at low reserve with room. The frozen gap cancels across complementary mappings. The `removed` probes project the learned change off one training contrast at a time. The `swapped_gap` probe exchanges the learned memory weights for the two shapes within each colour after recognition.

The exploratory `online` condition uses the original mean on the first encounter in each sensor state and the running mean of preceding observations in that state thereafter. Every presentation updates the mean after scoring, including stops. This condition uses no advance calibration on new descriptions. Its confusion matrices have true Figures in rows and retrieved references in columns. All recognition counts depend on the input wording. These are text descriptions of four known combinations, with no image input or test of a previously unseen combination.

## Forming prototypes from a continuing stream

```sh
python prototype_stream.py --output prototype-run
```

Choose a fresh output directory. Add `--local-model PATH` for the local snapshot and `--full` for all 138,240 decisions. The default keeps summaries and the linked schedule-401 trajectory for mapping 0 in each experiment. [Measurements](experiments/prototype-stream.json) · [Final prototype sums, counts, thresholds and weights](experiments/prototype-stream.safetensors)

The simulator introduces two more markings every 48 ticks until eight are present. Three 96-tick blocks then reorder the words, paraphrase the descriptions and restore the original wording. The body and memory continue across all seven blocks. Schedules 401–412 pair the order and draws across complementary yields. The simulator uses slots 2 and 3 of the pump task because they deliver 20 and 2 units throughout. Only the simulator and the evaluation code have the identity, yield assignment and number of possible Figures. Precomputed features are indexed by the current description. The learner receives the current vector, sensor state and action prior.

The frozen Qwen projection from [joint learning](experiments/inner-loop.safetensors) and the [initial readout](experiments/initial-linked.safetensors) supply the two-order action contrast. The prototype key uses a separate, order-insensitive average of unit-length Qwen input token embeddings, normalized again. The main condition drops six function words listed in the report. The sensitivity sweep also retains all words. No average over other descriptions enters the key.

An empty bank grows when the best cosine similarity falls below the threshold. A match updates the sum of observations and its normalized centre. Each new address adds a zero weight for each sensor state. A chosen pump stores its address at decision time. After the three-tick delay the learner processes groups of four outcomes, with a final partial group. Linked and shuffled runs use the same local update and row norm bound as the closed loop. Frozen runs update prototypes only. The single-address control learns a common weight per sensor state. The original motor rows and the background from previous experiments are inactive here.

The first cutoff was 0.70. After examining similarities on the circle and square descriptions we added 0.80 and tested it on triangles and stars in four new colours. Both sets use the same wording templates. The 0.50–0.90 sweep replays sensory observations alone. The main report stores cumulative counts of pairs of different Figures sharing an address (`merged`) and pairs of the same Figure using different addresses (`split`). Precision and recall use pairs sharing an address and pairs of the same Figure as denominators respectively. The `reused` count is local to a block and compares with the first address of each Figure in earlier blocks. An address can be shared by different Figures. Check the pair counts alongside reuse. The `zero_value_flips` probe removes the learned correction at each recorded decision with the original draw.

To restore a saved bank, choose the prefix `initial_`, `revised_` or `held_out_` and pass the corresponding tensors to `Bank.restore` after stripping the prefix. Each snapshot is taken after all pending outcomes have settled. It contains the learned memory for a fresh episode. The base model and adapter are separate.

## When new wording gains access to a learned value

```sh
python insight_access.py --output access-run
```

Choose a new directory. Use `--local-model PATH` for a local copy. The script runs both vocabularies from the [prototype experiment](prototype_stream.py), checks that reloaded weights and links reproduce two complete transfer trajectories, and saves [the report](experiments/insight-access.json) and [inference state](experiments/insight-access.safetensors). Add `--full` for all 101,376 action records. Pair observations and counterfactual probes are counted separately.

For each schedule 501–512 and both yield assignments, acquire the original addresses and their action values in 192 decisions. Each marking occurs 24 times. Use a threshold of 0.80 and the four-outcome delayed learning protocol. Freeze the resulting bank. A passive observation period then supplies a sequence of pairs, one paraphrase followed by an original description. The simulator supplies the pair boundaries. The matching rule sees vectors and the addresses they retrieve. No outcome is delivered in this period. Test with 192 paraphrase-only decisions in a fresh body, keeping the links and motor weights fixed. The same seed pairs the order and action draws across conditions.

Each round presents all eight paraphrases and all eight original descriptions once. Four pairs match. The others exchange two partners in each yield class. A separate bank at cosine threshold 0.999 distinguishes nearly exact repeats of the new wording. Each such entry counts the original addresses that follow it. An address becomes accessible when it has at least four observations and leads its closest competitor by at least three. Losing either condition closes access. Several new entries may access one original address. The original weights remain unchanged. No link gives zero correction to the Qwen action score.

- `accumulate` uses 16 rounds. The recorded openings and withdrawals include low-reserve, room-available probes before and after the change, with one common draw.
- `first` keeps the first observed partner. `permuted` randomly reassigns partners within yield classes each round, allowing chance matches. `coarse` uses 0.80 for the new entries. `disconnected` disables the learned correction.
- `shuffled_reward` permutes feedback during acquisition while preserving the original pairing protocol.
- The exploratory `opposite` and `opposite_first` conditions keep the same mismatch positions and draws but exchange partners across yield classes. `longer` extends the original sequence to 32 rounds.

The identity counts refer to the final links. Count each schedule once for identity because both yield assignments replay the same pairs. The two vocabularies also share pairing schedules. An opening may later be withdrawn. A local action flip reuses the draw and observation at that decision. The reports retain all transitions for `accumulate`, plus example trajectories for schedule 501, mapping 0. Use `restore(load_file(path), "circle")` or `"star"` for the trained original bank and final lookup links. The checkpoint supports inference after observation. Resuming the vote process requires the pairing history.

## Finding related observations without pair markers

```sh
python stream_access.py --output stream-run
```

Choose a new directory. Add `--local-model PATH` for a local model and `--full` for all 165,888 action records and every simulated sensory schedule. [Measurements](experiments/stream-access.json) · [Inference state](experiments/stream-access.safetensors)

The previous [pairing experiment](insight_access.py) supplies the frozen encoder, labelled environment for evaluation and original bank learning protocol. Two vocabularies and two complementary yield assignments use the same twelve schedules (601–612). Acquire original addresses in 192 decisions before the passive sensory period. Each association test uses a fresh body and 192 paraphrase-only decisions. The two snapshots after 512 and 2,048 signals come from one continuing sequence. The transfer probes never alter it.

The simulator generates 1,024 latent pairs per schedule, half correctly matched, the rest paired within the same yield class. Pair starts have independent exponential spacings with mean 2. Delays are uniform from 0.5 to 5.5 time units, with the order within each pair randomized. Sort all arrivals by time. Only one vector per arrival reaches the learner. Input arrays and pair identifiers in the report are for reconstruction. The learner receives neither identifiers, boundaries, timestamps, role labels nor feedback during this period.

A match in the existing bank at cosine threshold 0.80 counts as familiar. Other vectors enter the secondary bank at 0.999. The learner compares the current observation with each of the last four arrivals. Every familiar–unfamiliar combination casts one vote, regardless of arrival order. Reassess the affected links after each signal. Four votes for the leader and a lead of three open access. The guarded variant also requires a lead of at least 1.5 times the square root of the sum of the two largest counts. This heuristic has no calibrated significance level.

- `window` and `previous` use the last four or one signal respectively.
- `permuted` and `guarded_permuted` shuffle the familiar observations across their own slots within each 512-signal block. They preserve role order and counts. `guarded` uses the stricter criterion on the original stream.
- `declared` uses the simulator's true pair membership once both observations have arrived. `disconnected` suppresses all retrieved values. `shuffled_reward` permutes feedback during acquisition while keeping the four-signal rule.
- The two environments and vocabularies reuse the same signal schedules. Count final identity decisions once per schedule, and compare behaviour within matched schedules. A local flip removes the retrieved weight while holding the recorded state and draw fixed.

The checkpoint contains the original bank and final links for schedule 601, mapping 0, after 2,048 signals with the four-signal rule. Use the inference loader in `insight_access.py` with prefix `circle` or `star`. Both 192-choice transfers are checked after reloading. The checkpoint omits the running evidence counters and recent history needed to resume association learning.

### Confirmation on fresh schedules

```sh
python stream_confirmation.py --output confirmation-run.json
```

This exploratory follow-up uses schedules 613–624. Compare one 2,048-signal pass with two 1,024-signal passes that start with separate empty histories, counters and secondary banks. A link survives only if both intervals independently select the same original address for a query. Compare by vector because entry order differs. The interval boundaries are chosen for the check and carry no information about the simulator's pairs. Both policies are evaluated with the same initial experience and transfer draws. The same comparison is repeated on permuted streams. Add `--full` for all 46,080 action records. The local-model option is the same as above. [Follow-up measurements](experiments/stream-confirmation.json)

## Revising a Figure link from the consequences of chosen actions

```sh
python outcome_repair.py --output repair-run
```

Choose a new directory. Use `--local-model PATH` for local Qwen weights. Use `--full` for the 405,504 decisions, temporal counts and address maps for every condition. The [compact report](experiments/outcome-repair.json) retains all summaries and the full crossed example for schedule 601, assignment 0, in both vocabularies. The [inference state](experiments/outcome-repair.safetensors) stores the two banks and links after immediate revision in these examples. The script reloads them via `insight_access.restore` and checks every decision in both final tests. Continuing adaptation also requires the counts, measurements and pending traces.

1. For each of schedules 601–612 and 625–636, acquire the original descriptions in 192 decisions. For each pump action, store the measured energy increment three ticks later at its original address. The motor weights still learn from the state-dependent net payoff. Keep these weights and Qwen fixed thereafter.
2. Build links with the unmarked 2,048-signal stream and the previous four observations as in [stream_access.py](stream_access.py). Keep the temporal counts, including those for closed links. The original simulator pairs remain unchanged across worlds. In the crossed world, switch the yields of indices 2, 3, 6 and 7 before acquisition. Each former yield class splits evenly. Each world also runs with the two yields exchanged. The simulator hides the assignment from the decision rule.
3. Present only paraphrases for 192 choices in a fresh body. Only pump actions supply measurements. A reading must occur at least twice and have a strict majority at its address. Compare the estimate at the recorded paraphrase key with the separate estimates for the original addresses. Temporarily exclude candidates with known conflicting estimates. Unknown candidates remain eligible. Reapply the original minimum of four temporal votes and a lead of three to the remaining candidates. Reconsider the complete evidence at each update. A missing majority restores the original decision.
4. Freeze the resulting links and test 192 new choices with a fresh body and new draws. Schedules and draws match across policies within each phase. The chosen actions, resulting states and observed measurements can diverge.

`fixed` retains the initial map. `veto` only closes contradicted links. `immediate` reconsiders alternatives on arrival of the delayed outcome. `batched` and `shuffled` wait for four outcomes, with the last partial group released at the end. The shuffled control reassigns outcomes within each group without fixed points when possible. Compare it to `batched` to match update timing. The control affects repair only.

The transition table distinguishes exact identity, a wrong address with the same yield, a wrong address with different yield and closed access. Schedules repeat across vocabularies and assignments. In the crossed world, immediate repair gave identical final maps across these repeats. Counting each schedule once, 14 of 19 wrong links with different yields recovered the exact address, 3 reached a different address with the right yield and 2 closed. The 9 wrong links with equal yields persisted. The 115 initially correct links stayed correct. Another 19 previously closed links reached the correct address. All measurements here are deterministic conditional on a chosen cartridge. Extending this rule to noisy or changing yields requires separate tests.

To check the effect of one link in the saved example, take the circle run at repair tick 47. Hold the recorded prior, state and draw fixed. Add the motor weight at `circle_bank_weights[state, address]` for address 4 or 5 and apply `closed_loop.probability`. The two probabilities are 0.3720 and 0.6403. The draw of 0.6168 gives different choices. This comparison concerns the single recorded decision.

## Choosing a paid inspection after pump-based revision

```sh
python active_probe.py --output probe-run
python probe_comparison.py probe-run/active-probe.json
```

Use a new directory. Add `--local-model PATH` for local Qwen weights and `--full` for all 56,640 motor decisions. The [compact report](experiments/active-probe.json) retains all 1,576 inspection opportunities including controls, plus summaries and selected motor trajectories. The [learned policy and example memories](experiments/active-probe.safetensors) reload via `Policy.load` and `insight_access.restore`. The program checks all 264 learned choices in evaluation and both saved 192-choice motor tests after reload.

Each schedule starts from the original yield assignment 0 in [outcome_repair.py](outcome_repair.py), with fresh motor learning, 2,048 unmarked arrivals and immediate link revision from pump outcomes. The retained temporal counts exclude known yield contradictions. This experiment adds one inspection opportunity per paraphrase in random order. Two independent binary properties per cartridge are sampled anew per schedule. Original addresses have supplied calibration readings. Light and pressure each cost one unit from a separate eight-unit sensor battery. Waiting costs nothing. The simulator returns only the selected measurement after three ticks. The agent filters the candidate addresses by that reading, then applies the four-vote and three-vote-lead rule. The other links are unchanged.

Training uses circles and squares in schedules 701–732. A uniform random sensor samples one outcome per opportunity. Each action has a context determined by the lead over the runner-up (0–2, 3–7 or 8 and above) and whether their reference readings differ for that sensor. Ties in counts are ordered by address. A six-cell contextual bandit pools both sensors. It learns the average fraction of support eliminated by a reading, with support proportional to exp(count / 4). This is an engineered reward. It uses no correct-address label. Both policies update after all eight measurements. The control reassigns gains within that schedule without fixed points. Evaluation compares the two estimated gains to a price of 0.20, waits when neither exceeds it and breaks sensor ties by a seeded draw. The bands, scale, price and calibration are supplied.

Freeze the policy and transfer to triangles and stars on schedules 733–764. Schedule 601 is a separate illustration. The policy sees the two contexts, available charge and tie draw. The evaluator alone uses the true correspondence. Compare waiting, the learned choice, one random reallocation of the same plan per schedule, the other sensor at the same slots and the policy trained on shuffled gains. The final 192 motor choices start from a fresh body. Sensor expenditure is accounted for separately from the body's reserve.

The standalone [comparison](probe_comparison.py) reconstructs all reported final test links and enumerates every distinct placement of the learned light, press and wait counts within each schedule. It runs offline after learning. Across 256 held-out queries the learned plan made 92 inspections, corrected 15 of 32 wrong links and returned 215 correct addresses in total. The exact expectations for uniform reallocation were 6.25 corrections and 195.5 correct addresses. The learned plan returned more correct addresses than its schedule-specific expectation on 24 schedules, the same number on seven and fewer on one. Five previously closed links opened to a wrong address. The shuffled-gain policy always waited at the chosen price. Tests with noisy sensors or unknown calibration are outside this experiment.

## Learning whether inspection is worth the energy

```sh
python drive_probe.py --output drive-run
```

Choose a new directory. Add `--local-model PATH` for local Qwen weights. Add `--full` for all 165,888 decisions in the shared-reserve phase. The [compact report](experiments/drive-probe.json) includes the 768 training payments, all test inspections, interventions, summaries and all trajectories for seed 833. Load the [learned values](experiments/drive-probe.safetensors) with `Valuation.load`. Reload checks cover the reserve interventions and six 192-tick trajectories for seed 833. The file stores policy parameters. Reconstruct the individual memory with `active_probe.prepare` for the relevant schedule.

The [previous inspection policy](active_probe.py) supplies six estimates of evidence eliminated by a reading. We use these as a narrow operational measure of Expansion. Consumption uses the existing distance of the energy reserve outside 50–80. Per schedule, prepare the same acquired and pump-revised memory as before. Start each evaluation with a copy of that memory and one body for 192 ticks. The body starts at 30, 65 or 95 energy units with tank level 48. Schedules repeat across starting levels and conditions.

At each tick apply the existing drain of three units after tick zero and settle due pump and inspection results. Record the reserve for evaluation before any new payment. An unused paraphrase can be inspected for six units if affordable. Waiting leaves the option open. Pay immediately from the body, read the resulting state and decide whether to pump on the same tick. The pump and sensor each return after three ticks. A sensor return updates only its recorded paraphrase. Each key gets at most one inspection. The motor weights and Qwen stay fixed. Only the simulator and the evaluator know the true properties and yield.

On schedules 801–832 with circles and squares, sample a random sensor with probability 0.25 per eligible encounter. Learn the mean reduction in distance from the energy range on payment, grouped by the reserve before payment. Reassign the same effects among all payment records without fixed points for the shuffled control. Freeze the estimates and transfer to new schedules 833–864 with triangles and stars. Each score is the previously learned information gain plus the learned bodily effect divided by 20. The controller acts when the best score exceeds 0.20. Both scale and price are supplied. The payment effect is immediate and excludes future pump consequences.

- `wait` skips inspection. `information` ignores the bodily term but pays the same physical cost.
- `shared` includes both terms. `shuffled` uses effects learned from reassigned payments.
- `consumption` uses the bodily term alone and draws a sensor at random. The reading can still revise memory.
- `no_bonus` caps the bodily term at zero. The following two conditions were added after examining the first results and reuse the same schedules.
- `local_cost` also learns a separate effect at each of 50–55 from the same receipts. The broad estimate remains in use elsewhere.
- `discard` chooses like `shared` but discards the reading. Its subsequent choices can diverge, so the control is not matched on total spend.

At fixed contexts and tie draws, the combined policy selected 0, 106 and 256 inspections out of 256 opportunities at reserves 30, 65 and 95. All were affordable. In the actual trajectories 58 of 366 inspections above 80 eliminated no candidate. Compare time in range, deviation magnitude, charge spent and final identity separately. This design tests sensitivity to internal state under deterministic measurement and fixed preferences. It does not estimate long-term action values or establish that extra expenditure represents curiosity.

## Learning the future value of inspection under shortage

```sh
python future_probe.py --output future-run
python supply_risk.py future-run/future-probe.json --output risk-run
```

Choose new directories. Add `--local-model PATH` to the first command for local Qwen weights. Its `--full` option includes every reserve trajectory. The follow-up can also run directly on [the compact report](experiments/future-probe.json). [Learned action values](experiments/future-probe.safetensors) · [Supply delay experiment](experiments/supply-risk.json) · [Recalibrated values](experiments/supply-risk.safetensors)

This is a finite emergency task. Each fixture starts a new body. First acquire eight original addresses from Qwen vectors and measured pump increments in 192 choices per schedule. Exchange the yield classes on alternate schedules. The candidates are two familiar addresses, one yielding 20 units and one yielding 2. Their assignment to the two supply lines is hidden. Random binary reference readings differ on exactly one sensor. The previous [inspection policy](drive_probe.py) ranks sensors at tied support. The simulator flips a reading with probability 0.15. The learned policy sees the reserve, the announced sensor lag and the sensor ranking. It receives no line identity, future error or supply delay.

At tick 0 choose to wait, illuminate or press. A measurement costs six energy units. The body loses three units each subsequent tick. The sensor reports at tick 3 or 4. At tick 3 the line selector uses a distinguishing reading if available and chooses the line predicted to yield more from the measured original increments. It falls back to a seeded random choice without usable evidence. The valve then locks. Automatic pump requests at ticks 3, 6, 9, 12 and 15 normally deliver three ticks later. A receipt can cover exact exhaustion on the same tick. An earlier shutdown is terminal. Unobserved levels after shutdown count as zero through tick 18.

Training uses circles and squares in schedules 901–932. For every combination of reserve (21, 24 or 30) and lag (3 or 4), randomly allocate eight fixtures per action role in each schedule. A Monte Carlo update credits the initial action with the negative mean distance from 50–80 across all 19 levels. Only the chosen action supplies a return. Each of the 18 cells receives 256 observations. Recovery is a separate endpoint, a final reserve in range. The table stores values for these discrete contexts. Qwen stays fixed. Load with `ReturnTable.load`.

Freeze the policy and transfer to triangles and stars on schedules 933–964, eight fixtures per schedule. Each fixture repeats across reserves and lags. For paired comparisons, reuse the hidden connections, sensor error and fallback draw across actions. The evaluator computes all three trajectories after training. The immediate rule, always checking, discarding the reading, switching sensors and 64 within-context permutations of training returns provide controls. The stress test adds one tick to every conversion. The compact report retains the trajectories for schedule 933 and summaries for all cases.

At reserve 24 with a timely reading the policy inspected and recovered in 216 of 256 fixtures. The immediate rule waited and recovered in 122. The check rescued 114 trials and lost 20 that would otherwise have recovered. Withholding the reading while charging for the action gave 122 recoveries. A one-tick supply delay eliminated every recovery after paying at this reserve.

The exploratory [follow-up](supply_risk.py) reuses the same fixtures, initial action assignments and settings. Fit separate tables in three regimes. A single hidden draw per training episode delays all its portions by one tick with probability 0, 0.125 or 0.5. At test time integrate both supply timings at the specified probabilities for each fixture. Expected counts are calculated over these two possible outcomes. The agent has no estimate of the probability as an input. Compare the tables across regimes to test how training changes a choice. Detecting a regime change during operation remains open.

## Updating risk from the live supply stream

```sh
python online_reliability.py --output reliability-run
```

Choose a new directory. Add `--full` for all 140,274 cycle records including paired controls, stationary checks and the follow-up. The [compact report](experiments/online-reliability.json) retains all summaries and selected full streams. The [boundary checkpoint](experiments/reliability-state.json) stores the learned values, forecast, update count, seed and next cycle for the main controller. The script checks continuation from this file against the uninterrupted trajectory. It reuses the [previous Qwen-based report](experiments/future-probe.json) without rerunning the encoder.

**Calibration.** Use the 768 logged training choices with reserve 24 and a sensor reading due at tick 3. Replay each chosen action with the same randomized supply delays as the previous 0.5 regime. Estimate the mean return for each action separately for an on-time and a missed first delivery. The return is minus the mean distance from 50–80 at ticks 0–18. The two sets of estimates stay fixed in transfer.

**Online choice.** Initialize the predicted chance of a miss at 0.25. For each action, weight the two learned returns by the forecast and its complement. Choose the largest estimate. An inspection costs six units. Waiting still leads to a line choice and an observable delivery deadline. The first pump command goes out at tick 3. At tick 6 check for the energy receipt bearing that action ID. Update the forecast to 0.9 times its old value plus 0.1 times the miss indicator. The monitor receives one observation per cycle because all five portions share the same supply delay. It sees neither the future delivery time nor a change marker. The action threshold follows from the learned returns. The update rate and prior are supplied.

**Continuous operation.** Each run uses one controller and one simulated body with a monotonic clock. A fixed 40-tick cycle isolates inspection risk at the same starting reserve. The emergency uses the previous task through tick 18. Outstanding portions settle by tick 19. A stopped load discards late energy. At tick 20 the dock supplies 24 units after a shutdown. Otherwise the robot spends its surplus doing work until it reaches 24. It idles for any remaining ticks. No recharge counts as a recovery. Memory survives the entire run, including outages. The dock, work schedule and operating point are part of the simulator.

**Evaluation.** Reuse the 32 held-out address banks and sensor references from schedules 933–964. Draw fresh template orders, wiring, sensor errors and fallback choices. In streams 1001–1032 the hidden delay probability alternates between 0.05 and 0.65 across six stretches of 40–64 cycles. Half start in each condition. All policies see matched draws. Compare the recent estimate, a cumulative mean with one initial observation of weight one at 0.25, always inspecting and always waiting. Two feedback controls buffer 32 observations and deliver one per cycle during the next block, either in order or shuffled. These controls consume completed blocks only. The comparison between them isolates order at the same buffering schedule.

The response delay is the zero-based offset of the first of three consecutive choices favoured by the new rate. The evaluator alone uses that rate. Report already aligned cases and misses separately. Constant-rate runs measure switching without regime changes. The primary policy recovered in 6,206 of 10,029 cycles versus 5,257 with the cumulative mean. The median response delays were five cycles after deterioration and eleven after improvement.

**Follow-up.** After observing switches on stationary streams, repeat on fresh streams 1101–1132 with a second policy that waits for three consecutive recommendations before changing its current action. Both policies use the same forecast. Confirmation reduced switches from 276 to 182 but also reduced recoveries from 6,257 to 6,178 across 10,007 changing cycles. The response measure describes behaviour. It leaves the exact change point unknown to the controller.

## Will the agent retry an action it has learned to avoid?

```sh
python curiosity.py --output curiosity-run
```

Choose a new directory. Add `--full` for all 138,852 cycle records. The [compact report](experiments/curiosity.json) includes both complete histories for seed 1301 under all six policies. The [saved controller](experiments/curiosity-state.json) contains the forecast model, conditional returns, planning horizon, grid resolution and final belief for the changing stream 1301. The script rebuilds the planner and checks the next decision margin. It reuses [stored Qwen-derived memories](experiments/future-probe.json). This experiment updates a belief outside the encoder.

**Intervention.** Retain the operating point, 40-tick cycle, emergency dock and conditional returns from the previous experiment. Waiting now selects a random cartridge with guaranteed punctual delivery. Its outcome is independent of the experimental supply's timing. An inspection costs six units, uses the higher-ranked sensor to choose a cartridge, and exposes the experimental supply's first deadline at tick 6. Only the simulator and retrospective scorer see the schedule.

**Learning and choice.** Fit a symmetric two-state model to 64 separate simulated timing logs of 512 observations each (seeds 1201–1264). Calibration switches with probability 0.02 per cycle. For equal stationary state probabilities, the lag-k covariance is the squared half-difference between delay rates times (1 − 2 × switch probability) to power k. Use the mean and covariances at lags 1 and 9. If the covariances fail the positive decay check, use a single rate. Shuffling within each calibration stream triggers this fallback here. At test time start in the reliable state, condition on the deadline by Bayes' rule if observed, then propagate the belief through the transition model.

At each decision minimize expected cumulative mean distance from 50–80 over 24 cycles. Use backward induction on 1,001 belief points with linear interpolation. There is no information bonus. To identify a costly retry, require at least one preceding wait and a positive inspection margin that becomes negative when only the current deadline's influence on subsequent choices is removed. The immediate sensor benefit remains in both estimates. The one-cycle policy also runs independently with its own observation history.

**Controls.** Select the periodic rule on streams 1265–1296 by mean return over 11 candidate intervals. It inspects whenever immediately favourable or after six consecutive waits. Test on streams 1301–1332, with seven stretches of 32–72 cycles alternating between delay probabilities 0.05 and 0.65, starting reliable. Each paired stream keeps the higher delay probability after the first deterioration. Within a pair, preserve the random draws for timing, templates, wiring, reading errors and fallback lines. The offline matched-count estimate mixes the always and never outcomes in each stream in proportion to the planner's inspection count. It gives the expectation for uniformly placing that many inspections, since each cycle begins at the same reserve.

| Policy in changing streams | Inspections | Recoveries in 11,571 cycles | Mean distance |
| --- | ---: | ---: | ---: |
| Plan over 24 cycles | 5,776 | 7,292 | 29.88 |
| Current cycle only | 712 | 5,963 | 30.96 |
| Periodic retry | 4,859 | 6,870 | 30.45 |
| Shuffle calibration timing | 0 | 5,727 | 31.21 |
| Always inspect | 11,571 | 6,827 | 32.73 |
| Always wait | 0 | 5,727 | 31.21 |
| Uniform placement, expected | 5,776 | 6,288.99 | 31.94 |

Of 96 hidden improvements, 86 followed a wait by the planner. It inspected in all 86 improved stretches (median offset 8, counting from zero). In 84 it made three consecutive inspections (median offset to the start of the first such run 9 among those 84). The current-cycle policy was waiting before all 96 and resumed in none. The planner made 312 costly retries across the changing streams, including trials during poor conditions. The counterfactual identifies the value assigned to learning from an action. It cannot establish subjective curiosity.

The planner achieved lower mean distance than periodic retries in 27 of 32 changing streams. When deterioration persisted, the planner made 445 costly retries. Its mean distance rose to 31.22 versus 30.96 for the current-cycle policy, despite more recoveries (6,091 versus 5,963). The horizon, possibility of improvement and model structure are supplied assumptions.

## Learning how often the supply recovers

```sh
python reassessment.py --output rate-run
python changing_rate.py --output renewal-run
```

Use new output directories. Add `--full` to retain every decision. The [main report](experiments/reassessment.json) and [follow-up](experiments/changing-rate.json) keep all summaries and complete traces for the first seed in each experiment. The [posterior checkpoint](experiments/reassessment-state.json) comes from slow stream 1401. The follow-up embeds the changing-rate checkpoint for permanent deterioration in stream 1501. Both experiments reuse the same stored Qwen-derived memories, observed energy returns, sensors, 24-cycle horizon and uninformative fallback as the previous task. Learning takes place in the external controller.

**Two uncertainties.** Let s = 0.01844 (rounded) be the fitted deterioration probability per cycle. The old controller fixes the reverse transition at s. The adaptive controller considers rates 0, s/4, s and 4s with prior masses 0.15, 0.20, 0.55 and 0.10. Their initial mean is s. Each candidate maintains its own probability b of poor supply. On inspection, multiply the candidate weights by the likelihood of this deadline, normalise and update each b by Bayes' rule. Waiting provides no observation. In either case propagate b to s + (1 − s − rate)b. At decision time use the weighted mean of b and the posterior mean rate. The joint filter retains the dependence between state and rate. Planning approximates the future by holding the mean rate fixed over the horizon. It interpolates inspection margins between 65 rate values, each with a 1,001-point belief grid. There is no prescribed retry interval.

**Test.** Each condition contains 32 streams of 1,024 cycles (1401–1432). All start reliable. Deterioration has probability 0.02 per cycle. Recovery has probability 0.08, 0.005 or zero. In a fourth condition deterioration persists until cycle 512 (zero-based), when reliable supply returns for the remaining cycles. Deadlines are missed with probability 0.05 or 0.65. The true fast rate exceeds the largest model candidate. Only the simulator and scorer have the hidden schedule. Paired controllers share draws and receive evidence only from their own inspections.

| Condition | Mean final rate | Improved stretches sampled, adaptive / fixed | Mean distance, adaptive / fixed |
| --- | ---: | ---: | ---: |
| Fast | 0.06449 | 425 / 420 of 500 | 29.29 / 29.27 |
| Slow | 0.00647 | 27 / 95 of 106 | 30.99 / 31.00 |
| Permanent deterioration | 0.00608 | No improvements | 31.08 / 31.62 |
| Late return | 0.00680 | 2 / 32 of 32 | 30.97 / 29.69 |

Sampling means at least one inspection during the improved stretch. A single timely delivery does not establish a change. To isolate learned rates, place each candidate in the unreliable state, preserve only its posterior weight and count whether the controller inspects within 128 cycles. This happened in 31, 7, 0 and 2 streams respectively. In a retrospective control, replay the agent's own inspection times with the observed deadline bits randomly permuted within each stream. After this replay all 32 controllers in every condition inspected within the window. This comparison tests temporal order on the recorded schedule. It does not simulate the behavioural history a shuffled agent would have generated.

**Follow-up after observing missed improvements.** On fresh streams 1501–1532 repeat permanent deterioration and late return. Add a filter which, after each transition, retains the inferred recovery rate with probability 127/128 and draws it anew from the initial distribution with probability 1/128. Marginalise over these possibilities, preserving the current state probability. The renewal probability is supplied. This allows old evidence to lose influence during a wait without adding a fictitious receipt.

| Rule | Costly retries under permanent deterioration | Mean distance there | Late returns sampled | Median offset among sampled | Mean distance with late return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed rate | 1,403 | 31.45 | 32/32 | 8 | 29.62 |
| Learn one persistent rate | 168 | 30.90 | 2/32 | 27.5 | 30.80 |
| Allow rate changes | 835 | 31.19 | 32/32 | 17.5 | 29.55 |

A costly retry follows waiting and would be rejected on immediate return alone. The fixed rule responded sooner. The persistent-rate learner spent least in the permanently poor condition. The changing-rate controller preserved access to late evidence while reducing costly retries relative to the fixed rule. These are descriptive comparisons on simulated streams.

**Numerical sensitivity.** A separate replay with 257 rate values and 4,001 belief points changed 122 of 458,752 local decisions at the original states. Recomputing entire trajectories on this finer grid left the late-return counts unchanged. In the follow-up the changing-rate controller made 847 costly retries under permanent deterioration and had a median offset of 16 cycles after a late return. Exact retry timings are sensitive to the planning grid.

## Learning how much influence old evidence should retain

```sh
python volatility.py --output volatility-run
```

Choose a new directory. The [compact report](experiments/volatility.json) contains all 128 stream summaries. The [checkpoint](experiments/volatility-state.json) stores the two joint distributions, short-memory weight and observation count after the acceleration in stream 1601. Add `--full` for `cycles.npz`. Arrays use cycle, stream in report order and policy (learned, previous, frozen). The shuffled history has only the first two axes. A receipt of −1 denotes waiting, 0 an on-time delivery and 1 a delay. The short-memory weight is read before the decision and applies to the two-model policies only.

**Controller.** Reuse the fitted timing model and energy returns from [the previous experiment](experiments/reassessment-state.json), starting fresh beliefs. One predictor redistributes a fraction 1/2,048 of its probability mass over recovery rates each cycle, the other 1/32. Both preserve the current supply-state marginal at redistribution. Both process the same chosen deadlines. The short predictor starts with weight 5/21 so the initial weighted renewal probability equals the previous 1/128. This equality holds for the mean, not the whole memory curve.

At each inspection multiply the two weights by the probabilities each predictor assigned to the actual receipt before observing it, then normalise. After observation n, mix a fraction 1/(n + 1) of the initial weights back in to keep both alternatives available. This schedule and the two time scales are supplied. Waiting leaves their relative weights unchanged while both predictors propagate their states. Use weighted estimates of current unreliability and recovery probability in the existing 24-cycle planner. The previous controller uses one time scale of 1/128. The frozen control runs both predictors on its own receipts with their relative weights held at the initial values. Qwen weights are unchanged.

**Simulation.** Seeds 1601–1632 each contribute four matched streams of 8,192 cycles. At each cycle boundary the simulator can redraw the recovery probability from 0, 0.005, 0.02 and 0.08 with probabilities 0.15, 0.20, 0.55 and 0.10. A redraw can repeat a value. The probability of a redraw stays low (1/2,048), stays high (1/32) or switches between those levels in either direction at the midpoint. This is separate from the deterioration probability of 0.02 and the two miss probabilities of 0.05 and 0.65. Only the simulator and scorer have the schedule. The simulation tabulates the original settled robot cycle for each fixture, wiring, fallback, sensor inversion and action/timing combination. This works because the same reserve and empty queue precede every choice. Only the selected outcome is delivered.

| Redraw frequency | Short weight, first half | Short weight, second half | Retries in transfer | Mean distance, learned / previous / frozen |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.183 | 0.180 | 5/32 | 30.538 / 30.540 / 30.519 |
| High | 0.309 | 0.414 | 17/32 | 30.478 / 30.437 / 30.447 |
| Low to high | 0.183 | 0.360 | 17/32 | 30.531 / 30.494 / 30.506 |
| High to low | 0.309 | 0.201 | 3/32 | 30.472 / 30.451 / 30.457 |

Use the last 1,024 pre-decision weights of each half. The short weight increased in 27 of 32 accelerating streams and decreased in 23 of 32 decelerating ones. In both directions 27 of 32 paired comparisons with the corresponding unchanged stream favoured the expected direction at the end. For short weight w the fraction of a common initial deviation in the mean recovery rate that remains after 128 waits is (1 − w)(1 − 1/2,048)¹²⁸ + w(1 − 1/32)¹²⁸.

**Intervention.** Retain only the final relative weights. Put both predictors in the same certainly unreliable state with all mass on zero recovery probability. Count first inspections before cycle 512. The value 512 in each run means no inspection in the window. Summary transfer means are capped at 512. A retrospective control permutes the observed deadlines within each half of each stream, preserving inspection times and counts. All shuffled replays reached the cap. This control uses the recorded schedule and tests the influence of order. It does not evaluate a complete alternative policy in the environment.

Across 1,048,576 cycles per controller, the learner inspected 326,770 times versus 344,447 for the previous controller and 344,301 for the frozen combination. Mean distances were 30.505, 30.480 and 30.482 respectively. The learned weighting responded to volatility and altered later choices. It did not improve the overall energy objective on these streams.

## Which memory better serves the robot's drives?

```sh
python opportunity.py --output opportunity-run
python opportunity.py --extended --output opportunity-more
python personal_opportunity.py --state opportunity-more/opportunity-extended-state.json --output opportunity-online
```

Choose new directories. Add `--full` for NumPy archives with the chosen receipts and outcomes and a separate paired evaluation. Without `--state` the online run reads the published [extended estimates](experiments/opportunity-extended-state.json). See the [initial estimates](experiments/opportunity-state.json), [initial report](experiments/opportunity.json), [larger study](experiments/opportunity-extended.json) and [online comparison](experiments/personal-opportunity.json).

**What learns.** The two memory filters and their forecast weighting from the previous experiment continue to receive chosen observations. A new decision concerns which filter to follow when their recommended actions differ. The selected memory directs the next 24 cycles, including the first disagreement. Both filters update on the resulting trajectory. Outside these non-overlapping windows the previous blended planner acts. The final incomplete window is never opened. The Qwen encoder stays fixed.

**Two measured costs.** Consumption contributes the mean distance of the energy reserve from 50–80 over ticks 0–18. Safety contributes six cost units for a shutdown. At this operating point a failed recovery always entails shutdown, verified for every robot fixture, line assignment, fallback, sensor inversion and delivery option. The two signals are correlated. Six is an experimental priority, separate from the six energy units debited for sensing. The planner inside each memory is unchanged. The additional cost affects the choice of memory.

**Assignment and credit.** At a disagreement, encode three binary facts as 4 × (short requests inspection) + 2 × (blended forecast requests inspection) + (at least 24 consecutive waits). Training assigns either memory with equal probability. Credit the observed pair of totals to the selected memory and starting context only when the window closes. On transfer choose the smaller estimated combined cost. With fewer than 20 samples for either memory or a tie, follow the memory that agrees with the blended choice. A positive ledger gap (long minus short) favours short memory. The estimated cost of a missed opportunity to inspect is the expected cost of following the memory proposing a wait minus that of following the other one. The estimate includes later actions. No counterfactual enters training.

**Three experiments.** Use four matched volatility regimes of 4,096 cycles per seed, with the transition at the midpoint where applicable. Reuse 32 stored address banks. Train on 1701–1732 and test on 1801–1832. On these new test streams each rule acts on its own observations. The 24-cycle loss per cycle was 32.991 versus 33.056 with first-cycle credit alone, 32.903 after shuffling and 32.951 with the previous blended planner. Lower is better.

After the weak result against shuffling, collect a separate larger sample (1901–2156, 99,267 completed training windows) and test on 2201–2232. The corresponding losses were 33.111, 33.124, 33.078 and 33.111. Selecting by Consumption alone gave 33.170 under the common two-drive score. In each shuffle, keep the assignment and permute the two costs together among completed windows of the same context. In each report, `drive_wins` counts seed groups favouring the drive learner over that row after averaging the four regimes.

**What waiting cost.** Only after each run, replay both commitments from the learner's state at each disagreement, holding future external draws fixed. Check that the selected branch reproduces its logged totals. In context 5 of the larger test, the short memory proposed inspection after at least 24 waits and the blended planner favoured waiting. The training ledger favoured waiting by 2.53. Across 2,268 test windows, inspection cost 6.53 more on the first cycle, yet waiting cost 7.96 more over the whole window on average. These are signed differences. The evaluation exposes an error in the learned price. Of 128 further shuffled assignments, 104 achieved a lower mean window cost on these same decision points across all contexts. This comparison holds the starting histories fixed. It is separate from the closed-loop runs.

**Individual updates.** On fresh streams 2301–2332, initialise each robot's personal ledger from the larger training means with a weight of eight observations per memory and context. Each new completed window contributes one observation. In the exploration arms a quarter of disagreements use a fair random choice. Shared random draws occur at matched calendar times. All four policies receive only their own outcomes. The arm named `drive` combines updating and exploration.

| Personal updates | Exploration | Shutdowns in 524,288 cycles | Mean energy distance | Mean combined cost |
| --- | --- | ---: | ---: | ---: |
| No | No | 223,633 | 30.521 | 33.080 |
| Yes | No | 221,311 | 30.484 | 33.017 |
| No | Yes | 220,925 | 30.477 | 33.006 |
| Yes | Yes | 220,608 | 30.485 | 33.010 |

In 5,999 of 12,498 decisions the personal ledger recommended a different memory from the original ledger at the same context, before exploration. In 1,990 cases the new recommendation was to inspect. The update with exploration produced fewer shutdowns than exploration alone, but did not lower mean combined cost. Results are descriptive. The prior strength, exploration probability, context partition, commitment duration and drive priorities are supplied assumptions.

## When does personal evidence justify another trial?

```sh
python confidence.py --output confidence-run
python learn_confidence.py --output calibration-run
```

Choose new directories. Add `--full` for NumPy archives of the decision histories and paired evaluations. See the [exploration experiment](experiments/confidence.json), [first personal ledger](experiments/confidence-state.json), [learned reliability estimates](experiments/confidence-calibration.json) and [independent tests](experiments/confidence-transfer.json). Both scripts use the [previous pooled drive estimates](experiments/opportunity-extended-state.json), stored Qwen-derived address banks and the same simulated body. No language model weights change.

**What counts as exploration.** On disagreement the robot can follow the memory with higher estimated cost for 24 cycles. This may lead to waiting or to inspecting. Count these overrides separately from sensor payments. The personal cost estimates retain their initial weight of eight observations and update from each chosen window. Only completed personal windows count towards the strength of the evidence. Within each of eight contexts pair the kth long-memory result with the kth short-memory result. This comparison uses two different visits. It cannot reveal what would have happened at the same moment.

**Rule supplied for the first test.** Let n be the smaller of the two personal counts and f the fraction of these pairs won by the short memory, counting a tie as half. Put s = 2/(2 + n). With at least two pairs use c = 4f(1 − f), otherwise c = 0. Override with probability (s + (1 − s)c√s)/2. This score controls exploration. It is not a forecast of the probability of an error. For two unanimous pairs it gives 0.25, for a split 0.4268. The scarcity-only control uses s/2. The former quarter of fair random choices is equivalent to an override probability of 0.125.

**Continuous comparison.** Seeds 2401–2432, each under four matched regimes of 4,096 cycles. The adaptive rule made 3,638 overrides in 11,898 choices. Mean cost per cycle was 32.788 versus 32.773 with scarcity alone, 32.798 with the previous fixed probability and 32.818 without overrides. A post-run replay compares both commitments with identical external draws at the adaptive robot's own starting points. Its outcomes never enter the evidence counts. The alternative had a lower cost in 232 of 504 cases following two unanimous pairs and in 204 of 464 following two equally divided pairs.

**Equal exploration counts.** In a separate comparison the same adaptive rule may override only in the first 48 disagreements of each stream. Rotate the resulting counts by one seed within the same regime. Give each control stream this independent donor budget at randomly permuted positions among its first 48 disagreements. Both rules continue updating the ledger for the entire stream. This matches the override totals by regime. It leaves inspection counts and decision times free to differ. With 2,180 overrides each, the adaptive and random schedules produced 214,270 and 214,950 shutdowns and mean costs of 32.796 and 32.818 respectively. The adaptive rule had lower mean cost in 19 of 32 seed groups.

**Learning a reliability estimate.** As a follow-up, pair successive disagreements in each context. Use a random memory first and the other on the next visit. Record the personal preference before either choice. A success means its 24-cycle cost was lower across this pair. Ties score half. A missing second visit contributes no label. Group the observations by the number of earlier pairs (0, 1, 2–3, 4–7, 8 or more), separating unanimous and mixed evidence in the last three groups. With k successes in m examples estimate reliability as (k + 1)/(m + 2). The shuffled control reassigns success labels within robot and context before fitting. This follow-up learns the success frequency of an earlier recommendation. The two visits need not have identical supply conditions.

Train on 23,994 completed pairs (2501–2628). On 6,016 fresh pairs (2701–2732) mean squared error was 0.246016 for the learned estimates, 0.247306 after shuffling and 0.245844 for a constant 0.5. The unanimous group with at least eight previous pairs had only eight training examples and none in this test. On separate streams 2801–2832 use one minus estimated reliability capped at 0.5 as the override probability. Mean cost was 32.893 versus 32.891 for the supplied rule and 32.878 for the previous fixed probability. These descriptive comparisons do not establish an advantage for increasing exploration specifically in response to conflict.

## Which part of a failed prediction should the robot test?

```sh
python attribution.py --output attribution-run
```

Choose a new directory. Add `--full` for the chosen calibration records and both matched test sets as NumPy archives. The [report](experiments/attribution.json) includes confusion matrices, costs, provisional choices, examples and eight further fits. The [saved controller](experiments/attribution-state.json) contains the measured response frequencies, predicted costs and choices for all 210 count states. The code reuses [stored Qwen-derived address banks](experiments/future-probe.json) with a frozen encoder.

**Interventions.** This is a new controlled task. All episodes start with the same weak portion (2 instead of 20) on station A with the primary reader. The three equally frequent possibilities are a single forced reading inversion on this first trial, an exchange of actual cartridge yields on station A, or an exchange of the primary reader's two stored address associations. The last two persist within the episode. The first reading is otherwise clean. Later readings invert independently with probability 0.15. Deliveries are punctual. Every probe has the same six-unit sensor cost. The trigger is excluded from all cost comparisons.

Give the robot a second station B using the same address pair and an independent one-bit reader with a separate code. These are supplied reference channels. It can repeat A with the primary reader, use B with that reader, or use A with the independent reader. The simulator chooses a fresh line order each time. It applies the physical code before decoding and obtains the actual yield after line selection. Without fresh noise the three routes have the following outcomes under each single fault.

| Cause | A, primary | B, primary | A, independent |
| --- | ---: | ---: | ---: |
| Transient error has passed | 20 | 20 | 20 |
| Station A yields exchanged | 2 | 20 | 2 |
| Primary address associations reversed | 2 | 2 | 20 |

The robot has four probes. It then leaves memory alone, exchanges the expected yields for A only, or reverses the primary reader's address associations on both stations. The selected correction persists for 12 service cycles, four on each route with fresh wiring and errors. The two persistent faults produce identical receipts on the original route. Both attempted fixes can mask either of them there. Testing all three routes makes a wrong repair observable.

**Learning.** On 589,824 calibration episodes using banks 901–932, choose probes and repairs uniformly at random. The learner receives the probe actions, weak/strong receipts, chosen repair and its subsequent service outcomes. It receives no cause labels or outcomes for actions it skipped. For each probe the state stores counts of strong and weak receipts. For each count the contribution to the index is `count * 5**(2*route + weak)` using zero-based routes. Every state/action estimate has at least 148 observations in the main fit.

For each completed cycle use the original robot's mean energy deviation plus six units for a shutdown. At the final state select the repair with the lowest observed mean service cost. At earlier states use backward induction to minimise the expected cost of the probe plus the remaining decisions. A separate readout estimates the lowest-cost eventual repair from each prefix, using service outcomes after random repairs. It describes the provisional diagnosis. The action planner uses expected costs. The number of probes, interventions, fault classes, state representation and objective are supplied. The controller does not inspect the simulated fault.

**Transfer.** Hold the policy fixed and use banks 933–964, with 256 held-out triangle/star arrangements and 32 matched triplets per arrangement. A correct diagnosis means selecting the repair corresponding to the injected cause. This is a functional measure in the three-cause task. The first fitted policy changed station. A strong portion led it back to the original route. A weak portion led it to try the independent reader on A.

| Rule | Correct repairs in 24,576 episodes | Mean total cost over 16 cycles |
| --- | ---: | ---: |
| Choose each probe from previous receipts | 20,592 | 487.22 |
| Repeat the original route | 15,357 | 556.69 |
| Best fixed order by training cost | 20,695 | 494.00 |
| Random order | 20,177 | 506.43 |
| Complete orders reassigned across banks | 20,298 | 503.22 |
| Shuffled service feedback in training | 3,193 | 596.03 |
| Same adaptive probes, always keep memory | 8,192 | 570.42 |

The fixed order minimises predicted cost among all 81 schedules. The reassigned control permutes whole adaptive schedules from another bank, preserving the exact counts of every sequence. Both controls use their own receipts to choose the final repair. Shuffling reassigns total service costs within each chosen repair before fitting. The main shuffled result varies considerably with calibration data. Eight additional fits use new calibration draws and the same test streams. Their adaptive costs were lower than their corresponding fixed schedules in all eight comparisons. The first probe changed station in three fits and changed reader in five.

The main adaptive rule made 2,523 unnecessary changes in 8,192 transient cases. With the later inversion probability raised to 0.30 on matched draws, accuracy dropped from 83.79% to 61.46%. These tests assume a single cause, a stable fault during diagnosis and working reference channels. They measure task-specific correction of an address mapping or a local yield estimate.

## When has the robot seen enough to change memory?

```sh
python evidence.py --output evidence-run
python consolidation.py --state evidence-run/evidence-state.json --output consolidation-run
```

Use new output directories. Add `--full` to each command for episode traces. See the [estimated probabilities and costs](experiments/evidence-state.json), [stopping experiment](experiments/evidence.json) and [provisional memory experiment](experiments/consolidation.json). Both experiments reuse the task above and its 589,824 random training episodes. Only the evaluator sees the injected causes. The intervention changes the robot's local memory for this episode. The Qwen encoder remains fixed.

**Stopping.** Fit a mixture of three response patterns to the observed probe counts by expectation maximisation with five initialisations. Within each pattern, assume independent readings with one weak-portion probability per route. For each chosen repair regress mean service cost on the posterior probabilities of the patterns. In the shuffled control permute service costs within each repair before regression.

At each count state compare the expected cost of keeping memory, revising station A or remapping the primary reader for H cycles against the cost of each available probe and the best continuation after its outcome. Solve backwards from a supplied limit of eight probes. Compare costs rounded to eight decimal places, resolving ties in action order. Carry unrounded costs into the preceding step. The service schedule cycles through all three routes. Charge the same body costs as above for probes and service, with no separate charge for writing memory. Reserve separate draws for service so stopping early cannot change the comparison stream.

The test uses fresh matched draws (seed 940011) on the 256 held-out arrangements. With H = 48 and 15% independent reading errors, the results were as follows.

| Policy | Mean probes | Unnecessary edits / 8,192 | Persistent faults left untouched / 16,384 | Wrong repair for a persistent fault | Mean total cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous controller | 4 | 2,370 | 342 | 1,026 | 1,548.85 |
| New estimates, four probes required | 4 | 1,634 | 706 | 782 | 1,537.91 |
| Probe counts reassigned | 3.59 | 1,878 | 1,562 | 827 | 1,552.23 |
| Decide after each result | 3.59 | 645 | 570 | 344 | 1,494.22 |
| Shuffled training costs | 0 | 0 | 16,384 | 0 | 1,759.91 |

The reassignment control permutes the probe counts from another bank, preserving the exact histogram. It chooses routes and repairs using its own observations given that budget. Of the 645 unnecessary edits, 291 changed a station estimate and 354 damaged a reader mapping. At H = 12 adaptive stopping reduced mean cost from 485.07 to 425.73 but also reduced correct decisions from 20,838 to 18,881. H = 96 gave 651 unnecessary edits. With 30% noise at H = 48, adaptive stopping cost 1,794.54, above the 1,783.38 for keeping every original entry.

**Provisional changes.** Use new matched draws (seed 950011). Take the H = 12 decision as provisional and retain the original. Fit route-specific probabilities of a weak portion under each chosen repair by regressing observed service frequencies on the training posteriors. During 12 scheduled service cycles update the probabilities of the patterns using only outcomes under the provisional action. The review time is fixed. Compare future cost over the next 48 cycles after freezing each final choice. All rules share the same probe and provisional work history, excluded from these future costs.

| Rule at 15% noise | Unnecessary edits | Persistent faults left untouched | Wrong repair | Correct / 24,576 | Mean future cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retain provisional decision | 2,235 | 2,071 | 1,375 | 18,895 | 1,472.90 |
| Retain only if still best, otherwise restore | 49 | 3,485 | 33 | 21,009 | 1,415.69 |
| Choose again among all three versions | 103 | 103 | 90 | 24,280 | 1,327.50 |
| Restore every original | 0 | 16,384 | 0 | 8,192 | 1,760.14 |
| Choose again with shuffled service records | 3,491 | 3,491 | 2,352 | 15,242 | 1,571.01 |

Every candidate is relative to the original snapshot. Shuffling reassigns entire 12-cycle records within each provisional decision. At 30% noise reconsideration made 1,460 unnecessary edits versus 4,120 for immediate commitment. The design assumes a single stable cause, reversible local edits, informative reference routes and a known schedule. Both the number of patterns and the set of possible repairs are supplied.
