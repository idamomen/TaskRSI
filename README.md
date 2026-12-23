# TaskRSI

A map of the task space of a language model, read from its states while it reasons.

## The picture this tests

- A model moves through its state space differently on different tasks. A task can be described by how the state moves (its field and Koopman operators) and by where the state sits.
- Many tasks share broad patterns. A few broad patterns tell which part of the task space a task is in. Inside a part there are finer patterns, and they differ from part to part.
- A new task is placed broad first, then fine.
- The aim is generalization to tasks outside what the model has seen, and training that uses the map: exploration that finds the broad patterns, consolidation by use, choice of training data.

The earlier work had 50 tasks in five benchmarks (CogEval, SchemaBench, 3-SAT, TSP, AIME). Five tight groups cannot place a sixth. This run widens the sample.

## The run (B1)

Qwen3-4B answers problems of a broad sample of tasks. For every response we store the tokens, the states at layers 8, 16 and 24, the prompt text, and whether the answer is right.

- **Tasks.** The generators of [Reasoning Gym](https://github.com/open-thought/reasoning-gym) 0.1.25, each at up to two difficulty settings. A task is one generator at one setting. Five of the 106 generators are left out and four settings, each for a stated reason (`taskrsi/tasks.py`). Every scorer was checked: it gives 1 to reference answers and less than 1 to the reference answer of another problem.
- **Prompt.** The first two sentences of the system prompt of the earlier benchmarks, then the answer format of Reasoning Gym (`<answer>` tags).
- **Pipeline.** The generation and state scripts of the earlier benchmarks, unchanged (`pipeline/`, copied from the server that made the stored data): temperature 0.8, top-k 50, top-p 0.95; states in the CogEval coordinates of Qwen (48 components, 50 clusters), float32.
- **Two servers.** 4 H100 and 4 A100. Every task has responses from every GPU, so a difference between servers cannot look like a difference between tasks.

### Pilot (before the main run)

Every generator at every valid setting, 4 problems each, up to 8,000 new tokens, plus 48 stored 3-SAT problems. It gives the speed, the length of responses, and three checks: the stored 3-SAT states are reproduced, the two servers agree, and how much of the state variance of the new tasks lies in the CogEval coordinates.

### Rules fixed before the pilot was read

- **Settings of the main run.** Per generator, a setting qualifies if at least half of its pilot responses finished within the token limit. Among the qualifying settings the one with the shortest and the one with the longest mean response are used. If none qualifies, the setting with the largest share of finished responses is used.
- **Problems per task.** Enough for 120,000 generated tokens by the pilot's mean length, at least 48 and at most 200.
- **Sealed tasks.** 26 of the 101 generators, drawn with a fixed seed before any response was read (`design/sealed.json`): every generator of the categories graphs and logic, and 13 single generators. Their responses are generated in the main run but are not scored or loaded until the map and the prediction rule are frozen in a commit. The pilot report shows their response lengths only.

### What the pilot showed (1,166 responses of 293 task settings, 4.4 million generated tokens)

- **The pipeline reproduces the stored data.** The 48 stored 3-SAT problems were run again. The average state of the new responses differs from the stored ones by 0.015 to 0.028 SD, which is what two halves of the stored responses differ by (0.022 to 0.024). Another 3-SAT size is at 0.06 and TSP at 0.23. The fields agree at 0.97 to 0.98 (two stored halves: 0.97).
- **The two servers agree.** H100 against A100: 0.02 SD on the 3-SAT problems, 0.013 SD on all new tasks pooled.
- **The CogEval coordinates see most but not all.** At layer 16 the 48 CogEval components hold 0.36 of the token-level variance of the new tasks, and the 48 best components for the new tasks would hold 0.45. The main run therefore stores 96 coordinates: the 48 of CogEval, then 48 fitted on the pilot (`pipeline/basis96_qwen.npz`). They hold 0.55, and 0.54 on the half of the pilot not used for the fit. The first 48 coordinates and the clusters are unchanged, so everything stays comparable with the stored benchmarks.
- **Responses.** Mean 3,764 generated tokens, median 3,143; 19% hit the limit of 8,000. Speed about 320 tokens per second per GPU.
- **Accuracy varies.** Over the 215 open task settings: mean 0.55, at 0 for 23%, at 1 for 32%.

Logs: `results/pilot_report.txt`, `results/pilot_states.txt`, `results/pilot_tasks.csv`.

### Changes made after the pilot and before the main run

- **Answers without tags.** 6% of the finished pilot responses give the answer as plain final text. The whole final text is then read as the answer (`score`). The strict reading, which gives 0 without tags, is kept beside it (`score_strict`). This was decided from the format of the open generators, not from any result.
- **Problems stored when built.** Four generators (codeio, isomorphic_strings, polynomial_multiplication, ransom_note) do not make the same problem again in a new process. Their pilot responses are scored against the stored reference answer. For the main run every problem is stored with its metadata (`jobs/main_entries.pkl`).
- **Repeated problems.** A generator with few distinct problems at a setting repeats them. The responses to a repeated problem are separate samples, as in the stored CogEval set. Five tasks have fewer than 24 distinct problems (propositional_logic, tower_of_hanoi, coin_flip, sokoban and n_queens at their easiest setting).
- **Memory.** The A100s ran out of memory at a batch of 32 with long responses. A shard that fails is run again with half the batch, and the launcher records the exit code of the generation.

### The main run

188 tasks of 101 generators (87 generators at two settings), 15,522 problems, about 36 million generated tokens expected. 49 of the tasks belong to sealed generators. Design: `design/main.json`, made by `pilot_report.py` with the rules above. The problems are in three files by expected length of the responses, each spread over all eight GPUs.

## The three questions, and what counts against the picture

All readings are per task: the average run-end state at layer 16, and the linear field with the relaxation and the mean map of all tasks removed. The other descriptions (Koopman operators) are built in the dictionary of the companion project from the same files.

**1. Is there a space to zoom into?**
- *Neighbors.* A generator is connected if some other generator is at least half as similar to it as its own two halves are to each other. Against: fewer than half of the open generators are connected (tight islands only).
- *Finer patterns belong to their part.* For generators with two settings, the change from the easier to the harder setting is compared between generators. Against: the change is alike everywhere, or its likeness between two generators does not rise with their nearness in the map (rank correlation below 0.2 or not different from shuffled, p > 0.01).
- *Placing against the five earlier benchmarks.* Stated before unsealing: the sealed graph tasks land nearer to CogEval and TSP than to 3-SAT, and the sealed logic tasks nearer to 3-SAT than to TSP. Against: neither holds.

**2. Is the map more than a map of the text?**
- Against: the similarity of the prompt texts (TF-IDF) explains the similarity of the states as well as one half of the data explains the other (rank correlation with text at or above 0.9 of the split-half agreement).

**3. Does the place of a new task say how well the model does on it?**
- For each sealed task, its accuracy is predicted from the 5 nearest open tasks in the map, from the 5 nearest by prompt text, and by the mean of all open tasks. Its own accuracy is never used.
- Against: the map's error is not lower than the text's (paired interval over sealed tasks includes 0), or not lower than the mean of all open tasks.
- A response that hits the token limit or has no `<answer>` tags counts as not correct. The share of such responses is reported per task.

If question 1 or 2 fails, the map idea stops here. If question 3 fails, the map is a description only and should not drive training.

## Results of the main run (B1)

**What "similarity" means in the sections B1, B2 and B3 below.** Every similarity there is a cosine between two fitted descriptions of tasks (average state, linear field, Koopman operators). None of them is the task similarity the project has always used, which comes from decoding: a logistic regression tells the run-end states of two tasks apart, held out by response, and similarity = 2 (1 - AUC) (`field_cogeval.py` of the CogEval analysis; here `taskrsi/decoding.py`). The decoder similarity enters in the search test further down. The B1 to B3 results have not been redone with it.

15,522 responses, every problem answered once, 36.2 million generated tokens, 8% of the responses at the token limit (29% in the long part). 188 tasks of 101 generators: 139 open tasks (75 generators) and 49 sealed tasks (26 generators). Median per task: 48 responses, 57,000 run ends.

### Two errors in how the run was analyzed first

The criteria above were written by the assistant, not by the project lead, and two of them were wrong for what the project is after.

- **The main description was the linear field.** The nonlinear Koopman operator is the description that tells tasks apart most, and it should have been the main one. It was added afterwards (`taskrsi/koopman.py`), with the definition of the companion project's dictionary, checked to reproduce its stored operators (cosine 1.000000 on three stored tasks).
- **A cutoff was put on a gradient.** "A generator has a neighbor at least half as similar as its own two halves" turned a graded similarity into yes or no, and the result was reported as a failure. That statement is withdrawn. The similarity of tasks has a gradient under every description (table below).

Every description here also pools all run ends of a response. Similarity taken separately for what the reasoning is doing (reiterating the prompt, computing forward, rechecking, predicting an outcome, evaluating an outcome, preparing the next computation, preparing the response) is the next step, not yet done.

### How well each description tells tasks apart (139 open tasks; similarity between two separate halves of the responses)

| Description | Same task | Same generator, other difficulty | Other generator, same Reasoning Gym category | Other category | First half matched to its own task | Stands out |
|---|---|---|---|---|---|---|
| Nonlinear Koopman operator (300 coordinates) | +0.81 | +0.59 | +0.03 | -0.02 | 0.96 | 9.4 |
| Linear Koopman operator | +0.93 | +0.73 | +0.06 | -0.03 | 0.96 | 4.8 |
| Linear field | +0.93 | +0.72 | +0.05 | -0.03 | 0.96 | 5.0 |
| Nonlinear Koopman operator, 4 shared coordinates | +0.95 | +0.69 | +0.09 | -0.03 | 0.86 | 0.3 |
| Average state | +0.98 | +0.78 | +0.16 | -0.05 | 0.94 | 0.8 |

"Stands out": the same-task similarity minus the largest similarity with a task of another generator, in units of the spread of the similarities with tasks of other generators (median over tasks). Maps are compared with the relaxation and the mean over tasks removed. `compare_descriptions.py`, `results/compare_descriptions.txt`.

- The nonlinear Koopman operator tells tasks apart most, about twice as much as the linear descriptions. The linear Koopman operator and the linear field are equal here.
- Under every description: the same task, then the same generator at its other difficulty, then other generators of the same category, then the rest.

### The map and the prompt text

The similarity of the prompt texts explains 0.21 to 0.26 of what one half of the data explains of the other (0.26 for the nonlinear Koopman operator). The map is reliable (two halves agree at 0.96 to 0.98) and it is not a map of the text.

### Placing the sealed graph and logic tasks against the five stored benchmarks

Stated before the sealed tasks were opened: graph tasks nearer to CogEval and TSP than to 3-SAT; logic tasks nearer to 3-SAT than to TSP.

| Description | Graph tasks: CogEval and TSP minus 3-SAT | Logic tasks: 3-SAT minus TSP |
|---|---|---|
| Nonlinear Koopman operator | +0.086 [+0.046, +0.126], all 12 tasks | +0.090 [+0.062, +0.121], all 14 tasks |
| Linear Koopman operator | +0.113 [+0.048, +0.187], 92% of the tasks | +0.160 [+0.110, +0.208], all tasks |
| Linear field | +0.105 [+0.034, +0.180], 83% | +0.175 [+0.120, +0.233], all tasks |

Both hold. For the logic tasks 3-SAT is not the nearest benchmark: AIME and SchemaBench are as near or nearer.

### Accuracy of a sealed task from where it lands (pooled similarity)

Each sealed task's accuracy is predicted from the 5 nearest open tasks. Error is the absolute difference; 49 sealed tasks of 26 generators.

| Prediction from | Error |
|---|---|
| Mean of the open tasks | 0.339 |
| 5 nearest by prompt text | 0.332 |
| 5 nearest by the average state, 96 coordinates (the reading frozen in commit `156c74f` before unsealing) | 0.260 |
| 5 nearest by the nonlinear Koopman operator (added afterwards) | 0.244 |
| 5 nearest by the linear field | 0.235 |
| 5 nearest by the average state, 48 coordinates | 0.222 |

- The frozen reading against the text: -0.072 [-0.155, +0.011]. Against the mean: -0.079 [-0.174, +0.019]. Both intervals include 0.
- Sealed generators whose category has open generators (23 tasks): map 0.179, text 0.307, mean 0.415 (map minus text -0.128 [-0.231, -0.027]).
- The two whole sealed categories, graphs and logic (26 tasks): map 0.331, text 0.354, mean 0.272. With no relative of a task in the map, its place says nothing about its accuracy.
- (A comparison with response length stood here. It is withdrawn: see B3.)

These numbers were made from whole responses and for two categories only. B3 redoes the question from the start of the responses and over all categories.

Logs: `results/analysis_main_open.txt`, `results/analysis_main_sealed.txt` (as fixed), `results/analysis_main_koopman_open.txt`, `results/analysis_main_koopman_sealed.txt` (Koopman operators added afterwards), `results/check_complete.txt`. Scores: `results/main_scored.csv`. Run ends (96 coordinates, layer 16) are in `runs/runends/` on the laptop and the states of all three layers in `~/TaskRSI/runs/main_*_field96_qwen/states/` on the two servers.

## Success from the start of the responses (B3)

Two statements made from the results above are withdrawn.

- **"Response length predicts accuracy better than any similarity."** Response length is known only after the model has responded, a response at the token limit is scored wrong so the length is partly the outcome itself, and it is confounded with how much computation a task needs. The readings above were also made from whole responses, which already hold how the responses ended.
- **"No similarity predicts success in a whole new part of the task space."** Nothing here knows what Qwen was trained on. Graph and logic tasks were held out of this map, not out of the model's training. The statement also rested on two categories only.

`early_start.py` places every task from the first W generated tokens of each of its responses (the same number for every response) and predicts three things from the 5 most similar tasks of other generators: accuracy as scored, accuracy among the finished responses, and the share of finished responses. 188 tasks.

| Task placed from | Accuracy as scored: error (rank correlation) | Accuracy among finished responses | No task of the same Reasoning Gym category used |
|---|---|---|---|
| First 50 tokens, average state | 0.260 (+0.52) | 0.247 (+0.50) | 0.254 (+0.53) |
| First 50 tokens, nonlinear Koopman operator (300) | 0.280 (+0.44) | 0.277 (+0.36) | 0.303 (+0.30) |
| First 100 tokens, average state | 0.250 (+0.54) | 0.238 (+0.51) | 0.258 (+0.49) |
| First 100 tokens, nonlinear Koopman operator (300) | 0.263 (+0.51) | 0.252 (+0.47) | 0.286 (+0.42) |
| First 200 tokens, average state | 0.250 (+0.56) | 0.238 (+0.55) | 0.247 (+0.56) |
| First 200 tokens, nonlinear Koopman operator (300) | 0.255 (+0.55) | 0.247 (+0.53) | 0.273 (+0.47) |
| Prompt text | 0.314 (+0.19) | 0.292 (+0.26) | 0.349 (+0.05) |
| Mean of the other tasks | 0.324 | 0.311 | 0.334 |

- Where a task lands at the start of its responses says how well the model does on it. The prompt text does not. At 200 tokens every state-based reading is better than the mean with an interval that excludes 0 (average state -0.074 [-0.117, -0.032]).
- It holds for accuracy among the finished responses, so the token limit does not drive it.
- It holds when no task of the same Reasoning Gym category is used. By category (first 200 tokens, average state against the mean of the other categories) it helps in 9 of 12: arithmetic 0.169 against 0.365, cognition 0.195 against 0.444, code 0.146 against 0.517, games 0.236 against 0.319, arc 0.224 against 0.336, algebra 0.177 against 0.207, algorithmic 0.318 against 0.351, logic 0.234 against 0.279, probability 0.207 against 0.384. It does not help in graphs (0.293 against 0.253), geometry (4 tasks) and induction (2 tasks).
- From the start alone the nonlinear Koopman operator still tells tasks apart most (stands out 27.4 at 200 tokens, against 10.7 for the linear Koopman operator and 1.2 for the average state). For predicting success the average state does as well, and better with 50 tokens, where an operator has few steps to be fitted on.

The "beside response length" column and the last row of the table in B2 below use the withdrawn comparison and should be read with that in mind. The other columns of that table were made from whole responses.

Logs: `results/early_start_W50.txt`, `results/early_start_W100.txt`, `results/early_start_W200.txt`.

## Per item of the reasoning (B2)

The reasoning does several things, and tasks can be alike in one and not in another. The list, in the project lead's words: remembering / reiterating the prompt; computing something forward; recomputing / rechecking something; predicting the outcome of some computation; evaluating the outcome of some computation (comparing predictions and choosing); preparing next computation; preparing the response (like motor output).

### Marking

One response per task (188 responses, 44,103 sentences) was marked sentence by sentence with one of the seven items or "none of these" (`marking/INSTRUCTIONS.md`, `marking/marks_first.json`). 40 responses were marked a second time independently (`marking/marks_second.json`).

- Share of the sentences: rechecking 25%, computing forward 22%, preparing next computation 17%, reiterating the prompt 17%, evaluating the outcome 11%, predicting the outcome 4%, preparing the response 2%, none 1%.
- Two independent markings give the same mark on 88% of 10,632 sentences (Cohen's kappa 0.85). Computing forward and rechecking are confused most.

### Reading the item from the state

A reader sees the state at a run end and at the run ends before and after it (96 coordinates each, layer 16), with no text and no position. It is fitted on four fifths of the generators and tested on the fifth (`item_reader.py`).

- Read right: 62% of the run ends, against 24% for always saying the most frequent item. Per item: preparing next computation 71%, rechecking 63%, reiterating the prompt 62%, evaluating the outcome 57%, computing forward 55%, predicting the outcome 54%, preparing the response 51%.
- The reader, fitted on all marked responses, gives an item to every run end of the main run (`runs/runends/items_*.npy`, `results/item_shares.csv`).

### Similarity per item (`per_item.py`, `per_item_fair.py`)

For every task and item the nonlinear Koopman operator is fitted on the steps that start at a run end of that item (at least 3,000 steps needed).

| Item | Tasks with enough steps | Two halves of a task agree | Stands out |
|---|---|---|---|
| Reiterating the prompt | 138 | 0.57 | 24.2 |
| Computing forward | 176 | 0.51 | 14.6 |
| Rechecking | 173 | 0.53 | 11.1 |
| Predicting the outcome | 42 | 0.37 | 13.7 |
| Evaluating the outcome | 135 | 0.36 | 8.6 |
| Preparing next computation | 179 | 0.55 | 13.2 |
| Preparing the response | 22 | 0.32 | 17.2 |

- Tasks are told apart under every item, most under reiterating the prompt and least under evaluating the outcome.
- The items are different notions of similarity, but fewer than seven. Computing forward, rechecking and preparing next computation rank pairs of tasks almost alike (rank correlation 0.73 to 0.88). The others agree with them and with each other at 0.3 to 0.6.

Which similarity goes with success, on the 100 tasks that have enough steps of the five common items (accuracy predicted from the 5 most similar tasks of other generators):

| Similar in | Error | Rank correlation with the accuracy | Beside response length (partial rank correlation, p) |
|---|---|---|---|
| Evaluating the outcome | 0.256 | +0.51 | +0.19 (0.05) |
| Preparing next computation | 0.267 | +0.49 | +0.14 (0.16) |
| Computing forward | 0.277 | +0.47 | +0.23 (0.02) |
| Rechecking | 0.283 | +0.38 | +0.07 (0.49) |
| Reiterating the prompt | 0.300 | +0.39 | +0.10 (0.34) |
| All run ends pooled | 0.277 | +0.45 | +0.17 (0.10) |
| Mean of the other tasks | 0.332 | | |
| The task's own response lengths | 0.202 | +0.74 | |

- Similarity in computing forward and in evaluating the outcome goes with success a little beyond what response length says. Similarity in reiterating the prompt and in rechecking does not. The evidence is weak (100 tasks, p not corrected for five tests).
- The five together do not beat one of them, and adding them to response length does not help (+0.010 [-0.003, +0.024]).
- For the two categories sealed as wholes (graphs, logic; 26 tasks), no item's similarity predicts the accuracy better than the mean of the open tasks.

Limits: the operator of one item is fitted on a seventh of the data and is noisier than the pooled one (two halves agree at 0.36 to 0.57, against 0.81 pooled); the item of a run end comes from a reader that is right 62% of the time; predicting the outcome and preparing the response have enough steps in few tasks.

Logs: `results/marking_report.txt`, `results/item_reader.txt`, `results/per_item.txt`, `results/per_item_fair.txt`.

## Search test: which decoding measure finds the neighbors of a task (24 tasks)

The smallest test of the search itself: one task is the target, the other 23 are the known tasks, and a measure ranks the known tasks by similarity to the target. 24 tasks = 12 Reasoning Gym generators at two difficulty settings, 3 generators in each of 4 categories (algebra, arithmetic, games, graphs), drawn by a fixed rule with seed 20261222 (`design/search24.json`). The neighbor known for certain is the same generator at its other difficulty; a weaker second level is the 4 other tasks of the target's category. Qwen, layer 16, the 48 CogEval coordinates.

Before the test, `check_decoding.py` checked that `taskrsi/decoding.py` reproduces the decoding similarities the project already has for CogEval (78 pairs of tasks: rank correlation +0.987 with the stored AUCs, mean absolute difference 0.014; 15 pairs of graphs: +0.993, 0.004). The samples of run ends differ from the stored run, so agreement is up to sampling noise.

States during prompt reading: the state at every prompt token, stored by a forward pass over the prompts alone (`server/make_prompt_jobs.py`, `server/run_prompt_states.sh`); only the tokens of the problem text are used (the first 91 and the last 5 prompt tokens are the same for every problem), and run ends are taken as for the responses (`server/prompt_runends.py`). The pass ran on one server only and was halted before it finished, so prompt-reading states exist for 1,014 of the 1,963 problems of these 24 tasks (21 to 100 per task; the longest prompts are the ones missing).

| measure (`search_test.py`) | neighbor ranked first | mean rank of the neighbor | category above the rest |
|---|---|---|---|
| chance | 0.04 | 12.0 | 0.50 |
| decoder on the reasoning states (the project's task similarity) | 0.75 | 2.12 | 0.63 |
| decoder on the states during prompt reading | 1.00 | 1.00 | 0.56 |
| decoder on the state at the last prompt token | 0.96 | 1.04 | 0.51 |
| one decoder for the 23 known tasks, reasoning states | 0.75 | 1.58 | 0.64 |
| one decoder for the 23 known tasks, prompt reading | 1.00 | 1.00 | 0.63 |
| nonlinear Koopman operator, cosine (as fitted / mean of the known tasks subtracted) | 0.92 / 0.96 | 1.67 / 1.33 | 0.72 / 0.78 |
| linear Koopman operator, cosine | 0.88 / 0.88 | 2.21 / 1.54 | 0.67 / 0.75 |
| linear field A with the relaxation removed, cosine | 0.88 / 0.88 | 2.25 / 1.58 | 0.67 / 0.75 |
| linear field A, cosine | 0.88 / 0.88 | 2.33 / 1.58 | 0.67 / 0.75 |
| the wording of the prompt alone (TF-IDF, no model; `search_wording.py`) | 1.00 | 1.00 | 0.79 |

With little data of the target (5 random draws): one decoder at prompt reading from one problem 0.99 / 1.01 / 0.63; nonlinear Koopman (mean subtracted) from 5 responses 0.92 / 1.38 / 0.76, from 20 responses 0.93 / 1.32 / 0.77; decoder on the reasoning states from 5 responses 0.71 / 2.17 / 0.64.

What this shows and does not show:

- Among the measures on the reasoning states, the nonlinear Koopman operator ranks the neighbors best and the pairwise decoder worst (18 of 24 neighbors first). With 24 targets, 0.96 against 0.88 is 23 against 21 targets, so the three operators are not told apart by this test.
- At prompt reading the pairwise decoder finds the nearest task every time but gives no gradient beyond it: it tells almost any two tasks apart perfectly, so 83% of the 276 pairs have similarity below 0.02 (96% are exactly 0 at the last prompt token; on the reasoning states none is 0 and the median is 0.14). One decoder trained on all known tasks keeps some gradient (category 0.63).
- The wording of the prompt alone does as well as or better than every latent measure on both levels. The certain neighbor shares nearly all its wording with the target, and Reasoning Gym's categories follow what the prompts are about. So this test cannot show that a latent measure follows what the model computes and not how the prompt is worded. A test for that needs tasks whose wording and computation come apart.

Logs: `results/check_decoding.txt`, `results/search_test.txt`, `results/search_test.json` (every parameter, the tasks, the decoder similarity of every pair, the rank of the neighbor for every target and measure), `results/search_wording.txt`, `results/search_wording.json`.

## Layout

```
taskrsi/tasks.py     generators, settings, prompt, scoring, scorer check
build_jobs.py        problems of the pilot and of the main run (jobs/)
design/              sealed tasks, the design of the main run
pipeline/            generation and state scripts of the earlier benchmarks, CogEval coordinates of Qwen
server/              launch scripts for the two GPU servers
score.py             scores the responses
pilot_report.py      pilot: speed, lengths, checks, and the design of the main run by the fixed rules
pilot_states.py      pilot: stored 3-SAT states reproduced, the two servers, where the new tasks sit
taskrsi/readings.py  per task: average state and linear field from the run ends; similarity of two tasks
analysis.py          the three questions: open generators first (freezes the reading), then the sealed ones
taskrsi/decoding.py  the project's task similarity from decoding (copied from field_cogeval.py); check_decoding.py reproduces the stored CogEval numbers
search_test.py       the search on 24 tasks with every measure; search_wording.py: the wording of the prompt alone, and the spread of the decoder similarity
results/             logs and tables
```

## Status

- B1 is complete: pilot, main run and the analysis fixed in advance, then corrected (nonlinear Koopman operator as the main description).
- B2: the reasoning marked with the seven items, the reader of the items from the state, similarity per item against success and failure.
- B3: tasks placed from the start of their responses only; where a task lands says how well the model does on it, and the prompt text does not.
- Search test on 24 tasks: done on the laptop (decoders on reasoning states and on prompt reading, Koopman operators, field, wording of the prompt). The forward pass over the prompts is unfinished (7,928 of the 15,522 prompts have stored states, all on one server).
- Not done: B1 to B3 with the decoder similarity in place of the cosines.
