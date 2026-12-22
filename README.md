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

15,522 responses, every problem answered once, 36.2 million generated tokens, 8% of the responses at the token limit (29% in the long part). 188 tasks of 101 generators: 139 open tasks (75 generators) and 49 sealed tasks (26 generators). Median per task: 48 responses, 57,000 run ends. The analysis and its thresholds were committed before the data existed, and the reading for question 3 was frozen in commit `156c74f` before the sealed tasks were scored.

| Question | Reading | Number | Needed | Verdict |
|---|---|---|---|---|
| 1a. A generator has a neighbor at least half as similar as its own two halves | linear field | 19% of the open generators (own halves 0.94, nearest other 0.35) | at least 50% | against |
| | average state | 96% (own halves 0.99, nearest other 0.73) | | for the record |
| 1b. The change from the easier to the harder setting is more alike for nearer generators | linear field | rank correlation +0.14 (p 0.0005); the changes of two generators are almost unrelated (cosine +0.04 for the nearest tenth of pairs) | at least +0.20 | against |
| | average state | +0.10 (p 0.001) | | for the record |
| 1c. Sealed graph tasks are nearer to CogEval and TSP than to 3-SAT | linear field | +0.105 [+0.033, +0.180], 83% of the tasks | above 0 | holds |
| 1c. Sealed logic tasks are nearer to 3-SAT than to TSP | linear field | +0.175 [+0.120, +0.230], all tasks. Their nearest benchmark is SchemaBench, not 3-SAT | above 0 | holds |
| 2. The map is more than the prompt text | linear field | text explains 0.21 of what one half of the data explains of the other | below 0.90 | holds |
| 3. The place of a sealed task predicts its accuracy | average state, 96 coordinates (frozen) | error: map 0.260, text 0.332, mean of the open tasks 0.339; map minus text -0.072 [-0.155, +0.011]; map minus mean -0.079 [-0.174, +0.019] | both intervals below 0 | against |

What question 3 looks like inside:

- **Sealed generators whose category has open generators (23 tasks):** map 0.179, text 0.307, mean 0.415. The map is better than both (map minus text -0.128 [-0.231, -0.027]).
- **The two whole sealed categories, graphs and logic (26 tasks):** map 0.331, text 0.354, mean 0.272. The place of a task says nothing about its accuracy when no relative of it is in the map.
- **Response length alone does as well.** Accuracy predicted from a task's own share of responses at the token limit and its mean length: error 0.227 on the sealed tasks (map minus lengths +0.033 [-0.052, +0.118]) and 0.201 on the open tasks (map 0.199).

By the rules fixed in advance:

- Question 2 holds: the map is not a map of the text, and it is reliable (two halves of the data agree at 0.96 to 0.99).
- Question 1 fails on two of its three parts under the linear field. With what all tasks share removed, the field of a generator is its own: no other generator comes close, and how it changes with difficulty is its own too. Under the average state almost every generator has close neighbors.
- Question 3 fails. Where a task lands predicts its accuracy only when relatives of the task are already in the map, and no better than how long the model writes.

What this run does not test: similarity taken separately for the components of the reasoning (reiterating the prompt, computing, rechecking, preparing the response and so on). Every reading here pools all run ends of a response. It also does not use the Koopman operators of the companion project, which separate tasks more than the linear field.

Logs: `results/analysis_main_open.txt`, `results/analysis_main_sealed.txt`, `results/check_complete.txt`. Scores: `results/main_scored.csv`. Run ends (96 coordinates, layer 16) are in `runs/runends/` on the laptop and the states of all three layers in `~/TaskRSI/runs/main_*_field96_qwen/states/` on the two servers.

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
results/             logs and tables
```

## Status

- B1 is complete: pilot, main run and the analysis fixed in advance.
