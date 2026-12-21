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

- Pilot read. Main run started.
- The analysis (`analysis.py`, `taskrsi/readings.py`) was written and committed while the main run was generating, before any of its data existed. It was run once on the pilot's open tasks to test the code (`results/analysis_pilot_open.txt`). With 4 responses per task those numbers are not results.
- One comparison was added for the record, outside the criteria: accuracy predicted from a task's own response lengths, which needs no states. If the map does not beat it, what the map says about accuracy may be no more than how long the model writes.
