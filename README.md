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
results/             logs and tables
```

## Status

- Pilot running.
