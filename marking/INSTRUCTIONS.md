# Marking what each sentence of a model's reasoning is doing

Goal: research on how a language model's internal states differ between the things its reasoning does. You mark every sentence of several stored responses.
Accuracy matters more than speed. Another reader marks some of the same responses independently, and the two are compared.

## The marks

Give every numbered sentence exactly one mark. The wording of the seven items is fixed. Do not add items or rename them.

| Mark | Item |
|---|---|
| R | remembering / reiterating the prompt |
| F | computing something forward |
| C | recomputing / rechecking something |
| P | predicting the outcome of some computation |
| E | evaluating the outcome of some computation (comparing predictions and choosing) |
| N | preparing next computation |
| A | preparing the response (like motor output) |
| O | none of these |

## Rules

- One mark per sentence: the item that best says what that sentence is doing at that point of the reasoning.
- Read in order. The same words can be F the first time a step is done and C when it is done again or verified.
- Mark by what the sentence does, not by the topic of the task.
- A sentence that only restates what the problem gives or asks is R, also when the model is going through the givens one by one.
- A sentence that only announces what will be done ("let me check that", "next I need to ...") is N. The work itself is F, or C if it repeats or verifies earlier work.
- A sentence that states what a result will be or should be before it is worked out is P.
- A sentence that judges a result, compares candidates, or settles on one is E.
- A sentence that words or formats the final answer is A.
- Fillers such as "Okay, let's see." are O. Use O only when none of the seven fits.

## How to work

Your batch file lists an output folder on its first line and then the input files, one per line. For each input file, one at a time:

1. Read the whole file: the problem, the numbered sentences of the reasoning, and the final text (for context only).
2. Write `<output folder>/<key>.json`, where `<key>` is the name after "RESPONSE" on the first line of the input file, in exactly this form:
   `{"key": "<key>", "n": <number of numbered sentences>, "segments": [[first, last, "mark"], ...]}`
   A segment is a stretch of consecutive sentences with the same mark. The segments must start at sentence 1, end at sentence n, and follow each other with no gap and no overlap.
3. Check the file you wrote: valid JSON, segments contiguous from 1 to n, marks only from R F C P E N A O. Fix it if it fails.

Do not read other folders, and do not look at any other reader's output. Do not write anything else.

## Final report

Two lines only: how many files you wrote, and the keys (if any) you could not complete with the reason.
