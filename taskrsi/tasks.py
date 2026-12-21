"""Tasks of the broad sample: the generators of Reasoning Gym (reasoning-gym 0.1.25), their difficulty settings, the prompt and the scoring.

A task of the sample is one generator at one difficulty setting:
    c0, c1   level 0 and level 1 of the generator's own curriculum
    d        the generator's default configuration
Five generators are left out (EXCLUDED, with the reason) and four settings (INVALID). A scorer is used only after it gave 1 to reference answers and less
than 1 to the reference answer of another problem (check_scorers()).
The system prompt keeps the first two sentences of the prompts of the earlier benchmarks and takes the answer format of Reasoning Gym (<answer> tags), which
is the format its scorers expect."""
import json, warnings, zlib
warnings.filterwarnings("ignore")
import reasoning_gym as rg
from reasoning_gym.factory import DATASETS, create_curriculum, has_curriculum
from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer

VERSION = "0.1.25"
EXCLUDED = {"composite": "a mix of other generators", "boxnet": "no reference answer to check the scorer with", "rush_hour": "no reference answer to check the scorer with",
            "game_of_life_halting": "its scorer gives 1 to the wrong answer", "puzzle24": "its scorer gives 1 to the reference answer of another problem"}
INVALID = {("knight_swap", "c0"): "the curriculum configuration is rejected by the generator", ("knight_swap", "c1"): "the curriculum configuration is rejected by the generator",
           ("modulo_grid", "c1"): "the curriculum configuration is rejected by the generator", ("rubiks_cube", "c1"): "the reference answer does not score 1"}
GENERATORS = sorted(n for n in DATASETS if n not in EXCLUDED)
SYSTEM = "You are an AI assistant that helps people find information. You will receive a task and think step by step.\n" + SYSTEM_PROMPTS["default"].split("\n", 1)[1]
def category(name): return DATASETS[name][0].__module__.split(".")[1]
def settings(name): return tuple(st for st in (("c0", "c1", "d") if has_curriculum(name) else ("d",)) if (name, st) not in INVALID)
def seed_of(name, setting, part): return (zlib.crc32(f"{name}|{setting}".encode()) % 1_000_000) + {"pilot": 0, "main": 5_000_000}[part]
def make(name, setting, seed, size):
    """the dataset of one task: size problems, fixed by the seed"""
    if setting == "d": return rg.create_dataset(name, seed=seed, size=size)
    c = create_curriculum(name); c.set_global_level(int(setting[1])); return DATASETS[name][0](c.generate_configuration({"seed": seed, "size": size}))
def reference(entry):
    """a reference answer of a problem as the text a model would write (some generators accept many answers and store one example in the metadata)"""
    a = entry["answer"]; m = entry["metadata"]
    if a is None or str(a) == "None":
        a = m.get("possible_answer", m.get("example_correct_answer", m.get("example_answer")))
    return a if isinstance(a, str) else json.dumps(a)
def score(ds, entry, response):
    """response: the text after the reasoning, or None. Returns (score, strict score, answer read, tags found).
    score: the answer is the text inside the last <answer> tags, or the whole final text when there are no tags. strict score: 0 when there are no tags.
    No final text (the response hit the token limit) or a scorer that cannot read the answer give 0."""
    if not response or not response.strip(): return 0.0, 0.0, None, False
    tag = extract_answer(response); ans = tag if tag is not None else response.strip()
    try: s = float(ds.score_answer(ans, entry))
    except Exception: s = 0.0
    return s, (s if tag is not None else 0.0), ans, tag is not None
def check_scorers(n=6):
    """per generator and setting: mean score of the reference answers (must be 1) and of the reference answer of another problem (must be below 1)"""
    out = {}
    for name in GENERATORS:
        for st in settings(name):
            try:
                ds = make(name, st, seed_of(name, st, "pilot"), n); es = [ds[i] for i in range(n)]; good = [score(ds, e, f"<answer>{reference(e)}</answer>")[1] for e in es]
                bad = [score(ds, e, f"<answer>{reference(es[(i + 1) % n])}</answer>")[1] for i, e in enumerate(es) if reference(es[(i + 1) % n]) != reference(e)]
                out[(name, st)] = (sum(good) / n, sum(bad) / max(1, len(bad)), len(bad), None)
            except Exception as ex: out[(name, st)] = (None, None, 0, repr(ex)[:120])
    return out
