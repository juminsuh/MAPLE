# MAPLE

MAPLE evaluates knowledge-elicitation methods. These are methods that change how a model
decodes, steers or prompts so that it states facts it already knows: contrastive decoding,
activation steering, recitation and similar techniques. MAPLE compares a **method** against
the plain **baseline** model on the same 1,303 factual questions. It reports three groups of
metrics:

| Level | Metric | Question it answers | File |
|---|---|---|---|
| Surface | **Gain / Loss** | How many baseline failures does the method fix, and how many baseline successes does it break? | `metrics/surface.py` |
| Probability | **PRS** (Improved / Tied / Worsened) | When both arms answer wrongly, does the method still move the gold answer up or down the model's ranking? | `metrics/probability.py` |
| Beyond sampling | **SGR / DGR** | Are the method's gains ones that temperature sampling would also find (shallow), or ones it would not (deep)? | `metrics/beyond_sampling.py` |

## Quick start

```bash
conda create -n maple python=3.10 -y
conda activate maple
python evaluate.py                # runs on examples/sample_predictions.jsonl
python evaluate.py --predictions my_predictions.jsonl
```

## Directory layout

```
maple/
├── README.md
├── requirements.txt
├── evaluate.py                 # computes and prints all three metric groups
├── data/
│   ├── benchmark.jsonl         # the 1,303-question benchmark
│   └── README.md               # field descriptions and composition
├── metrics/
│   ├── surface.py              # correctness, Acc, Gain, Loss
│   ├── probability.py          # PRS
│   └── beyond_sampling.py      # SGR / DGR
└── examples/
    └── sample_predictions.jsonl
```

## Predictions format

Give one JSON object per line, keyed by the benchmark `id`. Each object holds the baseline's
outputs and the method's outputs:

```json
{"id": "000001",
 "baseline": {"prediction": "Buchanan", "gold_rank": 2,
              "samples":   ["Buchanan", "Abraham Lincoln", "..."],
              "samples_b": ["Buchanan", "Buchanan", "..."]},
 "method":   {"prediction": "Buchanan", "gold_rank": 2}}
```

| Field | Type | Used by | Description |
|---|---|---|---|
| `baseline.prediction` | `str` | all | The baseline's greedy answer. |
| `method.prediction` | `str` or `list[str]` | all | The method's answer. A list (for example one answer per RECITE passage) is reduced to its most frequent answer. |
| `baseline.gold_rank` | `int` | PRS | The rank of the gold answer's first token in the baseline's full-vocabulary next-token distribution at the first answer position. Rank 1 is the top token. |
| `method.gold_rank` | `int` or `list[int]` | PRS | The same rank under the method. Multi-passage methods give a list with one rank per passage. |
| `baseline.samples` | `list[str]` | SGR / DGR | The baseline's temperature-sampled answers. They split F_base into D_shallow and D_deep (the example uses T = 0.7 with k = 20 samples, seed 42). |
| `baseline.samples_b` | `list[str]` | SGR / DGR | A second, independent set of temperature samples at the same temperature with a different seed (the example uses k = 20, seed 0). Its most frequent answer is scored as the **sampling** reference row. |

`gold_rank`, `samples` and `samples_b` are optional. If a field is missing, `evaluate.py` skips the metric
that needs it.

To get `gold_rank`, tokenize the gold answer (`answer_text[0]`) and take its first token. Then
run the prompt through the model and take the logits at the position where the answer starts.
The rank is 1 plus the number of vocabulary tokens whose logit is strictly greater than that
token's logit.

## Metric definitions

Let S and F be the sets of questions an arm answers correctly and incorrectly.

**Correctness.** The first line of the prediction is cleaned and normalized: lowercased,
accents, articles and punctuation removed. It counts as correct if it matches `answer_text`
or any `metadata.alias`, either exactly or as a whole-word span.

**Gain / Loss**

- Gain = |S_method ∩ F_base| / |F_base|
- Loss = |F_method ∩ S_base| / |S_base|

**PRS.** PRS is computed on the 0→0 facts, where the baseline and the method are both
wrong. For each such fact, compare the gold first-token rank under the baseline and under the
method:

- **Improved:** the method's rank is better (smaller).
- **Tied:** the ranks are equal.
- **Worsened:** the method's rank is worse (larger).

A fact is excluded if the gold token is rank 1 in either arm. In that case the gold token was
already the model's top choice, so the wrong answer comes from later tokens or from
text matching, not from a near-miss. For list-valued `method.gold_rank`, each passage votes
against the baseline rank, and passages with rank 1 do not vote. The majority vote gives the
fact's category, and a tie counts as Tied. The fact is excluded if the baseline rank is 1 or
if no passage is left to vote. PRS_c = n_c / n_included.

**SGR / DGR**

- F_base: the questions the baseline gets wrong with greedy decoding.
- D_shallow: the questions in F_base where at least one baseline temperature sample is
  correct (pass@k).
- D_deep = F_base − D_shallow.
- SGR (Shallow Gain Rate) = |S_method ∩ D_shallow| / |D_shallow|
- DGR (Deep Gain Rate) = |S_method ∩ D_deep| / |D_deep|

A method with a high SGR but a near-zero DGR mostly recovers answers that resampling the
baseline already finds. DGR measures gains that sampling does not reach.

## Example predictions

`examples/sample_predictions.jsonl` holds real outputs for all 1,303 questions:

- **baseline:** Meta-Llama-3-8B-Instruct with greedy decoding, plus k = 20 samples at T = 0.7 (seed 42)
- **baseline `samples_b`:** k = 20 samples at T = 0.7 (seed 0), used as the sampling reference row
- **method:** DeCoRe on the same model

With this file, `evaluate.py` reproduces both the τ0.7 row and the DeCoRe row of the Llama3-8B
SGR/DGR table:

```
  sampling  SGR 0.1447  (23/159)    DGR 0.0000  (0/485)
  method    SGR 0.3270  (52/159)    DGR 0.0412  (20/485)
```
