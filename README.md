# 🍁 MAPLE: A Multi-Axis Evaluation Framework for Knowledge Extraction Enhancement in LLMs. 

arXiv preprint 2026. 
[[paper link]](https://arxiv.org/abs/2610.19827)

We introduce MAPLE, a unified framework for characterizing how Knowledge Extraction Enhancement (KEE) techniques affect parametric knowledge extraction. Its diagnostic metrics disentangle these effects at the surface, probability, and beyond-sampling levels by measuring answer recovery and disruption, gold-token rank shifts on unrecovered failures, and recovery of answers missed by fixed-budget sampling. 

| Level | Metric | Question it answers |
|---|---|---|
| Surface | **Gain / Loss** | How many baseline failures does the method fix, and how many baseline successes does it break? | 
| Probability | **PRS** (Improved / Tied / Worsened) | When both arms answer wrongly, does the method still move the gold answer up or down the model's ranking? | 
| Beyond-sampling | **SGR / DGR** | Are the method's gains ones that temperature sampling would also find (shallow), or ones it would not (deep)? | 

## 🔗 Directory layout

```
maple/
├── README.md
├── evaluate.py                 # computes and prints all three metric groups
├── data/
│   ├── benchmark.jsonl         # the 1,303-question benchmark
│   └── README.md               # field descriptions and composition
├── metrics/
│   ├── metrics.py              # Acc, Gain, Loss, PRS, SGR, DGR
│   └── utils.py                # Correctness
└── examples/
    └── sample_predictions.jsonl # results for Llama3-8B-Instruct/Baseline/DeCoRe
```

## 🧩 Predictions format

**Before you run the evaluation code, you should generate your method's outputs in the below format.**
Give one JSON object per line, keyed by the benchmark `id`. Each object holds the baseline's outputs and the method's outputs:

```json
{"id": "000001",
 "baseline": {"prediction": "Buchanan", "gold_rank": "int",
              "samples":   ["Buchanan", "Abraham Lincoln", "..."],
              "samples_b": ["Buchanan", "Buchanan", "..."]},
 "method":   {"prediction": "Buchanan", "gold_rank": "int"}}
```

| Field | Type | Used by | Description |
|---|---|---|---|
| `baseline.prediction` | `str` | all | The baseline's greedy answer. |
| `method.prediction` | `str` or `list[str]` | all | The method's greedy answer. If the method generates multiple outputs, the list (for example one answer per RECITE passage) is reduced to its most frequent answer. |
| `baseline.gold_rank` | `int` | PRS | The rank of the gold answer's first token in the baseline's full-vocabulary next-token distribution at the first answer position. To get `gold_rank`, tokenize the gold answer and take its first token. Then run the prompt through the model and take the logits at the position where the answer starts.|
| `method.gold_rank` | `int` or `list[int]` | PRS | The same rank under the method.|
| `baseline.samples` | `list[str]` | SGR / DGR | The baseline's temperature-sampled answers. They split F_base into D_shallow and D_deep (the example uses T = 0.7 with k = 20 samples, seed 42). |
| `baseline.samples_b` | `list[str]` | SGR / DGR | A second, independent set of temperature samples at the same temperature with a different seed (the example uses k = 20, seed 0). Its most frequent answer is scored as the **sampling** reference row. |


## 🚀 Quick start

```bash
conda create -n maple python=3.10 -y
conda activate maple
python evaluate.py                # runs on examples/sample_predictions.jsonl
python evaluate.py --predictions my_predictions.jsonl # runs on your method
```

## 🔍 Example results

With this file, `evaluate.py` reproduces both the τ0.7 row and the DeCoRe row of the Llama3-8B
SGR/DGR table:

```
Benchmark: 1303 facts | predictions: 1303 matched

[1] Surface — Acc / Gain / Loss
  Acc (baseline)  0.5058  (659/1303)
  Acc (method)    0.5334  (695/1303)
  Gain            0.1118  (72/644)
  Loss            0.0546  (36/659)

[2] Probability — PRS (0->0 facts, gold first-token rank)
  n_00=572  excluded=131  included=441
  Improved        0.3900  (172/441)
  Tied            0.2562  (113/441)
  Worsened        0.3537  (156/441)

[3] Beyond sampling — SGR / DGR
  |F_base|=644  |D_shallow|=159  |D_deep|=485
  sampling (t=0.7) SGR 0.1447  (23/159)    DGR 0.0000  (0/485)
  method    SGR 0.3270  (52/159)    DGR 0.0412  (20/485)
```
