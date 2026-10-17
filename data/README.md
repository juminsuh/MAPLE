# MAPLE benchmark data

`benchmark.jsonl` holds 1,303 factual questions, one JSON object per line. Every question asks
for a single short entity, and every answer is supported by text in a pretraining corpus.

## Fields

| Field | Description |
|---|---|
| `id` | Question id (`"000001"` … `"001303"`). The predictions file uses this id. |
| `question` | The question shown to the model. |
| `answer_text` | The gold answer, as a one-element list. A prediction is correct if it matches this answer or one of `metadata.alias` (see `metrics/surface.py`). |
| `metadata.subject` / `relation` / `object` | The source (subject, relation, object) triple, in Wikidata labels. |
| `metadata.subject_id` / `relation_id` / `object_id` | The Wikidata ids for that triple (`Q…` / `P…`). |
| `metadata.alias` | Other accepted names for the answer. They count as correct. |
| `metadata.domain_label` | The topic domain (see below). |
| `metadata.freq_bin` | The subject's popularity bin: `head` / `torso` / `tail`. |
| `metadata.pageview` | The subject's Wikipedia page-view statistic, which sets `freq_bin`. |
| `text_id` | The id of the source text. |
| `grounding.index` | The corpus index used for grounding (`v4_olmo-mix-1124_llama`). |
| `grounding.supporting` | Corpus sentences that state the fact. Each has its matched triple (`rebel_triplet`) and occurrence `count`. |
| `grounding.max_count`, `grounding.total_count` | The largest and the summed `count` over the supporting sentences. |

## Composition

- **Popularity (`freq_bin`):** head 624 · torso 583 · tail 96
- **Domain:** culture 344 · history 211 · religion 180 · society 132 · science 109 · sports 84 · education 77 · health 71 · politics 60 · law 35
- **Relations:** 97 distinct Wikidata relations
