# bilingual-moe

A small mixture-of-experts language model that learns to answer each person in **their** language, at **their** level, from real bilingual (Spanish–English) conversations.

Final project for CS-6321 (NLP), Utah Tech University, Fall 2026 — Zach Walton.

## What it does

- **Upcycles** `Qwen2.5-0.5B` into a mixture of experts: every 2nd layer's MLP is copied into 8 experts with a new top-2 router (12 MoE layers, ~1.6B total / ~0.65B active parameters per token).
- **Supervises the router per axis**: language experts (en → 0, es → 1) and level experts (simple → 3, intermediate → 4, advanced → 5). Experts 2, 6 and 7 are left free.
- **Trains only on real conversations**, formatted the way a diarization system would see them: `[speaker=Person A role=person]: ...`. No names, ages, language tags or level tags in the input.
- **Learns who is being addressed** from `to=` marks on real replies that answer the previous speaker in that speaker's language.
- **Learns the listener's level from their own words** (turn length + word difficulty). The level is a router target only, never part of the input.

Three models are compared: `moe_level` (language + level routing), `moe_lang` (language routing only) and `dense` (no MoE, same data).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the torch build for your CUDA first if needed
pytest -q tests
```

One run (1,419 steps × 32 sequences × 512 tokens, ~23M tokens) takes about 20 minutes on one RTX PRO 6000 in float32.

### Base model

[Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (Apache-2.0) downloads automatically from Hugging Face on the first run. To fetch it ahead of time:

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B
```

## Data

No data is redistributed here. Download each corpus from its source, accept its terms, and place it as shown.

| Corpus | Where to get it | Licence | Put it in |
|---|---|---|---|
| CHILDES FerFuLice | [doi:10.21415/T52S3R](https://doi.org/10.21415/T52S3R) | TalkBank rules | `data/raw/real/childes/FerFuLice/` |
| CHILDES Hoff | [doi:10.21415/3F26-N749](https://doi.org/10.21415/3F26-N749) | TalkBank rules | `data/raw/real/childes/Hoff/` |
| CHILDES Pérez-Bazán | [doi:10.21415/T5TG6M](https://doi.org/10.21415/T5TG6M) | TalkBank rules | `data/raw/real/childes/Perez/` |
| CHILDES Silva-Corvalán | [doi:10.21415/T5WS36](https://doi.org/10.21415/T5WS36) | TalkBank rules | `data/raw/real/childes/SilvaCorvalan/` |
| CHILDES Montes | [doi:10.21415/T50W2S](https://doi.org/10.21415/T50W2S) | TalkBank rules | `data/raw/real/childes/Montes/` |
| CHILDES FMB_home | [doi:10.21415/FWXJ-P781](https://doi.org/10.21415/FWXJ-P781) | TalkBank rules | `data/raw/real/childes/FMB_home/` |
| Bangor Miami | [talkbank.org/biling/access/Bangor/Miami.html](https://talkbank.org/biling/access/Bangor/Miami.html) (doi:10.21415/T5J01D) | GPL-3.0 | `data/raw/real/bangor/` |
| Tangrams Codeswitching Corpus | [doi:10.17605/OSF.IO/M4W8S](https://doi.org/10.17605/OSF.IO/M4W8S) | CC BY 4.0 | `data/raw/real/tangrams/tcc_utterance_osf.csv` |
| CommonAmigos | [github.com/emilyahn/commonamigos](https://github.com/emilyahn/commonamigos) | none stated; cite Ahn et al. (2020) | `data/raw/real/commonamigos/` (clone of the repo) |

TalkBank corpora need a free TalkBank account: log in, then download the transcript zip from each corpus page. Only the `.cha` transcripts are used, and each CHILDES folder keeps its own sub-folders. Follow the TalkBank ground rules and cite each corpus you use.

```
data/raw/real/
├── childes/{FerFuLice,FMB_home,Hoff,Montes,Perez,SilvaCorvalan}/**/*.cha
├── bangor/**/*.cha
├── tangrams/tcc_utterance_osf.csv
└── commonamigos/data/*/*_chat.json
```

## Pipeline

```bash
python scripts/normalize_real.py             # -> data/real/real_corpus.jsonl
python scripts/build_h11.py                  # -> data/processed_h11/{train,val}.jsonl, test prompts, speaker levels
#   --split family  holds out whole families instead of single recordings (writes *_h11f*)
python scripts/train.py configs/h11_moe_level.yaml   # also h11_moe_lang.yaml, h11_dense.yaml
#   override any key: seed=1 run_name=moe_level_h11_s1
python scripts/h11_eval.py --reference-only  # what the real people said (the human baseline)
python scripts/h11_eval.py --run runs/moe_level_h11_s0
python scripts/h11_router_probe.py --run runs/moe_level_h11_s0   # does the router detect the listener's level?
python scripts/build_h11_ctx.py 30 && python scripts/h11_eval.py --run runs/moe_level_h11_s0 --ctx 30
```

`scripts/canon.py` puts every corpus into one plain format (CHAT markup removed, retraced repeats dropped, sentence case, back-to-back turns merged) and labels each turn en / es / mixed with a word-frequency vote.

## Results

Held-out real conversations, split by recording; mean of 3 seeds. Each number is the % of replies in the addressee's language.

| | All | Hard cases | Cross-language | Minority language | CommonAmigos |
|---|---|---|---|---|---|
| Real people (their actual reply) | 71.6 | 37.8 | 17.2 | 50.0 | 36.9 |
| Qwen2.5-0.5B, not fine-tuned | 48.4 | 26.3 | 22.8 | 23.4 | 67.7 |
| dense | 81.1 | 51.3 | 47.8 | 43.5 | 54.7 |
| moe_lang | 81.0 | 52.7 | 51.2 | 43.1 | 59.8 |
| moe_level | 81.5 | 51.7 | 51.9 | 40.3 | 58.6 |

The router picks out the listener's level from their speech alone (AUC ≈ 0.93, children included), but the replies do not change their level beyond what the base model already does. The paper has the full tables, the family-split check, the 30-turn-history rescore and the limitations.

## Layout

```
src/moe_experts/   upcycled MoE and router, training loop, data formatting, word-grade scorer
scripts/           data prep, training entry point, evaluation
configs/           run configs and the word-grade table
tests/             unit tests for formatting and MoE dispatch
```

## Citation

If you use the corpora, cite them: MacWhinney (2000) for CHILDES plus each corpus DOI above; Deuchar & Parafita Couto (2011) for Bangor Miami; Beatty-Martínez et al. (2026), *Scientific Data* 13:1764, for Tangrams; Ahn et al. (2020), SCiL, pp. 254–264, for CommonAmigos.

## Licence

Code: MIT (see `LICENSE`). The base model and each corpus keep their own licences.
