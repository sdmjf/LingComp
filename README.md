# EMNLP 2026 — Linguistic Rules as Effective Prompt Compressors

**Every Time I Hire a Linguist, Inference Costs Go Down: On Linguistic Rules as Effective Prompt Compressors**

Jianfei Ma, Zhaoxin Feng, Emmanuele Chersoni, and Si Chen

*Accepted by EMNLP2026*


## Overview

This paper purposes a natural language prompt-compression framework built on a simple premise: much of the information that matters in a prompt can be identified with linguistic knowledge, **without asking another language model to score every token**.

Rather than running an LM during compression, we applies an evolved combination of deterministic lexical, syntactic, semantic, and discourse rules. The evolutionary search is performed offline; the selected compressor runs at deployment time using **CPU-side linguistic processing** only. This makes it a transparent and inference-free alternative to LM-scoring-based prompt compressors.

The paper evaluates our purposed method with a dual-path protocol that considers both downstream answer quality and reconstruction fidelity. Across short-passage QA, multi-document reasoning, and dialogue-memory QA, the evolved compressors remain competitive with recent advanced prompt-compression methods, especially at light-to-moderate compression ratios.

## Advantages

- No LM forward pass at compression time. Compression is performed with deterministic rules, avoiding the extra model-inference cost of token-importance scoring.
- Linguistically grounded. The search space combines signals from lexical, syntactic, semantic, and discourse levels rather than relying on a single heuristic.
- Offline search, efficient deployment. Evolution identifies a competitive rule set once; the resulting compressor can be deployed with CPU-side processing.
- Transparent behavior. The selected rules provide an inspectable account of why content is retained, pruned, or extracted.
- Evaluation beyond one score. The dual-path protocol separates direct task performance from the ability to preserve information needed for reconstruction.

## Methods
We starts with a collection of candidate rules from four linguistic levels: **Lexical, Syntactic, Semantic, Discourse**. An offline evolutionary procedure searches over **combinations of these rules**. At inference time, it applies the selected composition directly to a prompt. **No language model** is used to estimate token importance during this deployment-stage compression.

Prompt compression can appear successful for different reasons. To make this distinction explicit, we evaluate two complementary paths:
- (1) Direct: Can an LLM answer the downstream question from the compressed prompt?
- (2) Reconstruction: Does the compressed prompt preserve information that can be recovered for the downstream task?

## Results in brief
- Linguistic rules alone can form competitive prompt compressors without LM-based scoring at deployment time.
- LingComp is most reliable under light-to-moderate compression; performance drops under more aggressive budgets.
- Direct and reconstruction evaluations show distinct patterns, so a single downstream score is not sufficient to characterize a compressor.
- The strongest evolved rule compositions integrate multiple linguistic levels instead of depending on one type of cue.

This repo including various compressors in specific ratios. (1)Evolved compressor which perform well in the trainset. (2) We also using test set to obtain the better performance compressors in the test set.

## Reproduce the native self-evolution

The released evolution input is `data/evolution_train_data/train.csv`, the
400-example CSV used by the native pilot experiments.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm

export OPENROUTER_API_KEY=...  # receiver-model access
export PROXY_BASE_URL=https://...  # OpenAI-compatible mutation/judge proxy
export PROXY_API_KEY=...

python search/run_experiment_mb.py --iterations 50
```

The first BERTScore evaluation downloads its pretrained model if it is not
already present locally. See [search/README.md](search/README.md) for the
search-specific options.

## Citation

If you find our work useful, please cite:

```bibtex
@article{ma2026lingcomp,
  title   = {Every Time I Hire a Linguist, Inference Costs Go Down: On Linguistic Rules as Effective Prompt Compressors},
  author  = {Ma, Jianfei and Feng, Zhaoxin and Chersoni, Emmanuele and Chen, Si},
  journal = {arXiv preprint arXiv:2607.25335},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.25335}
}
```
