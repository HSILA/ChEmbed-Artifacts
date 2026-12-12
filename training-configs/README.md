# Training Configurations

YAML training and dataset configurations for all four ChEmbed variants, built on [nomic-ai/contrastors](https://github.com/nomic-ai/contrastors).

| File | Variant | Tokenizer |
|---|---|---|
| [train/chembed_vanilla.yaml](train/chembed_vanilla.yaml) | `ChEmbed_vanilla` | `bert-base-uncased` |
| [train/chembed_full.yaml](train/chembed_full.yaml) | `ChEmbed_full` | [BASF-AI/ChemVocab](https://huggingface.co/BASF-AI/ChemVocab) |
| [train/chembed_plug.yaml](train/chembed_plug.yaml) | `ChEmbed_plug` | [BASF-AI/ChemVocab](https://huggingface.co/BASF-AI/ChemVocab) |
| [train/chembed_progressive_1.yaml](train/chembed_progressive_1.yaml) | `ChEmbed_progressive` (Stage 1) | [BASF-AI/ChemVocab](https://huggingface.co/BASF-AI/ChemVocab) |
| [train/chembed_progressive_2.yaml](train/chembed_progressive_2.yaml) | `ChEmbed_progressive` (Stage 2) | [BASF-AI/ChemVocab](https://huggingface.co/BASF-AI/ChemVocab) |
| [data/chem_contrastive.yaml](data/chem_contrastive.yaml) | Training data shards | N/A |

To train a model, run:

```bash
torchrun --nproc-per-node=4 train.py --config=training-configs/train/<config.yaml> --dtype=bf16
```
