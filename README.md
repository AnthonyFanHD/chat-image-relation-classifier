# chat-image-relation-classifier

## One-line Value | 一句话价值
Classify interpersonal relationships from chat history and image evidence with LLM-based reasoning.
基于聊天记录与图像线索进行人物关系分类，并输出可解释理由。

## Before / After
Before:
- Relationship labeling relied on manual review with low consistency.
- Text and image signals were handled in separate ad-hoc workflows.

After:
- A unified flow combines chat classification and image-assisted reasoning.
- Output includes relation label, confidence hints, and explanation.

## How It Works | 细节
1. `main.py` builds `ChatRelationClassificationFlow`.
2. `modules/classifier.py` handles text-based relation classification.
3. `modules/image_classifier.py` filters face-valid images and generates image descriptions.
4. The flow returns relation name, reasoning, and possibility metadata.

## Tech Stack
- Python, Flask (service scaffold)
- LLM/VLLM endpoint adapters
- YAML-configured classification pipeline

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp configs/global_configs.yaml.demo configs/global_configs.yaml
python main.py
# optional service scaffold
python backend.py
```

## Scope & Limitations
- Public snapshot for portfolio demonstration.
- Backend API routes are scaffold-level in this snapshot and may require extension for production.

## Portfolio Note
Prepared for portfolio reference. Sensitive runtime values are removed.
Non-commercial use only under CC BY-NC 4.0.

## License
CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/
