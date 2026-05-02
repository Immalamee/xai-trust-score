# XAI Trust Score

Отдельная Python-библиотека для trust-oriented ранжирования методов объяснимого искусственного интеллекта.

Библиотека выделена из XAI-агента-оркестратора. Она принимает сводку метрик по explainers, рассчитывает Explainability Score, Robustness Index, штрафы за нестабильность и вычислительную стоимость, а затем формирует итоговый ranking методов.

## Основная задача

`xai-trust-score` отвечает на прикладной вопрос:

> какой explainer лучше выбрать для конкретной пары «модель–данные»?

Объектом оценки является конкретный метод объяснения: Grad-CAM, Score-CAM, Integrated Gradients, SHAP, LIME, ViT Attention, Surrogate Tree и другие.

## Установка из исходников

```bash
git clone https://github.com/<username>/xai-trust-score.git
cd xai-trust-score
pip install -e .
```

## Проверка

```bash
pip install -e .[dev]
pytest
xai-trust-score --summary examples/example_summary_by_method.json --output-dir outputs/example_run
```

## Использование как Python API

```python
from xai_trust_score import compute_trust_score_from_summary

trust_results, ranking, winner = compute_trust_score_from_summary(summary_by_method)

print(ranking)
print(winner)
```

## Использование через CLI

```bash
xai-trust-score --summary examples/example_summary_by_method.json --output-dir outputs/example_run
```

В выходной директории сохраняются:

```text
trust_report.json
trust_ranking.json
winner.json
meta_report.json
```

## Формат входа

Ожидается JSON вида:

```json
{
  "gradcam": {
    "count": 3,
    "deletion_auc": {"mean": 0.21, "std": 0.02},
    "insertion_auc": {"mean": 0.65, "std": 0.05},
    "infidelity": {"mean": 1.8, "std": 0.3},
    "robustness_score": {"mean": 0.72, "std": 0.04},
    "latency_s": {"mean": 0.04, "std": 0.01}
  }
}
```

## Отличие от общего Trust-ADE

Trust-ADE можно рассматривать как общий подход к оценке доверия к ИИ-системе. Эта библиотека реализует более узкую инженерную адаптацию: она оценивает не всю модель и не систему целиком, а отдельные XAI-методы, чтобы выбрать лучший explainer.

## Основная формула

В упрощенном виде:

```text
T(m) = w_es * ES(m) + w_ri * RI(m) + w_eff * Eff(m)
```

При наличии предыдущего запуска применяется drift-aware поправка:

```text
RI'(m) = RI(m) * exp(-gamma * CDR(m))
```

## Структура

```text
xai-trust-score/
├── src/xai_trust_score/
│   ├── scoring.py
│   ├── drift.py
│   ├── io.py
│   ├── report.py
│   └── cli.py
├── examples/
├── tests/
├── pyproject.toml
└── README.md
```

## Лицензия

MIT
