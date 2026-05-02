# Как загрузить библиотеку в отдельный GitHub-репозиторий

1. Создать на GitHub новый репозиторий, например `xai-trust-score`.

2. Распаковать архив.

3. В папке `xai-trust-score` выполнить:

```bash
git init
git add .
git commit -m "Initial standalone trust-score package"
git branch -M main
git remote add origin https://github.com/<username>/xai-trust-score.git
git push -u origin main
```

Если установлен GitHub CLI:

```bash
git init
git add .
git commit -m "Initial standalone trust-score package"
gh repo create xai-trust-score --public --source=. --remote=origin --push
```

Проверка перед загрузкой:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
pytest
xai-trust-score --summary examples/example_summary_by_method.json --output-dir outputs/example_run
```
