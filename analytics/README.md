# analytics — решение аналитических задач (Python)

Скрипты читают витрину ClickHouse (`vk.v_posts`, `vk.comments`, `vk.post_labels`) и сохраняют таблицы/графики в `reports/`.
У каждой задачи есть чистая функция `run(...)`, которую можно вызывать из Jupyter, и `main()` для запуска из консоли.

```bash
cd analytics
pip install -r requirements.txt
export CLICKHOUSE_HOST=localhost CLICKHOUSE_USER=... CLICKHOUSE_PASSWORD=...   # или source ../.env
python -m tasks.t1_dynamics
python -m pytest -q tests          # смоук-тесты на синтетике, ClickHouse не нужен
```

| № | Задача | Скрипт | Метод (baseline) | Что развивать |
|---|---|---|---|---|
| 1 | Динамика и распределение жалоб по категориям во времени | `tasks/t1_dynamics.py` | таблицы сопряжённости час/день/месяц/сезон, тепловые карты | разложение ряда (тренд/сезонность), STL |
| 2 | Сравнение районов | `tasks/t2_districts.py` | профили категорий, активность на 1000 подписчиков, χ² и остатки | кластеризация районов по профилю (K-means) |
| 3 | Классификация тематик и тональности | `nlp/` (порядок — ниже) | словарь, TF-IDF + LogReg, LLM без обучения, RuBERT; сравнение на золотом наборе | тональность комментариев |
| 4 | Кластеризация и Topic Modeling | `tasks/t4_topics.py` | TF-IDF + NMF, K-means | эмбеддинги + BERTopic/HDBSCAN |
| 5 | Прогноз резонансности | `tasks/t5_virality.py` | HistGradientBoosting по признакам публикации, разбиение по времени | признаки первых часов из `vk.post_stats_history` |
| 6 | Граф обсуждений, лидеры мнений | `tasks/t6_reply_graph.py` | PageRank, степени, betweenness, Louvain; экспорт в Gephi | динамика графа, пересечение авторов между пабликами |
| 7 | Гипотезы «будни / выходные» | `tasks/t7_weekday_weekend.py` | χ², Манна–Уитни, размеры эффекта | поправка на множественные сравнения, бутстрэп |

PySpark-агрегаты по всему корпусу сырых данных — в `../spark/`.

## Задача 3: разметка, обучение, сравнение

```bash
# 1. выборка: золотой набор (только вручную) + обучающий пул, разложенные по разметчикам
python -m nlp.sample_for_labeling --annotators andrey,kostya,stas,katya --gold 300 --overlap 60 --pool 1600
# 2. предразметка пула локальной LLM (LM Studio), люди потом проверяют и ставят checked=1
python -m nlp.llm_label data/labeling/train_*.csv --in-place
# 3. ручная разметка по docs/labeling-guide.md, затем сборка и согласованность
python -m nlp.merge_labels gold  data/labeling/gold_*.csv  --out data/labeling/gold.csv
python -m nlp.merge_labels train data/labeling/train_*.csv --out data/labeling/train.csv
# 4. модели
python -m nlp.train_baseline data/labeling/train.csv --gold data/labeling/gold.csv --write
python -m nlp.llm_label data/labeling/gold.csv --out data/labeling/gold_llm.csv --write-model llm-qwen14b
python -m nlp.train_rubert train data/labeling/train.csv --gold data/labeling/gold.csv --out models/rubert-v1
python -m nlp.train_rubert predict models/rubert-v1
# 5. сравнение всех моделей на золотом наборе → reports/t3_model_comparison.csv
python -m nlp.evaluate data/labeling/gold.csv --models keywords tfidf-logreg-v1 llm-qwen14b rubert-v1
```

Аугментация: `python -m nlp.synthetic.build` создаёт `data/labeling/train_synthetic.csv` — ~260 синтетических постов
(жалобы по всем категориям + «трудные» не-жалобы). Файл подхватывается маской `train_*.csv` в `merge_labels`.
Синтетика — только для обучения: в ClickHouse, статистику и задачи 1–7 не попадает. В отчёте сравните модели
с аугментацией и без неё на золотом наборе.

Золотой набор никогда не предразмечается LLM и не попадает в обучение — иначе сравнение будет нечестным.
Для RuBERT на CPU используйте `--base-model cointegrated/rubert-tiny2`; обучать можно и в Colab (нужен только CSV),
а `predict` запускать здесь. Папка `data/labeling/` в git не попадает (там тексты постов).

## Разметка постов и выбор модели

Все задачи принимают `--model`: какая разметка из `vk.post_labels` используется.
`keywords` пишет ingest автоматически (грубый словарь), ML-модели пишутся под своими именами (`tfidf-logreg-v1`, `rubert-v1`).
Когда появится обученная модель, перезапустите задачи с `--model rubert-v1` — словарь был нужен только для старта.

## Этика и персональные данные

В витрине нет имён: упоминания заменены на `@user`, а при заданном `PSEUDONYMIZE_SALT` id авторов — хеши.
В отчёт и презентацию идут только агрегаты; конкретные id авторов (например, из `t6_leaders.csv`) не публикуются.
