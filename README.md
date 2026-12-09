# comment-ai-code

## Схема ClickHouse

Примените схему к запущенному ClickHouse из корня репозитория.

```sh
clickhouse-client --multiquery < clickhouse/schema.sql
```

При загрузке сопоставляйте VK `id` с идентификатором сущности, `from_id` с
`author_id`, а `_collected_at` с `collected_at`. Счётчики публикаций берутся из
вложенных полей `count`. Ответы из `thread.items` загружаются отдельными строками
с идентификатором родительского комментария в `parent_comment_id`.

Таблицы `vk.groups`, `vk.posts`, `vk.comments` и `vk.post_labels` хранят актуальные
версии записей при чтении с `FINAL`. Результаты классификации хранятся отдельно
для каждой модели. Новые снимки публикаций автоматически попадают в
`vk.post_metrics_history`, где их можно читать с `FINAL` для устранения
дубликатов по времени сбора. Представления `vk.community_activity` и
`vk.problem_map` дают месячные агрегаты активности и классификации.
