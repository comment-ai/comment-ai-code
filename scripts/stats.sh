#!/usr/bin/env bash
# Сухая статистика набора данных: объём, число объектов, охват по пабликам
#   ./scripts/stats.sh            # из корня репозитория, при запущенном docker compose
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

ch() {
  docker compose exec -T clickhouse clickhouse-client -u "$CLICKHOUSE_USER" --password "$CLICKHOUSE_PASSWORD" \
    --format PrettyCompact -q "$1"
}

echo "===== Сырые выгрузки (JSONL) ====="
du -sh data 2>/dev/null || echo "папки data нет"
du -sh data/run_* 2>/dev/null | tail -5 || true

echo; echo "===== MongoDB: сырые документы ====="
docker compose exec -T mongo mongosh --quiet -u "$MONGO_USER" -p "$MONGO_PASSWORD" --authenticationDatabase admin --eval '
const d = db.getSiblingDB("vk");
d.getCollectionNames().sort().forEach(c => {
  const s = d.runCommand({collStats: c});
  print(c.padEnd(14), String(s.count).padStart(10), "док.", (s.size / 1048576).toFixed(1).padStart(10), "МБ");
});'

echo; echo "===== ClickHouse: объём таблиц ====="
ch "SELECT table, sum(rows) AS rows,
           formatReadableSize(sum(data_uncompressed_bytes)) AS uncompressed,
           formatReadableSize(sum(data_compressed_bytes)) AS compressed
    FROM system.parts WHERE database = 'vk' AND active
    GROUP BY table ORDER BY sum(data_uncompressed_bytes) DESC"

echo; echo "===== Охват по пабликам ====="
ch "SELECT g.screen_name AS screen_name, g.district AS district, count() AS posts,
           sum(p.comments) AS comments_in_vk, min(p.created_at) AS first_post, max(p.created_at) AS last_post
    FROM (SELECT * FROM vk.posts FINAL) AS p
    LEFT JOIN (SELECT * FROM vk.groups FINAL) AS g ON g.group_id = p.group_id
    GROUP BY screen_name, district ORDER BY posts DESC"

echo; echo "===== Итого объектов ====="
ch "SELECT (SELECT count() FROM vk.groups FINAL) AS groups,
           (SELECT count() FROM vk.posts FINAL) AS posts,
           (SELECT count() FROM vk.comments FINAL) AS comments,
           (SELECT uniqExact(author_id) FROM vk.comments FINAL) AS unique_authors,
           (SELECT countIf(is_complaint = 1) FROM vk.post_labels FINAL WHERE model = 'keywords') AS complaints_keywords"

echo; echo "===== Модели разметки ====="
ch "SELECT model, count() AS posts, countIf(is_complaint = 1) AS complaints, max(labeled_at) AS labeled_at
    FROM vk.post_labels FINAL GROUP BY model ORDER BY model"
