CREATE DATABASE IF NOT EXISTS vk;

CREATE TABLE IF NOT EXISTS vk.groups
(
    group_id UInt64,
    screen_name String,
    name String,
    district LowCardinality(String),
    kind LowCardinality(String),
    members_count UInt64,
    collected_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(collected_at)
ORDER BY group_id;

CREATE TABLE IF NOT EXISTS vk.posts
(
    group_id UInt64,
    post_id UInt64,
    author_id Int64,
    created_at DateTime('UTC'),
    text String,
    likes UInt64,
    reposts UInt64,
    views UInt64,
    comments UInt64,
    collected_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(collected_at)
ORDER BY (group_id, post_id);

CREATE TABLE IF NOT EXISTS vk.comments
(
    group_id UInt64,
    post_id UInt64,
    comment_id UInt64,
    parent_comment_id Nullable(UInt64),
    author_id Int64,
    created_at DateTime('UTC'),
    text String,
    likes UInt64,
    collected_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(collected_at)
ORDER BY (group_id, post_id, comment_id);

CREATE TABLE IF NOT EXISTS vk.post_labels
(
    group_id UInt64,
    post_id UInt64,
    model LowCardinality(String),
    categories Array(String),
    is_complaint Bool,
    score Float32,
    labeled_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(labeled_at)
ORDER BY (group_id, post_id, model);

CREATE TABLE IF NOT EXISTS vk.post_metrics_history
(
    group_id UInt64,
    post_id UInt64,
    collected_at DateTime64(6, 'UTC'),
    likes UInt64,
    reposts UInt64,
    views UInt64,
    comments UInt64
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(collected_at)
ORDER BY (group_id, post_id, collected_at);

-- Capture each incoming snapshot before the posts table merges older versions.
CREATE MATERIALIZED VIEW IF NOT EXISTS vk.capture_post_metrics
TO vk.post_metrics_history
AS
SELECT group_id, post_id, collected_at, likes, reposts, views, comments
FROM vk.posts;

CREATE VIEW IF NOT EXISTS vk.community_activity AS
SELECT
    p.group_id AS group_id,
    g.screen_name AS screen_name,
    g.district AS district,
    toStartOfMonth(toTimeZone(p.created_at, 'Europe/Moscow')) AS month,
    count() AS posts,
    sum(p.comments) AS comments_in_vk,
    avg(p.likes) AS avg_likes
FROM (SELECT * FROM vk.posts FINAL) AS p
LEFT JOIN (SELECT * FROM vk.groups FINAL) AS g ON p.group_id = g.group_id
GROUP BY p.group_id, g.screen_name, g.district, month;

CREATE VIEW IF NOT EXISTS vk.problem_map AS
SELECT
    if(empty(g.district), '(общегородские)', g.district) AS district,
    l.model AS model,
    arrayJoin(if(empty(l.categories), ['другое'], arrayDistinct(l.categories))) AS category,
    toStartOfMonth(toTimeZone(p.created_at, 'Europe/Moscow')) AS month,
    count() AS posts,
    countIf(l.is_complaint) AS complaints,
    sum(p.comments) AS comments_in_vk
FROM (SELECT * FROM vk.post_labels FINAL) AS l
INNER JOIN (SELECT * FROM vk.posts FINAL) AS p
    ON l.group_id = p.group_id AND l.post_id = p.post_id
LEFT JOIN (SELECT * FROM vk.groups FINAL) AS g ON p.group_id = g.group_id
GROUP BY district, l.model, category, month;
