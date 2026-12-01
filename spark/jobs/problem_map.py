"""
Читает все JSONL сборщика (posts/groups) рекурсивно, убирает повторные снимки одного поста,
размечает категории тем же словарём (config/categories.json) и считает агрегаты:
    docker compose --profile spark run --rm spark
"""
from __future__ import annotations

import argparse
import json
import re
import time

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

COUNT = T.StructType([T.StructField("count", T.LongType())])
POST_SCHEMA = T.StructType([
    T.StructField("id", T.LongType()), T.StructField("owner_id", T.LongType()),
    T.StructField("_group_id", T.LongType()), T.StructField("_collected_at", T.StringType()),
    T.StructField("date", T.LongType()), T.StructField("text", T.StringType()),
    T.StructField("from_id", T.LongType()), T.StructField("signer_id", T.LongType()),
    T.StructField("marked_as_ads", T.LongType()),
    T.StructField("likes", COUNT), T.StructField("reposts", COUNT),
    T.StructField("views", COUNT), T.StructField("comments", COUNT),
])
GROUP_SCHEMA = T.StructType([
    T.StructField("id", T.LongType()), T.StructField("screen_name", T.StringType()),
    T.StructField("name", T.StringType()), T.StructField("members_count", T.LongType()),
    T.StructField("_collected_at", T.StringType()),
])


def stem_regex(stems: list[str]) -> str:
    # (?U) — чтобы \w в Java-регулярках понимал кириллицу; основа ищется с начала слова
    parts = sorted({re.escape(s.lower().replace("ё", "е")) for s in stems}, key=len, reverse=True)
    return "(?U)(?<!\\w)(?:" + "|".join(parts) + ")"


def read_jsonl(spark: SparkSession, root: str, suffix: str, schema: T.StructType):
    return (spark.read.schema(schema)
            .option("recursiveFileLookup", "true")
            .option("pathGlobFilter", f"*{suffix}")
            .json(root))


def latest(df, keys: list[str]):
    w = Window.partitionBy(*keys).orderBy(F.col("_collected_at").desc_nulls_last())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/data")
    ap.add_argument("--sources", default="/config/sources.csv")
    ap.add_argument("--categories", default="/config/categories.json")
    ap.add_argument("--out", default="/data/spark_out")
    args = ap.parse_args()

    spark = (SparkSession.builder.appName("vk-problem-map")
             .config("spark.sql.session.timeZone", "Europe/Moscow")
             .getOrCreate())
    t0 = time.time()
    lexicon = json.load(open(args.categories, encoding="utf-8"))

    posts = read_jsonl(spark, args.input, "posts.jsonl", POST_SCHEMA).filter(F.col("id").isNotNull())
    posts = posts.withColumn("group_id", F.coalesce(F.col("_group_id"), F.abs("owner_id")))
    posts = latest(posts, ["group_id", "id"])

    groups = latest(
        read_jsonl(spark, args.input, "groups.jsonl", GROUP_SCHEMA).filter(F.col("id").isNotNull()), ["id"]
    ).select(F.col("id").alias("group_id"), "screen_name", "members_count")
    sources = (spark.read.option("header", True).option("comment", "#").csv(args.sources)
               .select(F.lower("screen_name").alias("screen_name"), "district", "kind"))
    groups = groups.withColumn("screen_name", F.lower("screen_name")).join(sources, "screen_name", "left")

    low = F.regexp_replace(F.lower(F.coalesce("text", F.lit(""))), "ё", "е")
    flags = [F.when(low.rlike(stem_regex(stems)), F.lit(cat)) for cat, stems in lexicon["categories"].items() if stems]
    cats = F.filter(F.array(*flags), lambda x: x.isNotNull())
    df = (posts
          .withColumn("ts", F.from_unixtime("date").cast("timestamp"))
          .withColumn("is_complaint", (low.rlike(stem_regex(lexicon["complaint_markers"])) & (F.size(cats) > 0)).cast("int"))
          .withColumn("category", F.explode(F.when(F.size(cats) > 0, cats).otherwise(F.array(F.lit("другое")))))
          .withColumn("comments_n", F.coalesce(F.col("comments.count"), F.lit(0)))
          .withColumn("likes_n", F.coalesce(F.col("likes.count"), F.lit(0)))
          .join(F.broadcast(groups), "group_id", "left")
          .withColumn("district", F.when(F.col("district").isNull() | (F.col("district") == ""), F.lit("(общегородские)")).otherwise(F.col("district")))
          .cache())

    problem_map = (df.groupBy("district", "category", F.date_format("ts", "yyyy-MM").alias("month"))
                   .agg(F.countDistinct("group_id", "id").alias("posts"),
                        F.sum("is_complaint").alias("complaints"),
                        F.sum("comments_n").alias("comments"),
                        F.round(F.avg("likes_n"), 2).alias("avg_likes")))
    time_profile = (df.filter("is_complaint = 1")
                    .groupBy("category", F.dayofweek("ts").alias("weekday_sun1"), F.hour("ts").alias("hour"))
                    .count())
    engagement = (df.groupBy("group_id", "screen_name", "category")
                  .agg(F.count("*").alias("posts"),
                       F.percentile_approx("comments_n", 0.5).alias("median_comments"),
                       F.round(F.avg((F.col("comments_n") == 0).cast("int")), 3).alias("share_no_comments")))

    for name, table in {"problem_map": problem_map, "time_profile": time_profile, "engagement": engagement}.items():
        table.write.mode("overwrite").parquet(f"{args.out}/{name}.parquet")
        table.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{args.out}/{name}_csv")

    n_posts = posts.count()
    print(f"[problem_map] постов (уникальных): {n_posts}, строк после explode: {df.count()}, "
          f"время: {time.time() - t0:.1f} с, результат: {args.out}")
    problem_map.orderBy(F.desc("complaints")).show(20, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
