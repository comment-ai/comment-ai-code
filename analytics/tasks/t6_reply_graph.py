"""Задача 6. Граф обсуждений «кто кому отвечает» и поиск лидеров мнений.

Вершины — авторы комментариев (псевдонимизированные id), ребро A → B — A ответил B (вес = число ответов).
Лидеры мнений: высокий взвешенный PageRank и входящая степень (им часто отвечают), посредники — betweenness.
Сообщества — алгоритм Louvain. Граф сохраняется в GEXF для визуализации в Gephi.

    python -m tasks.t6_reply_graph [--group-id 123]
"""
from __future__ import annotations

import argparse

import networkx as nx
import pandas as pd

from vkcity import db


def build_graph(comments: pd.DataFrame) -> nx.DiGraph:
    c = comments[comments["author_id"] > 0]
    root_author = c.set_index(["group_id", "post_id", "comment_id"])["author_id"]
    g = nx.DiGraph()
    for r in c.itertuples():
        target = r.reply_to_user
        if not target and r.thread_root_id:  # ответ в ветке без явного адресата — адресуем автору корня
            target = root_author.get((r.group_id, r.post_id, r.thread_root_id), 0)
        if target and target > 0 and target != r.author_id:
            w = g.get_edge_data(r.author_id, target, {"weight": 0})["weight"]
            g.add_edge(r.author_id, target, weight=w + 1)
    return g


def leaders(g: nx.DiGraph, top: int = 20) -> pd.DataFrame:
    if g.number_of_nodes() == 0:
        return pd.DataFrame()
    pr = nx.pagerank(g, weight="weight")
    k = min(500, g.number_of_nodes())  # приближённая betweenness: точная слишком дорога на больших графах
    btw = nx.betweenness_centrality(g, k=k, weight=None, seed=42)
    communities = nx.community.louvain_communities(g.to_undirected(), weight="weight", seed=42)
    comm_of = {n: i for i, comm in enumerate(communities) for n in comm}
    df = pd.DataFrame({
        "author_id": list(g.nodes),
        "pagerank": [pr[n] for n in g.nodes],
        "in_replies": [g.in_degree(n, weight="weight") for n in g.nodes],
        "out_replies": [g.out_degree(n, weight="weight") for n in g.nodes],
        "betweenness": [btw[n] for n in g.nodes],
        "community": [comm_of[n] for n in g.nodes],
    })
    return df.sort_values("pagerank", ascending=False).head(top).reset_index(drop=True)


def summary(g: nx.DiGraph) -> dict[str, float]:
    und = g.to_undirected()
    largest = max(nx.connected_components(und), key=len) if g.number_of_nodes() else set()
    return {
        "вершин": g.number_of_nodes(),
        "рёбер": g.number_of_edges(),
        "плотность": round(nx.density(g), 6),
        "доля в крупнейшей компоненте": round(len(largest) / max(g.number_of_nodes(), 1), 3),
        "взаимных пар": sum(1 for u, v in g.edges if g.has_edge(v, u)) // 2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-id", type=int, help="только один паблик")
    args = ap.parse_args()
    comments = db.comments()
    if args.group_id:
        comments = comments[comments["group_id"] == args.group_id]
    g = build_graph(comments)
    top = leaders(g)
    top.to_csv(db.report_path("t6_leaders.csv"), index=False)
    nx.write_gexf(g, db.report_path("t6_reply_graph.gexf"))
    print(summary(g))
    print(top)


if __name__ == "__main__":
    main()
