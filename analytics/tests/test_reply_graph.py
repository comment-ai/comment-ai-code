from tasks import t6_reply_graph


def test_t6_reply_graph(comments):
    g = t6_reply_graph.build_graph(comments)
    assert g.number_of_edges() > 0
    top = t6_reply_graph.leaders(g, top=5)
    assert len(top) == 5 and top["pagerank"].is_monotonic_decreasing
    assert t6_reply_graph.summary(g)["вершин"] == g.number_of_nodes()
