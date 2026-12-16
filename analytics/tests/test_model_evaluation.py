import numpy as np
import pandas as pd
from nlp import evaluate
from nlp.labels import label_cols
from test_dataset import parts, fill


def test_evaluate_perfect_and_empty_model(parts):
    gold = fill(parts[0]["a"], np.random.default_rng(2))
    gold[label_cols()] = gold[label_cols()].astype(int)
    cats = label_cols()[1:]
    perfect = pd.DataFrame({"group_id": gold["group_id"], "post_id": gold["post_id"],
                            "is_complaint": gold["is_complaint"],
                            "categories": [[c for c in cats if r[c] == 1] for _, r in gold.iterrows()]})
    empty = perfect.head(0)
    table = evaluate.evaluate(gold, {"perfect": perfect, "empty": empty}).set_index("model")
    assert table.loc["perfect", "categories_micro_f1"] == 1.0
    assert table.loc["empty", "categories_micro_f1"] == 0.0
