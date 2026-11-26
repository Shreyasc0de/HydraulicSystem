"""Single decision tree: a simple, readable model tested the same leak-free way as ours."""
NAME = "Decision tree (max depth 6)"
DESCRIPTION = ("One decision tree limited to 6 levels: easy to read and explain. "
               "Tested leak-free and compared with our best model per fault.")

from sklearn.tree import DecisionTreeClassifier


def make_model(target):
    return DecisionTreeClassifier(max_depth=6, random_state=42)
