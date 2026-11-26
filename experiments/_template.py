"""
Template for a new experiment. Copy this file, rename it without the leading "_"
(for example my_model.py), and fill in ONE of the two options below.
"""
NAME = "My experiment"
DESCRIPTION = "One sentence on what it tests."

# Option 1: a classifier. The runner tests it leak-free on valve, pump leakage and
# accumulator, and compares it with our models.
# from sklearn.neighbors import KNeighborsClassifier
# def make_model(target):
#     return KNeighborsClassifier(n_neighbors=15)

# Option 2: any analysis. ctx gives you: ctx["df"] (all 2,205 cycles), ctx["features"]
# (the 87 feature names), ctx["labels"], ctx["runs_of"](target), ctx["evaluate"](make_model).
# def run(ctx):
#     df = ctx["df"]
#     return {"summary": "What you found, in a sentence or two.",
#             "table": [{"metric": "rows", "value": len(df)}],
#             "figure": None}   # or a matplotlib figure
