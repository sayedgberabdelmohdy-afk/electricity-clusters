import pandas as pd

def make_features(data):
    wd = data[data.index.dayofweek < 5]
    we = data[data.index.dayofweek >= 5]
    mean = data.mean()
    return pd.concat([
        (wd.groupby(wd.index.hour).mean() / mean).T.add_prefix("wd_"),
        (we.groupby(we.index.hour).mean() / mean).T.add_prefix("we_"),
    ], axis=1)
