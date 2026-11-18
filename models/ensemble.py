from pathlib import Path

import numpy as np


data = np.load("../data/processed/alzheimers_processed.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]
feature_headers = data["feature_headers"]

class Node:
    def __init__(self, feature = None, threshold = None, left = None, right = None, value = None):
        self.feature = feature              # index of feature (column in X) ; None for leaves
        self.threshold = threshold          # split point: samples with feature <= threshold go left, the rest go right
        self.left = left                    # feature <= threshold
        self.right = right                  # feature > threshold
        self.value = value                  # prediction stored at a leaf

    def is_leaf(self):
        return self.value is not None       # A node is a leaf if it holds a prediction value

class DecisionTreeRegressor:
    def __init__(self, max_depth = 10, min_samples_split = 2, max_features = None, rng = None):
        self.max_depth = max_depth                      # maximum depth of tree
        self.min_samples_split = min_samples_split      # a node with fewer samples than this (number) becomes a lear
        self.max_features = max_features                # how many randomly chosen features to try per split (None = every feature)
        self.root = None

    def fit(self, X, y):
        self.importances = np.zeros(X.shape[1])         # one score per feature
        self.root = self.build_tree(X, y)

    def build_tree(self, X, y, depth = 0):
        # .shape is an attribute of a numpy array (rows, columns)
        n_samples, n_feats = X.shape

        # Base cases for leaf nodes:
        #       1. too deep
        #       2. too few samples
        #       3. y is already pure
        if (depth >= self.max_depth or n_samples < self.min_samples_split or np.all(y == y[0])):
            return Node(value = np.mean(y))

        # Random feature selection: only a subset of features is tried at each split
        if self.max_features is None:
            max_features = n_feats
        else:
            max_features = min(self.max_features, n_feats)

        feat_idxs = np.random.choice(n_feats, max_features, replace = False)

        best_feat, best_thresh, best_gain = self.best_split(X, y, feat_idxs)

        # no split, stop here
        if best_feat is None:
            return Node(value=np.mean(y))

        # Partition the data and branch one level deeper
        self.importances[best_feat] += n_samples * best_gain   # weighted variance reduction
        left_idxs, right_idxs = self.split(X[:, best_feat], best_thresh)
        left = self.build_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self.build_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        return Node(feature=best_feat, threshold=best_thresh, left=left, right=right)

    def best_split(self, X, y, feat_idxs):
        n = len(y)
        # Start below any possible reduction
        best_variance_reduction = -1
        split_idx, split_thresh = None, None
        parent_variance = np.var(y)

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            # Candidate thresholds (distinct value in this column)
            thresholds = np.unique(X_column)

            for thresh in thresholds:
                left_idxs, right_idxs = self.split(X_column, thresh)

                # skip splits that have each sample on one side
                if len(left_idxs) == 0 or len(right_idxs) == 0:
                    continue

                # Calculate variance reduction
                n = len(y)
                n_l, n_r = len(left_idxs), len (right_idxs)
                var_l, var_r = np.var(y[left_idxs]),  np.var(y[right_idxs])

                # Children's variance; weighted by their share of samples
                child_variance = (n_l / n) * var_l + (n_r / n) * var_r
                variance_reduction = parent_variance - child_variance

                # Keep the best split through iterations
                if variance_reduction > best_variance_reduction:
                    best_variance_reduction = variance_reduction
                    split_idx = feat_idx
                    split_thresh = thresh
 
        return split_idx, split_thresh, best_variance_reduction

    def split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs
 
    def predict(self, X):
        return np.array([self.traverse_tree(x, self.root) for x in X])
 
    def traverse_tree(self, x, node):
        if node.is_leaf():
            return node.value
 
        if x[node.feature] <= node.threshold:
            return self.traverse_tree(x, node.left)
        return self.traverse_tree(x, node.right)

def rmse(y_true, y_pred):       # root mean squared error
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):        # mean absolute error
    return np.mean(np.abs(y_true - y_pred))

def r2(y_true, y_pred):         # coefficient of determination
    num = np.sum((y_true - y_pred) ** 2)
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - num / denom

class RandomForestRegressor:
    def __init__(self, n_estimators=10, max_depth=10, min_samples_split=2, max_features=None, random_state=None):
        self.n_estimators = n_estimators                # number of trees to train
        self.max_depth = max_depth                      # max depth of each tree
        self.min_samples_split = min_samples_split      # minimum samples required to split a node
        self.max_features = max_features                # features tried per split
        self.random_state = random_state                # seed for np.random or None
        self.trees = []
 
    def fit(self, X, y):
        # Seed the global RNG so bootstrap samples and feature choices are repeatable
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.trees = []
        n_samples = X.shape[0]
 
        # Rule of thumb for regression max_features is n_features / 3
        max_features = self.max_features
        if max_features is None:
            max_features = max(1, int(X.shape[1] / 3))
 
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features
            )
            # Bootstrap sample creation
            bootstrap_idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_sample, y_sample = X[bootstrap_idxs], y[bootstrap_idxs]
 
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

        # Sum each trees importances then normalize
        # so that they add up to 1
        imp = np.sum([t.importances for t in self.trees], axis=0)
        self.feature_importances = imp / imp.sum()
        return self
 
    def predict(self, X):
        # Ensemble Step: Collect continuous predictions from every tree
        tree_preds = np.array([tree.predict(X) for tree in self.trees])  # (n_trees, n_samples)
 
        # Aggregate predictions using the mean (average)
        return np.mean(tree_preds, axis=0)
 

def main():
    model = RandomForestRegressor(
        n_estimators=10,
        max_depth=5,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nTest Set")
    print(f"RMSE: {rmse(y_test, predictions):.3f}")
    print(f"MAE:  {mae(y_test, predictions):.3f}")
    print(f"R^2:  {r2(y_test, predictions):.3f}")

    train_preds = model.predict(X_train)
    print("\nTrain Set")
    print(f"RMSE: {rmse(y_train, train_preds):.3f}")
    print(f"MAE:  {mae(y_train, train_preds):.3f}")
    print(f"R^2:  {r2(y_train, train_preds):.3f}\n")

    # All predictions shown as percentage
    for prediction in predictions[:20]:
        print(f"{prediction:.3f}%")

    # Feature importance
    importances = model.feature_importances
    order = np.argsort(importances)[::-1]

    prefixes = ("YearStart_", "LocationAbbr_", "Stratification1_", "Stratification2_")
    is_metadata = np.array([str(h).startswith(prefixes) for h in feature_headers])

    print("\nTop 10 Survey Topics")
    topic_order = [i for i in order if not is_metadata[i]]
    for i in topic_order[:10]:
        print(f"{str(feature_headers[i])}: {importances[i]:.3f}")

if __name__ == "__main__":
    main()
