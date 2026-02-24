# include "util.h"
/* =========================
 *   Utility functions
 * ========================= */
double mean(const vector<double>& y) {
    return accumulate(y.begin(), y.end(), 0.0) / y.size();
}

double mse(const vector<double>& y) {
    double m = mean(y);
    double err = 0.0;
    for (double v : y)
        err += (v - m) * (v - m);
    return err / y.size();
}
/* =========================
 *  Best split search (MSE)
 = *======================== */
bool find_best_split(
    const vector<vector<double>>& X,
    const vector<double>& y,
    int max_features,
    int& best_feature,
    double& best_threshold
) {
    int n_samples = X.size();
    int n_features = X[0].size();

    vector<int> feature_indices(n_features);
    iota(feature_indices.begin(), feature_indices.end(), 0);

    random_device rd;
    mt19937 rng(rd());
    shuffle(feature_indices.begin(), feature_indices.end(), rng);
    feature_indices.resize(max_features);

    double best_mse = numeric_limits<double>::max();
    bool found = false;

    for (int feature : feature_indices) {
        vector<pair<double, double>> values;
        for (int i = 0; i < n_samples; ++i)
            values.emplace_back(X[i][feature], y[i]);

        sort(values.begin(), values.end());

        for (int i = 1; i < n_samples; ++i) {
            if (values[i].first == values[i - 1].first)
                continue;

            double threshold = 0.5 * (values[i].first + values[i - 1].first);

            vector<double> y_left, y_right;
            for (auto& p : values) {
                if (p.first <= threshold)
                    y_left.push_back(p.second);
                else
                    y_right.push_back(p.second);
            }

            if (y_left.empty() || y_right.empty())
                continue;

            double total_mse =
            (y_left.size() * mse(y_left) +
            y_right.size() * mse(y_right)) / n_samples;

            if (total_mse < best_mse) {
                best_mse = total_mse;
                best_feature = feature;
                best_threshold = threshold;
                found = true;
            }
        }
    }
    return found;
}

/* =========================
 *  Build regression tree
 = *======================== */
TreeNode* build_tree(
    const vector<vector<double>>& X,
    const vector<double>& y,
    int depth,
    int max_depth,
    int min_samples,
    int max_features
) {
    TreeNode* node = new TreeNode();

    if (depth >= max_depth || y.size() <= min_samples) {
        node->is_leaf = true;
        node->value = mean(y);
        return node;
    }

    int best_feature;
    double best_threshold;

    if (!find_best_split(X, y, max_features, best_feature, best_threshold)) {
        node->is_leaf = true;
        node->value = mean(y);
        return node;
    }

    vector<vector<double>> X_left, X_right;
    vector<double> y_left, y_right;

    for (size_t i = 0; i < X.size(); ++i) {
        if (X[i][best_feature] <= best_threshold) {
            X_left.push_back(X[i]);
            y_left.push_back(y[i]);
        } else {
            X_right.push_back(X[i]);
            y_right.push_back(y[i]);
        }
    }

    if (X_left.empty() || X_right.empty()) {
        node->is_leaf = true;
        node->value = mean(y);
        return node;
    }

    node->is_leaf = false;
    node->feature = best_feature;
    node->threshold = best_threshold;
    node->left = build_tree(X_left, y_left, depth + 1, max_depth, min_samples, max_features);
    node->right = build_tree(X_right, y_right, depth + 1, max_depth, min_samples, max_features);

    return node;
}

/* =========================
 *  Tree prediction
 = *======================== */
double predict_tree(TreeNode* node, const vector<double>& x) {
    if (node->is_leaf)
        return node->value;

    if (x[node->feature] <= node->threshold)
        return predict_tree(node->left, x);
    else
        return predict_tree(node->right, x);
}
