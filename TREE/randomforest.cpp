#include "randomforest.h"

RandomForest::RandomForest(int n_trees_, int max_depth_, int min_samples_,int seed)
 : n_trees(n_trees_), max_depth(max_depth_), min_samples(min_samples_),
    random_seed(seed)
{

}
void RandomForest::fit(const vector<vector<double>>& X, const vector<double>& y)
{
    int n_features = X[0].size();
    max_features = sqrt(n_features);


    mt19937 rng(random_seed);
    uniform_int_distribution<int> dist(0, X.size() - 1);

    for (int i = 0; i < n_trees; ++i) {
        vector<vector<double>> X_sample;
        vector<double> y_sample;

        for (size_t j = 0; j < X.size(); ++j) {
            int idx = dist(rng);
            X_sample.push_back(X[idx]);
            y_sample.push_back(y[idx]);
        }

        trees.push_back(
            build_tree(X_sample, y_sample, 0, max_depth, min_samples, max_features)
            );
    }
}
double RandomForest::predict(const vector<double>& x) const
{
    double sum = 0.0;
    for (auto* tree : trees)
        sum += predict_tree(tree, x);
    return sum / trees.size();
}
