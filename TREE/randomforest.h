#ifndef RANDOMFOREST_H
#define RANDOMFOREST_H
# include "util.h"
class RandomForest
{
public:
    int n_trees;
    int max_depth;
    int min_samples;
    int max_features;
    int random_seed = 1;
    vector<TreeNode*> trees;
    RandomForest(int n_trees_, int max_depth_, int min_samples_,int seed);
    void fit(const vector<vector<double>>& X, const vector<double>& y);
    double predict(const vector<double>& x) const;
};

#endif // RANDOMFOREST_H
