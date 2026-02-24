#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
# include <stdio.h>

using namespace std;
/* =========================
 *   Tree Node
 * ========================= */
struct TreeNode {
    bool is_leaf;
    double value;

    int feature;
    double threshold;

    TreeNode* left;
    TreeNode* right;

    TreeNode() : is_leaf(true), value(0.0), left(nullptr), right(nullptr) {}
};
double mean(const vector<double>& y);
double mse(const vector<double>& y);
bool find_best_split(
    const vector<vector<double>>& X,
    const vector<double>& y,
    int max_features,
    int& best_feature,
    double& best_threshold
);
TreeNode* build_tree(
    const vector<vector<double>>& X,
    const vector<double>& y,
    int depth,
    int max_depth,
    int min_samples,
    int max_features
);
double predict_tree(TreeNode* node, const vector<double>& x) ;
