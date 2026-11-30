from xgboost import XGBClassifier, plot_tree
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
import numpy as np
import json 
import re
import math
import copy
import pprint

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
breast_cancer_model = XGBClassifier(n_estimators=3, max_depth=2, base_score=0.5)
breast_cancer_model.fit(X_train, y_train)

predictions = breast_cancer_model.predict(X_test)
print("Accuracy: " + str(accuracy_score(predictions, y_test)))

fig, axes = plt.subplots(3, 1, figsize=(20, 15))
for i, ax in enumerate(axes):
    plot_tree(breast_cancer_model, tree_idx=i, ax=ax)
    ax.set_title(f"Tree {i}")
plt.tight_layout()
plt.savefig("xgboost_trees.png")
# plt.show()

print("\n##########################################\n")
breast_cancer_model.get_booster().dump_model("trees.json", dump_format="json")
with open("trees.json", "r") as f:
    trees_json = f.read()
    # print(trees_json)
    for i in range(3):
        print(f"Tree {i} JSON representation:")
        print(trees_json.split("},")[i] + "}")

print("\n##########################################\n")
first_x_pred=breast_cancer_model.predict(X_test[:1], output_margin=True)
print("First prediction (output margin):", first_x_pred)
print("First prediction (probabilities):", breast_cancer_model.predict_proba(X_test[:1]))
print("First prediction (class):", breast_cancer_model.predict(X_test[:1]))
print("First prediction (real value):", y_test[0])
names = load_breast_cancer().feature_names

for f in [7, 16, 20, 22, 23, 27]:
    print(f"f{f:<2} {names[f]:<22} {np.float32(X_test[0][f])!r}" )

print("\n##########################################\n")

def eval_trees(trees, x):
    # print(trees)
    logits = 0.0
    for i, tree in enumerate(trees):
        node = tree
        # print('node',node)
        while "leaf" not in node:
            # print(node)
            feature_index = int(re.sub(r'\D', '', node["split"]))
            threshold = np.float32(node["split_condition"])
            # print(f"Tree {i} - Feature index: {feature_index}, Threshold: {threshold}, Value: {x[feature_index]}")
            yes_node = node["yes"]
            no_node = node["no"]
            children = {child["nodeid"]: child for child in node["children"]}
            if np.float32(x[feature_index]) < threshold:
                node = children[yes_node]
            else:
                node = children[no_node]
        # print(f"Tree {i} prediction: {node['leaf']}")
        logits += node['leaf']
    # print(f"Logit sum: {logits}")
    return logits


with open("trees.json", "r") as f:
    trees_json = json.load(f)
    logits = eval_trees(trees_json, X_test[0])
    probability = 1 / (1 + math.exp(-logits))
    print(f"Logits: {logits}")
    print(f"Probability: {probability}")

print("\n##########################################\n")

model_logits = breast_cancer_model.predict(X_test, output_margin=True)
model_probability = breast_cancer_model.predict_proba(X_test)[:, 1]
# print(f"Model Logits: {model_logits}")
# print(f"Model Probabilities: {model_probability}")
calculated_logits =[eval_trees(trees_json, case) for case in X_test]
calculated_probability = [1 / (1 + math.exp(-logit)) for logit in calculated_logits]
# print(f"Calculated Logits: {calculated_logits}")
# print(f"Calculated Probabilities: {calculated_probability}")

print('max difference in logits:', np.max(np.abs(model_logits - calculated_logits)))
print('max difference in probabilities:', np.max(np.abs(model_probability - calculated_probability)))

calculated_classes = (np.array(calculated_logits) > 0)
model_classes = breast_cancer_model.predict(X_test)
print('max difference in classes:', accuracy_score(model_classes, calculated_classes))

print("\n##########################################\n")
"""
This section uses a set selection of 16 for leaf and feature bits.
It then scales the feature values to the range [0, 2^BITS_SELECTED - 1]/f_max, where f_max is the maximum value of the feature in the training set.
It then goes through the xgboost trees and scales the threshold values to the same range.
Then it goes through the tree and scales the leaf values by 2^k where k is the maximum value that can be represented by the number of bits selected for the leaf values.
It then evaluates the trees on the test set and compares the results to the original model.
"""
# finds max and mins and scales features to the range [0, 2^BITS_SELECTED - 1]/f_max
BITS_SELECTED = 16
LEAF_BITS = 16
def find_used_features(node):
    """Return the set of feature indices split on in this node and every node below it."""
    # Base case: a leaf splits on nothing.
    if "leaf" in node:
        return set()

    # This node's feature: 'f27' -> 27
    features = {int(re.sub(r'\D', '', node["split"]))}

    # Recursive case: add every feature used anywhere in the children.
    for child in node["children"]:
        features |= find_used_features(child)   # |= adds one set to another
    return features

########################################################################################################
# function to make all these variables local to the function, so they don't pollute the global namespace
########################################################################################################
def phase3():

    # Combine the sets from all trees, then sort so the order is always the same.
    used_features = sorted(set().union(*(find_used_features(tree) for tree in trees_json)))

    feature_ranges = {}
    for feature in used_features:
        feature_ranges[feature] = {'min': np.min(X_train[:, feature]), 'max': np.max(X_train[:, feature]), 'scale': (2 ** BITS_SELECTED - 1) / np.max(X_train[:, feature])}
    print("Feature ranges:", feature_ranges)


    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # scales each feature to the range [0, 2^BITS_SELECTED - 1]/f_max 
    for feature in used_features:
        X_train_scaled[:, feature] = np.clip(np.round((X_train_scaled[:, feature]) * feature_ranges[feature]['scale']), 0, 2 ** BITS_SELECTED - 1)
        X_test_scaled[:, feature] = np.clip(np.round((X_test_scaled[:, feature]) * feature_ranges[feature]['scale']), 0, 2 ** BITS_SELECTED - 1)

    X_train_scaled = X_train_scaled.astype(np.int64)
    X_test_scaled = X_test_scaled.astype(np.int64)

    print("Scaled training data (first 5 samples):", X_train_scaled[:5])
    print("X train type:", X_train_scaled.dtype)
    print("Number of clipped values in test data:", (X_test_scaled == 65535).sum(axis=0))

    def scale_tree(node, feature_ranges, bits, k):
        # if leaf in a node, scale the leaf value and store it in a new key "leaf_q"
        # then check its a valid number for the given number of bits, if not raise an assertion error
        if "leaf" in node:
            node["leaf_q"] = int(np.round(node["leaf"] * 2**k))
            assert abs(node["leaf_q"]) <= 2 ** (LEAF_BITS - 1) - 1, f"Leaf value {node['leaf_q']} exceeds max representable value for {LEAF_BITS} bits"
            return

        feature = int(re.sub(r'\D', '', node["split"]))
        scale = feature_ranges[feature]['scale']

        # create threshold_q key in the node and store the quantized threshold value in it, using the scale factor for the feature
        t_q = np.clip(np.round(node["split_condition"] * scale), 0, 2 ** bits - 1)
        node["threshold_q"] = int(t_q)   # one number, so int() works here    

        for child in node["children"]:
            scale_tree(child, feature_ranges, bits, k)



    max_leaf = max(abs(leaf["leaf"]) for tree in trees_json for node in tree["children"] for leaf in node["children"])
    k = math.floor(math.log2((2 ** (LEAF_BITS - 1) - 1) / max_leaf))
    print(f"Max leaf value: {max_leaf}, k: {k}")

    # Work on a copy so the float trees stay untouched for the float walker.
    scaled_trees = copy.deepcopy(trees_json)
    for tree in scaled_trees:
        scale_tree(tree, feature_ranges, BITS_SELECTED, k=k)

    print("scaled_trees:", scaled_trees)

    print("\n##########################################\n")

    def eval_trees_scaled(scaled_trees, case):
        # print(trees)
        sum_q = 0
        for i, tree in enumerate(scaled_trees):
            node = tree
            while "leaf" not in node:
                feature_index = int(re.sub(r'\D', '', node["split"]))
                threshold =  node["threshold_q"]
                yes_node = node["yes"]
                no_node = node["no"]
                children = {child["nodeid"]: child for child in node["children"]}
                assert isinstance(int(case[feature_index]), int)
                if case[feature_index] < threshold:
                    node = children[yes_node]
                else:
                    node = children[no_node]
            sum_q += node['leaf_q']
        return sum_q


    model_logits = breast_cancer_model.predict(X_test, output_margin=True)
    model_probability = breast_cancer_model.predict_proba(X_test)[:, 1]
    # print(f"Model Logits: {model_logits}")
    # print(f"Model Probabilities: {model_probability}")
    calculated_sum_q =[eval_trees_scaled(scaled_trees, case) for case in X_test_scaled]
    calculated_logits_scaled = [sum_q / 2**k for sum_q in calculated_sum_q]
    calculated_probability = [1 / (1 + math.exp(-logit)) for logit in calculated_logits_scaled]
    # print(f"Calculated Logits: {calculated_logits_scaled}")
    # print(f"Calculated Probabilities: {calculated_probability}")

    print('max difference in logits:', np.max(np.abs(model_logits - calculated_logits_scaled)))
    print('max difference in probabilities:', np.max(np.abs(model_probability - calculated_probability)))

    print('max difference in classes:', accuracy_score(breast_cancer_model.predict(X_test), (np.array(calculated_logits_scaled) > 0)))
phase3()

"""
writes the above phase 3 function but now allowing for feature and leaf bits to be iterated over
"""
def eval_trees_scaled(scaled_trees, case):
    # print(trees)
    sum_q = 0
    for i, tree in enumerate(scaled_trees):
        node = tree
        while "leaf" not in node:
            feature_index = int(re.sub(r'\D', '', node["split"]))
            threshold =  node["threshold_q"]
            yes_node = node["yes"]
            no_node = node["no"]
            children = {child["nodeid"]: child for child in node["children"]}
            assert isinstance(int(case[feature_index]), int)
            if case[feature_index] < threshold:
                node = children[yes_node]
            else:
                node = children[no_node]
        sum_q += node['leaf_q']
    return sum_q

def build_and_eval(feature_bits, leaf_bits):
    used_features = sorted(set().union(*(find_used_features(tree) for tree in trees_json)))
    feature_scale = {feature: (2 ** feature_bits - 1) / np.max(X_train[:, feature]) for feature in used_features}
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # scales each feature to the range [0, 2^feature_bits - 1]/f_max 
    for feature in used_features:
        X_train_scaled[:, feature] = np.clip(np.round((X_train_scaled[:, feature]) * feature_scale[feature]), 0, 2 ** feature_bits - 1)
        X_test_scaled[:, feature] = np.clip(np.round((X_test_scaled[:, feature]) * feature_scale[feature]), 0, 2 ** feature_bits - 1)

    X_train_scaled = X_train_scaled.astype(np.int64)
    X_test_scaled = X_test_scaled.astype(np.int64)

    def scale_tree(node, feature_scale, feature_bits, k):
        # if leaf in a node, scale the leaf value and store it in a new key "leaf_q"
        # then check its a valid number for the given number of bits, if not raise an assertion error
        if "leaf" in node:
            node["leaf_q"] = int(np.round(node["leaf"] * 2**k))
            assert abs(node["leaf_q"]) <= 2 ** (leaf_bits - 1) - 1, f"Leaf value {node['leaf_q']} exceeds max representable value for {leaf_bits} bits"
            return

        feature = int(re.sub(r'\D', '', node["split"]))
        scale = feature_scale[feature]

        # create threshold_q key in the node and store the quantized threshold value in it, using the scale factor for the feature
        t_q = np.clip(np.round(node["split_condition"] * scale), 0, 2 ** feature_bits - 1)
        node["threshold_q"] = int(t_q)   # one number, so int() works here    

        for child in node["children"]:
            scale_tree(child, feature_scale, feature_bits, k)

    max_leaf = max(abs(leaf["leaf"]) for tree in trees_json for node in tree["children"] for leaf in node["children"])
    k = math.floor(math.log2((2 ** (leaf_bits - 1) - 1) / max_leaf)) 

    # Work on a copy so the float trees stay untouched for the float walker.
    scaled_trees = copy.deepcopy(trees_json)
    for tree in scaled_trees:
        scale_tree(tree, feature_scale, feature_bits, k=k)

    X_recombined = np.concatenate((X_train,X_test))
    model_logits = breast_cancer_model.predict(X_recombined, output_margin=True)
    model_probability = breast_cancer_model.predict_proba(X_recombined)[:, 1]

    X_scaled_combined = np.concatenate((X_train_scaled, X_test_scaled))
    calculated_sum_q =[eval_trees_scaled(scaled_trees, case) for case in X_scaled_combined]
    calculated_logits_scaled = [sum_q / 2**k for sum_q in calculated_sum_q]
    calculated_probability = [1 / (1 + math.exp(-logit)) for logit in calculated_logits_scaled]

    print(f"""Feature bits: {feature_bits}, Leaf bits: {leaf_bits}: Max difference in logits: {np.max(np.abs(model_logits - calculated_logits_scaled))}, Max difference in probabilities: {np.max(np.abs(model_probability - calculated_probability))}, Max difference in classes: {accuracy_score(breast_cancer_model.predict( X_recombined), (np.array(calculated_logits_scaled) > 0))}""")

    return scaled_trees, k, feature_scale 

print("\n##########################################\n")

print("Evaluating different feature bits with fixed leaf bits (16):")
for feature_bits in range(17, 1,-1):
    build_and_eval(feature_bits, 16)

print("\nEvaluating different leaf bits with fixed feature bits (16):")
for leaf_bits in range(17, 1,-1):
    build_and_eval(16, leaf_bits)


print("\n##########################################\n")

print(f"\nBest selected bits")
scaled_tree_selected, k_found, feature_scale_found = build_and_eval(feature_bits=12, leaf_bits=8)


used_features_selected = sorted(set().union(*(find_used_features(tree) for tree in trees_json)))
quantized_model = {
    "feature_bits": 12,
    "leaf_bits": 8,
    "sum_bits": 10,
    "k": k_found,
    "class_rule": "sum_q > 0",
    "used_features": used_features_selected,
    "scale": feature_scale_found,
    "trees": scaled_tree_selected
    }

# pprint.pprint(quantized_model, sort_dicts=False)
with open("quantized_model.json", "w") as f:
    json.dump(quantized_model, f, indent=2)

used_features = quantized_model["used_features"]
max_q = 2 ** quantized_model["feature_bits"] - 1                       
sum_lo = -(2 ** (quantized_model["sum_bits"] - 1))                    
sum_hi = 2 ** (quantized_model["sum_bits"] - 1) - 1

X_all = np.concatenate((X_train, X_test))
reference_classes = breast_cancer_model.predict(X_all)

mismatches = 0
with open("test_vectors.txt", "w") as out:
    for row, x in enumerate(X_all):
        # Quantize one 30-column row. Only the used columns get filled in; the
        # walker never reads the others, so they stay 0.
        x_q = np.zeros(X_all.shape[1], dtype=np.int64)
        for feature in used_features_selected:
            scale = quantized_model["scale"][feature]
            x_q[feature] = np.clip(np.round(x[feature] * scale), 0, max_q)

        # The golden model's output for this row.
        sum_q = int(eval_trees_scaled(quantized_model["trees"], x_q))
        assert sum_lo <= sum_q <= sum_hi, f"row {row}: sum_q {sum_q} overflows {quantized_model['sum_bits']} bits"
        class_q = int(sum_q > 0)

        if class_q != reference_classes[row]:
            mismatches += 1

        # One line: 6 inputs in used_features order, then sum_q, then class.
        # int() turns each np.int64 into a plain number before it becomes text.
        fields = [int(x_q[feature]) for feature in used_features] + [sum_q, class_q]
        out.write(" ".join(str(v) for v in fields) + "\n")

print(f"wrote {len(X_all)} vectors to test_vectors.txt, {mismatches} class mismatches vs XGBoost")