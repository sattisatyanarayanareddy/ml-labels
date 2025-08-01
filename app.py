import math
from collections import Counter

# Sample dataset: [Outlook, Temperature, Humidity, Wind, PlayTennis]
data = [
    ['Sunny', 'Hot', 'High', 'Weak', 'No'],
    ['Sunny', 'Hot', 'High', 'Strong', 'No'],
    ['Overcast', 'Hot', 'High', 'Weak', 'Yes'],
    ['Rain', 'Mild', 'High', 'Weak', 'Yes'],
    ['Rain', 'Cool', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'Cool', 'Normal', 'Strong', 'No'],
    ['Overcast', 'Cool', 'Normal', 'Strong', 'Yes'],
    ['Sunny', 'Mild', 'High', 'Weak', 'No'],
    ['Sunny', 'Cool', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'Mild', 'Normal', 'Weak', 'Yes'],
    ['Sunny', 'Mild', 'Normal', 'Strong', 'Yes'],
    ['Overcast', 'Mild', 'High', 'Strong', 'Yes'],
    ['Overcast', 'Hot', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'Mild', 'High', 'Strong', 'No']
]

features = ['Outlook', 'Temperature', 'Humidity', 'Wind']

# Calculate entropy
def entropy(data_subset):
    labels = [row[-1] for row in data_subset]
    label_counts = Counter(labels)
    total = len(labels)
    return -sum((count / total) * math.log2(count / total) for count in label_counts.values())

# Split dataset based on a feature
def split_data(data, feature_index, value):
    return [row for row in data if row[feature_index] == value]

# Information Gain
def info_gain(data, feature_index):
    total_entropy = entropy(data)
    feature_values = set(row[feature_index] for row in data)
    weighted_entropy = 0.0
    for value in feature_values:
        subset = split_data(data, feature_index, value)
        weight = len(subset) / len(data)
        weighted_entropy += weight * entropy(subset)
    return total_entropy - weighted_entropy

# ID3 Algorithm
def id3(data, features):
    labels = [row[-1] for row in data]
    if labels.count(labels[0]) == len(labels):
        return labels[0]
    if not features:
        return Counter(labels).most_common(1)[0][0]

    gains = [info_gain(data, i) for i in range(len(features))]
    best_feature_index = gains.index(max(gains))
    best_feature = features[best_feature_index]

    tree = {best_feature: {}}
    feature_values = set(row[best_feature_index] for row in data)
    
    for value in feature_values:
        subset = split_data(data, best_feature_index, value)
        # Remove the used feature from each row
        reduced_subset = [row[:best_feature_index] + row[best_feature_index + 1:] for row in subset]
        subtree = id3(reduced_subset, features[:best_feature_index] + features[best_feature_index + 1:])
        tree[best_feature][value] = subtree

    return tree

# Classify a sample
def classify(tree, features, sample):
    if isinstance(tree, str):
        return tree
    feature = next(iter(tree))
    feature_index = features.index(feature)
    feature_value = sample[feature_index]
    subtree = tree[feature].get(feature_value)
    if not subtree:
        return "Unknown"
    return classify(subtree, features, sample)

# Build tree
decision_tree = id3(data, features)
print("Decision Tree:")
print(decision_tree)

# Classify new sample
new_sample = ['Sunny', 'Cool', 'High', 'Strong']  # should return 'No'
prediction = classify(decision_tree, features, new_sample)
print("\nNew Sample Prediction:", prediction)
