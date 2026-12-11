# Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Step 1: Load the Iris dataset
iris = load_iris()

# Step 2: Separate features and labels
X = iris.data
y = iris.target

# Step 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1
)

# Step 4: Create k-NN model with k=3
knn = KNeighborsClassifier(n_neighbors=3)

# Step 5: Train the model
knn.fit(X_train, y_train)

# Step 6: Predict on test set
y_pred = knn.predict(X_test)

# Step 7: Check accuracy
accuracy = knn.score(X_test, y_test)

# Step 8: Display accuracy
print(f"Test accuracy: {accuracy * 100:.2f}%")
