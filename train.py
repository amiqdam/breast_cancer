import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import argparse
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Set experiment before any other MLflow operations
# mlflow.set_experiment("breast-cancer-logreg-mlflow")
# mlflow.set_experiment("breast-cancer-logreg")

parser = argparse.ArgumentParser()
parser.add_argument("--C", type=float, default=0.1, help="Inverse of regularization strength")
parser.add_argument("--max_iter", type=int, default=100, help="Maximum number of iterations")
args = parser.parse_args()

# load data
X, y = load_breast_cancer (return_X_y = True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# hyperparameter
# Args
C = args.C
max_iter = args.max_iter

# If basic iteration
#C = 0.4
#c = [0.01, 0.02, 0.1, 0.2, 1, 2, 10]
#max_iter = 50
# for C in c:
# with mlflow.start_run():
model = LogisticRegression(C=C, max_iter=max_iter)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# logging parameter in mlflow
mlflow.log_param("C",C)
mlflow.log_param("max_iter",max_iter)

# logging metrics
mlflow.log_metric("accuracy", acc)
mlflow.log_metric("f1_score", f1)

# log model
mlflow.sklearn.log_model(model,
  "model",
   registered_model_name="logistic_regression_model")

print("Accuracy: ", acc)
print("F1 Score: ", f1)
