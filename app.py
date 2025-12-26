from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv("student_data.csv")
X = data[['attendance', 'study_hours', 'internal_marks']]
y = data['final_result']

# Train ML model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        attendance = int(request.form["attendance"])
        study_hours = int(request.form["study_hours"])
        internal_marks = int(request.form["internal_marks"])

        prediction = model.predict([[attendance, study_hours, internal_marks]])

        if prediction[0] == 1:
            result = "PASS ✅"
        else:
            result = "FAIL ❌ (Warning Generated)"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
